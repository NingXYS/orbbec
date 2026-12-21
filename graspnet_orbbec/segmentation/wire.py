"""SAM2线材掩码、中心线与端部附近二维候选。"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import heapq
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from common.config import Config, load_config
from common.paths import ROOT


class SegmentationError(ValueError):
    """没有可验证的线材掩码或几何信息。"""


@dataclass
class WireInstance:
    instance_id: str
    source_mask_id: str
    mask: np.ndarray
    paths_xy: list[np.ndarray]
    geometry: dict
    ambiguity_reasons: list[str] = field(default_factory=list)

    @property
    def ambiguous(self):
        return bool(self.ambiguity_reasons)

    def to_dict(self):
        return {'instance_id': self.instance_id, 'source_mask_id': self.source_mask_id,
                'mask_file': f'instance_{self.instance_id}.png', 'mask_pixels': int(self.mask.sum()),
                'centerlines_xy': [p.astype(int).tolist() for p in self.paths_xy],
                'geometry': self.geometry, 'instance_ambiguous': self.ambiguous,
                'ambiguity_reasons': list(self.ambiguity_reasons),
                'identity_scope': 'single_image_mask_hypothesis'}


@dataclass
class WireResult:
    image_bgr: np.ndarray
    mask: np.ndarray
    skeleton: np.ndarray
    centerline_xy: np.ndarray
    candidates: list[dict]
    score: float
    elapsed_s: float
    crop_xyxy: list[int]
    warnings: list[str] = field(default_factory=list)
    target: str = "线材"
    paths_xy: list[np.ndarray] = field(default_factory=list)
    end_regions: list[np.ndarray] = field(default_factory=list)
    automation: dict = field(default_factory=dict)
    terminal_detections: list[dict] = field(default_factory=list)
    terminal_masks: list[np.ndarray] = field(default_factory=list)
    grasp_policy: dict = field(default_factory=dict)
    grasp_plans: list[dict] = field(default_factory=list)
    manual_terminal_annotations: list[dict] = field(default_factory=list)
    instances: list[WireInstance] = field(default_factory=list)
    path_instance_ids: list[str] = field(default_factory=list)
    source_masks: list[np.ndarray] = field(default_factory=list)
    instance_relations: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "target": self.target, "mask_pixels": int(self.mask.sum()), "sam_score": self.score,
            "elapsed_s": self.elapsed_s, "crop_xyxy": self.crop_xyxy,
            "centerline_xy": self.centerline_xy.astype(int).tolist(),
            "centerlines_by_component": [p.astype(int).tolist() for p in self.paths_xy],
            "candidates": self.candidates, "warnings": self.warnings,
            "terminal_semantics_verified": False, "robot_pose_valid": False,
            "coordinate_space": "original_rgb_pixels",
            "automation": self.automation,
            "terminal_detections": self.terminal_detections,
            "grasp_policy": self.grasp_policy, "grasp_plans": self.grasp_plans,
            "manual_terminal_annotations": self.manual_terminal_annotations,
            "wire_instances_schema_version": 1,
            "instances": [instance.to_dict() for instance in self.instances],
            "path_instance_ids": self.path_instance_ids,
            "source_masks": [{'source_mask_id': f'S{i+1:03d}',
                              'mask_file': f'source_mask_S{i+1:03d}.png'}
                             for i in range(len(self.source_masks))],
            "instance_relations": self.instance_relations,
            "instance_ambiguous": any(instance.ambiguous for instance in self.instances),
        }


def _end_region(mask, tip, radius):
    """沿前景连通路径扩展端部区域，避免圆形邻域吞入旁边的背景/另一根线。"""
    region = np.zeros_like(mask)
    h, w = mask.shape
    tx, ty = map(int, tip)
    distances = {(ty, tx): 0.0}
    queue = [(0.0, ty, tx)]
    while queue:
        distance, y, x = heapq.heappop(queue)
        if distance > distances[(y, x)]:
            continue
        region[y, x] = True
        for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            ny, nx = y + dy, x + dx
            d = distance + (1.41421356 if dx and dy else 1)
            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and d <= radius and d < distances.get((ny, nx), np.inf):
                distances[(ny, nx)] = d
                heapq.heappush(queue, (d, ny, nx))
    return region


def _prompt_components(mask: np.ndarray, positives: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if count <= 1:
        raise SegmentationError("分割未得到前景像素")
    if len(positives):
        ids = labels[positives[:, 1], positives[:, 0]]
        if np.any(ids == 0):
            raise SegmentationError("分割未覆盖全部前景点")
        chosen = np.unique(ids)
    else:
        # 线材可能出画后再入画，不能静默丢掉第二段；后续逐段提示歧义。
        chosen = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= 12)
        chosen = chosen[chosen > 0]
    return np.isin(labels, chosen)


def _skeleton_graph(skeleton):
    yx = np.argwhere(skeleton)
    ids = {tuple(p): i for i, p in enumerate(yx)}
    graph = [[] for _ in yx]
    for i, (y, x) in enumerate(yx):
        for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
            j = ids.get((y+dy, x+dx))
            # 数字骨架转角的冗余对角边会伪造分叉；真实斜线仍保留对角连接。
            if j is not None and not (dx and dy and ((y, x+dx) in ids or (y+dy, x) in ids)):
                graph[i].append((j, 1.41421356 if dx and dy else 1.0))
    return yx, graph


def _instance_geometry(mask, skeleton, path, crop):
    yx, graph = _skeleton_graph(skeleton)
    degrees = np.array([len(neighbors) for neighbors in graph])
    widths = 2*cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)[skeleton]
    median = float(np.median(widths)) if len(widths) else 0.0
    p95 = float(np.percentile(widths, 95)) if len(widths) else 0.0
    turns = np.array([], float)
    step = 8
    # 长线两端各 12px 的端面/孔洞毛刺不参与切线突变判定。
    trim = 12 if len(path) >= 64 else 0
    interior = path[trim:len(path)-trim] if trim else path
    if len(interior) > 2*step:
        a, b = interior[step:-step]-interior[:-2*step], interior[2*step:]-interior[step:-step]
        norms = np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)
        good = norms > 0
        turns = np.degrees(np.arccos(np.clip((a[good]*b[good]).sum(1)/norms[good], -1, 1)))
    endpoints = yx[degrees == 1, ::-1]
    x1, y1, x2, y2 = crop
    truncated = any(min(x-x1, y-y1, x2-1-x, y2-1-y) <= 4 for x, y in endpoints)
    reasons = []
    if np.any(degrees > 2):
        reasons.append('branch_or_crossing_unresolved')
    if len(endpoints) != 2:
        reasons.append('endpoint_count_not_two')
    if len(graph) and sum(map(len, graph))//2 >= len(graph):
        reasons.append('skeleton_cycle')
    if not len(path):
        reasons.append('centerline_unavailable')
    if median and p95/median > 2.5:
        reasons.append('width_inconsistent')
    if len(turns) and float(turns.max()) > 75:
        reasons.append('tangent_discontinuity')
    return {'connected_components': 1, 'skeleton_pixels': len(yx),
            'endpoint_count': len(endpoints), 'branch_pixels': int((degrees > 2).sum()),
            'median_width_px': median, 'p95_width_px': p95,
            'max_tangent_turn_deg': float(turns.max()) if len(turns) else None,
            'tangent_window_px': step, 'roi_truncated': bool(truncated)}, reasons


def prune_skeleton_spurs(skeleton: np.ndarray, max_spur_px: float = 0.0) -> np.ndarray:
    """修剪平切/斜切端面产生的短Y形毛刺；保留真实交叉与长分支的fail-closed保护。"""
    if not max_spur_px or max_spur_px <= 0:
        return skeleton
    skel = np.asarray(skeleton, dtype=bool).copy()
    while True:
        yx, graph = _skeleton_graph(skel)
        if len(yx) < 8:
            break
        deg = np.array([len(n) for n in graph])
        if not np.any(deg > 2):
            break
        twigs = []
        for e in np.where(deg == 1)[0]:
            path = [int(e)]
            length = 0.0
            cur, prev = int(e), -1
            hit_branch = None
            while length <= max_spur_px:
                nbrs = [(n, w) for n, w in graph[cur] if n != prev]
                if len(nbrs) != 1:
                    break
                nxt, w = nbrs[0]
                length += w
                if deg[nxt] > 2:
                    hit_branch = nxt
                    break
                path.append(nxt)
                prev, cur = cur, nxt
            if hit_branch is not None and length <= max_spur_px:
                twigs.append((length, path, hit_branch))
        if not twigs:
            break
        by_node = {}
        for t in twigs:
            by_node.setdefault(t[2], []).append(t)
        removed = False
        for bnode, group in by_node.items():
            group.sort(key=lambda t: t[0])
            max_prune = len(group) if deg[bnode] > len(group) else len(group) - 1
            for _, path, _ in group[:max_prune]:
                for idx in path:
                    skel[yx[idx][0], yx[idx][1]] = False
                removed = True
        if not removed:
            break
    return skel


def _skeleton_path(mask: np.ndarray, local_extent=34, *, prune_spur_px: float = 0.0):
    from skimage.morphology import skeletonize

    ys0, xs0 = np.nonzero(mask)
    if len(xs0) == 0:
        return np.zeros(mask.shape, bool), np.empty((0, 2), dtype=int), ["掩码过小，无法估计线材端部"], []
    # 只在紧致外接框内骨架化（补 2px 空白，边界行为与整图一致），再写回整图坐标。
    oy, ox = int(ys0.min()) - 2, int(xs0.min()) - 2
    sub = np.pad(mask[ys0.min():ys0.max() + 1, xs0.min():xs0.max() + 1].astype(bool), 2, constant_values=False)
    sub_skel = prune_skeleton_spurs(skeletonize(sub), prune_spur_px)
    skeleton = np.zeros(mask.shape, bool)
    sy, sx = np.nonzero(sub_skel)
    gy, gx = sy + oy, sx + ox
    keep = (gy >= 0) & (gy < mask.shape[0]) & (gx >= 0) & (gx < mask.shape[1])
    skeleton[gy[keep], gx[keep]] = True
    yx, graph = _skeleton_graph(skeleton)
    if len(yx) < 8:
        return skeleton, np.empty((0, 2), dtype=int), ["掩码过小，无法估计线材端部"], []
    ends = [i for i, neighbors in enumerate(graph) if len(neighbors) == 1]
    if len(ends) < 2:
        return skeleton, np.empty((0, 2), dtype=int), ["中心线没有两个清晰端点，可能闭合、粘连或分割错误"], []
    if len(ends) > 40:
        return skeleton, np.empty((0, 2), dtype=int), ["中心线分支过多，端部不可靠，请缩小提示区域或补充点选"], []

    best = None
    start = ends[0]
    # 两次最远点搜索限制分支场景的耗时；有环/分支时仅是主路径，不保证全局最长。
    for _ in range(2):
        dist = np.full(len(yx), np.inf)
        parent = np.full(len(yx), -1, int)
        dist[start] = 0
        queue = [(0.0, start)]
        while queue:
            distance, i = heapq.heappop(queue)
            if distance > dist[i]:
                continue
            for j, weight in graph[i]:
                candidate = distance + weight
                if candidate < dist[j]:
                    dist[j], parent[j] = candidate, i
                    heapq.heappush(queue, (candidate, j))
        end = max(ends, key=lambda j: dist[j] if np.isfinite(dist[j]) else -1)
        if best is None or dist[end] > best[0]:
            best = (dist[end], start, end, parent)
        start = end
    _, start, end, parent = best
    path = [end]
    while path[-1] != start:
        path.append(int(parent[path[-1]]))
    xy = yx[path, ::-1].copy()
    warnings = []
    local_paths = []
    if len(ends) != 2:
        warnings.append(f"中心线存在{len(ends)}个端点，逐端给出几何候选；粘连处不保证线材实例对应")
        # 多束粘连时逐端短距离搜索，不能只保留主路径的两个端点。
        for endpoint in ends:
            distances, parents = {endpoint: 0.0}, {}
            queue = [(0.0, endpoint)]
            while queue:
                distance, i = heapq.heappop(queue)
                if distance > distances[i]:
                    continue
                for j, weight in graph[i]:
                    d = distance + weight
                    if d <= local_extent and d < distances.get(j, np.inf):
                        distances[j], parents[j] = d, i
                        heapq.heappush(queue, (d, j))
            end = max(distances, key=distances.get)
            local = [end]
            while local[-1] != endpoint:
                local.append(parents[local[-1]])
            local_paths.append(yx[local[::-1], ::-1].copy())
    return skeleton, xy, warnings, local_paths


def analyze_mask(image_bgr: np.ndarray, mask: np.ndarray, *, score: float = 0,
                 elapsed_s: float = 0, crop_xyxy=None, inset_px: float = 12,
                 target: str = "线材", prune_spur_px: float = 0.0) -> WireResult:
    """端部由掩码几何推断，不宣称识别了金属端子或可执行抓取。"""
    if mask.shape != image_bgr.shape[:2] or mask.ndim != 2:
        raise SegmentationError("掩码必须与原始RGB同尺寸")
    mask = mask.astype(bool)
    if int(mask.sum()) < 12:
        raise SegmentationError("前景太少，无法分割线材")
    if not np.isfinite(inset_px) or inset_px <= 0:
        raise SegmentationError("端部内移像素必须为正数")
    h, w = mask.shape
    crop_xyxy = list(crop_xyxy or [0, 0, w, h])
    x1, y1, x2, y2 = crop_xyxy
    count, components = cv2.connectedComponents(mask.astype(np.uint8), 8)
    skeleton = np.zeros_like(mask)
    paths, warnings, instances, path_instance_ids = [], [], [], []
    candidates, end_regions = [], []
    if count > 2:
        warnings.append("掩码包含多段不连通前景，不能据此确认它们属于同一根线材")
    for component_id in range(1, count):
        component_mask = components == component_id
        part_skeleton, path, part_warnings, local_paths = _skeleton_path(
            component_mask, 2 * inset_px + 10, prune_spur_px=prune_spur_px
        )
        skeleton |= part_skeleton
        warnings.extend(part_warnings)
        geometry, reasons = _instance_geometry(component_mask, part_skeleton, path, crop_xyxy)
        geometry['source_connected_components'] = count-1
        if count > 2:
            reasons.append('disconnected_source_mask')
        instance_paths = ([path.copy()] if len(path) else []) + [p.copy() for p in local_paths]
        instance = WireInstance(f'W{component_id:03d}', 'S001', component_mask.copy(),
                                instance_paths, geometry, reasons)
        instances.append(instance)
        if not len(path):
            continue
        paths.append(path)
        path_instance_ids.append(instance.instance_id)
        total_length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        if total_length < 2 * inset_px + 5:
            warnings.append("中心线过短，无法在两端附近给出独立的候选区域")
        else:
            for directed in (local_paths or [path, path[::-1]]):
                tx, ty = directed[0]
                # 画面/搜索裁剪边缘的截断不是物理端点，不能给出端部抓取候选。
                border_truncated = min(tx - x1, ty - y1, x2 - 1 - tx, y2 - 1 - ty) <= 4
                if not border_truncated and prune_spur_px > 0:
                    pad = int(min(24, max(4, np.ceil(prune_spur_px) + 4)))
                    bx1, by1 = max(x1, int(tx) - pad), max(y1, int(ty) - pad)
                    bx2, by2 = min(x2, int(tx) + pad + 1), min(y2, int(ty) + pad + 1)
                    patch = component_mask[by1:by2, bx1:bx2]
                    if patch.any() and (
                        (bx1 == x1 and patch[:, 0].any())
                        or (bx2 == x2 and patch[:, -1].any())
                        or (by1 == y1 and patch[0, :].any())
                        or (by2 == y2 and patch[-1, :].any())
                    ):
                        border_truncated = True
                if border_truncated:
                    warnings.append(f"第{component_id}段有端点接近画面或裁剪边界，已排除截断端候选")
                    continue
                distances = np.r_[0.0, np.linalg.norm(np.diff(directed, axis=0), axis=1).cumsum()]
                if distances[-1] < inset_px + 5:
                    warnings.append('某端点附近可用中心线过短，未生成内移候选')
                    continue
                i = int(np.searchsorted(distances, inset_px))
                a, b = max(0, i - 5), min(len(directed) - 1, i + 5)
                vector = directed[b] - directed[a]
                norm = float(np.linalg.norm(vector))
                if norm <= 0:
                    continue
                axis = vector.astype(float) / norm
                region = _end_region(components == component_id, directed[0], 2 * inset_px)
                end_regions.append(region)
                candidates.append({"id": chr(65 + len(candidates)), "component_id": component_id,
                                   "instance_id": instance.instance_id,
                                   "tip_xy": directed[0].astype(int).tolist(),
                                   "near_tip_xy": directed[i].astype(int).tolist(),
                                   "tangent_xy": axis.tolist(),
                                   "inward_path_xy": directed.astype(int).tolist(),
                                   "path_ambiguous": instance.ambiguous or bool(local_paths),
                                   "inset_px": float(distances[i]),
                                   "end_region_pixels": int(region.sum()),
                                   "end_region_extent_px": float(2 * inset_px),
                                   "kind": "geometric_end_candidate", "confirmed": False})
    # 多段中心线不拼接，避免下游误把出画间隙当成一段真实线身。
    path = paths[0] if len(paths) == 1 and not any(i.ambiguous for i in instances) else np.empty((0, 2), dtype=int)
    return WireResult(image_bgr.copy(), mask, skeleton, path, candidates, float(score),
                      float(elapsed_s), crop_xyxy, warnings, target, paths, end_regions,
                      instances=instances, path_instance_ids=path_instance_ids, source_masks=[mask.copy()])


def _possible_fragment_link(first, second):
    if not first.paths_xy or not second.paths_xy:
        return False
    a, b = first.paths_xy[0], second.paths_xy[0]
    if len(a) < 9 or len(b) < 9:
        return False
    for path_a in (a, a[::-1]):
        for path_b in (b, b[::-1]):
            delta = path_b[0]-path_a[0]
            distance = np.linalg.norm(delta)
            if not 0 < distance <= 12:
                continue
            va, vb = path_a[0]-path_a[8], path_b[0]-path_b[8]
            na, nb = np.linalg.norm(va), np.linalg.norm(vb)
            if (na > 0 and nb > 0 and np.dot(va, delta)/(na*distance) > .8
                    and np.dot(vb, -delta)/(nb*distance) > .8):
                return True
    return False


def _same_wire_hypothesis(first, second):
    """只消除同中心线、同端点的包含式假设；平行线、分叉和断线不作等价。"""
    if (len(first.instances) != 1 or len(second.instances) != 1
            or first.instances[0].ambiguous or second.instances[0].ambiguous):
        return False
    a, b = first.paths_xy[0], second.paths_xy[0]
    if min(len(a), len(b))/max(len(a), len(b)) < .95:
        return False
    smaller = min(first.mask.sum(), second.mask.sum())
    if (first.mask & second.mask).sum() < .98*smaller:
        return False
    endpoints = min(max(np.linalg.norm(a[0]-b[0]), np.linalg.norm(a[-1]-b[-1])),
                    max(np.linalg.norm(a[0]-b[-1]), np.linalg.norm(a[-1]-b[0])))
    if endpoints > 3:
        return False
    for source, target in ((a, b), (b, a)):
        raster = np.ones(first.mask.shape, np.uint8)
        raster[target[:, 1], target[:, 0]] = 0
        distance = cv2.distanceTransform(raster, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[source[:, 1], source[:, 0]]
        if np.percentile(distance, 95) > .5 or distance.max() > 3:
            return False
    return True


def analyze_instance_masks(image_bgr, masks, *, scores=None, crop_xyxy=None, inset_px=12, prune_spur_px: float = 0.0):
    """逐个分析SAM掩码，保留来源与分量；OR只作为显示层，不参与实例归属。"""
    h, w = image_bgr.shape[:2]
    crop = list(crop_xyxy or [0, 0, w, h])
    scores = [0.0]*len(masks) if scores is None else list(scores)
    if len(scores) != len(masks):
        raise SegmentationError('独立掩码与评分数量不一致')
    blank = np.zeros((h, w), bool)
    result = WireResult(image_bgr.copy(), blank.copy(), blank.copy(), np.empty((0, 2), int),
                        [], float(np.mean(scores)) if scores else 0.0, 0, crop)
    result.source_masks = [np.asarray(mask, bool).copy() for mask in masks]
    retained, duplicates = [], []
    for source_index in sorted(range(len(masks)), key=lambda i: -scores[i]):
        mask, score = masks[source_index], scores[source_index]
        part = analyze_mask(image_bgr, mask, score=score, crop_xyxy=crop, inset_px=inset_px, prune_spur_px=prune_spur_px)
        result.mask |= part.mask
        same = next((entry for entry in retained if _same_wire_hypothesis(part, entry[0])), None)
        if same is not None:
            duplicates.append({'source_mask_id': f'S{source_index+1:03d}', 'retained_source_mask_id': same[1],
                               'reason': 'same_centerline_endpoints_and_containment'})
            continue
        retained.append((part, f'S{source_index+1:03d}'))
        result.skeleton |= part.skeleton
        result.warnings.extend(part.warnings)
        mapping = {}
        for instance in part.instances:
            old_id = instance.instance_id
            instance.instance_id = f'W{len(result.instances)+1:03d}'
            instance.source_mask_id = f'S{source_index+1:03d}'
            instance.geometry['sam_score'] = float(score)
            mapping[old_id] = instance.instance_id
            result.instances.append(instance)
        result.paths_xy.extend(part.paths_xy)
        result.path_instance_ids.extend(mapping[i] for i in part.path_instance_ids)
        for candidate, region in zip(part.candidates, part.end_regions):
            candidate['instance_id'] = mapping[candidate['instance_id']]
            candidate['component_id'] = int(candidate['instance_id'][1:])
            candidate['id'] = chr(65+len(result.candidates)) if len(result.candidates) < 26 else f'E{len(result.candidates)+1}'
            result.candidates.append(candidate)
            result.end_regions.append(region)
    result.automation['duplicate_wire_hypotheses'] = duplicates
    boxes = []
    for instance in result.instances:
        y, x = np.where(instance.mask)
        boxes.append([int(x.min()), int(y.min()), int(x.max())+1, int(y.max())+1])
    for i, first in enumerate(result.instances):
        for j in range(i+1, len(result.instances)):
            second = result.instances[j]
            a, b = boxes[i], boxes[j]
            if a[2]+12 < b[0] or b[2]+12 < a[0] or a[3]+12 < b[1] or b[3]+12 < a[1]:
                continue
            x1, y1 = max(0, min(a[0], b[0])-1), max(0, min(a[1], b[1])-1)
            x2, y2 = min(w, max(a[2], b[2])+1), min(h, max(a[3], b[3])+1)
            mask_a, mask_b = first.mask[y1:y2, x1:x2], second.mask[y1:y2, x1:x2]
            overlap = int((mask_a & mask_b).sum())
            touching = bool(np.any(cv2.dilate(mask_a.astype(np.uint8), np.ones((3, 3), np.uint8)) & mask_b))
            reason = ('touch_or_crossing_unresolved' if touching else
                      'possible_fragment_continuation' if _possible_fragment_link(first, second) else None)
            if reason:
                result.instance_relations.append({'instance_ids': [first.instance_id, second.instance_id],
                                                  'kind': reason, 'overlap_pixels': overlap})
                for instance in (first, second):
                    if reason not in instance.ambiguity_reasons:
                        instance.ambiguity_reasons.append(reason)
    owners = {i.instance_id: i for i in result.instances}
    for candidate in result.candidates:
        owner = owners[candidate['instance_id']]
        candidate['path_ambiguous'] = candidate['path_ambiguous'] or owner.ambiguous
        candidate['instance_ambiguity_reasons'] = list(owner.ambiguity_reasons)
    if len(result.paths_xy) == 1 and not any(i.ambiguous for i in result.instances):
        result.centerline_xy = result.paths_xy[0].copy()
    if any(i.ambiguous for i in result.instances):
        result.warnings.append('存在实例歧义：接触/交叉、断线或异常几何不能仅凭像素连通确定归属')
    return result


class Sam2WireSegmenter:
    """按框或正负点提示分割；模型常驻，提示框仅限制搜索，不作为输出掩码。"""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or load_config()
        self.predictor = None
        self.device = None

    def _load(self):
        if self.predictor is not None:
            return
        for path in (ROOT / "third_party/sam2_runtime", ROOT / "third_party/sam2"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        try:
            import torch
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise RuntimeError("SAM2依赖未就绪，请运行 bash scripts/install_sam2.sh") from exc
        checkpoint = Path(self.cfg.get_path("wire.checkpoint", "weights/sam2/sam2.1_hiera_small.pt"))
        if not checkpoint.is_absolute():
            checkpoint = ROOT / checkpoint
        if not checkpoint.is_file():
            raise RuntimeError(f"缺少SAM2权重：{checkpoint}")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model_cfg = str(self.cfg.get_path("wire.model_config", "configs/sam2.1/sam2.1_hiera_s.yaml"))
        model = build_sam2(model_cfg, str(checkpoint), device=self.device, apply_postprocessing=False)
        self.predictor = SAM2ImagePredictor(model, max_hole_area=0, max_sprinkle_area=0)

    def segment(self, image_bgr: np.ndarray, *, box=None, points=None, labels=None, target="线材") -> WireResult:
        import torch

        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise SegmentationError("需要原始BGR彩色图像")
        h, w = image_bgr.shape[:2]
        points = np.asarray(points if points is not None else [], dtype=np.float32).reshape(-1, 2)
        labels = np.asarray(labels if labels is not None else np.ones(len(points)), dtype=np.int32)
        if labels.shape != (len(points),) or not np.isin(labels, [0, 1]).all():
            raise SegmentationError("点提示标签必须为0/1，且与点数相同")
        if not np.isfinite(points).all() or (len(points) and
                (np.any(points < 0) or np.any(points[:, 0] >= w) or np.any(points[:, 1] >= h))):
            raise SegmentationError("点提示必须位于原始图像内")
        crop_box = [0, 0, w, h]
        prompt_box = None
        if box is not None:
            b = np.asarray(box, dtype=float)
            if b.shape != (4,) or not np.isfinite(b).all():
                raise SegmentationError("提示框须为有限的[x1,y1,x2,y2]")
            x1, y1, x2, y2 = map(int, np.rint(b))
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)
            if x2 - x1 < 4 or y2 - y1 < 4:
                raise SegmentationError("提示框太小或坐标顺序错误")
            margin = int(self.cfg.get_path("wire.crop_margin_px", 24))
            crop_box = [max(0, x1 - margin), max(0, y1 - margin), min(w, x2 + margin + 1), min(h, y2 + margin + 1)]
            prompt_box = np.array([x1, y1, x2, y2], dtype=np.float32)
        if prompt_box is None and not np.any(labels == 1):
            raise SegmentationError("请先框选线材、输入目标词，或在线身上点一个前景点")
        cx1, cy1, cx2, cy2 = crop_box
        if len(points) and (np.any(points[:, 0] < cx1) or np.any(points[:, 0] >= cx2)
                            or np.any(points[:, 1] < cy1) or np.any(points[:, 1] >= cy2)):
            raise SegmentationError("点提示在裁剪区域外，请扩大框或清除提示框")
        self._load()
        t0 = time.perf_counter()
        crop = cv2.cvtColor(image_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB)
        offset = np.array([cx1, cy1], dtype=np.float32)
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if self.device == "cuda" and torch.cuda.is_bf16_supported() else nullcontext()
        with torch.inference_mode(), amp:
            self.predictor.set_image(crop)
            masks, scores, _ = self.predictor.predict(
                point_coords=points - offset if len(points) else None,
                point_labels=labels if len(points) else None,
                box=prompt_box - np.tile(offset, 2) if prompt_box is not None else None,
                multimask_output=True,
            )
        positives = np.rint(points[labels == 1] - offset).astype(int)
        negatives = np.rint(points[labels == 0] - offset).astype(int)
        for seeds in (positives, negatives):
            seeds[:, 0] = np.clip(seeds[:, 0], 0, crop.shape[1] - 1)
            seeds[:, 1] = np.clip(seeds[:, 1], 0, crop.shape[0] - 1)
        choices = []
        for mask, score in zip(masks, scores):
            if not np.isfinite(score) or float(score) < float(self.cfg.get_path("wire.min_sam_score", 0.5)):
                continue
            mask = mask.astype(bool)
            if len(positives) and not mask[positives[:, 1], positives[:, 0]].all():
                continue
            if len(negatives) and mask[negatives[:, 1], negatives[:, 0]].any():
                continue
            try:
                component = _prompt_components(mask, positives)
            except SegmentationError:
                continue
            ys, xs = np.where(component)
            if len(xs) < 12:
                continue
            fill = len(xs) / ((int(xs.max()) - int(xs.min()) + 1) * (int(ys.max()) - int(ys.min()) + 1))
            if component.mean() > float(self.cfg.get_path("wire.max_mask_fraction", 0.65)):
                continue
            # 细线优先，防止框提示把整块桌面作为高分前景；保留真实SAM评分供核查。
            rank = float(score) - 0.25 * fill
            choices.append((rank, float(score), component))
        if not choices:
            raise SegmentationError("SAM2未得到符合提示的线材掩码，请在线身补前景点、背景补负点")
        _, score, selected = max(choices, key=lambda row: row[0])
        mask = np.zeros((h, w), dtype=bool)
        mask[cy1:cy2, cx1:cx2] = selected
        result = analyze_mask(image_bgr, mask, score=score, elapsed_s=time.perf_counter() - t0,
                              crop_xyxy=crop_box, inset_px=float(self.cfg.get_path("wire.inset_px", 12)), target=target)
        result.automation = {'method': 'manual_prompts', 'manual_prompts': True,
                             'coordinate_space': 'original_rgb_pixels',
                             'prompts': {'box': None if box is None else list(map(float, box)),
                                         'points': points.tolist(), 'labels': labels.tolist()}}
        return result


def draw_result(result: WireResult) -> np.ndarray:
    vis = result.image_bgr.copy()
    tint = np.zeros_like(vis)
    tint[:] = (0, 180, 255)
    vis[result.mask] = (vis[result.mask] * 0.40 + tint[result.mask] * 0.60).astype(np.uint8)
    contours, _ = cv2.findContours(result.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 255, 255), 1)
    for instance in result.instances:
        if instance.paths_xy:
            path = instance.paths_xy[0]
            anchor = tuple(path[len(path)//2].astype(int))
            label = instance.instance_id + ('?' if instance.ambiguous else '')
            cv2.putText(vis, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, .45,
                        (0, 80, 255) if instance.ambiguous else (255, 255, 0), 1)
    for region in result.end_regions:
        vis[region] = (vis[region] * 0.2 + np.array([0, 255, 0]) * 0.8).astype(np.uint8)
    vis[result.skeleton] = (255, 0, 255)
    for item in result.candidates:
        tip = np.asarray(item["tip_xy"], dtype=int)
        near = np.asarray(item["near_tip_xy"], dtype=int)
        axis = np.asarray(item["tangent_xy"])
        normal = np.array([-axis[1], axis[0]])
        cv2.circle(vis, tuple(tip), 5, (255, 255, 0), 1)
        if result.grasp_policy:
            cv2.putText(vis, item['id'], tuple(tip+[8,-8]), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,255,0), 2)
            continue
        cv2.circle(vis, tuple(near), 7, (0, 0, 255), 1)
        cv2.line(vis, tuple(np.rint(near - normal * 9).astype(int)),
                 tuple(np.rint(near + normal * 9).astype(int)), (0, 0, 255), 2)
        cv2.putText(vis, item["id"], tuple(near + [9, -8]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    for plan in result.grasp_plans:
        if plan.get('boundary_confirmed'):
            point = tuple(np.rint(plan['boundary_xy']).astype(int))
            cv2.drawMarker(vis, point, (255,160,255), cv2.MARKER_DIAMOND, 12, 2)
        if plan.get('grasp_xy_preview') is not None:
            point = tuple(np.rint(plan['grasp_xy_preview']).astype(int))
            cv2.drawMarker(vis, point, (0,255,0), cv2.MARKER_CROSS, 14, 2)
    for detection, mask in zip(result.terminal_detections, result.terminal_masks):
        vis[mask] = (vis[mask] * 0.3 + np.array([255, 220, 0]) * 0.7).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (255, 255, 0), 1)
        x, y = np.rint(detection['bbox_xyxy'][:2]).astype(int)
        cv2.putText(vis, f"{detection['id']} {detection['confidence']:.2f}", (x + 12, max(15, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    if result.manual_terminal_annotations or any(str(p.get('policy_version', '')).startswith('wire-v2-total') for p in result.grasp_plans):
        from segmentation.grasp_v2_overlay import draw_review
        vis=draw_review(vis,result)
    return vis


def save_result(
    result: WireResult,
    out: str | Path,
    *,
    source_rgb_path: str | Path | None = None,
) -> Path:
    import os

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    png_params = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    for instance in result.instances:
        if not cv2.imwrite(str(out/f'instance_{instance.instance_id}.png'), instance.mask.astype(np.uint8)*255, png_params):
            raise OSError('独立实例掩码保存失败')
    for index, mask in enumerate(result.source_masks):
        if not cv2.imwrite(str(out/f'source_mask_S{index+1:03d}.png'), mask.astype(np.uint8)*255, png_params):
            raise OSError('独立SAM来源掩码保存失败')

    color_out = out / "color.png"
    linked_color = False
    if source_rgb_path is not None:
        src_rgb = Path(source_rgb_path)
        if src_rgb.is_file():
            try:
                os.link(str(src_rgb), str(color_out))
                linked_color = True
            except OSError:
                linked_color = False
    if not linked_color:
        if not cv2.imwrite(str(color_out), result.image_bgr, png_params):
            raise OSError("图像保存失败：color.png")

    for name, img in (("mask.png", result.mask.astype(np.uint8) * 255),
                      ("skeleton.png", result.skeleton.astype(np.uint8) * 255), ("overlay.png", draw_result(result)),
                      *[(f"end_region_{c['id']}.png", region.astype(np.uint8) * 255)
                        for c, region in zip(result.candidates, result.end_regions)],
                      *[(d['mask_file'], mask.astype(np.uint8) * 255)
                        for d, mask in zip(result.terminal_detections, result.terminal_masks)]):
        if not cv2.imwrite(str(out / name), img, png_params):
            raise OSError(f"图像保存失败：{name}")
    (out / "recognition.json").write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return out
