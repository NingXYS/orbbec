"""YOLO-Seg 第一级线束与金属端子识别、碎片合并与交界评估原语。"""

from __future__ import annotations

import time

import cv2
import numpy as np
from skimage.morphology import skeletonize

from common.config import Config
from segmentation.wire import _skeleton_graph, prune_skeleton_spurs


def _box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = int(np.logical_and(mask_a, mask_b).sum())
    if inter == 0:
        return 0.0
    union = int(np.logical_or(mask_a, mask_b).sum())
    return float(inter / union) if union > 0 else 0.0


def filter_and_split_predictions(
    boxes_xyxy,
    confidences,
    class_ids,
    masks,
    names,
    cfg: Config | None = None,
    *,
    image_bgr: np.ndarray | None = None,
    filtered_out: list | None = None,
):
    """按类别分别过滤与NMS：端子严格去重，线身保留低置信度重叠片段。"""
    cfg = cfg if cfg is not None else Config()
    boxes = np.asarray(boxes_xyxy, dtype=float).reshape(-1, 4)
    confs = np.asarray(confidences, dtype=float).reshape(-1)
    classes = np.asarray(class_ids, dtype=int).reshape(-1)
    raw_masks = np.asarray(masks, dtype=bool)
    if len(boxes) == 0:
        return [], [], [], []
    if raw_masks.ndim != 3 or len(raw_masks) != len(boxes):
        raise ValueError("YOLO-Seg 掩码数量与检测框不一致")

    wire_class_ids = set(cfg.get_path("wire.auto.yolo_seg.wire_class_ids", [0]))
    terminal_class_ids = set(cfg.get_path("wire.auto.yolo_seg.terminal_class_ids", [1]))
    wire_conf = float(cfg.get_path("wire.auto.yolo_seg.wire_conf", 0.15))
    terminal_conf = float(
        cfg.get_path(
            "wire.auto.yolo_seg.terminal_conf",
            cfg.get_path("wire.auto.terminal_confidence", 0.45),
        )
    )
    terminal_nms_iou = float(cfg.get_path("wire.auto.yolo_seg.terminal_nms_iou", 0.50))
    terminal_mask_nms_iou = float(cfg.get_path("wire.auto.yolo_seg.terminal_mask_nms_iou", 0.40))
    max_term_sat = float(cfg.get_path("wire.auto.yolo_seg.terminal_max_hsv_saturation", 60.0))
    reject_border_px = int(cfg.get_path("wire.auto.yolo_seg.terminal_reject_border_px", 3))
    terminal_label = cfg.get_path("wire.auto.terminal_label", "线材金属端子")
    wire_nms_iou = float(cfg.get_path("wire.auto.yolo_seg.wire_mask_nms_iou", 0.45))
    wire_nms_contain = float(cfg.get_path("wire.auto.yolo_seg.wire_mask_nms_containment", 0.70))

    terminal_candidates = []
    wire_masks = []
    wire_scores = []
    wire_meta = []  # (y0, y1, x0, x1, area) 用于线身 Mask-NMS 快速剔除

    for idx in np.argsort(-confs):
        conf = float(confs[idx])
        cls = int(classes[idx])
        mask = raw_masks[idx]
        if not np.isfinite(conf):
            continue
        if cls in terminal_class_ids:
            if conf < terminal_conf or int(mask.sum()) < 6:
                continue
            if reject_border_px > 0:
                tys, txs = np.where(mask)
                mh, mw = mask.shape
                if (
                    int(txs.min()) < reject_border_px
                    or int(tys.min()) < reject_border_px
                    or int(txs.max()) >= mw - reject_border_px
                    or int(tys.max()) >= mh - reject_border_px
                ):
                    if filtered_out is not None:
                        filtered_out.append({"conf": conf, "reason": "terminal_border_truncated"})
                    continue
            if image_bgr is not None and max_term_sat > 0:
                tys, txs = np.where(mask)
                y0, y1 = int(tys.min()), int(tys.max()) + 1
                x0, x1 = int(txs.min()), int(txs.max()) + 1
                hsv_crop = cv2.cvtColor(image_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
                s_med = float(np.median(hsv_crop[mask[y0:y1, x0:x1], 1]))
                if s_med > max_term_sat:
                    if filtered_out is not None:
                        filtered_out.append({"conf": conf, "hsv_s_med": s_med, "reason": "terminal_hsv_saturation_too_high"})
                    continue
            box = boxes[idx]
            duplicate = False
            for kept_box, _, _, kept_mask, _ in terminal_candidates:
                if (
                    _box_iou(box, kept_box) >= terminal_nms_iou
                    or _mask_iou(mask, kept_mask) >= terminal_mask_nms_iou
                ):
                    duplicate = True
                    break
            if duplicate:
                continue
            terminal_candidates.append((box, conf, cls, mask, names[cls] if isinstance(names, (dict, list)) else str(cls)))
        elif cls in wire_class_ids:
            area = int(mask.sum())
            if conf < wire_conf or area < 12:
                continue
            ys, xs = np.where(mask)
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            duplicate = False
            for (ky0, ky1, kx0, kx1, karea), kept in zip(wire_meta, wire_masks):
                if y1 <= ky0 or ky1 <= y0 or x1 <= kx0 or kx1 <= x0:
                    continue
                iy0, iy1, ix0, ix1 = max(y0, ky0), min(y1, ky1), max(x0, kx0), min(x1, kx1)
                inter = int(np.logical_and(mask[iy0:iy1, ix0:ix1], kept[iy0:iy1, ix0:ix1]).sum())
                if inter == 0:
                    continue
                iou = inter / float(area + karea - inter)
                contain = inter / float(min(area, karea))
                # 平行双线交集接近 0，不会被误删；重复/被包含的半截碎片被去除。
                if iou >= wire_nms_iou or contain >= wire_nms_contain:
                    duplicate = True
                    break
            if duplicate:
                continue
            wire_masks.append(mask.copy())
            wire_scores.append(conf)
            wire_meta.append((y0, y1, x0, x1, area))

    detections = []
    terminal_masks = []
    for box, conf, cls, mask, raw_name in terminal_candidates:
        name = f"T{len(detections) + 1}"
        detections.append(
            {
                "id": name,
                "class_id": cls,
                "raw_class_name": raw_name,
                "label": terminal_label,
                "confidence": conf,
                "bbox_xyxy": box.tolist(),
                "kind": "terminal_model_detection",
                "confirmed": False,
                "mask_file": f"terminal_{name}.png",
            }
        )
        terminal_masks.append(mask.copy())

    return detections, terminal_masks, wire_masks, wire_scores


def clean_wire_mask(
    mask: np.ndarray,
    *,
    min_component_area: int = 24,
    min_speckle_area: int = 12,
):
    """填充掩码内部小孔洞（不外扩边缘），并拆分显著不连通的线身片段。"""
    binary = np.asarray(mask, dtype=np.uint8)
    if binary.ndim != 2 or not binary.any():
        return [], {"holes_filled": 0, "speckles_removed": 0, "split_components": 0}

    # 用 RETR_CCOMP 仅填充内部孔洞，避免膨胀改变外轮廓。
    contours, hierarchy = cv2.findContours(binary.copy(), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    filled = binary.copy()
    holes_filled = 0
    if hierarchy is not None:
        for i, h in enumerate(hierarchy[0]):
            if h[3] != -1:
                cv2.drawContours(filled, contours, i, 1, thickness=-1)
                holes_filled += 1

    count, labels, stats, _ = cv2.connectedComponentsWithStats(filled, 8)
    components = []
    speckles_removed = 0
    for cid in range(1, count):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_speckle_area:
            speckles_removed += 1
            continue
        if area < min_component_area:
            speckles_removed += 1
            continue
        components.append(labels == cid)

    return components, {
        "holes_filled": holes_filled,
        "speckles_removed": speckles_removed,
        "split_components": max(0, len(components) - 1),
    }


def _local_pca_axis(mask: np.ndarray, center_xy: np.ndarray, radius_px: float = 40.0) -> np.ndarray | None:
    ys, xs = np.where(mask)
    if len(xs) < 6:
        return None
    pts = np.column_stack([xs, ys]).astype(float)
    d2 = ((pts - center_xy) ** 2).sum(axis=1)
    local = pts[d2 <= radius_px ** 2]
    if len(local) < 6:
        local = pts
    centered = local - local.mean(axis=0)
    _, eigvecs = np.linalg.eigh(centered.T @ centered / max(len(centered), 1))
    axis = eigvecs[:, -1]
    norm = float(np.linalg.norm(axis))
    return axis / norm if norm > 0 else None


def _merged_skeleton_is_simple(merged: np.ndarray, max_spur_px: float = 20.0) -> bool:
    """检查合并后掩码的骨架是否为无交叉的单一曲线（允许 <= max_spur_px 的端面毛刺）。"""
    ys, xs = np.where(merged)
    if len(xs) == 0:
        return False
    # 仅对紧致外接框做骨架化（四周补 2px 空白，边界行为与整图一致）。
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    sub = np.pad(merged[y0:y1, x0:x1], 2, constant_values=False)
    skel = prune_skeleton_spurs(skeletonize(sub), max_spur_px)
    yx, graph = _skeleton_graph(skel)
    if len(yx) < 8:
        return False
    degrees = np.array([len(n) for n in graph])
    return not np.any(degrees > 2)


def subtract_terminal_masks(
    wire_masks: list[np.ndarray],
    wire_scores: list[float],
    terminal_masks: list[np.ndarray],
    *,
    min_component_area: int = 100,
    min_speckle_area: int = 100,
):
    """从线身掩码中扣除金属端子掩码，使线身端点精确落在金属/绝缘交界处。"""
    if not wire_masks:
        return [], [], {"terminals_subtracted_px": 0, "dropped_empty_wires": 0, "clean_stats": []}

    terminal_union = np.logical_or.reduce(terminal_masks) if terminal_masks else None
    cleaned_masks = []
    cleaned_scores = []
    clean_stats = []
    subtracted_px = 0
    dropped_empty = 0

    cut_collar_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    cut_smooth_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cut_collar = (
        cv2.dilate(terminal_union.astype(np.uint8), cut_collar_kernel) > 0
        if terminal_union is not None
        else None
    )

    for wm, ws in zip(wire_masks, wire_scores):
        if terminal_union is not None:
            overlap_px = int(np.logical_and(wm, terminal_union).sum())
            subtracted_px += overlap_px
            insulation = np.logical_and(wm, ~terminal_union)
            if overlap_px > 0 and cut_collar is not None:
                # 仅在扣除端子的切口局部邻域做 3x3 椭圆开运算，去除 1-2px 锯齿毛刺，不侵蚀线身其他区域。
                opened = cv2.morphologyEx(insulation.astype(np.uint8), cv2.MORPH_OPEN, cut_smooth_kernel) > 0
                insulation = np.where(cut_collar, opened, insulation)
        else:
            insulation = wm
        parts, st = clean_wire_mask(
            insulation,
            min_component_area=min_component_area,
            min_speckle_area=min_speckle_area,
        )
        clean_stats.append(st)
        if not parts:
            dropped_empty += 1
            continue
        for part in parts:
            cleaned_masks.append(part)
            cleaned_scores.append(ws)

    return cleaned_masks, cleaned_scores, {
        "terminals_subtracted_px": subtracted_px,
        "dropped_empty_wires": dropped_empty,
        "clean_stats": clean_stats,
    }


def merge_wire_fragments(wire_masks: list[np.ndarray], wire_scores: list[float], cfg: Config | None = None):
    """合并同一根线材的重叠截断片段，同时禁止把交叉线粘连成同一实例。"""
    cfg = cfg if cfg is not None else Config()
    if not wire_masks:
        return [], [], {"input_fragments": 0, "merged_count": 0, "provenance": []}

    containment_thresh = float(cfg.get_path("wire.auto.yolo_seg.merge_containment_thresh", 0.75))
    overlap_ratio_thresh = float(cfg.get_path("wire.auto.yolo_seg.merge_overlap_ratio", 0.18))
    overlap_px_thresh = int(cfg.get_path("wire.auto.yolo_seg.merge_overlap_px", 120))
    max_angle_deg = float(cfg.get_path("wire.auto.yolo_seg.merge_max_angle_deg", 30.0))
    max_spur_px = float(cfg.get_path("wire.auto.yolo_seg.prune_spur_px", 20.0))

    order = sorted(range(len(wire_masks)), key=lambda i: -wire_scores[i])
    clusters = [
        {
            "mask": wire_masks[i].copy(),
            "score": float(wire_scores[i]),
            "sources": [i],
        }
        for i in order
    ]

    merged_count = 0
    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(clusters):
            j = i + 1
            while j < len(clusters):
                a = clusters[i]["mask"]
                b = clusters[j]["mask"]
                inter = np.logical_and(a, b)
                overlap = int(inter.sum())
                if overlap == 0:
                    j += 1
                    continue
                min_area = max(1, min(int(a.sum()), int(b.sum())))
                ratio = overlap / min_area
                should_merge = False
                if ratio >= containment_thresh:
                    should_merge = True
                elif ratio >= overlap_ratio_thresh or overlap >= overlap_px_thresh:
                    ys, xs = np.where(inter)
                    center = np.array([float(xs.mean()), float(ys.mean())])
                    axis_a = _local_pca_axis(a, center)
                    axis_b = _local_pca_axis(b, center)
                    if axis_a is not None and axis_b is not None:
                        cos_ang = float(np.clip(abs(np.dot(axis_a, axis_b)), 0.0, 1.0))
                        angle = float(np.degrees(np.arccos(cos_ang)))
                        if angle <= max_angle_deg and _merged_skeleton_is_simple(np.logical_or(a, b), max_spur_px=max_spur_px):
                            should_merge = True
                if should_merge:
                    clusters[i]["mask"] = np.logical_or(a, b)
                    clusters[i]["score"] = max(clusters[i]["score"], clusters[j]["score"])
                    clusters[i]["sources"].extend(clusters[j]["sources"])
                    clusters.pop(j)
                    merged_count += 1
                    changed = True
                    continue
                j += 1
            i += 1

    merged_masks = [c["mask"] for c in clusters]
    merged_scores = [c["score"] for c in clusters]
    provenance = [c["sources"] for c in clusters]
    return merged_masks, merged_scores, {
        "input_fragments": len(wire_masks),
        "output_instances": len(merged_masks),
        "merged_count": merged_count,
        "provenance": provenance,
    }


def _terminal_ends(terminal_mask: np.ndarray):
    ty, tx = np.where(terminal_mask)
    pts = np.column_stack([tx, ty]).astype(float)
    centroid = pts.mean(axis=0)
    centered = pts - centroid
    _, eigvecs = np.linalg.eigh(centered.T @ centered / max(len(centered), 1))
    axis = eigvecs[:, -1]
    proj = centered @ axis
    lo = np.percentile(proj, 15)
    hi = np.percentile(proj, 85)
    end_neg = pts[proj <= lo].mean(axis=0)
    end_pos = pts[proj >= hi].mean(axis=0)
    if float(np.dot(end_pos - centroid, axis)) < 0.0:
        end_neg, end_pos = end_pos, end_neg
    return axis, centroid, end_neg, end_pos


def trace_wire_from_terminal(
    image_bgr: np.ndarray,
    terminal_mask: np.ndarray,
    *,
    exclude_mask: np.ndarray | None = None,
    cfg: Config | None = None,
):
    """第二级局部暗线追踪：当YOLO未在端子旁分出线身时，沿端子主轴用BLACKHAT追踪局部线身。"""
    cfg = cfg if cfg is not None else Config()
    h, w = image_bgr.shape[:2]
    if terminal_mask.shape != (h, w) or int(terminal_mask.sum()) < 6:
        return {"ok": False, "mask": None, "reason": "stage2_terminal_mask_invalid"}

    kernel_size = int(cfg.get_path("wire.auto.yolo_seg.stage2.kernel_size", 25)) | 1
    trace_radius_px = int(cfg.get_path("wire.auto.yolo_seg.stage2.trace_radius_px", 240))
    min_blackhat = float(cfg.get_path("wire.auto.yolo_seg.stage2.min_blackhat", 45.0))
    end_dominance_ratio = float(cfg.get_path("wire.auto.yolo_seg.stage2.end_dominance_ratio", 1.6))
    seed_radius_px = int(cfg.get_path("wire.auto.yolo_seg.stage2.seed_radius_px", 14))
    min_trace_length_px = float(cfg.get_path("wire.auto.yolo_seg.stage2.min_trace_length_px", 45.0))
    min_wire_width_px = float(cfg.get_path("wire.auto.yolo_seg.stage2.min_wire_width_px", 2.5))
    max_wire_width_px = float(cfg.get_path("wire.auto.yolo_seg.stage2.max_wire_width_px", 22.0))
    max_axis_angle_deg = float(
        cfg.get_path(
            "wire.auto.yolo_seg.stage2.max_axis_angle_deg",
            cfg.get_path("wire.auto.terminal_match.max_axis_angle_deg", 40.0),
        )
    )
    prune_spur_px = float(
        cfg.get_path(
            "wire.auto.yolo_seg.stage2.prune_spur_px",
            cfg.get_path("wire.auto.yolo_seg.prune_spur_px", 20.0),
        )
    )

    axis, centroid, end_neg, end_pos = _terminal_ends(terminal_mask)
    ty, tx = np.where(terminal_mask)
    pad = trace_radius_px + 20
    rx1 = max(0, int(tx.min()) - pad)
    ry1 = max(0, int(ty.min()) - pad)
    rx2 = min(w, int(tx.max()) + pad + 1)
    ry2 = min(h, int(ty.max()) + pad + 1)

    roi_bgr = image_bgr[ry1:ry2, rx1:rx2]
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    t_roi = terminal_mask[ry1:ry2, rx1:rx2]
    forbid = cv2.dilate(t_roi.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if exclude_mask is not None:
        ex_roi = exclude_mask[ry1:ry2, rx1:rx2]
        if np.any(ex_roi):
            forbid |= cv2.dilate(ex_roi.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    rh, rw = gray.shape
    end_probes = []
    for label, end_pt, dvec in (("neg", end_neg, -axis), ("pos", end_pos, axis)):
        ex_local = np.array([end_pt[0] - rx1, end_pt[1] - ry1], dtype=float)
        vals = []
        for dist in range(6, 36, 2):
            cx = int(round(ex_local[0] + dvec[0] * dist))
            cy = int(round(ex_local[1] + dvec[1] * dist))
            if 0 <= cx < rw and 0 <= cy < rh:
                px1, px2 = max(0, cx - 3), min(rw, cx + 4)
                py1, py2 = max(0, cy - 3), min(rh, cy + 4)
                patch_bh = bh[py1:py2, px1:px2]
                patch_ok = ~forbid[py1:py2, px1:px2]
                if np.any(patch_ok):
                    vals.append(float(patch_bh[patch_ok].max()))
        probe_mean = float(np.mean(vals)) if vals else 0.0
        probe_p25 = float(np.percentile(vals, 25)) if vals else 0.0
        qualified = len(vals) >= 5 and probe_p25 >= min_blackhat and probe_mean >= min_blackhat
        end_probes.append(
            {
                "label": label,
                "end_xy": end_pt.tolist(),
                "end_local": ex_local,
                "dir": dvec,
                "valid_samples": len(vals),
                "probe_mean": probe_mean,
                "probe_p25": probe_p25,
                "qualified": qualified,
            }
        )

    qual = [p for p in end_probes if p["qualified"]]
    probe_summary = {
        p["label"]: {
            "probe_mean": round(p["probe_mean"], 2),
            "probe_p25": round(p["probe_p25"], 2),
            "valid_samples": p["valid_samples"],
            "qualified": p["qualified"],
        }
        for p in end_probes
    }
    if not qual:
        return {
            "ok": False,
            "mask": None,
            "reason": "stage2_no_wire_contrast_at_terminal",
            "probe_stats": probe_summary,
        }
    if len(qual) == 2:
        qual.sort(key=lambda p: p["probe_p25"], reverse=True)
        if qual[0]["probe_p25"] < end_dominance_ratio * max(qual[1]["probe_p25"], 1e-6):
            return {
                "ok": False,
                "mask": None,
                "reason": "stage2_both_ends_ambiguous",
                "probe_stats": probe_summary,
            }
    win = qual[0]
    win_end_local = win["end_local"]
    win_dir = win["dir"]

    yy, xx = np.ogrid[:rh, :rw]
    dx = xx - win_end_local[0]
    dy = yy - win_end_local[1]
    dist2_from_end = dx ** 2 + dy ** 2

    # 局部背景基线：仅取线束出口两侧紧邻的条带（避开线身本体与远处的型材黑缝/背板孔/夹爪）
    perp = np.array([-win_dir[1], win_dir[0]], dtype=float)
    along = dx * win_dir[0] + dy * win_dir[1]
    lat = np.abs(dx * perp[0] + dy * perp[1])
    flank_max_along = min(float(trace_radius_px), 120.0)
    flank_mask = (along >= 6.0) & (along <= flank_max_along) & (lat >= 12.0) & (lat <= 32.0) & (~forbid)
    if int(flank_mask.sum()) >= 30:
        bg_baseline = float(np.percentile(bh[flank_mask], 75))
    else:
        bg_vals = bh[~forbid]
        bg_baseline = float(np.percentile(bg_vals, 50)) if bg_vals.size else 0.0

    signal_ref = min(float(win["probe_mean"]), float(win["probe_p25"]))
    thresh = max(min_blackhat * 0.75, bg_baseline + 0.35 * max(0.0, signal_ref - bg_baseline))
    cand = (bh >= thresh) & (~forbid) & (dist2_from_end <= float(trace_radius_px) ** 2)

    seed_center = win_end_local + win_dir * 8.0
    seed_zone = cand & (((xx - seed_center[0]) ** 2 + (yy - seed_center[1]) ** 2) <= float(seed_radius_px) ** 2)
    sy, sx = np.where(seed_zone)
    if len(sx) == 0:
        return {
            "ok": False,
            "mask": None,
            "reason": "stage2_no_connected_wire_seed",
            "probe_stats": probe_summary,
        }

    seed_pts = np.column_stack([sx, sy]).astype(float)
    nearest_seed_idx = int(np.linalg.norm(seed_pts - win_end_local, axis=1).argmin())
    seed_x, seed_y = int(sx[nearest_seed_idx]), int(sy[nearest_seed_idx])

    _, labels = cv2.connectedComponents(cand.astype(np.uint8), 8)
    chosen_label = int(labels[seed_y, seed_x])
    if chosen_label == 0:
        return {
            "ok": False,
            "mask": None,
            "reason": "stage2_no_connected_wire_seed",
            "probe_stats": probe_summary,
        }

    comp_raw = labels == chosen_label
    parts, _ = clean_wire_mask(comp_raw, min_component_area=40, min_speckle_area=40)
    if not parts:
        return {
            "ok": False,
            "mask": None,
            "reason": "stage2_traced_wire_too_short",
            "probe_stats": probe_summary,
        }
    if len(parts) == 1:
        comp = parts[0]
    else:
        def _part_min_dist(m):
            py, px = np.where(m)
            return float(np.linalg.norm(np.column_stack([px, py]) - win_end_local, axis=1).min())

        comp = min(parts, key=_part_min_dist)

    skel = prune_skeleton_spurs(skeletonize(comp), prune_spur_px)
    yx, graph = _skeleton_graph(skel)
    if len(yx) < min_trace_length_px:
        return {
            "ok": False,
            "mask": None,
            "reason": "stage2_traced_wire_too_short",
            "probe_stats": probe_summary,
        }
    deg = [len(n) for n in graph]
    if any(d > 2 for d in deg) or deg.count(1) != 2:
        return {
            "ok": False,
            "mask": None,
            "reason": "stage2_traced_wire_ambiguous",
            "probe_stats": probe_summary,
        }

    dt = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5)
    median_width = float(2.0 * np.median(dt[skel])) if skel.any() else 0.0
    if not (min_wire_width_px <= median_width <= max_wire_width_px):
        return {
            "ok": False,
            "mask": None,
            "reason": "stage2_traced_width_implausible",
            "probe_stats": probe_summary,
        }

    ends_idx = [i for i, d in enumerate(deg) if d == 1]
    end_xy_pts = yx[ends_idx, ::-1].astype(float)
    start_node = ends_idx[int(np.linalg.norm(end_xy_pts - win_end_local, axis=1).argmin())]
    walk = [start_node]
    cur, prev = start_node, -1
    while len(walk) < 22:
        nbrs = [n for n, _ in graph[cur] if n != prev]
        if not nbrs:
            break
        nxt = nbrs[0]
        walk.append(nxt)
        prev, cur = cur, nxt
    exit_vec = yx[walk[-1], ::-1].astype(float) - yx[walk[0], ::-1].astype(float)
    exit_norm = float(np.linalg.norm(exit_vec))
    if exit_norm > 0:
        cos_ang = float(np.clip(np.dot(exit_vec / exit_norm, win_dir), -1.0, 1.0))
        angle_deg = float(np.degrees(np.arccos(cos_ang)))
        if angle_deg > max_axis_angle_deg:
            return {
                "ok": False,
                "mask": None,
                "reason": "stage2_traced_axis_misaligned",
                "probe_stats": probe_summary,
            }

    full_mask = np.zeros((h, w), dtype=bool)
    full_mask[ry1:ry2, rx1:rx2] = comp
    return {
        "ok": True,
        "mask": full_mask,
        "score": 0.70,
        "win_end_xy": win["end_xy"],
        "win_dir_xy": win_dir.tolist(),
        "trace_length_px": int(len(yx)),
        "median_width_px": median_width,
        "probe_stats": probe_summary,
        "reason": None,
    }


def bridge_wire_to_terminal(
    image_bgr: np.ndarray,
    terminal_mask: np.ndarray,
    wire_masks: list[np.ndarray],
    *,
    exclude_mask: np.ndarray | None = None,
    cfg: Config | None = None,
):
    """第二级(a)：YOLO 已分出线身但末端距端子约 1cm 未接触时，沿端子主轴桥接局部暗线。

    仅在同轴、有暗线像素证据、桥接后骨架仍为无分叉单曲线时成功；否则 fail-closed。
    """
    cfg = cfg if cfg is not None else Config()
    base = "wire.auto.yolo_seg.gap_bridge."
    max_gap = float(cfg.get_path(base + "max_wire_endpoint_gap_px", 70.0))
    max_angle = float(cfg.get_path(base + "max_axis_angle_deg", 40.0))
    probe_min = float(cfg.get_path(base + "probe_min_dist_px", 4))
    probe_hw = int(cfg.get_path(base + "probe_half_width_px", 6))
    min_bh = float(cfg.get_path(base + "min_blackhat", 35.0))
    min_frac = float(cfg.get_path(base + "min_dark_fraction", 0.55))
    bridge_w = int(cfg.get_path(base + "bridge_width_px", 6))
    prune_spur_px = float(cfg.get_path("wire.auto.yolo_seg.prune_spur_px", 20.0))
    lateral_max = 28.0

    h, w = image_bgr.shape[:2]
    if terminal_mask.shape != (h, w) or int(terminal_mask.sum()) < 6 or not wire_masks:
        return {"ok": False, "reason": "bridge_invalid_input"}

    axis, _, end_neg, end_pos = _terminal_ends(terminal_mask)
    ty, tx = np.where(terminal_mask)
    pad = int(max_gap) + 40
    rx1, ry1 = max(0, int(tx.min()) - pad), max(0, int(ty.min()) - pad)
    rx2, ry2 = min(w, int(tx.max()) + pad + 1), min(h, int(ty.max()) + pad + 1)
    gray = cv2.cvtColor(image_bgr[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2GRAY)
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    forbid = cv2.dilate(terminal_mask[ry1:ry2, rx1:rx2].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ex_roi = None
    if exclude_mask is not None and np.any(exclude_mask):
        ex_roi = exclude_mask[ry1:ry2, rx1:rx2]
        forbid |= cv2.dilate(ex_roi.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    rh, rw = gray.shape

    candidates = []
    for end_pt, dvec in ((end_neg, -axis), (end_pos, axis)):
        for widx, wmask in enumerate(wire_masks):
            wys, wxs = np.where(wmask[ry1:ry2, rx1:rx2])
            if len(wxs) == 0:
                continue
            pts = np.column_stack([wxs + rx1, wys + ry1]).astype(float)
            rel = pts - end_pt
            proj = rel @ dvec
            lateral = np.abs(rel[:, 0] * dvec[1] - rel[:, 1] * dvec[0])
            ok = (proj > 0) & (proj <= max_gap) & (lateral <= lateral_max)
            if not ok.any():
                continue
            cand_pts = pts[ok]
            dist = np.linalg.norm(cand_pts - end_pt, axis=1)
            wire_pt = cand_pts[int(dist.argmin())]
            gap_len = float(dist.min())
            if gap_len < 1.0:
                continue
            gap_vec = (wire_pt - end_pt) / gap_len
            if np.degrees(np.arccos(np.clip(float(gap_vec @ dvec), -1, 1))) > max_angle:
                continue
            w_axis = _local_pca_axis(wmask, wire_pt, radius_px=40.0)
            if w_axis is None:
                continue
            if np.degrees(np.arccos(np.clip(abs(float(w_axis @ dvec)), 0, 1))) > max_angle:
                continue
            # 暗线像素证据
            vals = []
            n_steps = max(2, int((gap_len - probe_min) / 2))
            for k in range(n_steps + 1):
                p = end_pt + gap_vec * (probe_min + (gap_len - probe_min) * k / n_steps)
                cx, cy = int(round(p[0] - rx1)), int(round(p[1] - ry1))
                if not (0 <= cx < rw and 0 <= cy < rh):
                    continue
                py1, py2, px1, px2 = max(0, cy - probe_hw), min(rh, cy + probe_hw + 1), max(0, cx - probe_hw), min(rw, cx + probe_hw + 1)
                patch, okp = bh[py1:py2, px1:px2], ~forbid[py1:py2, px1:px2]
                vals.append(float(patch[okp].max()) if okp.any() else 0.0)
            if len(vals) < 3:
                continue
            frac = float(np.mean(np.asarray(vals) >= min_bh))
            if frac < min_frac or float(np.median(vals)) < min_bh:
                continue
            # 桥接线段不得穿过其他端子
            if ex_roi is not None:
                seg = np.zeros((rh, rw), np.uint8)
                cv2.line(seg, (int(round(end_pt[0] - rx1)), int(round(end_pt[1] - ry1))),
                         (int(round(wire_pt[0] - rx1)), int(round(wire_pt[1] - ry1))), 1, 1)
                if np.any(seg.astype(bool) & ex_roi):
                    continue
            candidates.append((gap_len, widx, end_pt, wire_pt))

    if not candidates:
        return {"ok": False, "reason": "bridge_no_aligned_dark_gap"}
    candidates.sort(key=lambda c: c[0])
    if len(candidates) > 1 and candidates[0][1] != candidates[1][1] and candidates[1][0] - candidates[0][0] < 8.0:
        return {"ok": False, "reason": "bridge_ambiguous_wire"}
    gap_len, widx, end_pt, wire_pt = candidates[0]

    corridor = np.zeros((h, w), np.uint8)
    cv2.line(corridor, tuple(np.rint(end_pt).astype(int)), tuple(np.rint(wire_pt).astype(int)), 1, max(1, bridge_w))
    corridor = corridor.astype(bool)
    corridor &= ~(cv2.dilate(terminal_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    if exclude_mask is not None:
        corridor &= ~exclude_mask
    merged = np.logical_or(wire_masks[widx], corridor)
    if not _merged_skeleton_is_simple(merged, max_spur_px=prune_spur_px):
        return {"ok": False, "reason": "bridge_creates_fork"}
    return {
        "ok": True,
        "wire_index": int(widx),
        "mask": merged,
        "method": "gap_bridge",
        "gap_px": gap_len,
        "end_xy": end_pt.tolist(),
        "wire_pt_xy": wire_pt.tolist(),
        "reason": None,
    }


def evaluate_stage1_terminals(
    result,
    wire_union_mask: np.ndarray,
    cfg: Config | None = None,
    *,
    stage2_rescued_ids: set[str] | None = None,
    stage2_failures: dict[str, str] | None = None,
):
    """在严格实例关联之后，对每个端子做第一级/第二级状态归类与诊断。"""
    cfg = cfg if cfg is not None else Config()
    contact_gap_px = float(cfg.get_path("wire.auto.yolo_seg.stage1_contact_gap_px", 10.0))
    min_inward_px = float(cfg.get_path("wire.auto.yolo_seg.min_inward_px", 30.0))

    has_union = wire_union_mask is not None and bool(np.any(wire_union_mask))
    if has_union:
        union_dist = cv2.distanceTransform((~wire_union_mask).astype(np.uint8), cv2.DIST_L2, 5)
    else:
        union_dist = None

    rescued_set = set(stage2_rescued_ids or ())
    failures_map = dict(stage2_failures or {})
    owners = {inst.instance_id: inst for inst in result.instances}
    reports = []
    counts = {
        "stage1_matched": 0,
        "stage2_matched": 0,
        "stage1_union_connected_but_instance_rejected": 0,
        "stage1_unmatched_needs_stage2": 0,
        "stage2_failed_needs_sam2": 0,
    }

    for det, t_mask in zip(result.terminal_detections, result.terminal_masks):
        assoc = det.get("wire_association", {})
        axis, centroid, end_a, end_b = _terminal_ends(t_mask)
        if union_dist is not None:
            ty, tx = np.where(t_mask)
            min_gap_px = float(union_dist[ty, tx].min())
            d_a = float(union_dist[int(np.clip(round(end_a[1]), 0, union_dist.shape[0] - 1)),
                                   int(np.clip(round(end_a[0]), 0, union_dist.shape[1] - 1))])
            d_b = float(union_dist[int(np.clip(round(end_b[1]), 0, union_dist.shape[0] - 1)),
                                   int(np.clip(round(end_b[0]), 0, union_dist.shape[1] - 1))])
            union_boundary_xy = end_a.tolist() if d_a <= d_b else end_b.tolist()
        else:
            min_gap_px = float("inf")
            union_boundary_xy = None

        tid = det.get("id")
        status = "stage2_failed_needs_sam2" if tid in failures_map else "stage1_unmatched_needs_stage2"
        inward_len_px = 0.0
        instance_ambiguity_reasons = []
        if assoc.get("status") == "matched":
            inst = owners.get(assoc.get("instance_id"))
            if inst is not None and inst.paths_xy:
                path = inst.paths_xy[0]
                idx = int(assoc.get("path_index", 0))
                inward = path[idx:] if assoc.get("endpoint_index") == 0 else path[: idx + 1][::-1]
                if len(inward) >= 2:
                    inward_len_px = float(np.linalg.norm(np.diff(inward, axis=0), axis=1).sum())
            if inward_len_px >= min_inward_px:
                status = "stage2_matched" if tid in rescued_set else "stage1_matched"
            else:
                status = "stage1_union_connected_but_instance_rejected"
        elif min_gap_px <= contact_gap_px:
            status = "stage1_union_connected_but_instance_rejected"

        if assoc.get("instance_id") and assoc["instance_id"] in owners:
            instance_ambiguity_reasons = list(owners[assoc["instance_id"]].ambiguity_reasons)
        elif assoc.get("matches"):
            for m in assoc["matches"]:
                inst = owners.get(m.get("instance_id"))
                if inst is not None and inst.ambiguity_reasons:
                    instance_ambiguity_reasons.extend(inst.ambiguity_reasons)
            instance_ambiguity_reasons = sorted(set(instance_ambiguity_reasons))

        counts[status] += 1
        entry = {
            "terminal_id": det.get("id"),
            "confidence": det.get("confidence"),
            "status": status,
            "min_gap_to_wire_union_px": min_gap_px if np.isfinite(min_gap_px) else None,
            "union_boundary_xy": union_boundary_xy,
            "terminal_axis_xy": axis.tolist(),
            "terminal_centroid_xy": centroid.tolist(),
            "wire_association_status": assoc.get("status"),
            "instance_id": assoc.get("instance_id"),
            "boundary_xy": assoc.get("boundary_xy"),
            "inward_length_px": inward_len_px,
            "rejection_reasons": list(assoc.get("rejection_reasons", [])),
            "instance_ambiguity_reasons": instance_ambiguity_reasons,
            "stage2_failure_reason": failures_map.get(tid),
        }
        det["stage1"] = entry
        reports.append(entry)

    counts["total_matched"] = counts["stage1_matched"] + counts["stage2_matched"]
    summary = {
        "total_terminals": len(reports),
        "counts": counts,
        "terminals": reports,
    }
    result.automation["stage1_terminal_report"] = summary
    return summary


def predict_yolo_wire_terminal(model, image: np.ndarray, cfg: Config | None = None):
    """执行一次 YOLO-Seg 推理并完成双类过滤、孔洞清理和同线碎片合并。"""
    import torch

    cfg = cfg if cfg is not None else Config()
    if getattr(model, "task", None) != "segment":
        raise ValueError("YOLO-Seg 主识别模型必须是 segment 任务")

    imgsz = int(cfg.get_path("wire.auto.yolo_seg.imgsz", 1280))
    raw_conf = float(cfg.get_path("wire.auto.yolo_seg.raw_conf", 0.15))
    raw_iou = float(cfg.get_path("wire.auto.yolo_seg.raw_iou", 0.90))
    device = cfg.get_path("wire.auto.yolo_seg.device", None)
    if device is None:
        device = "0" if torch.cuda.is_available() else "cpu"

    t0 = time.perf_counter()
    use_half = (
        bool(cfg.get_path("wire.auto.yolo_seg.half", True))
        and str(device) != "cpu"
        and torch.cuda.is_available()
    )
    pred = model.predict(
        image,
        conf=raw_conf,
        iou=raw_iou,
        imgsz=imgsz,
        device=device,
        half=use_half,
        retina_masks=True,
        verbose=False,
    )[0]
    infer_s = time.perf_counter() - t0

    if pred.boxes is None or len(pred.boxes) == 0:
        blank = np.zeros(image.shape[:2], dtype=bool)
        return {
            "detections": [],
            "terminal_masks": [],
            "wire_masks": [],
            "wire_scores": [],
            "wire_union_mask": blank,
            "stats": {
                "infer_s": infer_s,
                "half": use_half,
                "raw_detections": 0,
                "merge": {"input_fragments": 0, "output_instances": 0, "merged_count": 0},
            },
        }

    if pred.masks is None or tuple(pred.masks.data.shape[1:]) != image.shape[:2]:
        raise ValueError("YOLO-Seg 未返回与输入图像同尺寸的像素掩码")

    boxes = pred.boxes.xyxy.cpu().numpy()
    confs = pred.boxes.conf.cpu().numpy()
    classes = pred.boxes.cls.cpu().numpy().astype(int)
    masks = pred.masks.data.cpu().numpy() > 0.5

    filtered_terminals = []
    detections, terminal_masks, raw_wire_masks, raw_wire_scores = filter_and_split_predictions(
        boxes, confs, classes, masks, pred.names, cfg,
        image_bgr=image, filtered_out=filtered_terminals,
    )

    subtract_terminals = bool(cfg.get_path("wire.auto.yolo_seg.subtract_terminals", True))
    min_component_area = int(cfg.get_path("wire.auto.yolo_seg.min_wire_component_area", 100))

    if subtract_terminals:
        cleaned_masks, cleaned_scores, sub_stats = subtract_terminal_masks(
            raw_wire_masks,
            raw_wire_scores,
            terminal_masks,
            min_component_area=min_component_area,
            min_speckle_area=min_component_area,
        )
        clean_stats = sub_stats["clean_stats"]
    else:
        cleaned_masks = []
        cleaned_scores = []
        clean_stats = []
        for mask, score in zip(raw_wire_masks, raw_wire_scores):
            parts, st = clean_wire_mask(
                mask,
                min_component_area=min_component_area,
                min_speckle_area=min_component_area,
            )
            clean_stats.append(st)
            for part in parts:
                cleaned_masks.append(part)
                cleaned_scores.append(score)
        sub_stats = {"terminals_subtracted_px": 0, "dropped_empty_wires": 0}

    merged_masks, merged_scores, merge_stats = merge_wire_fragments(cleaned_masks, cleaned_scores, cfg)
    if merged_masks:
        wire_union_mask = np.logical_or.reduce(merged_masks)
    else:
        wire_union_mask = np.zeros(image.shape[:2], dtype=bool)

    return {
        "detections": detections,
        "terminal_masks": terminal_masks,
        "wire_masks": merged_masks,
        "wire_scores": merged_scores,
        "wire_union_mask": wire_union_mask,
        "stats": {
            "infer_s": infer_s,
            "half": use_half,
            "raw_detections": int(len(boxes)),
            "filtered_terminals": filtered_terminals,
            "raw_wire_masks": len(raw_wire_masks),
            "cleaned_wire_components": len(cleaned_masks),
            "terminals_subtracted_px": sub_stats["terminals_subtracted_px"],
            "dropped_empty_wires": sub_stats["dropped_empty_wires"],
            "clean_stats": clean_stats,
            "merge": merge_stats,
        },
    }
