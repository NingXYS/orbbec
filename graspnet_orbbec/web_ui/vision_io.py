"""视觉快照、16-bit 对齐深度伪彩与单点查询、识别结果解析、点位配置与报告摘要。"""

from __future__ import annotations

from collections import OrderedDict
from datetime import datetime
import json
import math
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from arm.grasp_angle import closing_angle_review
from arm.moveit_wire_adapter import TARGET_STATUS, select_best_auto_candidate

COLORMAPS = {
    "turbo": cv2.COLORMAP_TURBO,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "jet": cv2.COLORMAP_JET,
    "inferno": cv2.COLORMAP_INFERNO,
    "plasma": cv2.COLORMAP_PLASMA,
}

DEFAULT_ASSEMBLY_TARGET_REL = "configs/wire_assembly_fixed_20261106.json"
DEFAULT_FIXTURES_DIR_REL = "configs/assembly_fixtures"
DEFAULT_START_POSE_REL = "configs/wire_start_pose.json"
DEFAULT_TOOL_REL = "configs/wire_tool_piper_x_135mm_00R6.json"
DEFAULT_BINDING_REL = "configs/wire_handeye_00R6.json"
DEFAULT_VISION_CONFIG_REL = "configs/gemini305_yolo_seg.yaml"


class PathValidationError(ValueError):
    """Raised when a user-supplied resource ID fails path traversal checks."""


def _validate_single_segment(raw_id: str, label: str = "id") -> str:
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise PathValidationError(f"{label} 不能为空")
    val = raw_id.strip()
    if (
        "/" in val
        or "\\" in val
        or "\x00" in val
        or val in (".", "..")
        or ".." in val
    ):
        raise PathValidationError(f"非法的 {label}: {raw_id!r}")
    return val


def _safe_child_dir(base_dir: Path, segment: str, label: str = "id") -> Path:
    clean = _validate_single_segment(segment, label=label)
    base_resolved = base_dir.resolve()
    target = (base_resolved / clean).resolve()
    if target.parent != base_resolved:
        raise PathValidationError(f"路径越界被拒绝: {segment!r}")
    return target


def _read_json_safe(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _iso_mtime(path: Path) -> str:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="seconds")
    except OSError:
        return ""


def _downsample_polyline(pts: Sequence[Sequence[Any]], max_points: int = 360) -> List[List[float]]:
    n = len(pts)
    if n == 0:
        return []
    if n <= max_points:
        return [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts if len(p) >= 2]
    step = max(1, n // max_points)
    out = [
        [round(float(pts[i][0]), 2), round(float(pts[i][1]), 2)]
        for i in range(0, n, step)
        if len(pts[i]) >= 2
    ]
    last = pts[-1]
    if len(last) >= 2:
        last_pt = [round(float(last[0]), 2), round(float(last[1]), 2)]
        if not out or out[-1] != last_pt:
            out.append(last_pt)
    return out


def _project_3d_dir_to_2d(
    point_cam_m: Optional[Sequence[float]],
    dir_cam: Optional[Sequence[float]],
    k_mat: Optional[List[List[float]]] = None,
) -> Optional[List[float]]:
    """Project a 3D camera-frame direction at point_cam_m into a unit 2D image vector [dx, dy]."""
    if not point_cam_m or not dir_cam or len(point_cam_m) != 3 or len(dir_cam) != 3:
        return None
    try:
        p0 = np.asarray(point_cam_m, dtype=float)
        v = np.asarray(dir_cam, dtype=float)
        if not (np.isfinite(p0).all() and np.isfinite(v).all()):
            return None
        v_norm = float(np.linalg.norm(v))
        if v_norm < 1e-9 or p0[2] <= 1e-4:
            return None
        v = v / v_norm
        p1 = p0 + 0.01 * v
        if p1[2] <= 1e-4:
            p1 = p0 - 0.01 * v
            sign = -1.0
        else:
            sign = 1.0
        if k_mat is not None and len(k_mat) == 3:
            fx = float(k_mat[0][0])
            fy = float(k_mat[1][1])
        else:
            fx = fy = 613.0
        du = sign * fx * (p1[0] / p1[2] - p0[0] / p0[2])
        dv = sign * fy * (p1[1] / p1[2] - p0[1] / p0[2])
        norm2 = math.hypot(du, dv)
        if norm2 < 1e-9:
            return None
        return [round(du / norm2, 4), round(dv / norm2, 4)]
    except Exception:
        return None


class VisionIO:
    """只读视觉产物、深度查询、识别解析与点位/报告摘要访问层。"""

    def __init__(self, project_root: Path):
        self.root = Path(project_root).resolve()
        self.wire_grasp_dir = self.root / "output" / "wire_grasp"
        self.wire_dir = self.root / "output" / "wire"
        self.configs_dir = self.root / "configs"
        self._lock = threading.Lock()
        self._depth_cache: "OrderedDict[Tuple[str, int], Tuple[np.ndarray, float]]" = OrderedDict()
        self._png_cache: "OrderedDict[Tuple[str, int, float, float, str], bytes]" = OrderedDict()

    # ── Snapshots ────────────────────────────────────────────────────────

    def resolve_snapshot_dir(self, snapshot_id: str) -> Path:
        target = _safe_child_dir(self.wire_grasp_dir, snapshot_id, label="snapshot_id")
        if not target.is_dir() or not (target / "capture" / "rgb.png").is_file():
            raise FileNotFoundError(f"快照不存在或缺少 capture/rgb.png: {snapshot_id}")
        return target

    def _detect_depth_scale_mm(self, capture_dir: Path) -> float:
        frames = _read_json_safe(capture_dir / "frames.json")
        if frames:
            val = frames.get("depth_scale_mm_per_unit")
            if isinstance(val, (int, float)) and math.isfinite(val) and val > 0:
                return float(val)
        cam = _read_json_safe(capture_dir / "camera.json")
        if cam:
            for key in ("depth_scale_mm_per_unit", "depth_scale"):
                val = cam.get(key)
                if isinstance(val, (int, float)) and math.isfinite(val) and val > 0:
                    return float(val)
            depth_meta = cam.get("depth")
            if isinstance(depth_meta, dict):
                for key in ("depth_scale_mm_per_unit", "scale_mm"):
                    val = depth_meta.get(key)
                    if isinstance(val, (int, float)) and math.isfinite(val) and val > 0:
                        return float(val)
        return 1.0

    def _load_depth_array(self, snapshot_dir: Path) -> Tuple[np.ndarray, float]:
        capture_dir = snapshot_dir / "capture"
        depth_path = capture_dir / "depth.png"
        if not depth_path.is_file():
            raise FileNotFoundError(f"快照缺少 capture/depth.png: {snapshot_dir.name}")
        mtime_ns = depth_path.stat().st_mtime_ns
        key = (str(depth_path), mtime_ns)
        with self._lock:
            cached = self._depth_cache.get(key)
            if cached is not None:
                self._depth_cache.move_to_end(key)
                return cached
        arr = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if arr is None or arr.ndim != 2:
            raise ValueError(f"无法读取 16-bit 深度图: {depth_path}")
        scale = self._detect_depth_scale_mm(capture_dir)
        with self._lock:
            self._depth_cache[key] = (arr, scale)
            while len(self._depth_cache) > 8:
                self._depth_cache.popitem(last=False)
        return arr, scale

    def list_snapshots(self, limit: int = 80) -> List[Dict[str, Any]]:
        if not self.wire_grasp_dir.is_dir():
            return []
        entries: List[Tuple[float, Path]] = []
        for child in self.wire_grasp_dir.iterdir():
            if not child.is_dir():
                continue
            rgb_path = child / "capture" / "rgb.png"
            if not rgb_path.is_file():
                continue
            try:
                mtime = rgb_path.stat().st_mtime
            except OSError:
                mtime = 0.0
            entries.append((mtime, child))
        entries.sort(key=lambda item: (item[0], item[1].name), reverse=True)

        items: List[Dict[str, Any]] = []
        for _, snap_dir in entries[:limit]:
            capture_dir = snap_dir / "capture"
            cam = _read_json_safe(capture_dir / "camera.json") or {}
            pair = _read_json_safe(snap_dir / "pair.json") or {}
            rgb_info = cam.get("rgb") if isinstance(cam.get("rgb"), dict) else {}
            width = rgb_info.get("width")
            height = rgb_info.get("height")
            matched_rec: Optional[str] = None
            if snap_dir.name.startswith("real_"):
                rec_candidate = "recognition_" + snap_dir.name[len("real_") :]
                if (self.wire_grasp_dir / rec_candidate / "recognition.json").is_file():
                    matched_rec = rec_candidate
            items.append(
                {
                    "id": snap_dir.name,
                    "name": snap_dir.name,
                    "path": str(snap_dir.relative_to(self.root)),
                    "mtime": _iso_mtime(capture_dir / "rgb.png"),
                    "has_rgb": True,
                    "has_depth": (capture_dir / "depth.png").is_file(),
                    "has_pair": (snap_dir / "pair.json").is_file(),
                    "paired_status": pair.get("status"),
                    "width": int(width) if isinstance(width, (int, float)) else None,
                    "height": int(height) if isinstance(height, (int, float)) else None,
                    "depth_scale_mm_per_unit": round(self._detect_depth_scale_mm(capture_dir), 6),
                    "matched_recognition_id": matched_rec,
                }
            )
        return items

    def get_snapshot_rgb_path(self, snapshot_id: str) -> Path:
        snap_dir = self.resolve_snapshot_dir(snapshot_id)
        return snap_dir / "capture" / "rgb.png"

    def _compute_depth_stats(
        self,
        arr: np.ndarray,
        scale_mm: float,
        min_mm: Optional[float] = None,
        max_mm: Optional[float] = None,
    ) -> Dict[str, Any]:
        h, w = arr.shape[:2]
        total_pixels = int(h * w)
        valid_mask = arr > 0
        valid_pixels = int(np.count_nonzero(valid_mask))
        valid_ratio = (valid_pixels / total_pixels) if total_pixels > 0 else 0.0
        hole_ratio = 1.0 - valid_ratio

        if valid_pixels > 0:
            valid_mm = arr[valid_mask].astype(np.float64) * scale_mm
            raw_min = float(valid_mm.min())
            raw_max = float(valid_mm.max())
            p02 = float(np.percentile(valid_mm, 2))
            p98 = float(np.percentile(valid_mm, 98))
        else:
            raw_min = raw_max = p02 = p98 = 0.0

        dmin = float(min_mm) if (min_mm is not None and math.isfinite(min_mm)) else p02
        dmax = float(max_mm) if (max_mm is not None and math.isfinite(max_mm)) else p98
        if dmax <= dmin + 1e-3:
            dmin = raw_min
            dmax = raw_max if raw_max > raw_min + 1e-3 else raw_min + 1.0

        return {
            "width": int(w),
            "height": int(h),
            "depth_scale_mm_per_unit": round(scale_mm, 6),
            "valid_pixels": valid_pixels,
            "total_pixels": total_pixels,
            "valid_ratio": round(valid_ratio, 4),
            "hole_ratio": round(hole_ratio, 4),
            "min_mm": round(raw_min, 2),
            "max_mm": round(raw_max, 2),
            "p02_mm": round(p02, 2),
            "p98_mm": round(p98, 2),
            "display_min_mm": round(dmin, 2),
            "display_max_mm": round(dmax, 2),
        }

    def _build_colorbar_stops(self, dmin: float, dmax: float, colormap_name: str, steps: int = 11) -> List[Dict[str, Any]]:
        cmap = COLORMAPS.get(colormap_name, cv2.COLORMAP_TURBO)
        grad = np.linspace(0, 255, steps, dtype=np.uint8).reshape(1, steps)
        colored = cv2.applyColorMap(grad, cmap)[0]  # BGR
        stops: List[Dict[str, Any]] = []
        for idx in range(steps):
            ratio = idx / max(1, steps - 1)
            b, g, r = int(colored[idx, 0]), int(colored[idx, 1]), int(colored[idx, 2])
            mm = dmin + ratio * (dmax - dmin)
            stops.append(
                {
                    "ratio": round(ratio, 3),
                    "mm": round(mm, 1),
                    "hex": f"#{r:02x}{g:02x}{b:02x}",
                }
            )
        return stops

    def get_depth_meta(
        self,
        snapshot_id: str,
        *,
        min_mm: Optional[float] = None,
        max_mm: Optional[float] = None,
        colormap: str = "turbo",
    ) -> Dict[str, Any]:
        snap_dir = self.resolve_snapshot_dir(snapshot_id)
        arr, scale_mm = self._load_depth_array(snap_dir)
        cmap_name = colormap if colormap in COLORMAPS else "turbo"
        stats = self._compute_depth_stats(arr, scale_mm, min_mm=min_mm, max_mm=max_mm)
        stats["snapshot_id"] = snapshot_id
        stats["colormap"] = cmap_name
        stats["colorbar_stops"] = self._build_colorbar_stops(
            stats["display_min_mm"], stats["display_max_mm"], cmap_name
        )
        return stats

    def render_depth_colormap_png(
        self,
        snapshot_id: str,
        *,
        min_mm: Optional[float] = None,
        max_mm: Optional[float] = None,
        colormap: str = "turbo",
    ) -> bytes:
        snap_dir = self.resolve_snapshot_dir(snapshot_id)
        depth_path = snap_dir / "capture" / "depth.png"
        arr, scale_mm = self._load_depth_array(snap_dir)
        cmap_name = colormap if colormap in COLORMAPS else "turbo"
        stats = self._compute_depth_stats(arr, scale_mm, min_mm=min_mm, max_mm=max_mm)
        dmin = stats["display_min_mm"]
        dmax = stats["display_max_mm"]

        cache_key = (str(depth_path), depth_path.stat().st_mtime_ns, dmin, dmax, cmap_name)
        with self._lock:
            cached = self._png_cache.get(cache_key)
            if cached is not None:
                self._png_cache.move_to_end(cache_key)
                return cached

        depth_mm = arr.astype(np.float32) * float(scale_mm)
        span = max(1e-3, float(dmax - dmin))
        norm = np.clip((depth_mm - float(dmin)) / span, 0.0, 1.0)
        gray = (norm * 255.0).astype(np.uint8)
        bgr = cv2.applyColorMap(gray, COLORMAPS[cmap_name])
        bgr[arr == 0] = (36, 28, 24)  # BGR dark slate for depth holes

        ok, encoded = cv2.imencode(".png", bgr)
        if not ok:
            raise RuntimeError("编码伪彩深度图 PNG 失败")
        data = encoded.tobytes()
        with self._lock:
            self._png_cache[cache_key] = data
            while len(self._png_cache) > 16:
                self._png_cache.popitem(last=False)
        return data

    def query_depth_pixel(self, snapshot_id: str, u: int, v: int) -> Dict[str, Any]:
        snap_dir = self.resolve_snapshot_dir(snapshot_id)
        arr, scale_mm = self._load_depth_array(snap_dir)
        h, w = arr.shape[:2]
        if u < 0 or v < 0 or u >= w or v >= h:
            return {
                "snapshot_id": snapshot_id,
                "u": int(u),
                "v": int(v),
                "in_bounds": False,
                "valid": False,
                "raw_value": 0,
                "depth_scale_mm_per_unit": round(scale_mm, 6),
                "depth_mm": None,
                "depth_m": None,
                "neighborhood_3x3_median_mm": None,
            }
        raw = int(arr[v, u])
        valid = raw > 0
        depth_mm = round(raw * scale_mm, 2) if valid else None
        depth_m = round((raw * scale_mm) / 1000.0, 5) if valid else None

        y0, y1 = max(0, v - 1), min(h, v + 2)
        x0, x1 = max(0, u - 1), min(w, u + 2)
        patch = arr[y0:y1, x0:x1]
        nz = patch[patch > 0]
        med_mm = round(float(np.median(nz)) * scale_mm, 2) if nz.size > 0 else None

        return {
            "snapshot_id": snapshot_id,
            "u": int(u),
            "v": int(v),
            "in_bounds": True,
            "valid": valid,
            "raw_value": raw,
            "depth_scale_mm_per_unit": round(scale_mm, 6),
            "depth_mm": depth_mm,
            "depth_m": depth_m,
            "neighborhood_3x3_median_mm": med_mm,
        }

    # ── Recognitions ─────────────────────────────────────────────────────

    def resolve_recognition_dir(self, rec_id: str) -> Path:
        clean = _validate_single_segment(rec_id, label="rec_id")
        if clean.startswith("wire__"):
            sub = clean[len("wire__") :]
            target = _safe_child_dir(self.wire_dir, sub, label="rec_id")
        else:
            target = _safe_child_dir(self.wire_grasp_dir, clean, label="rec_id")
        if not target.is_dir() or not (target / "recognition.json").is_file():
            raise FileNotFoundError(f"识别目录不存在或缺少 recognition.json: {rec_id}")
        return target

    def _find_linked_snapshot_id(self, rec_dir: Path, rec_data: Dict[str, Any]) -> Optional[str]:
        # 1. 最权威来源：grasp_policy.capture_snapshot（与 REAL_GRASP_STARTUP.md 来源校验一致）
        policy = rec_data.get("grasp_policy")
        if isinstance(policy, dict):
            cap_snap = policy.get("capture_snapshot")
            if isinstance(cap_snap, str) and cap_snap.strip():
                snap_name = Path(cap_snap.strip()).name
                if (self.wire_grasp_dir / snap_name / "capture" / "rgb.png").is_file():
                    return snap_name
        # 2. 其次按命名规则兜底
        name = rec_dir.name
        if name.startswith("recognition_"):
            cand = "real_" + name[len("recognition_") :]
            if (self.wire_grasp_dir / cand / "capture" / "rgb.png").is_file():
                return cand
        # 3. 检查候选内字段兜底
        for plan in rec_data.get("grasp_plans", []) or []:
            if not isinstance(plan, dict):
                continue
            cv_info = plan.get("coordinate_verification")
            if isinstance(cv_info, dict):
                snap = cv_info.get("snapshot") or cv_info.get("capture_snapshot")
                if isinstance(snap, str) and snap:
                    snap_name = Path(snap).name
                    if (self.wire_grasp_dir / snap_name / "capture" / "rgb.png").is_file():
                        return snap_name
        return None

    def list_recognitions(self, limit: int = 80) -> List[Dict[str, Any]]:
        entries: List[Tuple[float, str, str, Path]] = []
        if self.wire_grasp_dir.is_dir():
            for child in self.wire_grasp_dir.iterdir():
                rec_file = child / "recognition.json"
                if child.is_dir() and rec_file.is_file():
                    entries.append((rec_file.stat().st_mtime, child.name, "wire_grasp", child))
        if self.wire_dir.is_dir():
            for child in self.wire_dir.iterdir():
                rec_file = child / "recognition.json"
                if child.is_dir() and rec_file.is_file():
                    entries.append((rec_file.stat().st_mtime, f"wire__{child.name}", "wire", child))
        entries.sort(key=lambda x: (x[0], x[1]), reverse=True)

        items: List[Dict[str, Any]] = []
        for _, rec_id, group, rec_dir in entries[:limit]:
            rec_file = rec_dir / "recognition.json"
            data = _read_json_safe(rec_file) or {}
            plans = data.get("grasp_plans") if isinstance(data.get("grasp_plans"), list) else []
            ready_plans = [
                p
                for p in plans
                if isinstance(p, dict)
                and p.get("status") == TARGET_STATUS
                and p.get("boundary_confirmed") is True
                and not p.get("readiness_blockers")
            ]
            best_id: Optional[str] = None
            try:
                _, _, meta = select_best_auto_candidate(data)
                best_id = meta.get("candidate_id")
            except Exception:
                best_id = ready_plans[0].get("candidate_id") if ready_plans else None

            items.append(
                {
                    "id": rec_id,
                    "name": rec_dir.name,
                    "path": str(rec_dir.relative_to(self.root)),
                    "source_group": group,
                    "mtime": _iso_mtime(rec_file),
                    "has_overlay": (rec_dir / "overlay.png").is_file(),
                    "has_color": (rec_dir / "color.png").is_file(),
                    "candidate_count": len(plans),
                    "ready_count": len(ready_plans),
                    "best_candidate_id": best_id,
                    "linked_snapshot_id": self._find_linked_snapshot_id(rec_dir, data),
                }
            )
        return items

    def load_recognition_detail(self, rec_id: str) -> Dict[str, Any]:
        rec_dir = self.resolve_recognition_dir(rec_id)
        rec_file = rec_dir / "recognition.json"
        data = json.loads(rec_file.read_text(encoding="utf-8"))

        crop = data.get("crop_xyxy")
        if isinstance(crop, list) and len(crop) == 4:
            img_w = int(crop[2] - crop[0])
            img_h = int(crop[3] - crop[1])
        else:
            img_w, img_h = 1280, 800
            for img_name in ("color.png", "overlay.png"):
                p = rec_dir / img_name
                if p.is_file():
                    im = cv2.imread(str(p))
                    if im is not None:
                        img_h, img_w = im.shape[:2]
                        break

        linked_snap = self._find_linked_snapshot_id(rec_dir, data)
        k_mat: Optional[List[List[float]]] = None
        if linked_snap:
            cam = _read_json_safe(self.wire_grasp_dir / linked_snap / "capture" / "camera.json")
            if cam and isinstance(cam.get("rgb"), dict) and isinstance(cam["rgb"].get("K"), list):
                k_mat = cam["rgb"]["K"]

        cand_map = {
            c.get("id"): c
            for c in (data.get("candidates") or [])
            if isinstance(c, dict) and c.get("id")
        }

        best_id: Optional[str] = None
        try:
            _, _, meta = select_best_auto_candidate(data)
            best_id = meta.get("candidate_id")
        except Exception:
            pass

        candidates_out: List[Dict[str, Any]] = []
        for plan in data.get("grasp_plans") or []:
            if not isinstance(plan, dict):
                continue
            cid = plan.get("candidate_id")
            cand = cand_map.get(cid, {})
            ev = cand.get("terminal_model_evidence") or []
            conf = max((float(item.get("confidence", 0.0)) for item in ev if isinstance(item, dict)), default=0.0)
            if conf == 0.0 and isinstance(cand.get("confidence"), (int, float)):
                conf = float(cand["confidence"])

            blockers = list(plan.get("readiness_blockers") or [])
            status = plan.get("status")
            ready = bool(
                status == TARGET_STATUS
                and plan.get("boundary_confirmed") is True
                and not blockers
            )

            angle_info = closing_angle_review(plan)
            grasp_base_m = plan.get("grasp_base_m")
            grasp_base_mm = (
                [round(float(v) * 1000.0, 2) for v in grasp_base_m]
                if isinstance(grasp_base_m, list) and len(grasp_base_m) == 3
                else None
            )

            closing_2d = _project_3d_dir_to_2d(
                plan.get("grasp_camera_m"), plan.get("closing_direction_camera"), k_mat=k_mat
            )
            tangent_2d = _project_3d_dir_to_2d(
                plan.get("grasp_camera_m"), plan.get("wire_tangent_camera"), k_mat=k_mat
            )

            b_ver = plan.get("boundary_verification") if isinstance(plan.get("boundary_verification"), dict) else {}
            cv_info = plan.get("coordinate_verification") if isinstance(plan.get("coordinate_verification"), dict) else {}

            candidates_out.append(
                {
                    "candidate_id": cid,
                    "instance_id": plan.get("instance_id"),
                    "status": status,
                    "ready": ready,
                    "boundary_confirmed": bool(plan.get("boundary_confirmed")),
                    "boundary_source": b_ver.get("source"),
                    "yolo_stage": cand.get("yolo_boundary_stage"),
                    "confidence": round(conf, 4),
                    "offset_mm": plan.get("offset_mm"),
                    "boundary_xy": plan.get("boundary_xy"),
                    "grasp_xy_preview": plan.get("grasp_xy_preview"),
                    "grasp_base_m": grasp_base_m,
                    "grasp_base_mm": grasp_base_mm,
                    "grasp_camera_m": plan.get("grasp_camera_m"),
                    "closing_direction_base": plan.get("closing_direction_base"),
                    "approach_direction_base": plan.get("approach_direction_base"),
                    "wire_tangent_camera": plan.get("wire_tangent_camera"),
                    "closing_direction_camera": plan.get("closing_direction_camera"),
                    "closing_2d_vec": closing_2d,
                    "tangent_2d_vec": tangent_2d,
                    "closing_angle_deg": (
                        round(float(angle_info["angle_deg"]), 2)
                        if isinstance(angle_info.get("angle_deg"), (int, float))
                        else None
                    ),
                    "closing_angle_passed": bool(angle_info.get("passed")) if "passed" in angle_info else None,
                    "readiness_blockers": blockers,
                    "rejection_reasons": list(plan.get("rejection_reasons") or []),
                    "depth_diagnostics": cv_info.get("depth_diagnostics"),
                    "metric_model": plan.get("metric_model"),
                    "depth_positioning_verified": bool(plan.get("depth_positioning_verified")),
                }
            )

        raw_lines = data.get("centerlines_by_component")
        if isinstance(raw_lines, list) and raw_lines:
            centerlines = [_downsample_polyline(line) for line in raw_lines if isinstance(line, list) and line]
        elif isinstance(data.get("centerline_xy"), list) and data["centerline_xy"]:
            centerlines = [_downsample_polyline(data["centerline_xy"])]
        else:
            centerlines = []

        terminals_out: List[Dict[str, Any]] = []
        for td in data.get("terminal_detections") or []:
            if not isinstance(td, dict):
                continue
            assoc = td.get("wire_association") if isinstance(td.get("wire_association"), dict) else {}
            terminals_out.append(
                {
                    "id": td.get("id"),
                    "label": td.get("label") or td.get("raw_class_name"),
                    "confidence": round(float(td.get("confidence", 0.0)), 4),
                    "bbox_xyxy": td.get("bbox_xyxy"),
                    "status": assoc.get("status"),
                    "instance_id": assoc.get("instance_id"),
                }
            )

        automation = data.get("automation") if isinstance(data.get("automation"), dict) else {}
        has_overlay = (rec_dir / "overlay.png").is_file()
        has_color = (rec_dir / "color.png").is_file()

        return {
            "id": rec_id,
            "name": rec_dir.name,
            "path": str(rec_dir.relative_to(self.root)),
            "image_width": img_w,
            "image_height": img_h,
            "linked_snapshot_id": linked_snap,
            "has_overlay": has_overlay,
            "has_color": has_color,
            "overlay_url": f"/api/vision/recognitions/{rec_id}/overlay" if has_overlay else None,
            "color_url": f"/api/vision/recognitions/{rec_id}/color" if has_color else None,
            "elapsed_s": round(float(data.get("elapsed_s", 0.0)), 3) if isinstance(data.get("elapsed_s"), (int, float)) else None,
            "mask_pixels": data.get("mask_pixels"),
            "method": automation.get("method"),
            "warnings": list(data.get("warnings") or []),
            "best_candidate_id": best_id,
            "centerlines": centerlines,
            "terminal_detections": terminals_out,
            "candidates": candidates_out,
        }

    def get_recognition_image_path(self, rec_id: str, kind: str) -> Path:
        rec_dir = self.resolve_recognition_dir(rec_id)
        filename = "overlay.png" if kind == "overlay" else "color.png"
        img_path = rec_dir / filename
        if not img_path.is_file():
            raise FileNotFoundError(f"识别目录缺少 {filename}: {rec_id}")
        return img_path

    # ── Poses (Start Pose & Assembly Target) ─────────────────────────────

    def _summarize_pose_file(
        self,
        rel_path: str,
        *,
        kind: str,
        operator_guide: List[str],
    ) -> Dict[str, Any]:
        full_path = self.root / rel_path
        base: Dict[str, Any] = {
            "kind": kind,
            "configured": False,
            "exists": full_path.is_file(),
            "valid": False,
            "path": rel_path,
            "error": None,
            "target_id": None,
            "recorded_at": None,
            "status": None,
            "joint_names": [],
            "joint_positions_rad": None,
            "joint_positions_deg": None,
            "flange_pose": None,
            "tcp_pose": None,
            "final_approach": None,
            "blockers": [],
            "warnings": [],
            "tool_file": None,
            "operator_guide": operator_guide,
        }
        if not full_path.is_file():
            base["error"] = f"尚未配置 {rel_path}"
            return base
        try:
            data = json.loads(full_path.read_text(encoding="utf-8"))
        except Exception as exc:
            base["error"] = f"读取 JSON 失败: {exc}"
            return base

        if not isinstance(data, dict):
            base["error"] = "配置文件格式无效（非 JSON 对象）"
            return base

        joints_rad = data.get("joint_positions_rad")
        joints_deg = data.get("joint_positions_deg")
        if not (isinstance(joints_rad, list) and len(joints_rad) == 6):
            base["error"] = "缺少有效的 6 轴 joint_positions_rad"
            return base
        if not (isinstance(joints_deg, list) and len(joints_deg) == 6):
            joints_deg = [round(math.degrees(float(v)), 3) for v in joints_rad]
        else:
            joints_deg = [round(float(v), 3) for v in joints_deg]

        def _fmt_pose(goal: Any) -> Optional[Dict[str, Any]]:
            if not isinstance(goal, dict):
                return None
            pos_m = goal.get("position_m")
            pos_mm = goal.get("position_mm")
            if pos_mm is None and isinstance(pos_m, list) and len(pos_m) == 3:
                pos_mm = [round(float(v) * 1000.0, 2) for v in pos_m]
            elif isinstance(pos_mm, list):
                pos_mm = [round(float(v), 2) for v in pos_mm]
            rpy_rad = goal.get("rpy_rad")
            rpy_deg = goal.get("rpy_deg")
            if rpy_deg is None and isinstance(rpy_rad, list) and len(rpy_rad) == 3:
                rpy_deg = [round(math.degrees(float(v)), 2) for v in rpy_rad]
            elif isinstance(rpy_deg, list):
                rpy_deg = [round(float(v), 2) for v in rpy_deg]
            return {
                "position_m": [round(float(v), 6) for v in pos_m] if isinstance(pos_m, list) else None,
                "position_mm": pos_mm,
                "rpy_rad": [round(float(v), 6) for v in rpy_rad] if isinstance(rpy_rad, list) else None,
                "rpy_deg": rpy_deg,
            }

        contract = data.get("planning_contract") if isinstance(data.get("planning_contract"), dict) else {}
        tool = data.get("tool") if isinstance(data.get("tool"), dict) else {}

        strict_valid = True
        strict_error: Optional[str] = None
        try:
            if kind == "start_pose":
                from arm.start_pose import JOINT_NAMES, load_start_pose

                load_start_pose(full_path, root=self.root, frame_id="base_link", joints=JOINT_NAMES)
            elif kind == "assembly_target":
                from arm.assembly_target import JOINT_NAMES, load_assembly_target

                load_assembly_target(full_path, root=self.root, frame_id="base_link", joints=JOINT_NAMES)
        except Exception as exc:
            strict_valid = False
            strict_error = str(exc)

        base.update(
            {
                "configured": True,
                "valid": strict_valid,
                "error": strict_error,
                "target_id": data.get("target_id") or data.get("pose_id"),
                "recorded_at": data.get("recorded_at"),
                "status": data.get("status"),
                "joint_names": list(data.get("joint_names") or ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]),
                "joint_positions_rad": [round(float(v), 6) for v in joints_rad],
                "joint_positions_deg": joints_deg,
                "flange_pose": _fmt_pose(data.get("flange_goal")),
                "tcp_pose": _fmt_pose(data.get("grasp_tcp_goal")),
                "final_approach": data.get("final_approach"),
                "blockers": list(contract.get("blockers") or []),
                "warnings": list(data.get("warnings") or []),
                "tool_file": tool.get("file"),
            }
        )
        return base

    # ── Assembly Fixtures (Schema v2) ────────────────────────────────────

    def resolve_fixture_path(self, fixture_id: str) -> Path:
        clean = _validate_single_segment(fixture_id, label="fixture_id")
        if "_backup_" in clean:
            raise PathValidationError(f"不允许直接操作备份文件: {fixture_id!r}")
        fixtures_dir = (self.root / DEFAULT_FIXTURES_DIR_REL).resolve()
        filename = clean if clean.endswith(".json") else f"{clean}.json"
        target = (fixtures_dir / filename).resolve()
        if target.parent != fixtures_dir:
            raise PathValidationError(f"工位路径越界被拒绝: {fixture_id!r}")
        if not target.is_file():
            raise FileNotFoundError(f"工位配置文件不存在: {DEFAULT_FIXTURES_DIR_REL}/{filename}")
        return target

    def _summarize_fixture_file(self, path: Path) -> Dict[str, Any]:
        rel = str(path.relative_to(self.root))
        fid_fallback = path.stem
        base: Dict[str, Any] = {
            "fixture_id": fid_fallback,
            "path": rel,
            "exists": path.is_file(),
            "valid": False,
            "error": None,
            "recorded_at": None,
            "camera_serial": None,
            "charuco": None,
            "slots": [],
            "latest_homing": {
                "status": "unhomed",
                "converged": False,
                "homed_at": None,
                "mean_corner_error_px": None,
                "max_corner_error_px": None,
                "iterations": 0,
                "board_shift_mm": None,
                "board_rot_deg": None,
            },
        }
        try:
            from arm.assembly_fixture import compute_slot_goal_transform, load_assembly_fixture

            loaded = load_assembly_fixture(path, root=self.root, require_converged=False)
        except Exception as exc:
            base["error"] = str(exc)
            return base

        raw = loaded["data"]
        homing = loaded["latest_homing"]
        converged = homing.get("status") == "converged"
        charuco = loaded["charuco"]
        slots_summary: List[Dict[str, Any]] = []
        raw_slots = raw.get("slots") if isinstance(raw.get("slots"), dict) else {}
        for sid in sorted(loaded["slots"]):
            slot_info = loaded["slots"][sid]
            raw_slot = raw_slots.get(sid) if isinstance(raw_slots.get(sid), dict) else {}
            flange_xyz_mm = None
            tcp_xyz_mm = None
            if converged:
                try:
                    T_slot_new, _ = compute_slot_goal_transform(loaded, sid, require_converged=True)
                    flange_xyz_mm = [round(float(v * 1000.0), 2) for v in T_slot_new[:3, 3]]
                    T_tcp_new = T_slot_new @ loaded["T_flange_grasp"]
                    tcp_xyz_mm = [round(float(v * 1000.0), 2) for v in T_tcp_new[:3, 3]]
                except Exception:
                    pass
            slots_summary.append(
                {
                    "slot_id": sid,
                    "insertion": slot_info["insertion"],
                    "fine_offset_tool_m": slot_info["fine_offset_tool_m"],
                    "taught_at": raw_slot.get("taught_at"),
                    "flange_xyz_mm": flange_xyz_mm,
                    "tcp_xyz_mm": tcp_xyz_mm,
                }
            )

        base.update(
            {
                "fixture_id": loaded["fixture_id"],
                "valid": True,
                "recorded_at": raw.get("recorded_at"),
                "camera_serial": loaded["homing_reference"]["camera_serial"],
                "charuco": {
                    "dictionary": charuco["dictionary"],
                    "squares_x": charuco["squares_x"],
                    "squares_y": charuco["squares_y"],
                    "id_offset": charuco["id_offset"],
                    "marker_ids": charuco["marker_ids"],
                },
                "slots": slots_summary,
                "latest_homing": {
                    "status": homing.get("status", "unhomed"),
                    "converged": converged,
                    "homed_at": homing.get("homed_at"),
                    "mean_corner_error_px": homing.get("mean_corner_error_px"),
                    "max_corner_error_px": homing.get("max_corner_error_px"),
                    "iterations": homing.get("iterations", 0),
                    "board_shift_mm": homing.get("board_shift_mm"),
                    "board_rot_deg": homing.get("board_rot_deg"),
                },
            }
        )
        return base

    def list_assembly_fixtures(self) -> List[Dict[str, Any]]:
        fixtures_dir = self.root / DEFAULT_FIXTURES_DIR_REL
        if not fixtures_dir.is_dir():
            return []
        files = sorted(
            p for p in fixtures_dir.glob("*.json")
            if p.is_file() and "_backup_" not in p.stem
        )
        return [self._summarize_fixture_file(p) for p in files]

    def get_poses_summary(self) -> Dict[str, Any]:
        return {
            "start_pose": self._summarize_pose_file(
                DEFAULT_START_POSE_REL,
                kind="start_pose",
                operator_guide=[
                    "1. 将机械臂切入拖动示教模式，移动到合适的拍照/待命安全位。",
                    "2. 放手并确保机械臂完全静止。",
                    "3. 点击【物理拖动后记录开始位】，被动双采样写入 configs/wire_start_pose.json。",
                    "4. 记录完成后请退出示教模式再执行规划或回位运动。",
                ],
            ),
            "assembly_target": self._summarize_pose_file(
                DEFAULT_ASSEMBLY_TARGET_REL,
                kind="assembly_target",
                operator_guide=[
                    "1. 切入拖动示教模式，将夹爪移动并精确定位到固定装配终点。",
                    "2. 确保机械臂停稳（无抖动），点击【物理拖动后记录装配终点】。",
                    "3. 记录保留末段沿 base_link -Y 30mm 直线进给配置。",
                    "4. 记录完成后必须退出示教模式。",
                ],
            ),
            "assembly_fixtures": self.list_assembly_fixtures(),
        }

    # ── Reports ──────────────────────────────────────────────────────────

    def resolve_report_path(self, report_id: str) -> Path:
        target_dir = _safe_child_dir(self.wire_grasp_dir, report_id, label="report_id")
        rep = target_dir / "report.json"
        if not rep.is_file():
            raise FileNotFoundError(f"报告不存在: {report_id}")
        return rep

    def _summarize_report_dict(self, report_id: str, rep_path: Path, data: Dict[str, Any]) -> Dict[str, Any]:
        spec = data.get("motion_spec") if isinstance(data.get("motion_spec"), dict) else {}
        warnings = list(data.get("warnings") or spec.get("warnings") or [])
        blockers = list(data.get("execution_blockers") or spec.get("execution_blockers") or [])
        candidate_id = data.get("candidate_id") or spec.get("candidate_id")
        raw_motion = data.get("physical_motion_performed")
        motion_performed = None if raw_motion is None and "physical_motion_performed" in data else bool(raw_motion)
        return {
            "id": report_id,
            "name": report_id,
            "path": str(rep_path.relative_to(self.root)),
            "mtime": _iso_mtime(rep_path),
            "kind": data.get("kind", "wire_grasp"),
            "status": data.get("status", "unknown"),
            "execute_requested": bool(data.get("execute_requested", False)),
            "physical_motion_performed": motion_performed,
            "candidate_id": candidate_id,
            "start_pose_id": data.get("start_pose_id"),
            "completed_at": data.get("completed_at"),
            "warnings_count": len(warnings),
            "blockers_count": len(blockers),
        }

    def list_reports(self, limit: int = 50) -> List[Dict[str, Any]]:
        if not self.wire_grasp_dir.is_dir():
            return []
        entries: List[Tuple[float, str, Path]] = []
        for child in self.wire_grasp_dir.iterdir():
            rep = child / "report.json"
            if child.is_dir() and rep.is_file():
                entries.append((rep.stat().st_mtime, child.name, rep))
        entries.sort(key=lambda x: (x[0], x[1]), reverse=True)

        items: List[Dict[str, Any]] = []
        for _, rep_id, rep_path in entries[:limit]:
            data = _read_json_safe(rep_path) or {}
            items.append(self._summarize_report_dict(rep_id, rep_path, data))
        return items

    def load_report_detail(self, report_id: str) -> Dict[str, Any]:
        rep_path = self.resolve_report_path(report_id)
        data = json.loads(rep_path.read_text(encoding="utf-8"))
        spec = data.get("motion_spec") if isinstance(data.get("motion_spec"), dict) else {}
        warnings = list(data.get("warnings") or spec.get("warnings") or [])
        blockers = list(data.get("execution_blockers") or spec.get("execution_blockers") or [])
        stages = [
            s.get("name")
            for s in (spec.get("stages") or [])
            if isinstance(s, dict) and s.get("name")
        ]
        if not stages and isinstance(data.get("motion_results"), list):
            stages = [m.get("name") for m in data["motion_results"] if isinstance(m, dict) and m.get("name")]

        fb = data.get("feedback_checks") if isinstance(data.get("feedback_checks"), dict) else {}
        fb_summary: Dict[str, Any] = {}
        for k, v in fb.items():
            if isinstance(v, dict):
                fb_summary[k] = {
                    sk: sv
                    for sk, sv in v.items()
                    if not isinstance(sv, (list, dict)) or len(str(sv)) < 160
                }
            else:
                fb_summary[k] = v

        raw_motion = data.get("physical_motion_performed")
        motion_performed = None if raw_motion is None and "physical_motion_performed" in data else bool(raw_motion)
        return {
            "id": report_id,
            "name": report_id,
            "path": str(rep_path.relative_to(self.root)),
            "mtime": _iso_mtime(rep_path),
            "kind": data.get("kind", "wire_grasp"),
            "status": data.get("status", "unknown"),
            "execute_requested": bool(data.get("execute_requested", False)),
            "physical_motion_performed": motion_performed,
            "motion_evidence": data.get("motion_evidence"),
            "candidate_id": data.get("candidate_id") or spec.get("candidate_id"),
            "start_pose_id": data.get("start_pose_id"),
            "completed_at": data.get("completed_at"),
            "warnings": warnings,
            "execution_blockers": blockers,
            "stages": stages,
            "motion_results": data.get("motion_results") or [],
            "gripper_results": data.get("gripper_results") or [],
            "feedback_checks_summary": fb_summary,
            "error": data.get("error"),
        }
