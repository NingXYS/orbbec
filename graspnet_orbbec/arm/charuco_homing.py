"""眼在手 ChArUco Visual Homing 纯数学与视觉核心库；不访问机械臂或 ROS。

说明：
- 纯数学函数（SE(3) 对数/指数映射、阻尼步进、位姿传递、收敛与门控判定）仅依赖 NumPy，
  可在系统 /usr/bin/python3（ROS 2 Humble）或 .conda/bin/python 中直接导入。
- 涉及 OpenCV（ChArUco 生成、按 ID 段过滤检测、PnP 位姿估计）的函数采用延迟导入 cv2，
  遵守仓库双 Python 环境隔离规范（视觉层在 .conda/bin/python 中执行）。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def rigid_transform(value: Any, label: str = 'T_base_flange') -> np.ndarray:
    """校验并返回 4x4 右手刚体齐次矩阵（自包含实现，避免传递导入 cv2）。"""
    transform = np.asarray(value, dtype=np.float64)
    if (
        transform.shape != (4, 4)
        or not np.isfinite(transform).all()
        or not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9)
    ):
        raise ValueError(f'{label}必须是有限米制4x4刚体矩阵')
    rotation = transform[:3, :3]
    if (
        not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        or abs(float(np.linalg.det(rotation)) - 1.0) > 1e-6
    ):
        raise ValueError(f'{label}旋转部分不是右手正交矩阵')
    return transform.copy()


# ---------------------------------------------------------------------------
# ChArUco 规格与多工位防串扰 ID 规划
# ---------------------------------------------------------------------------

SUPPORTED_DICTIONARIES: Dict[str, Tuple[str, int]] = {
    'DICT_4X4_50': ('DICT_4X4_50', 50),
    'DICT_4X4_100': ('DICT_4X4_100', 100),
    'DICT_4X4_250': ('DICT_4X4_250', 250),
    'DICT_5X5_50': ('DICT_5X5_50', 50),
    'DICT_5X5_100': ('DICT_5X5_100', 100),
}

DEFAULT_CHARUCO_SPEC: Dict[str, Any] = {
    'dictionary': 'DICT_4X4_50',
    'squares_x': 4,
    'squares_y': 4,
    'square_length_m': 0.016,
    'marker_length_m': 0.012,
    'id_offset': 0,
    'expected_corner_count': 9,
}

FIXTURE_CHARUCO_PRESETS: Dict[str, Dict[str, Any]] = {
    'fixture_left': {
        **DEFAULT_CHARUCO_SPEC,
        'id_offset': 0,
        'description': '白板左侧胶壳工位（首批验证，ID 0-7）',
    },
    'fixture_center': {
        **DEFAULT_CHARUCO_SPEC,
        'id_offset': 10,
        'description': '白板中间胶壳工位（预留，ID 10-17）',
    },
    'fixture_right': {
        **DEFAULT_CHARUCO_SPEC,
        'id_offset': 20,
        'description': '白板右侧胶壳工位（预留，ID 20-27）',
    },
}


class HomingGateError(ValueError):
    """Visual Homing 安全门控触发异常（Fail-Closed）。"""


def validate_charuco_spec(spec: Mapping[str, Any]) -> Dict[str, Any]:
    """严格校验 ChArUco 标定片规格并返回标准化副本。"""
    if not isinstance(spec, Mapping):
        raise ValueError('ChArUco 规格必须是字典对象')
    dictionary = str(spec.get('dictionary', 'DICT_4X4_50'))
    if dictionary not in SUPPORTED_DICTIONARIES:
        raise ValueError(f'不支持的 ArUco 字典：{dictionary}')
    _, dict_capacity = SUPPORTED_DICTIONARIES[dictionary]

    try:
        squares_x = int(spec['squares_x'])
        squares_y = int(spec['squares_y'])
        square_length_m = float(spec['square_length_m'])
        marker_length_m = float(spec['marker_length_m'])
        id_offset = int(spec.get('id_offset', 0))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'ChArUco 规格缺少或包含无效字段：{exc}') from exc

    if squares_x < 3 or squares_y < 3:
        raise ValueError('ChArUco 棋盘格至少为 3x3')
    if not math.isfinite(square_length_m) or not 0.005 <= square_length_m <= 0.15:
        raise ValueError('ChArUco 棋盘单格尺寸必须在 5-150 mm 范围内')
    if not math.isfinite(marker_length_m) or not 0.0 < marker_length_m < square_length_m:
        raise ValueError('ChArUco 码边长必须为正且严格小于单格边长')

    marker_count = (squares_x * squares_y) // 2
    expected_corners = (squares_x - 1) * (squares_y - 1)
    if 'expected_corner_count' in spec and int(spec['expected_corner_count']) != expected_corners:
        raise ValueError(
            f'ChArUco 期望角点数不一致：配置={spec["expected_corner_count"]}, 应为={expected_corners}'
        )
    if id_offset < 0 or id_offset + marker_count > dict_capacity:
        raise ValueError(
            f'ChArUco id_offset={id_offset} 越界（字典容量={dict_capacity}, 需 {marker_count} 个码）'
        )
    return {
        'dictionary': dictionary,
        'squares_x': squares_x,
        'squares_y': squares_y,
        'square_length_m': square_length_m,
        'marker_length_m': marker_length_m,
        'id_offset': id_offset,
        'marker_count': marker_count,
        'marker_ids': list(range(id_offset, id_offset + marker_count)),
        'expected_corner_count': expected_corners,
    }


def charuco_board_corner_points_3d(spec: Mapping[str, Any]) -> np.ndarray:
    """按 OpenCV CharucoBoard 约定返回全部内部棋盘角点 3D 坐标 (N, 3)，单位米，Z=0。"""
    norm = validate_charuco_spec(spec)
    sx, sy = norm['squares_x'], norm['squares_y']
    sq = norm['square_length_m']
    pts = []
    for row in range(1, sy):
        for col in range(1, sx):
            pts.append([col * sq, row * sq, 0.0])
    return np.asarray(pts, dtype=np.float64)


def points_2d_non_collinear(points_xy: np.ndarray, *, min_ratio: float = 0.05) -> bool:
    """检查 2D 点集非共线（居中后奇异值比 s_min / s_max > min_ratio）。"""
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.isfinite(pts).all():
        return False
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    _, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
    if singular_values[0] <= 1e-9:
        return False
    return bool(singular_values[1] / singular_values[0] > min_ratio)


# ---------------------------------------------------------------------------
# SE(3) / SO(3) 李群李代数纯数学工具
# ---------------------------------------------------------------------------

def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=np.float64,
    )


def rotation_angle_rad(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """返回两个 3x3 旋转矩阵之间的测地夹角（弧度，非负）。"""
    rel = np.asarray(R_a, dtype=np.float64).T @ np.asarray(R_b, dtype=np.float64)
    cos_val = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    return math.acos(cos_val)


def so3_exp(omega: Sequence[float]) -> np.ndarray:
    """SO(3) 指数映射 exp([omega]_x)。"""
    w = np.asarray(omega, dtype=np.float64)
    if w.shape != (3,) or not np.isfinite(w).all():
        raise ValueError('so3_exp 需要有限三维角速度向量')
    theta = float(np.linalg.norm(w))
    W = _skew(w)
    if theta < 1e-7:
        a = 1.0 - (theta * theta) / 6.0
        b = 0.5 - (theta * theta) / 24.0
    else:
        a = math.sin(theta) / theta
        b = (1.0 - math.cos(theta)) / (theta * theta)
    return np.eye(3, dtype=np.float64) + a * W + b * (W @ W)


def so3_log(R: np.ndarray) -> np.ndarray:
    """SO(3) 对数映射 log(R) -> omega (3,)，使用 atan2 保证 theta 接近 0 与 pi 全程高精度。"""
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3) or not np.isfinite(R).all():
        raise ValueError('so3_log 需要有限 3x3 旋转矩阵')
    vee = np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float64,
    )
    sin_theta = 0.5 * float(np.linalg.norm(vee))
    cos_theta = 0.5 * (float(np.trace(R)) - 1.0)
    theta = math.atan2(sin_theta, cos_theta)
    if theta < 1e-7:
        return 0.5 * (1.0 + (theta * theta) / 6.0) * vee
    if math.pi - theta < 1e-6:
        # 极度接近 180° 时从 (R + I) / 2 的最大列提取旋转轴，并按 vee 方向确定符号。
        M = 0.5 * (R + np.eye(3, dtype=np.float64))
        col_norms = np.linalg.norm(M, axis=0)
        idx = int(np.argmax(col_norms))
        axis = M[:, idx] / max(float(col_norms[idx]), 1e-12)
        if float(np.dot(axis, vee)) < 0.0:
            axis = -axis
        return axis * theta
    return (theta / (2.0 * sin_theta)) * vee


def se3_log(T: np.ndarray) -> np.ndarray:
    """SE(3) 对数映射，返回 6 维旋量 [v (3), omega (3)]，满足 se3_exp(se3_log(T)) == T。"""
    mat = rigid_transform(T, 'SE(3)矩阵')
    R = mat[:3, :3]
    t = mat[:3, 3]
    omega = so3_log(R)
    theta = float(np.linalg.norm(omega))
    W = _skew(omega)
    if theta < 1e-6:
        d = 1.0 / 12.0 + (theta * theta) / 720.0
    else:
        half_theta = 0.5 * theta
        cot_half = math.cos(half_theta) / math.sin(half_theta)
        d = (1.0 - half_theta * cot_half) / (theta * theta)
    V_inv = np.eye(3, dtype=np.float64) - 0.5 * W + d * (W @ W)
    v = V_inv @ t
    return np.concatenate([v, omega])


def se3_exp(twist: Sequence[float]) -> np.ndarray:
    """SE(3) 指数映射，输入 6 维旋量 [v (3), omega (3)]，返回 4x4 刚体变换矩阵。"""
    xi = np.asarray(twist, dtype=np.float64)
    if xi.shape != (6,) or not np.isfinite(xi).all():
        raise ValueError('se3_exp 需要有限 6 维旋量')
    v = xi[:3]
    omega = xi[3:]
    theta = float(np.linalg.norm(omega))
    W = _skew(omega)
    R = so3_exp(omega)
    if theta < 1e-6:
        b = 0.5 - (theta * theta) / 24.0
        c = 1.0 / 6.0 - (theta * theta) / 120.0
    else:
        b = (1.0 - math.cos(theta)) / (theta * theta)
        c = (theta - math.sin(theta)) / (theta ** 3)
    V = np.eye(3, dtype=np.float64) + b * W + c * (W @ W)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = V @ v
    return T


# ---------------------------------------------------------------------------
# Visual Homing 控制律、位姿传递与 Fail-Closed 门控
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HomingGateConfig:
    """Visual Homing 迭代与 Fail-Closed 安全门控参数。"""

    damping: float = 0.7
    mean_error_threshold_px: float = 1.50
    max_error_threshold_px: float = 2.20
    consecutive_converged_frames: int = 2
    min_common_corners: int = 6
    max_step_translation_m: float = 0.080
    max_step_rotation_deg: float = 15.0
    step_clamp_translation_m: Optional[float] = None
    step_clamp_rotation_deg: Optional[float] = None
    max_iterations: int = 10
    max_non_decreasing_steps: int = 2
    min_error_improvement_px: float = 1e-4
    max_total_shift_m: float = 0.250
    max_total_rotation_deg: float = 45.0

    def __post_init__(self) -> None:
        if not 0.0 < self.damping <= 1.0:
            raise ValueError('阻尼系数 damping 必须在 (0, 1] 内')
        if self.mean_error_threshold_px <= 0 or self.max_error_threshold_px <= 0:
            raise ValueError('像素收敛阈值必须为正')
        if self.consecutive_converged_frames < 1:
            raise ValueError('连续收敛帧数至少为 1')
        if self.min_common_corners < 4:
            raise ValueError('最小公共角点数至少为 4')
        if self.max_step_translation_m <= 0 or self.max_step_rotation_deg <= 0:
            raise ValueError('单步平移/旋转上限必须为正')
        if self.step_clamp_translation_m is not None:
            if not 0.0 < self.step_clamp_translation_m <= self.max_step_translation_m:
                raise ValueError('平滑限幅平移必须在 (0, max_step_translation_m] 内')
        if self.step_clamp_rotation_deg is not None:
            if not 0.0 < self.step_clamp_rotation_deg <= self.max_step_rotation_deg:
                raise ValueError('平滑限幅旋转必须在 (0, max_step_rotation_deg] 内')
        if self.max_iterations < 1:
            raise ValueError('最大迭代步数至少为 1')
        if self.max_non_decreasing_steps < 1:
            raise ValueError('连续误差不下降步数上限至少为 1')


def corner_reprojection_stats(
    current_corners_px: Mapping[Any, Sequence[float]],
    reference_corners_px: Mapping[Any, Sequence[float]],
    *,
    min_common_corners: int = 6,
    board_spec: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """计算当前角点与参考角点 u* 的公共角点像素误差统计。"""
    curr_map = {int(k): np.asarray(v, dtype=np.float64) for k, v in current_corners_px.items()}
    ref_map = {int(k): np.asarray(v, dtype=np.float64) for k, v in reference_corners_px.items()}
    common_ids = sorted(set(curr_map).intersection(ref_map))

    if len(common_ids) < min_common_corners:
        return {
            'ok': False,
            'reason': f'公共角点数不足：{len(common_ids)} < {min_common_corners}',
            'common_corner_ids': common_ids,
            'common_count': len(common_ids),
            'non_collinear': False,
            'mean_error_px': float('inf'),
            'max_error_px': float('inf'),
            'rms_error_px': float('inf'),
            'per_corner_error_px': {},
        }

    curr_pts = np.array([curr_map[cid] for cid in common_ids], dtype=np.float64)
    ref_pts = np.array([ref_map[cid] for cid in common_ids], dtype=np.float64)
    if curr_pts.shape != (len(common_ids), 2) or ref_pts.shape != (len(common_ids), 2):
        raise ValueError('角点像素坐标必须是二维 [u, v]')
    if not (np.isfinite(curr_pts).all() and np.isfinite(ref_pts).all()):
        raise ValueError('角点像素坐标包含非有限值')

    non_collinear = points_2d_non_collinear(ref_pts) and points_2d_non_collinear(curr_pts)
    if non_collinear and board_spec is not None:
        board_pts = charuco_board_corner_points_3d(board_spec)
        if any(cid < 0 or cid >= len(board_pts) for cid in common_ids):
            raise ValueError('角点 ID 超出 ChArUco 棋盘角点范围')
        non_collinear = points_2d_non_collinear(board_pts[common_ids, :2])

    errors = np.linalg.norm(curr_pts - ref_pts, axis=1)
    per_corner = {str(cid): float(err) for cid, err in zip(common_ids, errors)}
    return {
        'ok': bool(non_collinear),
        'reason': None if non_collinear else '公共角点共线或几何退化',
        'common_corner_ids': common_ids,
        'common_count': len(common_ids),
        'non_collinear': bool(non_collinear),
        'mean_error_px': float(np.mean(errors)),
        'max_error_px': float(np.max(errors)),
        'rms_error_px': float(np.sqrt(np.mean(errors ** 2))),
        'per_corner_error_px': per_corner,
    }


def compute_damped_flange_step(
    T_base_flange_curr: np.ndarray,
    T_cam_board_curr: np.ndarray,
    T_cam_board_ref: np.ndarray,
    T_flange_cam: np.ndarray,
    *,
    damping: float = 0.7,
    max_step_translation_m: float = 0.080,
    max_step_rotation_deg: float = 15.0,
    step_clamp_translation_m: Optional[float] = None,
    step_clamp_rotation_deg: Optional[float] = None,
) -> Dict[str, Any]:
    """计算一步 SE(3) 阻尼归零法兰步进，超硬上限 Fail-Closed 抛出 HomingGateError，可选单步平滑限幅。

    控制律：
      delta_T_cam = T_cam_board_curr @ inv(T_cam_board_ref)
      delta_T_flange_full = T_flange_cam @ delta_T_cam @ inv(T_flange_cam)
      delta_T_flange = exp(damping * scale * log(delta_T_flange_full))
      T_base_flange_next = T_base_flange_curr @ delta_T_flange
    """
    if not 0.0 < float(damping) <= 1.0:
        raise ValueError('damping 必须在 (0, 1] 内')
    T_flange = rigid_transform(T_base_flange_curr, 'T_base_flange_curr')
    T_cb_curr = rigid_transform(T_cam_board_curr, 'T_cam_board_curr')
    T_cb_ref = rigid_transform(T_cam_board_ref, 'T_cam_board_ref')
    T_fc = rigid_transform(T_flange_cam, 'T_flange_cam')

    delta_T_cam = T_cb_curr @ np.linalg.inv(T_cb_ref)
    delta_T_flange_full = T_fc @ delta_T_cam @ np.linalg.inv(T_fc)

    full_trans_m = float(np.linalg.norm(delta_T_flange_full[:3, 3]))
    full_rot_deg = math.degrees(rotation_angle_rad(np.eye(3), delta_T_flange_full[:3, :3]))

    twist = se3_log(delta_T_flange_full)
    delta_T_flange = se3_exp(float(damping) * twist)
    raw_step_trans_m = float(np.linalg.norm(delta_T_flange[:3, 3]))
    raw_step_rot_deg = math.degrees(rotation_angle_rad(np.eye(3), delta_T_flange[:3, :3]))

    # 先执行硬门控（防异常 PnP 跳变 / 移台过大），再执行可选平滑步幅限幅。
    if raw_step_trans_m > float(max_step_translation_m):
        raise HomingGateError(
            f'单步归零平移 {raw_step_trans_m * 1000:.2f} mm 超过安全上限 '
            f'{max_step_translation_m * 1000:.1f} mm，已 Fail-Closed 中止'
        )
    if raw_step_rot_deg > float(max_step_rotation_deg):
        raise HomingGateError(
            f'单步归零旋转 {raw_step_rot_deg:.2f}° 超过安全上限 '
            f'{max_step_rotation_deg:.1f}°，已 Fail-Closed 中止'
        )

    step_trans_m = raw_step_trans_m
    step_rot_deg = raw_step_rot_deg
    scale = 1.0
    if step_clamp_translation_m is not None:
        clamp_t = float(step_clamp_translation_m)
        if not math.isfinite(clamp_t) or clamp_t <= 0.0:
            raise ValueError('step_clamp_translation_m 必须为正')
        if step_trans_m > clamp_t:
            scale = min(scale, clamp_t / step_trans_m)
    if step_clamp_rotation_deg is not None:
        clamp_r = float(step_clamp_rotation_deg)
        if not math.isfinite(clamp_r) or clamp_r <= 0.0:
            raise ValueError('step_clamp_rotation_deg 必须为正')
        if step_rot_deg > clamp_r:
            scale = min(scale, clamp_r / step_rot_deg)

    step_clamped = scale < 1.0
    if step_clamped:
        delta_T_flange = se3_exp((float(damping) * scale) * twist)
        step_trans_m = float(np.linalg.norm(delta_T_flange[:3, 3]))
        step_rot_deg = math.degrees(rotation_angle_rad(np.eye(3), delta_T_flange[:3, :3]))
        if step_clamp_translation_m is not None and step_trans_m > float(step_clamp_translation_m):
            refine = (float(step_clamp_translation_m) / step_trans_m) * (1.0 - 1e-6)
            scale *= refine
            delta_T_flange = se3_exp((float(damping) * scale) * twist)
            step_trans_m = float(np.linalg.norm(delta_T_flange[:3, 3]))
            step_rot_deg = math.degrees(rotation_angle_rad(np.eye(3), delta_T_flange[:3, :3]))

    T_next = T_flange @ delta_T_flange
    return {
        'T_base_flange_next': T_next,
        'delta_T_flange': delta_T_flange,
        'delta_T_cam': delta_T_cam,
        'step_translation_m': step_trans_m,
        'step_rotation_deg': step_rot_deg,
        'unclamped_step_translation_m': raw_step_trans_m,
        'unclamped_step_rotation_deg': raw_step_rot_deg,
        'step_clamped': step_clamped,
        'step_clamp_scale': scale,
        'full_translation_m': full_trans_m,
        'full_rotation_deg': full_rot_deg,
    }


def compute_photo_to_slot_delta(
    T_base_flange_photo0: np.ndarray,
    T_base_flange_slot0: np.ndarray,
) -> np.ndarray:
    """计算建档不变刚体偏置 T_delta = inv(T_photo0) @ T_slot0。"""
    T_photo0 = rigid_transform(T_base_flange_photo0, 'T_base_flange_photo0')
    T_slot0 = rigid_transform(T_base_flange_slot0, 'T_base_flange_slot0')
    return np.linalg.inv(T_photo0) @ T_slot0


def compute_photo_shift_metrics(
    T_base_flange_photo0: np.ndarray,
    T_base_flange_photo_new: np.ndarray,
) -> Dict[str, Any]:
    """计算移台前后拍照位法兰的平移与旋转变化量，以及刚体变换 M = T_photo_new @ inv(T_photo0)。"""
    T_p0 = rigid_transform(T_base_flange_photo0, 'T_base_flange_photo0')
    T_pnew = rigid_transform(T_base_flange_photo_new, 'T_base_flange_photo_new')
    M_base = T_pnew @ np.linalg.inv(T_p0)
    shift_m = float(np.linalg.norm(T_pnew[:3, 3] - T_p0[:3, 3]))
    rot_deg = math.degrees(rotation_angle_rad(T_p0[:3, :3], T_pnew[:3, :3]))
    return {
        'board_shift_m': shift_m,
        'board_shift_mm': shift_m * 1000.0,
        'board_rot_deg': rot_deg,
        'M_base': M_base,
    }


def transfer_slot_pose(
    T_base_flange_photo0: np.ndarray,
    T_base_flange_photo_new: np.ndarray,
    T_photo0_flange_slot: np.ndarray,
    *,
    fine_offset_tool_m: Sequence[float] = (0.0, 0.0, 0.0),
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """无手眼误差刚体位姿传递：T_slot_new = T_photo_new @ T_photo0_slot @ T_fine_tool。"""
    T_p0 = rigid_transform(T_base_flange_photo0, 'T_base_flange_photo0')
    T_pnew = rigid_transform(T_base_flange_photo_new, 'T_base_flange_photo_new')
    T_delta = rigid_transform(T_photo0_flange_slot, 'T_photo0_flange_slot')
    fine = np.asarray(fine_offset_tool_m, dtype=np.float64)
    if fine.shape != (3,) or not np.isfinite(fine).all():
        raise ValueError('fine_offset_tool_m 必须是有限三维米制向量')
    T_fine = np.eye(4, dtype=np.float64)
    T_fine[:3, 3] = fine
    T_slot_new = T_pnew @ T_delta @ T_fine
    metrics = compute_photo_shift_metrics(T_p0, T_pnew)
    return T_slot_new, metrics


def generate_search_grid_poses(
    T_base_flange_photo0: np.ndarray,
    *,
    step_m: float = 0.060,
    grid_radius: int = 1,
    T_flange_cam: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """生成超视野时的 3x3 平面微搜寻位姿列表（不含中心点 (0,0)，按由近及远排序）。"""
    if not math.isfinite(step_m) or not 0.01 <= step_m <= 0.12:
        raise ValueError('网格搜寻步长 step_m 必须在 10-120 mm 内')
    if grid_radius < 1 or grid_radius > 2:
        raise ValueError('网格半径仅支持 1 (3x3) 或 2 (5x5)')
    T_p0 = rigid_transform(T_base_flange_photo0, 'T_base_flange_photo0')
    T_fc = rigid_transform(T_flange_cam, 'T_flange_cam') if T_flange_cam is not None else np.eye(4)
    T_cf = np.linalg.inv(T_fc)

    offsets: List[Tuple[int, int]] = []
    for ix in range(-grid_radius, grid_radius + 1):
        for iy in range(-grid_radius, grid_radius + 1):
            if ix == 0 and iy == 0:
                continue
            offsets.append((ix, iy))
    offsets.sort(key=lambda pair: (pair[0] * pair[0] + pair[1] * pair[1], abs(pair[0]), pair[0], pair[1]))

    poses: List[Dict[str, Any]] = []
    for ix, iy in offsets:
        shift_cam = np.eye(4, dtype=np.float64)
        shift_cam[0, 3] = ix * step_m
        shift_cam[1, 3] = iy * step_m
        delta_flange = T_fc @ shift_cam @ T_cf
        T_candidate = T_p0 @ delta_flange
        poses.append({
            'grid_xy': [ix, iy],
            'offset_cam_m': [ix * step_m, iy * step_m, 0.0],
            'T_base_flange': T_candidate,
        })
    return poses


class HomingSession:
    """Visual Homing 有状态闭环控制器，统一管理收敛验收与全部 Fail-Closed 门控。"""

    def __init__(
        self,
        *,
        T_base_flange_photo0: np.ndarray,
        T_cam_board_ref: np.ndarray,
        reference_corners_px: Mapping[Any, Sequence[float]],
        T_flange_cam: np.ndarray,
        board_spec: Optional[Mapping[str, Any]] = None,
        gate: Optional[HomingGateConfig] = None,
    ) -> None:
        self.T_base_flange_photo0 = rigid_transform(T_base_flange_photo0, 'T_base_flange_photo0')
        self.T_cam_board_ref = rigid_transform(T_cam_board_ref, 'T_cam_board_ref')
        self.reference_corners_px = {
            str(int(k)): [float(v[0]), float(v[1])] for k, v in reference_corners_px.items()
        }
        self.T_flange_cam = rigid_transform(T_flange_cam, 'T_flange_cam')
        self.board_spec = validate_charuco_spec(board_spec) if board_spec is not None else None
        self.gate = gate or HomingGateConfig()

        self.iterations: int = 0
        self.consecutive_converged: int = 0
        self.non_decreasing_steps: int = 0
        self.prev_mean_error_px: Optional[float] = None
        self.history: List[Dict[str, Any]] = []
        self.status: str = 'running'
        self.abort_reason: Optional[str] = None

    def _abort(self, reason: str, stats: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.status = 'aborted'
        self.abort_reason = reason
        record = {
            'action': 'abort',
            'status': 'aborted',
            'reason': reason,
            'iterations': self.iterations,
            'stats': stats,
        }
        self.history.append(record)
        return record

    def step(
        self,
        T_base_flange_curr: np.ndarray,
        current_corners_px: Mapping[Any, Sequence[float]],
        T_cam_board_curr: Optional[np.ndarray],
    ) -> Dict[str, Any]:
        """根据当前静止帧的法兰位姿、角点像素与 PnP 位姿给出下一步动作。

        返回 action:
        - 'converged': 连续满足收敛阈值，可安全更新 latest_homing
        - 'hold_verify': 本帧满足阈值但需再静止采一帧复验（连续 2 帧）
        - 'move': 需执行下一步阻尼法兰位姿 T_base_flange_next
        - 'abort': 触发 Fail-Closed 门控，严禁覆盖旧 latest_homing
        """
        if self.status != 'running':
            return self._abort(f'归零会话已结束（status={self.status}）')

        T_curr = rigid_transform(T_base_flange_curr, 'T_base_flange_curr')
        stats = corner_reprojection_stats(
            current_corners_px,
            self.reference_corners_px,
            min_common_corners=self.gate.min_common_corners,
            board_spec=self.board_spec,
        )
        if not stats['ok']:
            return self._abort(stats['reason'] or '公共角点检测无效', stats)

        mean_err = stats['mean_error_px']
        max_err = stats['max_error_px']
        within_tol = (
            mean_err < self.gate.mean_error_threshold_px
            and max_err < self.gate.max_error_threshold_px
        )

        if within_tol:
            self.consecutive_converged += 1
            if self.consecutive_converged >= self.gate.consecutive_converged_frames:
                shift = compute_photo_shift_metrics(self.T_base_flange_photo0, T_curr)
                if shift['board_shift_m'] > self.gate.max_total_shift_m:
                    return self._abort(
                        f'总移台平移 {shift["board_shift_mm"]:.1f} mm 超过上限 '
                        f'{self.gate.max_total_shift_m * 1000:.1f} mm',
                        stats,
                    )
                if shift['board_rot_deg'] > self.gate.max_total_rotation_deg:
                    return self._abort(
                        f'总移台旋转 {shift["board_rot_deg"]:.2f}° 超过上限 '
                        f'{self.gate.max_total_rotation_deg:.1f}°',
                        stats,
                    )
                self.status = 'converged'
                result = {
                    'action': 'converged',
                    'status': 'converged',
                    'iterations': self.iterations,
                    'T_base_flange_photo_new': T_curr,
                    'mean_corner_error_px': mean_err,
                    'max_corner_error_px': max_err,
                    'board_shift_mm': shift['board_shift_mm'],
                    'board_rot_deg': shift['board_rot_deg'],
                    'stats': stats,
                }
                self.history.append(result)
                return result
            result = {
                'action': 'hold_verify',
                'status': 'running',
                'iterations': self.iterations,
                'consecutive_converged': self.consecutive_converged,
                'mean_corner_error_px': mean_err,
                'max_corner_error_px': max_err,
                'stats': stats,
            }
            self.history.append(result)
            return result

        # 本帧未收敛，重置连续收敛计数。
        self.consecutive_converged = 0

        if self.prev_mean_error_px is not None:
            if mean_err >= self.prev_mean_error_px - self.gate.min_error_improvement_px:
                self.non_decreasing_steps += 1
            else:
                self.non_decreasing_steps = 0
            if self.non_decreasing_steps >= self.gate.max_non_decreasing_steps:
                return self._abort(
                    f'连续 {self.non_decreasing_steps} 步像素均值误差未下降'
                    f'（当前 {mean_err:.3f} px, 前步 {self.prev_mean_error_px:.3f} px）',
                    stats,
                )
        self.prev_mean_error_px = mean_err

        if self.iterations >= self.gate.max_iterations:
            return self._abort(
                f'达到最大迭代步数 {self.gate.max_iterations} 仍未收敛'
                f'（mean={mean_err:.3f} px, max={max_err:.3f} px）',
                stats,
            )

        if T_cam_board_curr is None:
            return self._abort('当前帧缺少有效的 ChArUco PnP 位姿 T_cam_board_curr', stats)

        try:
            step_info = compute_damped_flange_step(
                T_curr,
                T_cam_board_curr,
                self.T_cam_board_ref,
                self.T_flange_cam,
                damping=self.gate.damping,
                max_step_translation_m=self.gate.max_step_translation_m,
                max_step_rotation_deg=self.gate.max_step_rotation_deg,
                step_clamp_translation_m=self.gate.step_clamp_translation_m,
                step_clamp_rotation_deg=self.gate.step_clamp_rotation_deg,
            )
        except HomingGateError as exc:
            return self._abort(str(exc), stats)

        next_shift = compute_photo_shift_metrics(
            self.T_base_flange_photo0, step_info['T_base_flange_next']
        )
        if next_shift['board_shift_m'] > self.gate.max_total_shift_m:
            return self._abort(
                f'下一步累计平移 {next_shift["board_shift_mm"]:.1f} mm 超过上限 '
                f'{self.gate.max_total_shift_m * 1000:.1f} mm',
                stats,
            )
        if next_shift['board_rot_deg'] > self.gate.max_total_rotation_deg:
            return self._abort(
                f'下一步累计旋转 {next_shift["board_rot_deg"]:.2f}° 超过上限 '
                f'{self.gate.max_total_rotation_deg:.1f}°',
                stats,
            )

        self.iterations += 1
        result = {
            'action': 'move',
            'status': 'running',
            'iterations': self.iterations,
            'mean_corner_error_px': mean_err,
            'max_corner_error_px': max_err,
            'stats': stats,
            **step_info,
        }
        self.history.append(result)
        return result


# ---------------------------------------------------------------------------
# OpenCV 视觉层（延迟导入 cv2，在 .conda/bin/python 中执行）
# ---------------------------------------------------------------------------

def _import_cv2():
    import cv2  # noqa: PLC0415

    if not hasattr(cv2, 'aruco') or not hasattr(cv2.aruco, 'CharucoDetector'):
        raise RuntimeError('当前 OpenCV 环境缺少 cv2.aruco.CharucoDetector（需 .conda OpenCV >= 4.7）')
    return cv2


def build_charuco_board(spec: Mapping[str, Any]):
    """构造带严格 ID 段的 OpenCV CharucoBoard 与 Dictionary。"""
    cv2 = _import_cv2()
    norm = validate_charuco_spec(spec)
    dict_const = getattr(cv2.aruco, norm['dictionary'])
    dictionary = cv2.aruco.getPredefinedDictionary(dict_const)
    ids = np.asarray(norm['marker_ids'], dtype=np.int32)
    board = cv2.aruco.CharucoBoard(
        (norm['squares_x'], norm['squares_y']),
        float(norm['square_length_m']),
        float(norm['marker_length_m']),
        dictionary,
        ids,
    )
    return board, dictionary, norm


def detect_charuco_corners(
    image: np.ndarray,
    spec: Mapping[str, Any],
    *,
    camera_matrix: Optional[np.ndarray] = None,
    dist_coeffs: Optional[np.ndarray] = None,
    min_corners: int = 6,
) -> Dict[str, Any]:
    """检测图像中属于指定工位 ID 段的 ChArUco 棋盘角点，严格隔离其他工位码。"""
    cv2 = _import_cv2()
    arr = np.asarray(image)
    if arr.ndim == 3:
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    elif arr.ndim == 2:
        gray = arr
    else:
        raise ValueError('输入图像必须是 2D 灰度图或 3 通道 BGR 图像')
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    board, dictionary, norm = build_charuco_board(spec)
    valid_id_set = set(norm['marker_ids'])

    det_params = cv2.aruco.DetectorParameters()
    det_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    aruco_detector = cv2.aruco.ArucoDetector(dictionary, det_params)
    raw_mc, raw_mi, _ = aruco_detector.detectMarkers(gray)

    if raw_mi is None or len(raw_mi) == 0:
        return {
            'ok': False,
            'reason': '未检测到任何 ArUco 码',
            'corners_px': {},
            'corner_ids': [],
            'marker_ids': [],
            'rejected_foreign_marker_ids': [],
            'corner_count': 0,
            'non_collinear': False,
        }

    raw_ids = [int(x) for x in raw_mi.ravel().tolist()]
    foreign_ids = sorted({mid for mid in raw_ids if mid not in valid_id_set})
    keep_indices = [idx for idx, mid in enumerate(raw_ids) if mid in valid_id_set]

    if not keep_indices:
        return {
            'ok': False,
            'reason': (
                f'未检测到目标 ID 段 {norm["marker_ids"][0]}-{norm["marker_ids"][-1]} 的码'
                f'（已隔离外部码：{foreign_ids}）'
            ),
            'corners_px': {},
            'corner_ids': [],
            'marker_ids': [],
            'rejected_foreign_marker_ids': foreign_ids,
            'corner_count': 0,
            'non_collinear': False,
        }

    kept_ids = [raw_ids[idx] for idx in keep_indices]
    if len(set(kept_ids)) != len(kept_ids):
        return {
            'ok': False,
            'reason': f'同帧出现重复目标 ArUco ID：{sorted(kept_ids)}，已 Fail-Closed 拒绝',
            'corners_px': {},
            'corner_ids': [],
            'marker_ids': sorted(set(kept_ids)),
            'rejected_foreign_marker_ids': foreign_ids,
            'corner_count': 0,
            'non_collinear': False,
        }

    filtered_mc = tuple(raw_mc[idx] for idx in keep_indices)
    filtered_mi = raw_mi[keep_indices]

    charuco_params = cv2.aruco.CharucoParameters()
    charuco_params.tryRefineMarkers = False
    if camera_matrix is not None:
        charuco_params.cameraMatrix = np.asarray(camera_matrix, dtype=np.float64)
    if dist_coeffs is not None:
        charuco_params.distCoeffs = np.asarray(dist_coeffs, dtype=np.float64)

    charuco_detector = cv2.aruco.CharucoDetector(board, charuco_params, det_params)
    cc, ci, _, _ = charuco_detector.detectBoard(
        gray, markerCorners=filtered_mc, markerIds=filtered_mi
    )

    if ci is None or cc is None or len(ci) == 0:
        return {
            'ok': False,
            'reason': '已检测到目标 ArUco 码，但未能插值出有效棋盘角点',
            'corners_px': {},
            'corner_ids': [],
            'marker_ids': sorted(kept_ids),
            'rejected_foreign_marker_ids': foreign_ids,
            'corner_count': 0,
            'non_collinear': False,
        }

    corners_px: Dict[str, List[float]] = {}
    pts_list = []
    id_list = []
    for corner, cid_arr in zip(cc, ci):
        cid = int(cid_arr[0])
        u, v = float(corner[0, 0]), float(corner[0, 1])
        if 0 <= cid < norm['expected_corner_count'] and math.isfinite(u) and math.isfinite(v):
            corners_px[str(cid)] = [u, v]
            pts_list.append([u, v])
            id_list.append(cid)

    pts_arr = np.asarray(pts_list, dtype=np.float64) if pts_list else np.zeros((0, 2))
    board_pts = charuco_board_corner_points_3d(norm)
    non_collinear = (
        len(id_list) >= 3
        and points_2d_non_collinear(pts_arr)
        and points_2d_non_collinear(board_pts[id_list, :2])
    )
    ok = len(id_list) >= min_corners and non_collinear
    reason = None
    if len(id_list) < min_corners:
        reason = f'检出棋盘角点不足：{len(id_list)} < {min_corners}'
    elif not non_collinear:
        reason = '检出棋盘角点共线或几何退化'

    return {
        'ok': ok,
        'reason': reason,
        'corners_px': dict(sorted(corners_px.items(), key=lambda kv: int(kv[0]))),
        'corner_ids': sorted(id_list),
        'marker_ids': sorted(kept_ids),
        'rejected_foreign_marker_ids': foreign_ids,
        'corner_count': len(id_list),
        'non_collinear': bool(non_collinear),
    }


def aggregate_reference_corners(
    detections: Sequence[Mapping[str, Any]],
    *,
    board_spec: Optional[Mapping[str, Any]] = None,
    min_frames: int = 5,
    min_corners: int = 6,
    max_jitter_px: Optional[float] = 1.5,
) -> Dict[str, Any]:
    """对多帧静止检测结果按中位数聚合参考角点 u*，并校验角点抖动上限。"""
    if len(detections) < min_frames:
        raise ValueError(f'有效检测帧数不足：{len(detections)} < {min_frames}')
    per_id: Dict[int, List[List[float]]] = {}
    for det in detections:
        for k, uv in (det.get('corners_px') or {}).items():
            cid = int(k)
            per_id.setdefault(cid, []).append([float(uv[0]), float(uv[1])])

    min_obs = max(min_frames, math.ceil(len(detections) * 0.7))
    ref_corners: Dict[str, List[float]] = {}
    jitter_max = 0.0
    ids_kept: List[int] = []
    for cid in sorted(per_id):
        samples = np.asarray(per_id[cid], dtype=np.float64)
        if len(samples) < min_obs:
            continue
        med = np.median(samples, axis=0)
        deviations = np.linalg.norm(samples - med, axis=1)
        jitter_max = max(jitter_max, float(np.max(deviations)))
        ref_corners[str(cid)] = [float(med[0]), float(med[1])]
        ids_kept.append(cid)

    if len(ids_kept) < min_corners:
        raise ValueError(f'多帧稳定共视角点不足：{len(ids_kept)} < {min_corners}')
    pts = np.asarray([ref_corners[str(cid)] for cid in ids_kept], dtype=np.float64)
    if not points_2d_non_collinear(pts):
        raise ValueError('多帧聚合参考角点共线')
    if board_spec is not None:
        board_pts = charuco_board_corner_points_3d(board_spec)
        if not points_2d_non_collinear(board_pts[ids_kept, :2]):
            raise ValueError('多帧聚合参考角点在标定板平面共线')
    if max_jitter_px is not None and jitter_max > max_jitter_px:
        raise ValueError(f'多帧静止角点最大抖动 {jitter_max:.3f} px 超过阈值 {max_jitter_px:.2f} px')
    return {
        'reference_corners_px': ref_corners,
        'corner_count': len(ids_kept),
        'frame_count': len(detections),
        'max_jitter_px': jitter_max,
    }


def estimate_board_pose(
    corners_px: Mapping[Any, Sequence[float]],
    spec: Mapping[str, Any],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    *,
    min_corners: int = 6,
    max_reproj_rms_px: float = 2.0,
) -> Dict[str, Any]:
    """根据检测到的 ChArUco 内部棋盘角点用平面 IPPE + LM 精修估计 T_cam_board。"""
    cv2 = _import_cv2()
    norm = validate_charuco_spec(spec)
    K = np.asarray(camera_matrix, dtype=np.float64)
    D = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError('camera_matrix 必须是有限 3x3 内参矩阵')
    if not np.isfinite(D).all():
        raise ValueError('dist_coeffs 必须是有限畸变向量')

    board_pts = charuco_board_corner_points_3d(norm)
    cids = sorted(int(k) for k in corners_px)
    if len(cids) < min_corners:
        raise ValueError(f'PnP 角点数不足：{len(cids)} < {min_corners}')
    if any(cid < 0 or cid >= len(board_pts) for cid in cids):
        raise ValueError('PnP 角点 ID 越界')

    obj_pts = board_pts[cids].reshape(-1, 1, 3)
    img_pts = np.asarray([corners_px[str(cid)] if str(cid) in corners_px else corners_px[cid]
                          for cid in cids], dtype=np.float64).reshape(-1, 1, 2)
    if not points_2d_non_collinear(obj_pts[:, 0, :2]) or not points_2d_non_collinear(img_pts[:, 0, :]):
        raise ValueError('PnP 角点共线，无法稳定求解 6DoF 位姿')

    ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, D, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError('solvePnP 求解失败')
    ok_ref, rvec, tvec = cv2.solvePnP(
        obj_pts, img_pts, K, D, rvec=rvec, tvec=tvec,
        useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok_ref:
        raise ValueError('solvePnP 迭代精修失败')

    if float(tvec[2, 0]) <= 0.0:
        raise ValueError(f'PnP 解算标定板在相机后方（z={float(tvec[2, 0]):.4f} m）')

    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, D)
    errs = np.linalg.norm(proj.reshape(-1, 2) - img_pts.reshape(-1, 2), axis=1)
    reproj_rms = float(np.sqrt(np.mean(errs ** 2)))
    reproj_max = float(np.max(errs))
    if reproj_rms > max_reproj_rms_px:
        raise ValueError(
            f'PnP 重投影 RMS {reproj_rms:.3f} px 超过阈值 {max_reproj_rms_px:.2f} px'
        )

    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = tvec.reshape(3)
    return {
        'T_cam_board': rigid_transform(T, 'T_cam_board'),
        'rvec': rvec.reshape(3),
        'tvec': tvec.reshape(3),
        'reproj_rms_px': reproj_rms,
        'reproj_max_px': reproj_max,
        'corner_count': len(cids),
    }


def project_board_corners(
    T_cam_board: np.ndarray,
    spec: Mapping[str, Any],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    *,
    corner_ids: Optional[Iterable[int]] = None,
) -> Dict[str, List[float]]:
    """将 ChArUco 内部棋盘角点从标定板系投影到像素平面（可用于仿真与重投影诊断）。"""
    cv2 = _import_cv2()
    norm = validate_charuco_spec(spec)
    T = rigid_transform(T_cam_board, 'T_cam_board')
    K = np.asarray(camera_matrix, dtype=np.float64)
    D = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
    board_pts = charuco_board_corner_points_3d(norm)
    cids = list(range(len(board_pts))) if corner_ids is None else [int(i) for i in corner_ids]
    obj_pts = board_pts[cids].reshape(-1, 1, 3)
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    tvec = T[:3, 3].reshape(3, 1)
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, D)
    return {
        str(cid): [float(pt[0]), float(pt[1])]
        for cid, pt in zip(cids, proj.reshape(-1, 2))
    }


# ---------------------------------------------------------------------------
# 300 DPI 1:1 实寸打印图生成（含 5 mm 静默白边 + 50 mm 实寸校验尺）
# ---------------------------------------------------------------------------

def mm_to_px(mm: float, dpi: int = 300) -> int:
    return int(round(float(mm) * float(dpi) / 25.4))


def render_charuco_print_sheet(
    spec: Mapping[str, Any],
    *,
    fixture_id: str = 'fixture_left',
    dpi: int = 300,
    quiet_margin_mm: float = 5.0,
    ruler_mm: float = 50.0,
    a4_page: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """生成可直接 1:1 300 DPI 激光打印的灰度图（含 5 mm 白边、裁切标记与 50 mm 校验尺）。"""
    cv2 = _import_cv2()
    if dpi not in (300, 600):
        raise ValueError('打印分辨率 dpi 仅支持 300 或 600')
    board, _, norm = build_charuco_board(spec)
    active_w_mm = norm['squares_x'] * norm['square_length_m'] * 1000.0
    active_h_mm = norm['squares_y'] * norm['square_length_m'] * 1000.0
    total_w_mm = active_w_mm + 2.0 * quiet_margin_mm
    total_h_mm = active_h_mm + 2.0 * quiet_margin_mm

    active_w_px = mm_to_px(active_w_mm, dpi)
    active_h_px = mm_to_px(active_h_mm, dpi)
    quiet_px = mm_to_px(quiet_margin_mm, dpi)
    cut_w_px = active_w_px + 2 * quiet_px
    cut_h_px = active_h_px + 2 * quiet_px
    ruler_px = mm_to_px(ruler_mm, dpi)

    board_img = board.generateImage((active_w_px, active_h_px), marginSize=0, borderBits=1)

    if a4_page:
        canvas_w = mm_to_px(210.0, dpi)
        canvas_h = mm_to_px(297.0, dpi)
        x0 = (canvas_w - cut_w_px) // 2
        y0 = mm_to_px(38.0, dpi)
    else:
        pad_x = mm_to_px(18.0, dpi)
        pad_top = mm_to_px(26.0, dpi)
        pad_bottom = mm_to_px(38.0, dpi)
        canvas_w = max(cut_w_px + 2 * pad_x, ruler_px + 2 * pad_x, mm_to_px(120.0, dpi))
        canvas_h = cut_h_px + pad_top + pad_bottom
        x0 = (canvas_w - cut_w_px) // 2
        y0 = pad_top

    canvas = np.full((canvas_h, canvas_w), 255, dtype=np.uint8)

    # 粘贴有效 ChArUco 区域（四周留足 quiet_margin_mm 纯白静默区）
    bx = x0 + quiet_px
    by = y0 + quiet_px
    canvas[by:by + active_h_px, bx:bx + active_w_px] = board_img

    # 在 74x74 mm 裁切框外围绘制浅灰 L 形裁切角标（绝不侵入 5 mm 静默白边内部）
    tick = mm_to_px(3.5, dpi)
    gap = mm_to_px(1.0, dpi)
    gray_mark = 140
    lw = max(1, dpi // 150)
    corners_box = [
        (x0, y0, -1, -1),
        (x0 + cut_w_px, y0, 1, -1),
        (x0, y0 + cut_h_px, -1, 1),
        (x0 + cut_w_px, y0 + cut_h_px, 1, 1),
    ]
    for cx, cy, sx_dir, sy_dir in corners_box:
        cv2.line(canvas, (cx + sx_dir * gap, cy), (cx + sx_dir * (gap + tick), cy), gray_mark, lw)
        cv2.line(canvas, (cx, cy + sy_dir * gap), (cx, cy + sy_dir * (gap + tick)), gray_mark, lw)

    # 绘制顶部标题与规格说明（全 ASCII 保证 OpenCV 字体清晰无乱码）
    scale = dpi / 300.0
    font = cv2.FONT_HERSHEY_SIMPLEX
    id_lo, id_hi = norm['marker_ids'][0], norm['marker_ids'][-1]
    title = f'{fixture_id} | {norm["dictionary"]} | IDs {id_lo}-{id_hi}'
    subtitle = (
        f'{norm["squares_x"]}x{norm["squares_y"]} ChArUco | '
        f'sq={norm["square_length_m"]*1000:.0f}mm mk={norm["marker_length_m"]*1000:.0f}mm | '
        f'active={active_w_mm:.0f}x{active_h_mm:.0f}mm cut={total_w_mm:.0f}x{total_h_mm:.0f}mm | {dpi} DPI'
    )
    cv2.putText(
        canvas, title, (mm_to_px(10.0, dpi), y0 - mm_to_px(14.5, dpi)),
        font, 0.70 * scale, 0, max(2, int(round(2 * scale))), cv2.LINE_AA,
    )
    cv2.putText(
        canvas, subtitle, (mm_to_px(10.0, dpi), y0 - mm_to_px(8.0, dpi)),
        font, 0.45 * scale, 40, max(1, int(round(1.2 * scale))), cv2.LINE_AA,
    )

    # 绘制 50 mm 实寸校验尺（含 5 mm 次刻度与 10 mm 主刻度）
    rx0 = (canvas_w - ruler_px) // 2
    ry0 = y0 + cut_h_px + mm_to_px(14.0, dpi)
    cv2.line(canvas, (rx0, ry0), (rx0 + ruler_px, ry0), 0, max(2, int(round(2 * scale))))
    step_count = int(round(ruler_mm / 5.0))
    for k in range(step_count + 1):
        mm_val = k * 5.0
        tx = rx0 + mm_to_px(mm_val, dpi)
        is_major = (k % 2 == 0)
        tick_h = mm_to_px(4.5 if is_major else 2.5, dpi)
        cv2.line(canvas, (tx, ry0 - tick_h), (tx, ry0), 0, max(1, int(round((2 if is_major else 1) * scale))))
        if is_major:
            label = f'{int(mm_val)}'
            cv2.putText(
                canvas, label, (tx - mm_to_px(2.0, dpi), ry0 + mm_to_px(4.8, dpi)),
                font, 0.42 * scale, 0, max(1, int(round(1.2 * scale))), cv2.LINE_AA,
            )
    cv2.putText(
        canvas,
        f'{ruler_mm:.0f} mm Verification Ruler (Print 100% Actual Size, No Scaling, Caliper <= 0.2 mm)',
        (mm_to_px(10.0, dpi), ry0 + mm_to_px(12.0, dpi)),
        font, 0.42 * scale, 30, max(1, int(round(1.2 * scale))), cv2.LINE_AA,
    )

    metadata = {
        'fixture_id': fixture_id,
        'dpi': dpi,
        'charuco': norm,
        'active_size_mm': [active_w_mm, active_h_mm],
        'active_size_px': [active_w_px, active_h_px],
        'actual_printed_active_mm': [
            active_w_px * 25.4 / dpi,
            active_h_px * 25.4 / dpi,
        ],
        'cut_size_mm': [total_w_mm, total_h_mm],
        'cut_size_px': [cut_w_px, cut_h_px],
        'quiet_margin_mm': quiet_margin_mm,
        'ruler_mm': ruler_mm,
        'ruler_px': ruler_px,
        'actual_printed_ruler_mm': ruler_px * 25.4 / dpi,
        'canvas_size_px': [canvas_w, canvas_h],
        'board_bbox_px': [bx, by, bx + active_w_px, by + active_h_px],
        'a4_page': a4_page,
    }
    return canvas, metadata


def save_print_sheet(
    image_gray: np.ndarray,
    output_path: Path,
    *,
    dpi: int = 300,
) -> Path:
    """将 300 DPI 打印图保存为带精确物理 DPI 元数据的 PNG 或 PDF。"""
    from PIL import Image  # noqa: PLC0415

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pil_img = Image.fromarray(np.asarray(image_gray, dtype=np.uint8), mode='L')
    suffix = target.suffix.lower()
    if suffix == '.pdf':
        pil_img.save(str(target), format='PDF', resolution=float(dpi))
    elif suffix == '.png':
        pil_img.save(str(target), format='PNG', dpi=(float(dpi), float(dpi)))
    else:
        raise ValueError(f'不支持的输出格式：{suffix}（仅支持 .png / .pdf）')
    return target


__all__ = [
    'DEFAULT_CHARUCO_SPEC',
    'FIXTURE_CHARUCO_PRESETS',
    'HomingGateConfig',
    'HomingGateError',
    'HomingSession',
    'SUPPORTED_DICTIONARIES',
    'aggregate_reference_corners',
    'build_charuco_board',
    'charuco_board_corner_points_3d',
    'compute_damped_flange_step',
    'compute_photo_shift_metrics',
    'compute_photo_to_slot_delta',
    'corner_reprojection_stats',
    'detect_charuco_corners',
    'estimate_board_pose',
    'generate_search_grid_poses',
    'mm_to_px',
    'points_2d_non_collinear',
    'project_board_corners',
    'render_charuco_print_sheet',
    'rotation_angle_rad',
    'save_print_sheet',
    'se3_exp',
    'se3_log',
    'so3_exp',
    'so3_log',
    'transfer_slot_pose',
    'validate_charuco_spec',
]
