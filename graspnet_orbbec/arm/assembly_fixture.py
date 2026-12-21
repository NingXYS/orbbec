"""Schema v2 装配工位配置校验、无手眼误差位姿传递与工具系（link6）-Y/-Z 轨迹检验。

说明：
- 本模块不导入 cv2，不访问机械臂或 ROS，可在 .conda/bin/python 与系统 /usr/bin/python3
  （ROS 2 Humble / MoveIt）中无缝复用。
- 与现有 arm/assembly_target.py（Schema v1 固定装配目标）完全解耦并保持 100% 向后兼容。
"""

from __future__ import annotations

import copy
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

import numpy as np

from arm.charuco_homing import (
    charuco_board_corner_points_3d,
    compute_photo_shift_metrics,
    points_2d_non_collinear,
    rigid_transform,
    rotation_angle_rad,
    se3_exp,
    se3_log,
    so3_exp,
    so3_log,
    transfer_slot_pose,
    validate_charuco_spec,
)


JOINT_NAMES = [f'joint{i}' for i in range(1, 7)]
FIXTURE_SCHEMA_VERSION = 2
DEFAULT_FIXTURES_DIR_REL = 'configs/assembly_fixtures'
DEFAULT_MAX_ANCHOR_IK_JUMP_DEG = 60.0
DEFAULT_CONVERGED_MEAN_PX = 1.50
DEFAULT_CONVERGED_MAX_PX = 2.20
HARD_MAX_CONVERGED_MEAN_PX = 2.50
HARD_MAX_CONVERGED_MAX_PX = 3.50

AXIS_TO_INDEX: Dict[str, int] = {'x': 0, 'y': 1, 'z': 2}


def _matrix_to_quaternion_xyzw(rotation: np.ndarray) -> np.ndarray:
    """与 moveit_wire_adapter.matrix_to_quaternion 完全等价（自包含，无 cv2 传递依赖）。"""
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError('旋转矩阵必须是有限3x3')
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        q = np.array([
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
            0.25 * scale,
        ])
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        q = np.array([
            0.25 * scale,
            (matrix[0, 1] + matrix[1, 0]) / scale,
            (matrix[0, 2] + matrix[2, 0]) / scale,
            (matrix[2, 1] - matrix[1, 2]) / scale,
        ])
    elif matrix[1, 1] > matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        q = np.array([
            (matrix[0, 1] + matrix[1, 0]) / scale,
            0.25 * scale,
            (matrix[1, 2] + matrix[2, 1]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
        ])
    else:
        scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        q = np.array([
            (matrix[0, 2] + matrix[2, 0]) / scale,
            (matrix[1, 2] + matrix[2, 1]) / scale,
            0.25 * scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
        ])
    q /= float(np.linalg.norm(q))
    if q[3] < 0.0:
        q = -q
    return q


def transform_to_pose(value: Any, label: str = '位姿') -> Dict[str, Dict[str, float]]:
    transform = rigid_transform(value, label)
    pos = transform[:3, 3]
    q = _matrix_to_quaternion_xyzw(transform[:3, :3])
    return {
        'position': {'x': float(pos[0]), 'y': float(pos[1]), 'z': float(pos[2])},
        'orientation': {'x': float(q[0]), 'y': float(q[1]), 'z': float(q[2]), 'w': float(q[3])},
    }


def validate_urdf_joint_limits(
    urdf: str,
    joint_names: Sequence[str],
    joint_positions_rad: Sequence[float],
    *,
    label: str = '目标',
) -> None:
    """检查六轴弧度全部落在 URDF 运行模型限位内（自包含实现，无 cv2 传递依赖）。"""
    model = ET.fromstring(urdf)
    limits = {joint.attrib['name']: joint.find('limit') for joint in model.findall('joint')}
    for name, value in zip(joint_names, joint_positions_rad):
        limit = limits.get(name)
        if limit is None or not float(limit.attrib['lower']) <= float(value) <= float(limit.attrib['upper']):
            raise ValueError(f'{label} {name} 超出运行模型限位或缺少限位')


def axis_unit_vector(axis: str, direction: int) -> np.ndarray:
    """返回局部坐标轴单位方向向量（axis in {'x','y','z'}, direction in {-1, 1}）。"""
    if axis not in AXIS_TO_INDEX:
        raise ValueError(f'坐标轴必须是 x/y/z，收到：{axis!r}')
    if direction not in (-1, 1):
        raise ValueError(f'坐标轴方向必须是 -1 或 1，收到：{direction!r}')
    vec = np.zeros(3, dtype=np.float64)
    vec[AXIS_TO_INDEX[axis]] = float(direction)
    return vec


def tool_axis_rotation_matrix(axis: str, direction: int, angle_rad: float) -> np.ndarray:
    """返回绕工具系指定轴 direction * e_axis 右手旋转 angle_rad 的 3x3 旋转矩阵。"""
    if not math.isfinite(float(angle_rad)):
        raise ValueError('旋转角度必须是有限数值')
    unit = axis_unit_vector(axis, direction)
    return so3_exp(unit * float(angle_rad))


def compute_tool_axis_entry_pose(
    T_goal: np.ndarray,
    axis: str,
    direction: int,
    distance_m: float,
) -> np.ndarray:
    """沿工具系 (axis, direction) 反向回退 distance_m，计算直线插入入口位姿。

    例：沿工具系 -Y 插入 30 mm -> 入口位姿为 T_goal @ Trans(0, +0.030, 0)。
    """
    goal = rigid_transform(T_goal, '装配终点法兰')
    dist = float(distance_m)
    if not math.isfinite(dist) or not 0.005 <= dist <= 0.15:
        raise ValueError('工具系直线插入距离必须在 5-150 mm 范围内')
    step = -axis_unit_vector(axis, direction) * dist
    T_local = np.eye(4, dtype=np.float64)
    T_local[:3, 3] = step
    return goal @ T_local


def compute_tool_axis_retract_pose(
    T_start: np.ndarray,
    axis: str,
    direction: int,
    distance_m: float,
) -> np.ndarray:
    """从当前位姿沿工具系 (axis, direction) 退刀 distance_m，计算退刀终点位姿。

    例：沿工具系 -Z 退刀 40 mm -> 退刀终点为 T_start @ Trans(0, 0, -0.040)。
    """
    start = rigid_transform(T_start, '退刀起点法兰')
    dist = float(distance_m)
    if not math.isfinite(dist) or not 0.005 <= dist <= 0.15:
        raise ValueError('工具系直线退刀距离必须在 5-150 mm 范围内')
    step = axis_unit_vector(axis, direction) * dist
    T_local = np.eye(4, dtype=np.float64)
    T_local[:3, 3] = step
    return start @ T_local


def apply_tool_axis_rotation(
    T_entry: np.ndarray,
    axis: str,
    direction: int,
    angle_rad: float,
    *,
    pivot: str = 'grasp_tcp',
    tool_transform: Optional[np.ndarray] = None,
) -> np.ndarray:
    """在入口位姿上绕工具系指定轴旋转 angle_rad，支持法兰或夹持中心（grasp_tcp）支点。"""
    entry = rigid_transform(T_entry, '入口法兰')
    R_local = tool_axis_rotation_matrix(axis, direction, angle_rad)
    if pivot == 'flange':
        delta = np.eye(4, dtype=np.float64)
        delta[:3, :3] = R_local
        return entry @ delta
    if pivot == 'grasp_tcp':
        if tool_transform is None:
            raise ValueError('grasp_tcp 支点需要有效的工具偏置 T_flange_grasp')
        tool = rigid_transform(tool_transform, '工具偏置')
        p_tcp = tool[:3, 3]
        delta = np.eye(4, dtype=np.float64)
        delta[:3, :3] = R_local
        delta[:3, 3] = p_tcp - R_local @ p_tcp
        return entry @ delta
    raise ValueError(f'不支持的旋转支点：{pivot!r}')


def validate_tool_axis_approach(
    transforms: Sequence[np.ndarray],
    axis: str,
    direction: int,
    distance_m: float,
    *,
    reference_transform: Optional[np.ndarray] = None,
    max_lateral_error_m: float = 0.0002,
    max_orientation_error_deg: float = 0.1,
    max_length_error_m: float = 0.0002,
    monotonicity_tol_m: float = 1e-5,
    frame_label: str = 'link6',
) -> Dict[str, Any]:
    """对工具系直线轨迹（插入或退刀）做逐点正解复核。

    将各轨迹点左乘 inv(T_ref) 变到工具局部系，严格校验：
    1. 横向两轴偏差 <= max_lateral_error_m（默认 0.2 mm）
    2. 姿态偏差 <= max_orientation_error_deg（默认 0.1°）
    3. 沿指定工具轴方向严格单调推进
    4. 行程长度误差 <= max_length_error_m（默认 0.2 mm）
    """
    matrices = [rigid_transform(t, '工具系轨迹点') for t in transforms]
    if len(matrices) < 2:
        raise ValueError('工具系直线轨迹点不足（至少 2 点）')
    idx = AXIS_TO_INDEX.get(axis)
    if idx is None or direction not in (-1, 1):
        raise ValueError(f'无效的工具系直线轴定义：axis={axis!r}, direction={direction!r}')
    dist = float(distance_m)
    if not math.isfinite(dist) or dist <= 0:
        raise ValueError('工具系直线期望距离必须为正')

    T_ref = rigid_transform(reference_transform, '工具系参考位姿') if reference_transform is not None else matrices[-1]
    T_ref_inv = np.linalg.inv(T_ref)

    local_positions = []
    orient_errors = []
    for mat in matrices:
        T_local = T_ref_inv @ mat
        local_positions.append(T_local[:3, 3])
        orient_errors.append(rotation_angle_rad(np.eye(3), T_local[:3, :3]))
    local_positions_arr = np.asarray(local_positions, dtype=np.float64)

    lat_indices = [j for j in range(3) if j != idx]
    if reference_transform is not None:
        lateral = float(np.max(np.linalg.norm(local_positions_arr[:, lat_indices], axis=1)))
    else:
        lateral = float(
            np.max(
                np.linalg.norm(
                    local_positions_arr[:, lat_indices] - local_positions_arr[-1, lat_indices],
                    axis=1,
                )
            )
        )
    max_angle = float(max(orient_errors))
    travel = float((local_positions_arr[-1, idx] - local_positions_arr[0, idx]) * direction)
    min_step = float(np.min(np.diff(local_positions_arr[:, idx]) * direction))

    if (
        lateral > max_lateral_error_m
        or max_angle > math.radians(max_orientation_error_deg)
        or abs(travel - dist) > max_length_error_m
        or min_step < -monotonicity_tol_m
    ):
        raise ValueError(
            f'工具系 {frame_label}/{axis}({direction:+d}) 直线未满足固定姿态、横向精度、长度和单调性：'
            f'lateral={lateral*1000:.3f}mm, orient={math.degrees(max_angle):.3f}deg, '
            f'travel={travel*1000:.3f}mm (expected {dist*1000:.3f}mm), min_step={min_step*1000:.4f}mm'
        )
    return {
        'frame': frame_label,
        'axis': f'{frame_label}/{axis}',
        'local_axis': axis,
        'direction': int(direction),
        'travel_m': travel,
        'expected_distance_m': dist,
        'max_lateral_error_m': lateral,
        'max_orientation_error_rad': max_angle,
        'max_orientation_error_deg': math.degrees(max_angle),
        'fk_samples': len(matrices),
    }


def validate_tool_axis_rotation(
    transforms: Sequence[np.ndarray],
    axis: str,
    direction: int,
    angle_rad: float,
    *,
    pivot: str = 'grasp_tcp',
    tool_transform: Optional[np.ndarray] = None,
    max_position_error_m: float = 0.0002,
    max_off_axis_error_deg: float = 0.1,
    frame_label: str = 'link6',
) -> Dict[str, Any]:
    """对工具系预旋转轨迹逐点正解复核，拒绝支点漂移、偏轴旋转、反向或未达目标角。"""
    matrices = [rigid_transform(t, '工具系旋转轨迹点') for t in transforms]
    if len(matrices) < 2:
        raise ValueError('工具系预旋转轨迹点不足')
    unit = axis_unit_vector(axis, direction)
    if not math.isfinite(float(angle_rad)) or abs(float(angle_rad)) <= 1e-9:
        raise ValueError('工具系预旋转角度必须为非零有限值')

    if pivot == 'flange':
        pivot_positions = np.asarray([m[:3, 3] for m in matrices], dtype=np.float64)
    elif pivot == 'grasp_tcp':
        if tool_transform is None:
            raise ValueError('grasp_tcp 支点需要有效的工具偏置')
        tool = rigid_transform(tool_transform, '工具偏置')
        pivot_positions = np.asarray([(m @ tool)[:3, 3] for m in matrices], dtype=np.float64)
    else:
        raise ValueError(f'不支持的旋转支点：{pivot!r}')

    max_pos_err = float(np.max(np.linalg.norm(pivot_positions - pivot_positions[0], axis=1)))
    R0 = matrices[0][:3, :3]
    phis: List[float] = []
    off_axis_errors: List[float] = []
    for mat in matrices:
        R_rel_local = R0.T @ mat[:3, :3]
        # 投影到目标轴方向的旋转角（右乘工具局部系）
        from arm.charuco_homing import so3_log

        omega = so3_log(R_rel_local)
        phi = float(np.dot(omega, unit))
        phis.append(phi)
        R_ideal = tool_axis_rotation_matrix(axis, direction, phi)
        off_axis_errors.append(rotation_angle_rad(R_rel_local, R_ideal))

    sign = 1.0 if float(angle_rad) > 0 else -1.0
    if (
        max_pos_err > max_position_error_m
        or max(off_axis_errors) > math.radians(max_off_axis_error_deg)
        or abs(phis[-1] - float(angle_rad)) > math.radians(max_off_axis_error_deg)
        or float(np.min(np.diff(phis) * sign)) < -math.radians(0.05)
    ):
        raise ValueError(
            f'工具系 {frame_label}/{axis} 预旋转未满足定心、单调旋转及目标角度：'
            f'pos_err={max_pos_err*1000:.3f}mm, off_axis={math.degrees(max(off_axis_errors)):.3f}deg, '
            f'final={math.degrees(phis[-1]):.3f}deg (expected {math.degrees(float(angle_rad)):.3f}deg)'
        )
    return {
        'frame': frame_label,
        'axis': f'{frame_label}/{axis}',
        'direction': int(direction),
        'pivot': pivot,
        'angle_rad': float(phis[-1]),
        'angle_deg': float(math.degrees(phis[-1])),
        'target_angle_deg': float(math.degrees(float(angle_rad))),
        'max_position_error_m': max_pos_err,
        'max_off_axis_error_rad': float(max(off_axis_errors)),
        'fk_samples': len(matrices),
    }


def validate_cartesian_geodesic_motion(
    transforms: Sequence[np.ndarray],
    start_T: np.ndarray,
    target_T: np.ndarray,
    *,
    max_lateral_error_m: float = 0.002,
    max_orientation_error_deg: float = 1.0,
    max_endpoint_pos_error_m: float = 0.001,
    max_endpoint_ori_error_deg: float = 0.25,
    monotonicity_tol_m: float = 0.0005,
    monotonicity_tol_deg: float = 0.25,
    label: str = '笛卡尔直线',
) -> Dict[str, Any]:
    """对任意起终点的笛卡尔直线 + SO(3) 测地插值轨迹做逐点 FK 复核，拒绝绕路/扭转/倒退。"""
    T0 = rigid_transform(start_T, f'{label}起点位姿')
    T1 = rigid_transform(target_T, f'{label}终点位姿')
    matrices = [rigid_transform(t, f'{label}轨迹点') for t in transforms]
    if len(matrices) < 2:
        raise ValueError(f'{label}轨迹点不足（至少 2 点）')

    start_pos_err = float(np.linalg.norm(matrices[0][:3, 3] - T0[:3, 3]))
    start_ori_err = rotation_angle_rad(matrices[0][:3, :3], T0[:3, :3])
    end_pos_err = float(np.linalg.norm(matrices[-1][:3, 3] - T1[:3, 3]))
    end_ori_err = rotation_angle_rad(matrices[-1][:3, :3], T1[:3, :3])
    if (
        start_pos_err > float(max_endpoint_pos_error_m)
        or start_ori_err > math.radians(float(max_endpoint_ori_error_deg))
    ):
        raise ValueError(
            f'{label}起点偏差过大：pos={start_pos_err * 1000:.3f}mm, ori={math.degrees(start_ori_err):.3f}deg'
        )
    if (
        end_pos_err > float(max_endpoint_pos_error_m)
        or end_ori_err > math.radians(float(max_endpoint_ori_error_deg))
    ):
        raise ValueError(
            f'{label}终点偏差过大：pos={end_pos_err * 1000:.3f}mm, ori={math.degrees(end_ori_err):.3f}deg'
        )

    p0, R0 = T0[:3, 3], T0[:3, :3]
    p1, R1 = T1[:3, 3], T1[:3, :3]
    dp = p1 - p0
    total_dist_m = float(np.linalg.norm(dp))
    u_dir = (dp / total_dist_m) if total_dist_m > 1e-6 else None

    omega_total = so3_log(R0.T @ R1)
    total_rot_rad = float(np.linalg.norm(omega_total))

    s_pos_list: List[float] = []
    rot_prog_rad_list: List[float] = []
    max_lat_err = 0.0
    max_ori_err = 0.0

    for mat in matrices:
        p = mat[:3, 3]
        R = mat[:3, :3]
        if u_dir is not None:
            s_pos = float(np.dot(p - p0, u_dir))
            s_clamped = min(max(s_pos, 0.0), total_dist_m)
            lat_err = float(np.linalg.norm(p - (p0 + s_clamped * u_dir)))
        else:
            s_pos = 0.0
            lat_err = float(np.linalg.norm(p - p0))
        s_pos_list.append(s_pos)
        max_lat_err = max(max_lat_err, lat_err)

        if total_rot_rad > 1e-6:
            omega_cur = so3_log(R0.T @ R)
            t_rot = float(np.dot(omega_cur, omega_total) / (total_rot_rad * total_rot_rad))
            t_rot_clamped = min(max(t_rot, 0.0), 1.0)
            R_exp = R0 @ so3_exp(t_rot_clamped * omega_total)
            ori_err = rotation_angle_rad(R, R_exp)
            rot_prog_rad_list.append(t_rot * total_rot_rad)
        else:
            ori_err = rotation_angle_rad(R, R0)
            rot_prog_rad_list.append(0.0)
        max_ori_err = max(max_ori_err, ori_err)

    min_pos_step_m = float(np.min(np.diff(s_pos_list))) if u_dir is not None else 0.0
    min_rot_step_rad = float(np.min(np.diff(rot_prog_rad_list))) if total_rot_rad > 1e-6 else 0.0

    if (
        max_lat_err > float(max_lateral_error_m)
        or max_ori_err > math.radians(float(max_orientation_error_deg))
        or min_pos_step_m < -float(monotonicity_tol_m)
        or min_rot_step_rad < -math.radians(float(monotonicity_tol_deg))
    ):
        raise ValueError(
            f'{label}未满足直线与测地姿态插值约束：'
            f'lateral={max_lat_err * 1000:.3f}mm, orient={math.degrees(max_ori_err):.3f}deg, '
            f'min_pos_step={min_pos_step_m * 1000:.3f}mm, min_rot_step={math.degrees(min_rot_step_rad):.3f}deg'
        )

    return {
        'translation_m': total_dist_m,
        'rotation_rad': total_rot_rad,
        'rotation_deg': math.degrees(total_rot_rad),
        'max_lateral_error_m': max_lat_err,
        'max_orientation_error_rad': max_ori_err,
        'max_orientation_error_deg': math.degrees(max_ori_err),
        'start_position_error_m': start_pos_err,
        'end_position_error_m': end_pos_err,
        'end_orientation_error_deg': math.degrees(end_ori_err),
        'fk_samples': len(matrices),
    }


def validate_anchor_ik_solution(
    q_solved: Sequence[float],
    seed_joint_positions_rad: Sequence[float],
    urdf: str,
    *,
    joint_names: Sequence[str] = JOINT_NAMES,
    max_joint_jump_deg: float = DEFAULT_MAX_ANCHOR_IK_JUMP_DEG,
    actual_flange: Optional[np.ndarray] = None,
    expected_flange: Optional[np.ndarray] = None,
    label: str = '工位装配锚定IK',
) -> Dict[str, Any]:
    """校验锚定种子构型 IK 解：URDF 限位、单轴防翻肘跳变 <= 60° 及可选 FK 一致性。"""
    names = list(joint_names)
    if names != JOINT_NAMES:
        raise ValueError(f'{label}六轴名称或顺序不一致')
    q = np.asarray(q_solved, dtype=np.float64)
    seed = np.asarray(seed_joint_positions_rad, dtype=np.float64)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError(f'{label}需要有限六轴 IK 解')
    if seed.shape != (6,) or not np.isfinite(seed).all():
        raise ValueError(f'{label}需要有限六轴参考种子构型')
    if not math.isfinite(float(max_joint_jump_deg)) or float(max_joint_jump_deg) <= 0:
        raise ValueError('max_joint_jump_deg 必须为正')

    validate_urdf_joint_limits(urdf, names, q.tolist(), label=label)

    jumps_rad = np.abs(q - seed)
    jumps_deg = np.degrees(jumps_rad)
    max_jump_deg = float(np.max(jumps_deg))
    if max_jump_deg > float(max_joint_jump_deg):
        worst_idx = int(np.argmax(jumps_deg))
        raise ValueError(
            f'{label}触发防翻肘保护：{names[worst_idx]} 相对种子构型跳变 '
            f'{max_jump_deg:.2f}° 超过上限 {float(max_joint_jump_deg):.1f}°'
        )

    result: Dict[str, Any] = {
        'joint_names': names,
        'joint_positions_rad': q.tolist(),
        'max_joint_jump_rad': float(np.max(jumps_rad)),
        'max_joint_jump_deg': max_jump_deg,
        'per_joint_jump_deg': {n: float(d) for n, d in zip(names, jumps_deg)},
        'runtime_model_sha256': hashlib.sha256(urdf.encode()).hexdigest(),
    }

    if actual_flange is not None and expected_flange is not None:
        act = rigid_transform(actual_flange, f'{label}实际FK法兰')
        exp = rigid_transform(expected_flange, f'{label}期望法兰')
        pos_err = float(np.linalg.norm(act[:3, 3] - exp[:3, 3]))
        ori_err = rotation_angle_rad(act[:3, :3], exp[:3, :3])
        if pos_err > 0.001 or ori_err > math.radians(0.1):
            raise ValueError(
                f'{label}正解与目标位姿偏差过大：pos={pos_err*1000:.3f}mm, ori={math.degrees(ori_err):.3f}deg'
            )
        result['position_error_m'] = pos_err
        result['orientation_error_rad'] = ori_err
    return result


def plan_safe_joint_transit_waypoint(
    q_curr: Sequence[float],
    q_goal: Sequence[float],
    *,
    T_curr: Optional[np.ndarray] = None,
    T_goal: Optional[np.ndarray] = None,
    min_j1_sweep_rad: float = math.radians(20.0),
    min_arm_delta_rad: float = math.radians(15.0),
    radial_margin_m: float = 0.08,
    forward_x_threshold_m: float = 0.24,
) -> Optional[Dict[str, Any]]:
    """在伸展位与收拢位之间大角度跨越 J1 时，生成两段式柱面安全过渡点，避免横扫白板/支架。

    策略（无硬编码魔数，仅复用起终点的合法关节角）：
    - 退回（当前比目标明显外伸，如拍照位/视觉归零位 -> 开始位）：
      先锁定 J1、收拢 J2..J6 至目标收拢构型（立即向 -X 远离白板并避开支架），再单轴旋转 J1。
    - 接近（目标比当前明显外伸，如开始位 -> 拍照位）：
      先保持 J2..J6 收拢状态将 J1 转至目标方位角（远离白板与支架），再原地展开 J2..J6。
    - 小幅移动或两端均已收拢：返回 None，直接单段确定性 Pilz PTP。
    """
    q0 = np.asarray(q_curr, dtype=np.float64)
    q1 = np.asarray(q_goal, dtype=np.float64)
    if q0.shape != (6,) or q1.shape != (6,) or not (np.isfinite(q0).all() and np.isfinite(q1).all()):
        raise ValueError('安全过渡规划需要有限六轴弧度向量')

    d_j1 = abs(float(q1[0] - q0[0]))
    d_arm = max(abs(float(q1[1] - q0[1])), abs(float(q1[2] - q0[2])))
    if d_j1 < float(min_j1_sweep_rad) or d_arm < float(min_arm_delta_rad):
        return None

    t0 = np.asarray(T_curr, dtype=np.float64) if T_curr is not None else None
    t1 = np.asarray(T_goal, dtype=np.float64) if T_goal is not None else None

    retract_needed = False
    approach_needed = False
    if t0 is not None and t1 is not None and t0.shape == (4, 4) and t1.shape == (4, 4):
        r0 = math.hypot(float(t0[0, 3]), float(t0[1, 3]))
        r1 = math.hypot(float(t1[0, 3]), float(t1[1, 3]))
        x0 = float(t0[0, 3])
        x1 = float(t1[0, 3])
        if r0 > r1 + float(radial_margin_m) or (x0 > float(forward_x_threshold_m) and r0 > r1 + 0.04):
            retract_needed = True
        elif r1 > r0 + float(radial_margin_m) or (x1 > float(forward_x_threshold_m) and r1 > r0 + 0.04):
            approach_needed = True
    else:
        if float(q0[1] - q1[1]) > 0.25:
            retract_needed = True
        elif float(q1[1] - q0[1]) > 0.25:
            approach_needed = True

    if retract_needed:
        return {
            'mode': 'retract_then_yaw',
            'joint_positions_rad': [float(q0[0]), *[float(v) for v in q1[1:6]]],
            'j1_sweep_deg': math.degrees(d_j1),
            'arm_delta_deg': math.degrees(d_arm),
        }
    if approach_needed:
        return {
            'mode': 'yaw_then_extend',
            'joint_positions_rad': [float(q1[0]), *[float(v) for v in q0[1:6]]],
            'j1_sweep_deg': math.degrees(d_j1),
            'arm_delta_deg': math.degrees(d_arm),
        }
    return None


def validate_joint_trajectory_monotonic(
    joint_names: Sequence[str],
    points_positions: Sequence[Sequence[float]],
    goal_positions: Optional[Sequence[float]] = None,
    *,
    expected_names: Sequence[str] = JOINT_NAMES,
    max_detour_rad: float = 0.05,
    max_goal_error_rad: float = 0.02,
    label: str = '关节轨迹',
) -> Dict[str, Any]:
    """校验关节规划轨迹在起终点区间内近似单调，拒绝 OMPL/异常规划产生的大幅绕路甩臂。"""
    names = list(joint_names)
    expected = list(expected_names)
    if set(names) != set(expected) or len(names) != len(expected):
        raise ValueError(f'{label}关节名称不完整：{names}')
    if not points_positions:
        raise ValueError(f'{label}轨迹点为空')
    order = [names.index(n) for n in expected]
    pts = np.asarray([[float(row[idx]) for idx in order] for row in points_positions], dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != len(expected) or not np.isfinite(pts).all():
        raise ValueError(f'{label}包含无效关节数值')

    start = pts[0]
    end = pts[-1]
    tol = float(max_detour_rad)
    max_excursion = 0.0
    for j, jname in enumerate(expected):
        lo = min(float(start[j]), float(end[j]))
        hi = max(float(start[j]), float(end[j]))
        under = lo - float(np.min(pts[:, j]))
        over = float(np.max(pts[:, j])) - hi
        excursion = max(0.0, under, over)
        max_excursion = max(max_excursion, excursion)
        if excursion > tol:
            raise ValueError(
                f'{label}触发防绕路保护：{jname} 偏离起终点区间 '
                f'{math.degrees(excursion):.2f}° 超过上限 {math.degrees(tol):.2f}°'
            )

    if goal_positions is not None:
        goal = np.asarray(goal_positions, dtype=np.float64)
        if goal.shape != (len(expected),) or not np.isfinite(goal).all():
            raise ValueError(f'{label}目标关节向量无效')
        goal_err = float(np.max(np.abs(end - goal)))
        if goal_err > float(max_goal_error_rad):
            raise ValueError(
                f'{label}末点与目标关节偏差过大：{math.degrees(goal_err):.2f}° '
                f'(>{math.degrees(float(max_goal_error_rad)):.2f}°)'
            )

    return {
        'points': int(len(pts)),
        'max_detour_rad': max_excursion,
        'max_detour_deg': math.degrees(max_excursion),
    }


# ---------------------------------------------------------------------------
# Schema v2 工位配置加载与校验
# ---------------------------------------------------------------------------

def _validate_insertion_spec(insertion: Mapping[str, Any], *, label: str) -> Dict[str, Any]:
    if not isinstance(insertion, Mapping):
        raise ValueError(f'{label}缺少有效的 insertion 对象')
    try:
        approach_frame = str(insertion.get('approach_frame', 'link6'))
        approach_axis = str(insertion.get('approach_axis', 'y'))
        approach_direction = int(insertion.get('approach_direction', -1))
        approach_distance_m = float(insertion.get('approach_distance_m', 0.030))
        max_speed_m_s = float(insertion.get('max_speed_m_s', 0.010))
        pre_rotation_deg = float(insertion.get('pre_rotation_deg', 0.0))
        rotation_pivot = str(insertion.get('rotation_pivot', 'grasp_tcp'))
        max_angular_speed_deg_s = float(insertion.get('max_angular_speed_deg_s', 5.0))

        retract_frame = str(insertion.get('retract_frame', 'link6'))
        retract_axis = str(insertion.get('retract_axis', 'z'))
        retract_direction = int(insertion.get('retract_direction', -1))
        retract_distance_m = float(insertion.get('retract_distance_m', 0.040))
        retract_speed_m_s = float(insertion.get('retract_speed_m_s', 0.030))
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{label} insertion 参数类型无效：{exc}') from exc

    if approach_frame != 'link6':
        raise ValueError(f'{label} approach_frame 必须为 link6，收到：{approach_frame!r}')
    if approach_axis not in AXIS_TO_INDEX or approach_direction not in (-1, 1):
        raise ValueError(f'{label} approach_axis/direction 无效')
    if not math.isfinite(approach_distance_m) or not 0.005 <= approach_distance_m <= 0.100:
        raise ValueError(f'{label} approach_distance_m 必须在 5-100 mm 内')
    if not math.isfinite(max_speed_m_s) or not 0.0 < max_speed_m_s <= 0.010:
        raise ValueError(f'{label} max_speed_m_s 必须在 (0, 10] mm/s 内')
    if not math.isfinite(pre_rotation_deg) or not -45.0 <= pre_rotation_deg <= 45.0:
        raise ValueError(f'{label} pre_rotation_deg 必须在 [-45, 45]° 内')
    if rotation_pivot not in ('flange', 'grasp_tcp'):
        raise ValueError(f'{label} rotation_pivot 必须是 flange 或 grasp_tcp')
    if not math.isfinite(max_angular_speed_deg_s) or not 0.0 < max_angular_speed_deg_s <= 15.0:
        raise ValueError(f'{label} max_angular_speed_deg_s 必须在 (0, 15] deg/s 内')

    if retract_frame != 'link6':
        raise ValueError(f'{label} retract_frame 必须为 link6，收到：{retract_frame!r}')
    if retract_axis not in AXIS_TO_INDEX or retract_direction not in (-1, 1):
        raise ValueError(f'{label} retract_axis/direction 无效')
    if not math.isfinite(retract_distance_m) or not 0.005 <= retract_distance_m <= 0.100:
        raise ValueError(f'{label} retract_distance_m 必须在 5-100 mm 内')
    if not math.isfinite(retract_speed_m_s) or not 0.0 < retract_speed_m_s <= 0.050:
        raise ValueError(f'{label} retract_speed_m_s 必须在 (0, 50] mm/s 内')

    return {
        'approach_frame': approach_frame,
        'approach_axis': approach_axis,
        'approach_direction': approach_direction,
        'approach_distance_m': approach_distance_m,
        'max_speed_m_s': max_speed_m_s,
        'pre_rotation_deg': pre_rotation_deg,
        'rotation_pivot': rotation_pivot,
        'max_angular_speed_deg_s': max_angular_speed_deg_s,
        'retract_frame': retract_frame,
        'retract_axis': retract_axis,
        'retract_direction': retract_direction,
        'retract_distance_m': retract_distance_m,
        'retract_speed_m_s': retract_speed_m_s,
    }


def _validate_homing_reference(
    ref: Mapping[str, Any],
    charuco_norm: Mapping[str, Any],
    *,
    label: str,
) -> Dict[str, Any]:
    if not isinstance(ref, Mapping):
        raise ValueError(f'{label}缺少有效的 homing_reference')
    try:
        T_photo0 = rigid_transform(ref['T_base_flange_photo0'], f'{label}拍照位法兰')
        q_photo0 = np.asarray(ref['joint_positions_rad_photo0'], dtype=np.float64)
        if q_photo0.shape != (6,) or not np.isfinite(q_photo0).all():
            raise ValueError(f'{label} joint_positions_rad_photo0 需要有限六轴弧度')
        corners = ref['reference_corners_px']
        if not isinstance(corners, Mapping) or len(corners) < 6:
            raise ValueError(f'{label} reference_corners_px 至少需要 6 个角点')
        norm_corners: Dict[str, List[float]] = {}
        cids: List[int] = []
        pts: List[List[float]] = []
        max_cid = int(charuco_norm['expected_corner_count'])
        for k, uv in corners.items():
            cid = int(k)
            if not 0 <= cid < max_cid:
                raise ValueError(f'{label}参考角点 ID={cid} 越界')
            arr = np.asarray(uv, dtype=np.float64)
            if arr.shape != (2,) or not np.isfinite(arr).all():
                raise ValueError(f'{label}参考角点 {k} 不是有限二维像素坐标')
            norm_corners[str(cid)] = [float(arr[0]), float(arr[1])]
            cids.append(cid)
            pts.append([float(arr[0]), float(arr[1])])
        board_pts = charuco_board_corner_points_3d(charuco_norm)
        if not points_2d_non_collinear(np.asarray(pts)) or not points_2d_non_collinear(board_pts[cids, :2]):
            raise ValueError(f'{label}参考角点共线或几何退化')

        camera_serial = str(ref['camera_serial']).strip()
        if not camera_serial:
            raise ValueError(f'{label}缺少 camera_serial')
        img_wh = ref['image_size_wh']
        if (
            not isinstance(img_wh, (list, tuple))
            or len(img_wh) != 2
            or int(img_wh[0]) <= 0
            or int(img_wh[1]) <= 0
        ):
            raise ValueError(f'{label} image_size_wh 无效')
    except (KeyError, TypeError) as exc:
        raise ValueError(f'{label} homing_reference 缺少字段：{exc}') from exc

    return {
        'T_base_flange_photo0': T_photo0,
        'joint_positions_rad_photo0': q_photo0.tolist(),
        'reference_corners_px': dict(sorted(norm_corners.items(), key=lambda kv: int(kv[0]))),
        'camera_serial': camera_serial,
        'image_size_wh': [int(img_wh[0]), int(img_wh[1])],
    }


def _validate_slot_entry(slot_id: str, slot: Mapping[str, Any], *, label: str) -> Dict[str, Any]:
    if not isinstance(slot, Mapping):
        raise ValueError(f'{label}孔位 {slot_id!r} 必须是 JSON 对象')
    try:
        T_delta = rigid_transform(slot['T_photo0_flange_slot'], f'{label}孔位 {slot_id} T_photo0_flange_slot')
        q_seed = np.asarray(slot['seed_joint_positions_rad'], dtype=np.float64)
        if q_seed.shape != (6,) or not np.isfinite(q_seed).all():
            raise ValueError(f'{label}孔位 {slot_id} seed_joint_positions_rad 需要有限六轴弧度')
        fine = np.asarray(slot.get('fine_offset_tool_m', [0.0, 0.0, 0.0]), dtype=np.float64)
        if fine.shape != (3,) or not np.isfinite(fine).all():
            raise ValueError(f'{label}孔位 {slot_id} fine_offset_tool_m 必须是有限三维米制向量')
        if np.any(np.abs(fine) > 0.020):
            raise ValueError(f'{label}孔位 {slot_id} fine_offset_tool_m 单轴微调不得超过 ±20 mm')
        insertion = _validate_insertion_spec(slot['insertion'], label=f'{label}孔位 {slot_id}')
    except (KeyError, TypeError) as exc:
        raise ValueError(f'{label}孔位 {slot_id!r} 缺少有效字段：{exc}') from exc
    return {
        'slot_id': slot_id,
        'T_photo0_flange_slot': T_delta,
        'seed_joint_positions_rad': q_seed.tolist(),
        'fine_offset_tool_m': fine.tolist(),
        'insertion': insertion,
    }


def validate_latest_homing(
    latest_homing: Optional[Mapping[str, Any]],
    *,
    require_converged: bool = True,
    max_mean_error_px: float = DEFAULT_CONVERGED_MEAN_PX,
    max_corner_error_px: float = DEFAULT_CONVERGED_MAX_PX,
    label: str = '装配工位',
) -> Dict[str, Any]:
    """严格检查 latest_homing 状态；require_converged=True 时未收敛直接 Fail-Closed 拒绝。"""
    if not isinstance(latest_homing, Mapping):
        if require_converged:
            raise ValueError(f'{label}缺少 latest_homing 记录，请先执行一键重定位台面')
        return {'status': 'unhomed', 'T_base_flange_photo_new': None}

    status = str(latest_homing.get('status', 'unhomed'))
    if require_converged and status != 'converged':
        raise ValueError(f'{label}尚未完成视觉归零收敛（latest_homing.status={status!r}），禁止装配')

    if status == 'converged':
        T_photo_new = rigid_transform(
            latest_homing.get('T_base_flange_photo_new'),
            f'{label} latest_homing.T_base_flange_photo_new',
        )
        homed_at = str(latest_homing.get('homed_at') or '').strip()
        if not homed_at:
            raise ValueError(f'{label} latest_homing 缺少 homed_at 时间戳')
        try:
            mean_px = float(latest_homing['mean_corner_error_px'])
            max_px = float(latest_homing['max_corner_error_px'])
            iterations = int(latest_homing.get('iterations', 0))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'{label} latest_homing 残差字段无效：{exc}') from exc
        eff_mean_tol = max_mean_error_px if require_converged else max(max_mean_error_px, HARD_MAX_CONVERGED_MEAN_PX)
        eff_max_tol = max_corner_error_px if require_converged else max(max_corner_error_px, HARD_MAX_CONVERGED_MAX_PX)
        if (
            not math.isfinite(mean_px)
            or not math.isfinite(max_px)
            or mean_px < 0.0
            or max_px < 0.0
            or mean_px >= eff_mean_tol
            or max_px >= eff_max_tol
        ):
            raise ValueError(
                f'{label} latest_homing 残差未达到收敛门控：'
                f'mean={mean_px:.3f}px (<{eff_mean_tol}), max={max_px:.3f}px (<{eff_max_tol})'
            )
        return {
            'status': 'converged',
            'homed_at': homed_at,
            'T_base_flange_photo_new': T_photo_new,
            'mean_corner_error_px': mean_px,
            'max_corner_error_px': max_px,
            'iterations': iterations,
            'board_shift_mm': latest_homing.get('board_shift_mm'),
            'board_rot_deg': latest_homing.get('board_rot_deg'),
        }

    return {
        'status': status,
        'homed_at': latest_homing.get('homed_at'),
        'T_base_flange_photo_new': None,
        'mean_corner_error_px': latest_homing.get('mean_corner_error_px'),
        'max_corner_error_px': latest_homing.get('max_corner_error_px'),
        'iterations': int(latest_homing.get('iterations', 0) or 0),
        'board_shift_mm': latest_homing.get('board_shift_mm'),
        'board_rot_deg': latest_homing.get('board_rot_deg'),
    }


def load_assembly_fixture(
    path: Path | str,
    *,
    root: Path | str,
    frame_id: str = 'base_link',
    expected_camera_serial: Optional[str] = None,
    require_converged: bool = False,
    require_slots: bool = False,
    max_mean_error_px: float = DEFAULT_CONVERGED_MEAN_PX,
    max_corner_error_px: float = DEFAULT_CONVERGED_MAX_PX,
) -> Dict[str, Any]:
    """加载并严格校验 Schema v2 工位配置文件（不访问机械臂或 ROS）。"""
    source = Path(path).resolve(strict=True)
    raw = source.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError('工位配置文件必须是 JSON 对象')
    label = f"装配工位({data.get('fixture_id', source.stem)})"
    try:
        if data['schema_version'] != FIXTURE_SCHEMA_VERSION:
            raise ValueError(f'{label}需要 schema_version={FIXTURE_SCHEMA_VERSION}')
        fixture_id = str(data['fixture_id']).strip()
        if not fixture_id:
            raise ValueError(f'{label}缺少有效 fixture_id')
        if data['robot_model'] != 'piper_x':
            raise ValueError(f'{label}仅支持 piper_x 机型')
        if frame_id != 'base_link' or data['reference_frame'] != frame_id:
            raise ValueError(f'{label}需要 base_link 参考坐标系')

        tool_info = data['tool']
        tool_path = (Path(root) / tool_info['file']).resolve(strict=True)
        tool_raw = tool_path.read_bytes()
        if hashlib.sha256(tool_raw).hexdigest() != tool_info['sha256']:
            raise ValueError(f'{label}工具配置 sha256 不匹配（工具文件已变更）')
        tool_json = json.loads(tool_raw)
        T_flange_grasp = rigid_transform(tool_json['T_flange_grasp'], f'{label}工具偏置')

        charuco = validate_charuco_spec(data['charuco'])
        homing_ref = _validate_homing_reference(data['homing_reference'], charuco, label=label)

        tool_serial = tool_json.get('camera_serial')
        if tool_serial and tool_serial != homing_ref['camera_serial']:
            raise ValueError(
                f'{label}工具文件绑定相机序列号 {tool_serial} 与工位相机 {homing_ref["camera_serial"]} 不一致'
            )
        if expected_camera_serial and homing_ref['camera_serial'] != expected_camera_serial:
            raise ValueError(
                f'{label}相机序列号不匹配：工位={homing_ref["camera_serial"]}, 期望={expected_camera_serial}'
            )

        raw_slots = data.get('slots', {})
        if not isinstance(raw_slots, Mapping):
            raise ValueError(f'{label} slots 必须是映射对象')
        if require_slots and not raw_slots:
            raise ValueError(f'{label}尚未示教任何装配孔位')
        slots = {
            str(sid): _validate_slot_entry(str(sid), sdata, label=label)
            for sid, sdata in raw_slots.items()
        }

        latest_homing = validate_latest_homing(
            data.get('latest_homing'),
            require_converged=require_converged,
            max_mean_error_px=max_mean_error_px,
            max_corner_error_px=max_corner_error_px,
            label=label,
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f'{label}缺少有效字段：{exc}') from exc

    return {
        'data': data,
        'fixture_id': fixture_id,
        'source': str(source),
        'source_sha256': hashlib.sha256(raw).hexdigest(),
        'tool_file': str(tool_path),
        'tool_sha256': tool_info['sha256'],
        'T_flange_grasp': T_flange_grasp,
        'charuco': charuco,
        'homing_reference': homing_ref,
        'slots': slots,
        'latest_homing': latest_homing,
    }


def compute_slot_goal_transform(
    fixture: Mapping[str, Any],
    slot_id: str,
    *,
    require_converged: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """计算指定孔位当前基座系下的法兰终点位姿 T_slot_new 及移台度量。"""
    slots = fixture['slots']
    if slot_id not in slots:
        raise ValueError(f"工位 {fixture['fixture_id']} 不存在孔位 {slot_id!r}，可用：{sorted(slots)}")
    slot = slots[slot_id]
    homing = fixture['latest_homing']
    T_photo0 = fixture['homing_reference']['T_base_flange_photo0']

    if homing.get('status') == 'converged' and homing.get('T_base_flange_photo_new') is not None:
        T_photo_active = homing['T_base_flange_photo_new']
    elif not require_converged:
        T_photo_active = T_photo0
    else:
        raise ValueError(
            f"工位 {fixture['fixture_id']} 未完成视觉归零收敛（status={homing.get('status')!r}），拒绝计算装配位姿"
        )

    T_slot_new, shift_metrics = transfer_slot_pose(
        T_photo0,
        T_photo_active,
        slot['T_photo0_flange_slot'],
        fine_offset_tool_m=slot['fine_offset_tool_m'],
    )
    return T_slot_new, shift_metrics


def load_fixture_slot_stage(
    path: Path | str,
    slot_id: str,
    *,
    root: Path | str,
    frame_id: str = 'base_link',
    joints: Sequence[str] = JOINT_NAMES,
    expected_camera_serial: Optional[str] = None,
    require_converged: bool = True,
) -> Dict[str, Any]:
    """从 Schema v2 工位文件加载指定孔位的装配阶段描述，供 MoveIt 规划与执行使用。"""
    if list(joints) != JOINT_NAMES:
        raise ValueError('工位装配需要官方六轴顺序 joint1..joint6')
    fixture = load_assembly_fixture(
        path,
        root=root,
        frame_id=frame_id,
        expected_camera_serial=expected_camera_serial,
        require_converged=require_converged,
        require_slots=True,
    )
    if slot_id not in fixture['slots']:
        raise ValueError(
            f"工位 {fixture['fixture_id']} 中不存在孔位 {slot_id!r}，可选：{sorted(fixture['slots'])}"
        )
    slot = fixture['slots'][slot_id]
    T_slot_new, shift_metrics = compute_slot_goal_transform(
        fixture, slot_id, require_converged=require_converged
    )
    ins = slot['insertion']
    T_entry_new = compute_tool_axis_entry_pose(
        T_slot_new,
        ins['approach_axis'],
        ins['approach_direction'],
        ins['approach_distance_m'],
    )
    T_retract_new = compute_tool_axis_retract_pose(
        T_slot_new,
        ins['retract_axis'],
        ins['retract_direction'],
        ins['retract_distance_m'],
    )

    return {
        'name': 'assembly',
        'kind': 'fixture_slot',
        'schema_version': FIXTURE_SCHEMA_VERSION,
        'fixture_id': fixture['fixture_id'],
        'slot_id': slot_id,
        'target_id': f"{fixture['fixture_id']}:{slot_id}",
        'source': fixture['source'],
        'source_sha256': fixture['source_sha256'],
        'camera_serial': fixture['homing_reference']['camera_serial'],
        'joint_names': list(JOINT_NAMES),
        'seed_joint_positions_rad': list(slot['seed_joint_positions_rad']),
        'joint_positions_rad': None,  # 运行期由锚定种子构型 IK 求解后填入
        'max_anchor_ik_jump_deg': DEFAULT_MAX_ANCHOR_IK_JUMP_DEG,
        'pose': transform_to_pose(T_slot_new, f"{fixture['fixture_id']}:{slot_id}终点法兰"),
        'T_base_flange': T_slot_new.tolist(),
        'entry_pose': transform_to_pose(T_entry_new, f"{fixture['fixture_id']}:{slot_id}入口法兰"),
        'T_base_flange_entry': T_entry_new.tolist(),
        'retract_pose': transform_to_pose(T_retract_new, f"{fixture['fixture_id']}:{slot_id}退刀法兰"),
        'T_base_flange_retract': T_retract_new.tolist(),
        'T_flange_grasp': fixture['T_flange_grasp'].tolist(),
        'tool_file': fixture['tool_file'],
        'tool_sha256': fixture['tool_sha256'],
        'joint_goal_tolerance_rad': 0.001,
        'insertion': copy.deepcopy(ins),
        'final_approach': {
            'frame_id': ins['approach_frame'],
            'axis': ins['approach_axis'],
            'direction': ins['approach_direction'],
            'distance_m': ins['approach_distance_m'],
            'max_speed_m_s': ins['max_speed_m_s'],
            'pre_rotation_deg': ins['pre_rotation_deg'],
            'rotation_pivot': ins['rotation_pivot'],
            'max_angular_speed_deg_s': ins['max_angular_speed_deg_s'],
        },
        'retract_approach': {
            'frame_id': ins['retract_frame'],
            'axis': ins['retract_axis'],
            'direction': ins['retract_direction'],
            'distance_m': ins['retract_distance_m'],
            'max_speed_m_s': ins['retract_speed_m_s'],
        },
        'homing_summary': {
            'status': fixture['latest_homing']['status'],
            'homed_at': fixture['latest_homing'].get('homed_at'),
            'mean_corner_error_px': fixture['latest_homing'].get('mean_corner_error_px'),
            'max_corner_error_px': fixture['latest_homing'].get('max_corner_error_px'),
            'iterations': fixture['latest_homing'].get('iterations'),
            'board_shift_mm': shift_metrics['board_shift_mm'],
            'board_rot_deg': shift_metrics['board_rot_deg'],
        },
        'warnings': [
            'operator_requested_fixture_visual_homing_assembly',
            'held_wire_and_physical_obstacles_require_on_site_review',
            'gripper_closure_is_not_independent_grasp_success_detection',
        ],
    }


def interpolate_linear_slots(
    slot_start: Mapping[str, Any],
    slot_end: Mapping[str, Any],
    count: int,
    *,
    id_prefix: str = 'row0_col',
    start_index: int = 0,
) -> Dict[str, Dict[str, Any]]:
    """按首尾两孔示教刚体 SE(3) 测地插值生成同一排多孔位配置（支持多孔扩展）。"""
    if count < 2:
        raise ValueError('多孔线性插值至少需要 count >= 2')
    T0 = rigid_transform(slot_start['T_photo0_flange_slot'], '首孔 T_photo0_flange_slot')
    T1 = rigid_transform(slot_end['T_photo0_flange_slot'], '尾孔 T_photo0_flange_slot')
    q0 = np.asarray(slot_start['seed_joint_positions_rad'], dtype=np.float64)
    q1 = np.asarray(slot_end['seed_joint_positions_rad'], dtype=np.float64)
    if q0.shape != (6,) or q1.shape != (6,):
        raise ValueError('首尾孔位都需要 6 轴种子构型')
    rel_twist = se3_log(np.linalg.inv(T0) @ T1)

    generated: Dict[str, Dict[str, Any]] = {}
    for k in range(count):
        alpha = float(k) / float(count - 1)
        Tk = T0 @ se3_exp(alpha * rel_twist)
        qk = (1.0 - alpha) * q0 + alpha * q1
        sid = f'{id_prefix}{start_index + k}'
        generated[sid] = {
            'T_photo0_flange_slot': Tk.tolist(),
            'seed_joint_positions_rad': qk.tolist(),
            'fine_offset_tool_m': [0.0, 0.0, 0.0],
            'insertion': copy.deepcopy(slot_start['insertion']),
        }
    return generated


def update_fixture_homing_atomic(
    path: Path | str,
    latest_homing: Mapping[str, Any],
    *,
    root: Path | str,
    create_backup: bool = True,
    max_mean_error_px: float = DEFAULT_CONVERGED_MEAN_PX,
    max_corner_error_px: float = DEFAULT_CONVERGED_MAX_PX,
) -> Dict[str, Any]:
    """Fail-Closed 原子更新工位文件的 latest_homing：仅允许写入已收敛结果，且更新前重验。"""
    if max_mean_error_px > HARD_MAX_CONVERGED_MEAN_PX or max_corner_error_px > HARD_MAX_CONVERGED_MAX_PX:
        raise ValueError(
            f'收敛门控上限超界：mean<={HARD_MAX_CONVERGED_MEAN_PX}px, max<={HARD_MAX_CONVERGED_MAX_PX}px'
        )
    target = Path(path).resolve(strict=True)
    validate_latest_homing(
        latest_homing,
        require_converged=True,
        max_mean_error_px=max_mean_error_px,
        max_corner_error_px=max_corner_error_px,
        label=target.stem,
    )

    original_bytes = target.read_bytes()
    data = json.loads(original_bytes)
    updated = copy.deepcopy(data)
    updated['latest_homing'] = {
        'status': 'converged',
        'homed_at': str(latest_homing['homed_at']),
        'T_base_flange_photo_new': rigid_transform(
            latest_homing['T_base_flange_photo_new'], 'T_base_flange_photo_new'
        ).tolist(),
        'mean_corner_error_px': float(latest_homing['mean_corner_error_px']),
        'max_corner_error_px': float(latest_homing['max_corner_error_px']),
        'iterations': int(latest_homing.get('iterations', 0)),
        'board_shift_mm': (
            None if latest_homing.get('board_shift_mm') is None
            else float(latest_homing['board_shift_mm'])
        ),
        'board_rot_deg': (
            None if latest_homing.get('board_rot_deg') is None
            else float(latest_homing['board_rot_deg'])
        ),
    }

    with tempfile.NamedTemporaryFile(
        mode='w', encoding='utf-8', dir=target.parent, suffix='.json', delete=False
    ) as tmp:
        pending = Path(tmp.name)
        json.dump(updated, tmp, ensure_ascii=False, indent=2)
        tmp.write('\n')
    try:
        # 替换前做完整 Schema v2 + 收敛门控自检。
        load_assembly_fixture(
            pending,
            root=root,
            require_converged=True,
            max_mean_error_px=max_mean_error_px,
            max_corner_error_px=max_corner_error_px,
        )
        if target.read_bytes() != original_bytes:
            raise ValueError('更新期间工位配置文件被外部修改，拒绝覆盖')
        backup_path: Optional[Path] = None
        if create_backup:
            stamp = datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f')
            backup_path = target.with_name(f'{target.stem}_backup_{stamp}.json')
            with backup_path.open('xb') as bak:
                bak.write(original_bytes)
        os.replace(pending, target)
    finally:
        pending.unlink(missing_ok=True)
    return {
        'target': str(target),
        'backup': str(backup_path) if backup_path is not None else None,
        'latest_homing': updated['latest_homing'],
    }


def update_fixture_slot_fine_offset_atomic(
    path: Path | str,
    slot_id: str,
    fine_offset_tool_m: Sequence[float],
    *,
    root: Path | str,
    max_abs_offset_m: float = 0.005,
    create_backup: bool = True,
) -> Dict[str, Any]:
    """原子更新指定工位孔位的工具系精调偏置 fine_offset_tool_m（默认单轴限幅 ±5 mm）。"""
    target = Path(path).resolve(strict=True)
    fine = np.asarray(fine_offset_tool_m, dtype=np.float64)
    if fine.shape != (3,) or not np.isfinite(fine).all():
        raise ValueError('fine_offset_tool_m 必须是有限三维米制向量 [dx, dy, dz]')
    limit_m = float(max_abs_offset_m)
    if not math.isfinite(limit_m) or limit_m <= 0.0 or limit_m > 0.020:
        raise ValueError('max_abs_offset_m 必须在 (0, 20] mm 范围内')
    if np.any(np.abs(fine) > limit_m + 1e-12):
        raise ValueError(
            f'工具系精调偏置单轴须在 ±{limit_m * 1000.0:.1f} mm 安全范围内，'
            f'当前输入为 {[round(float(v * 1000.0), 3) for v in fine]} mm'
        )

    original_bytes = target.read_bytes()
    loaded = load_assembly_fixture(target, root=root, require_converged=False)
    if slot_id not in loaded['slots']:
        raise KeyError(f"工位 {loaded['fixture_id']} 不存在孔位 {slot_id!r}")

    updated = copy.deepcopy(loaded['data'])
    updated['slots'][slot_id]['fine_offset_tool_m'] = [round(float(v), 6) for v in fine]

    with tempfile.NamedTemporaryFile(
        mode='w', encoding='utf-8', dir=target.parent, suffix='.json', delete=False
    ) as tmp:
        pending = Path(tmp.name)
        json.dump(updated, tmp, ensure_ascii=False, indent=2)
        tmp.write('\n')
    try:
        load_assembly_fixture(pending, root=root, require_converged=False)
        if target.read_bytes() != original_bytes:
            raise ValueError('更新期间工位配置文件被外部修改，拒绝覆盖')
        backup_path: Optional[Path] = None
        if create_backup:
            stamp = datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f')
            backup_path = target.with_name(f'{target.stem}_backup_{stamp}.json')
            with backup_path.open('xb') as bak:
                bak.write(original_bytes)
        os.replace(pending, target)
    finally:
        pending.unlink(missing_ok=True)
    return {
        'target': str(target),
        'backup': str(backup_path) if backup_path is not None else None,
        'fixture_id': loaded['fixture_id'],
        'slot_id': slot_id,
        'fine_offset_tool_m': updated['slots'][slot_id]['fine_offset_tool_m'],
        'fine_offset_mm': [round(float(v * 1000.0), 3) for v in updated['slots'][slot_id]['fine_offset_tool_m']],
    }


__all__ = [
    'AXIS_TO_INDEX',
    'DEFAULT_CONVERGED_MAX_PX',
    'DEFAULT_CONVERGED_MEAN_PX',
    'DEFAULT_FIXTURES_DIR_REL',
    'DEFAULT_MAX_ANCHOR_IK_JUMP_DEG',
    'FIXTURE_SCHEMA_VERSION',
    'HARD_MAX_CONVERGED_MAX_PX',
    'HARD_MAX_CONVERGED_MEAN_PX',
    'apply_tool_axis_rotation',
    'axis_unit_vector',
    'compute_slot_goal_transform',
    'compute_tool_axis_entry_pose',
    'compute_tool_axis_retract_pose',
    'interpolate_linear_slots',
    'load_assembly_fixture',
    'load_fixture_slot_stage',
    'plan_safe_joint_transit_waypoint',
    'tool_axis_rotation_matrix',
    'update_fixture_homing_atomic',
    'update_fixture_slot_fine_offset_atomic',
    'validate_anchor_ik_solution',
    'validate_cartesian_geodesic_motion',
    'validate_joint_trajectory_monotonic',
    'validate_latest_homing',
    'validate_tool_axis_approach',
    'validate_tool_axis_rotation',
]
