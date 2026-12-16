"""Phase 2 离线集成测试：Schema v2 工位配置接入 MoveIt 抓取/锚定 IK/工具系 link6 -Y 插入/-Z 退刀/回起点。

说明：
- 全程离线在 .conda/bin/python 中运行，不连真机、不依赖 ROS 2 运行时（零 skip）；
- 覆盖 CLI 互斥与 Fail-Closed 门控、锚定种子 IK 防翻肘（<=60°）、任意姿态工具系 link6 -Y 插入
  （含 pre_rotation_deg=0° 与非零预旋转）、link6 -Z 垂直退刀、逐点碰撞复查、限速裁剪、
  会话中篡改检测、plan-only / execute 完整序列及 run_auto_wire_grasp.sh 壳脚本校验。
"""

from __future__ import annotations

import ast
import copy
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm.assembly_fixture import (
    JOINT_NAMES,
    apply_tool_axis_rotation,
    compute_tool_axis_entry_pose,
    compute_tool_axis_retract_pose,
    load_assembly_fixture,
    load_fixture_slot_stage,
    transform_to_pose,
    validate_anchor_ik_solution,
    validate_tool_axis_approach,
    validate_tool_axis_rotation,
)
from arm.assembly_target import (
    flange_lever_bounds,
    limit_flange_speed,
    limit_rotation_speed,
    load_assembly_target,
)
from arm.charuco_homing import compute_photo_to_slot_delta, se3_exp, se3_log, so3_exp
from arm.feedback_safety import MotionAudit
from arm.handeye_bridge import sha256
from arm.start_pose import load_start_pose


RUNNER_PATH = ROOT / 'scripts/run_moveit_wire_grasp.py'
AUTO_SH_PATH = ROOT / 'scripts/run_auto_wire_grasp.sh'

MINIMAL_URDF = """<?xml version="1.0"?>
<robot name="piper_x_test">
  <link name="base_link"/>
  <link name="link1"/><link name="link2"/><link name="link3"/>
  <link name="link4"/><link name="link5"/><link name="link6"/>
  <joint name="joint1" type="revolute">
    <parent link="base_link"/><child link="link1"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.618" upper="2.618" effort="10" velocity="2"/>
  </joint>
  <joint name="joint2" type="revolute">
    <parent link="link1"/><child link="link2"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="0.0" upper="3.14" effort="10" velocity="2"/>
  </joint>
  <joint name="joint3" type="revolute">
    <parent link="link2"/><child link="link3"/>
    <origin xyz="0.2 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.967" upper="0.0" effort="10" velocity="2"/>
  </joint>
  <joint name="joint4" type="revolute">
    <parent link="link3"/><child link="link4"/>
    <origin xyz="0.2 0 0" rpy="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-1.745" upper="1.745" effort="10" velocity="2"/>
  </joint>
  <joint name="joint5" type="revolute">
    <parent link="link4"/><child link="link5"/>
    <origin xyz="0.05 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-1.22" upper="1.22" effort="10" velocity="2"/>
  </joint>
  <joint name="joint6" type="revolute">
    <parent link="link5"/><child link="link6"/>
    <origin xyz="0.05 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.094" upper="2.094" effort="10" velocity="2"/>
  </joint>
</robot>
"""


def _make_transform(rpy_deg, xyz_m):
    rx, ry, rz = [math.radians(v) for v in rpy_deg]
    R = so3_exp([0.0, 0.0, rz]) @ so3_exp([0.0, ry, 0.0]) @ so3_exp([rx, 0.0, 0.0])
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(xyz_m, dtype=np.float64)
    return T


def _rotation_angle(left, right):
    rel = np.asarray(left, dtype=np.float64).T @ np.asarray(right, dtype=np.float64)
    return math.acos(float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0)))


def _make_fixture_file(
    tmp_path,
    *,
    converged: bool = True,
    camera_serial: str = 'CV2C861000R6',
    pre_rotation_deg: float = 0.0,
    slot_id: str = 'row0_col0',
) -> tuple[Path, np.ndarray, list[float]]:
    """生成带真实工具 sha256 与任意三维倾斜姿态的 Schema v2 工位配置文件。"""
    tool_rel = 'configs/wire_tool_piper_x_135mm_00R6.json'
    tool_sha = sha256(ROOT / tool_rel)

    T_photo0 = _make_transform([-105.0, 14.0, -48.0], [0.28, 0.22, 0.48])
    # 任意三维倾斜插孔姿态（检验工具系 link6 -Y/-Z 绝不依赖基座坐标轴对齐）
    T_slot0 = _make_transform([-72.0, 28.0, -35.0], [0.24, 0.11, 0.44])
    T_delta = compute_photo_to_slot_delta(T_photo0, T_slot0)

    M_shift = _make_transform([2.0, -1.5, 6.0], [0.018, -0.014, 0.004])
    T_photo_new = M_shift @ T_photo0
    T_slot_new = T_photo_new @ T_delta

    q_seed = [0.52, 1.48, -2.05, 0.85, 0.42, -0.95]
    ref_corners = {
        str(r * 3 + c): [580.0 + c * 42.0, 340.0 + r * 42.0]
        for r in range(3)
        for c in range(3)
    }

    latest_homing = (
        {
            'status': 'converged',
            'homed_at': '2026-12-15T21:23:23+08:00',
            'T_base_flange_photo_new': T_photo_new.tolist(),
            'mean_corner_error_px': 0.85,
            'max_corner_error_px': 1.15,
            'iterations': 4,
            'board_shift_mm': 23.1,
            'board_rot_deg': 6.4,
        }
        if converged
        else {
            'status': 'unhomed',
            'homed_at': None,
            'T_base_flange_photo_new': None,
            'mean_corner_error_px': None,
            'max_corner_error_px': None,
            'iterations': 0,
            'board_shift_mm': None,
            'board_rot_deg': None,
        }
    )

    cfg = {
        'schema_version': 2,
        'fixture_id': 'fixture_left',
        'robot_model': 'piper_x',
        'reference_frame': 'base_link',
        'tool': {'file': tool_rel, 'sha256': tool_sha},
        'charuco': {
            'dictionary': 'DICT_4X4_50',
            'squares_x': 4,
            'squares_y': 4,
            'square_length_m': 0.016,
            'marker_length_m': 0.012,
            'id_offset': 0,
            'expected_corner_count': 9,
        },
        'homing_reference': {
            'T_base_flange_photo0': T_photo0.tolist(),
            'joint_positions_rad_photo0': [0.78, 1.78, -2.02, 0.28, 0.88, 0.45],
            'reference_corners_px': ref_corners,
            'camera_serial': camera_serial,
            'image_size_wh': [1280, 800],
        },
        'slots': {
            slot_id: {
                'T_photo0_flange_slot': T_delta.tolist(),
                'seed_joint_positions_rad': q_seed,
                'fine_offset_tool_m': [0.0, 0.0, 0.0],
                'insertion': {
                    'approach_frame': 'link6',
                    'approach_axis': 'y',
                    'approach_direction': -1,
                    'approach_distance_m': 0.030,
                    'max_speed_m_s': 0.010,
                    'pre_rotation_deg': pre_rotation_deg,
                    'rotation_pivot': 'grasp_tcp',
                    'max_angular_speed_deg_s': 5.0,
                    'retract_frame': 'link6',
                    'retract_axis': 'z',
                    'retract_direction': -1,
                    'retract_distance_m': 0.040,
                    'retract_speed_m_s': 0.030,
                },
            }
        },
        'latest_homing': latest_homing,
    }
    path = tmp_path / 'fixture_left.json'
    path.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    return path, T_slot_new, q_seed


def _make_start_pose_file(tmp_path) -> Path:
    ref = json.loads((ROOT / 'configs/wire_assembly_fixed_20261106.json').read_text(encoding='utf-8'))
    ref['target_id'] = 'wire_start_pose_phase2_test'
    ref.pop('final_approach', None)
    path = tmp_path / 'wire_start_pose.json'
    path.write_text(json.dumps(ref, indent=2), encoding='utf-8')
    return path


# ---------------------------------------------------------------------------
# 轻量级 ROS 消息桩 + AST 提取运行器方法（在 .conda 中实现零 skip 离线验证）
# ---------------------------------------------------------------------------

class _FakeDuration:
    def __init__(self, sec=0, nanosec=0):
        self.sec = int(sec)
        self.nanosec = int(nanosec)


class _FakePoint:
    def __init__(self, positions, t_ns):
        self.positions = [float(v) for v in positions]
        self.velocities = [0.0] * len(positions)
        self.accelerations = [0.0] * len(positions)
        self.effort = []
        sec, nsec = divmod(int(t_ns), 10**9)
        self.time_from_start = _FakeDuration(sec, nsec)


class _FakeTrajectory:
    def __init__(self, joint_names, points):
        self.joint_trajectory = SimpleNamespace(joint_names=list(joint_names), points=list(points))
        self.multi_dof_joint_trajectory = SimpleNamespace(points=[])


class _FakeMoveItErrorCodes:
    SUCCESS = 1
    NO_IK_SOLUTION = -31


class _FakeGetParameters:
    class Request:
        def __init__(self):
            self.names = []


class _FakeGetCartesianPath:
    class Request:
        def __init__(self):
            self.header = SimpleNamespace(frame_id='base_link')
            self.group_name = 'arm'
            self.link_name = 'tcp_link'
            self.start_state = SimpleNamespace(joint_state=SimpleNamespace(name=[], position=[]))
            self.waypoints = []
            self.max_step = 0.001
            self.jump_threshold = 2.0
            self.revolute_jump_threshold = 0.1
            self.avoid_collisions = True
            self.max_velocity_scaling_factor = 0.05
            self.max_acceleration_scaling_factor = 0.05


class _FakeGetStateValidity:
    class Request:
        def __init__(self):
            self.group_name = 'arm'
            self.robot_state = SimpleNamespace(joint_state=SimpleNamespace(name=[], position=[]))


def _fake_pose_matrix(pose_dict):
    pos = pose_dict['position']
    ori = pose_dict['orientation']
    return SimpleNamespace(
        position=SimpleNamespace(x=float(pos['x']), y=float(pos['y']), z=float(pos['z'])),
        orientation=SimpleNamespace(x=float(ori['x']), y=float(ori['y']), z=float(ori['z']), w=float(ori['w'])),
    )


def _matrix_from_fake_pose(pose):
    q = np.array([pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w], dtype=float)
    q = q / np.linalg.norm(q)
    x, y, z, w = q
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    T[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
    return T


def _load_runner_methods():
    """用 AST 提取 run_moveit_wire_grasp.py 的关键函数与 WireMoveGroup 装配方法，避免导入 rclpy。"""
    tree = ast.parse(RUNNER_PATH.read_text(encoding='utf-8'))
    wanted_funcs = {'validate_cartesian_trajectory', 'reverse_cartesian_trajectory', 'run_motion_sequence'}
    wanted_methods = {
        'validate_assembly_goal',
        '_prepare_tool_frame_assembly_approach',
        '_prepare_tool_frame_assembly_retract',
        'prepare_assembly_approach',
        'prepare_assembly_retract',
        '_check_trajectory_state_validity',
    }
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted_funcs]
    cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'WireMoveGroup')
    for m in cls_node.body:
        if isinstance(m, ast.FunctionDef) and m.name in wanted_methods:
            body.append(m)

    scope = {
        'copy': copy,
        'math': math,
        'np': np,
        'MoveItErrorCodes': _FakeMoveItErrorCodes,
        'GetParameters': _FakeGetParameters,
        'GetCartesianPath': _FakeGetCartesianPath,
        'GetStateValidity': _FakeGetStateValidity,
        'pose_matrix': _fake_pose_matrix,
        'transform_to_pose': transform_to_pose,
        'rotation_angle': _rotation_angle,
        'flange_lever_bounds': flange_lever_bounds,
        'limit_flange_speed': limit_flange_speed,
        'limit_rotation_speed': limit_rotation_speed,
        'apply_tool_axis_rotation': apply_tool_axis_rotation,
        'compute_tool_axis_entry_pose': compute_tool_axis_entry_pose,
        'compute_tool_axis_retract_pose': compute_tool_axis_retract_pose,
        'validate_anchor_ik_solution': validate_anchor_ik_solution,
        'validate_tool_axis_approach': validate_tool_axis_approach,
        'validate_tool_axis_rotation': validate_tool_axis_rotation,
        'message_to_ordereddict': lambda traj: {'points': len(traj.joint_trajectory.points)},
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), '<offline runner methods>', 'exec'), scope)
    return scope


class _KinematicCartesianNode:
    """精确 1-to-1 SE(3) 运动学映射桩：q -> T_base_flange = T_ref @ se3_exp(S @ (q - q_ref))。

    利用真实 6-DOF 旋量映射，使 MoveIt 的 IK / FK / GetCartesianPath 全部输出真实几何矩阵，
    从而真实触发工具系直线精度、定心预旋转、恒速上限、防翻肘与碰撞复查。
    """

    def __init__(
        self,
        methods,
        T_ref: np.ndarray,
        q_ref: list[float],
        *,
        ik_jump_rad: float = 0.0,
        ik_fail: bool = False,
        cartesian_fraction: float = 1.0,
        fail_validity_on_call: int | None = None,
    ):
        self._m = methods
        self.T_ref = np.asarray(T_ref, dtype=np.float64)
        self.q_ref = np.asarray(q_ref, dtype=np.float64)
        # 6 轴到 SE(3) 局部旋量的可逆对角比例（1 rad 关节变化对应 0.25 m 平移或 0.5 rad 旋转）
        self.scale = np.array([0.25, 0.25, 0.25, 0.5, 0.5, 0.5], dtype=np.float64)
        self.ik_jump_rad = float(ik_jump_rad)
        self.ik_fail = bool(ik_fail)
        self.cartesian_fraction = float(cartesian_fraction)
        self.fail_validity_on_call = fail_validity_on_call

        self.args = SimpleNamespace(
            base_frame='base_link',
            group='arm',
            tip_link='tcp_link',
            expected_parent_frame='link6',
            joints=list(JOINT_NAMES),
            vel=0.05,
            acc=0.05,
        )
        self._assembly_cartesian = None
        self._cartesian_trajectories = {}
        self.service_calls = []
        self.validity_calls = 0

    def _q_from_T(self, T: np.ndarray) -> list[float]:
        twist = se3_log(np.linalg.inv(self.T_ref) @ np.asarray(T, dtype=np.float64))
        q = self.q_ref + twist / self.scale
        return q.tolist()

    def _assembly_fk(self, names, positions):
        ordered = np.array([float(positions[list(names).index(n)]) for n in JOINT_NAMES], dtype=np.float64)
        twist = (ordered - self.q_ref) * self.scale
        return self.T_ref @ se3_exp(twist)

    def compute_seeded_ik(self, pose_dict, seed_joints, *, gripper_width_m=None):
        if self.ik_fail:
            return False, _FakeMoveItErrorCodes.NO_IK_SOLUTION, []
        T_goal = _matrix_from_fake_pose(_fake_pose_matrix(pose_dict))
        q = self._q_from_T(T_goal)
        if abs(self.ik_jump_rad) > 0.0:
            # 模拟翻肘解：joint3 大跳变且在 URDF 限位内（或在合理范围）
            q[0] = float(seed_joints[0]) + self.ik_jump_rad
        return True, _FakeMoveItErrorCodes.SUCCESS, q

    def _call_service(self, kind, service, request):
        self.service_calls.append(service)
        if service == 'move_group/get_parameters':
            return SimpleNamespace(values=[SimpleNamespace(string_value=MINIMAL_URDF)])
        if service == 'check_state_validity':
            self.validity_calls += 1
            valid = self.fail_validity_on_call is None or self.validity_calls != self.fail_validity_on_call
            return SimpleNamespace(valid=valid)
        if service == 'compute_cartesian_path':
            q_start = [
                float(request.start_state.joint_state.position[request.start_state.joint_state.name.index(n)])
                for n in JOINT_NAMES
            ]
            T_start = self._assembly_fk(JOINT_NAMES, q_start)
            waypoints_T = [T_start] + [_matrix_from_fake_pose(wp) for wp in request.waypoints]
            points = []
            t_ns = 0
            # 为每段生成多点 SE(3) 测地插值轨迹（每步间隔 100 ms，满足 <= 0.1 rad 跳变）
            sub_steps = 8 if len(waypoints_T) == 2 else 3
            for seg_idx in range(len(waypoints_T) - 1):
                Ta = waypoints_T[seg_idx]
                Tb = waypoints_T[seg_idx + 1]
                rel = se3_log(np.linalg.inv(Ta) @ Tb)
                start_k = 0 if seg_idx == 0 else 1
                for k in range(start_k, sub_steps + 1):
                    alpha = float(k) / float(sub_steps)
                    Tk = Ta @ se3_exp(alpha * rel)
                    qk = self._q_from_T(Tk)
                    points.append(_FakePoint(qk, t_ns))
                    t_ns += 100_000_000  # 0.1 s
            return SimpleNamespace(
                error_code=SimpleNamespace(val=_FakeMoveItErrorCodes.SUCCESS),
                fraction=self.cartesian_fraction,
                solution=_FakeTrajectory(JOINT_NAMES, points),
            )
        raise AssertionError(f'未知服务调用: {service}')

    def _check_trajectory_state_validity(self, joints, gripper_width_m, *, label='装配直线'):
        return self._m['_check_trajectory_state_validity'](self, joints, gripper_width_m, label=label)

    def validate_assembly_goal(self, stage):
        return self._m['validate_assembly_goal'](self, stage)

    def _prepare_tool_frame_assembly_approach(self, stage, runtime, goal_matrix, approach):
        return self._m['_prepare_tool_frame_assembly_approach'](self, stage, runtime, goal_matrix, approach)

    def _prepare_tool_frame_assembly_retract(self, assembly, planning_gripper_width_m, retract_cfg):
        return self._m['_prepare_tool_frame_assembly_retract'](self, assembly, planning_gripper_width_m, retract_cfg)

    def prepare_assembly_approach(self, stage):
        return self._m['prepare_assembly_approach'](self, stage)

    def prepare_assembly_retract(self, assembly, planning_gripper_width_m):
        return self._m['prepare_assembly_retract'](self, assembly, planning_gripper_width_m)


# ---------------------------------------------------------------------------
# 1. 锚定 IK、防翻肘与工具系 link6 -Y 插入 / -Z 退刀测试
# ---------------------------------------------------------------------------

def test_tool_frame_approach_and_retract_arbitrary_tilted_pose(tmp_path):
    """任意三维倾斜姿态下：锚定 IK -> link6 -Y 30mm (<=10mm/s) 插入 -> link6 -Z 40mm (<=30mm/s) 退刀。"""
    methods = _load_runner_methods()
    fixture_path, T_slot_new, q_seed = _make_fixture_file(tmp_path, converged=True, pre_rotation_deg=0.0)
    stage = load_fixture_slot_stage(
        fixture_path, 'row0_col0', root=ROOT, expected_camera_serial='CV2C861000R6', require_converged=True
    )
    stage['planning_gripper_width_m'] = 0.0
    assert stage['joint_positions_rad'] is None

    # 设定轻微偏移后的实际新孔位关节解作为参考（与种子相差 ~4°，远小于 60° 门控）
    q_slot_new_ref = [v + 0.05 for v in q_seed]
    node = _KinematicCartesianNode(methods, T_slot_new, q_slot_new_ref)

    # 1) 锚定种子 IK + URDF/FK 校验
    runtime = node.validate_assembly_goal(stage)
    assert stage['joint_positions_rad'] == pytest.approx(q_slot_new_ref, abs=1e-6)
    assert runtime['max_joint_jump_deg'] < 5.0
    assert runtime['position_error_m'] < 1e-6

    # 2) 工具系 link6 -Y 恒速直线插入（pre_rotation_deg=0°）
    entry = node.prepare_assembly_approach(stage)
    assert isinstance(entry, dict)
    assert entry['name'] == 'assembly_entry'
    assert entry['kind'] == 'joint'
    assert stage['kind'] == 'cartesian_tool'
    assert stage['cartesian_check']['frame'] == 'link6'
    assert stage['cartesian_check']['axis'] == 'link6/y'
    assert stage['cartesian_check']['direction'] == -1
    assert stage['cartesian_check']['travel_m'] == pytest.approx(0.030, abs=1e-5)
    assert stage['cartesian_check']['max_speed_m_s'] <= 0.010 + 1e-9
    assert stage['cartesian_check']['collision_checked_points'] >= 2
    assert 'assembly' in node._cartesian_trajectories

    # 校验入口相对终点正好在 link6 +Y 30mm（而非 base_link Y！）
    T_entry_actual = np.asarray(entry['T_base_flange'], dtype=np.float64)
    rel_entry_local = np.linalg.inv(T_slot_new) @ T_entry_actual
    assert np.allclose(rel_entry_local[:3, 3], [0.0, 0.030, 0.0], atol=1e-4)
    # 确认在基座系中并非沿 base_link Y（因为姿态是三维倾斜的）
    base_delta = T_slot_new[:3, 3] - T_entry_actual[:3, 3]
    assert abs(base_delta[0]) > 0.005 or abs(base_delta[2]) > 0.005

    # 3) 工具系 link6 -Z 直线退刀（40 mm, <= 30 mm/s，松爪后规划）
    retract = node.prepare_assembly_retract(stage, planning_gripper_width_m=0.1)
    assert retract['name'] == 'assembly_retract'
    assert retract['kind'] == 'cartesian_tool'
    assert retract['retract_spec'] == {
        'frame_id': 'link6',
        'axis': 'z',
        'direction': -1,
        'distance_m': pytest.approx(0.040),
        'max_speed_m_s': pytest.approx(0.030),
    }
    assert retract['cartesian_check']['frame'] == 'link6'
    assert retract['cartesian_check']['axis'] == 'link6/z'
    assert retract['cartesian_check']['direction'] == -1
    assert retract['cartesian_check']['travel_m'] == pytest.approx(0.040, abs=1e-5)
    assert retract['cartesian_check']['max_speed_m_s'] <= 0.030 + 1e-9
    assert retract['cartesian_check']['collision_checked_points'] >= 2
    assert 'assembly_retract' in node._cartesian_trajectories

    T_retract_actual = np.asarray(retract['T_base_flange'], dtype=np.float64)
    rel_retract_local = np.linalg.inv(T_slot_new) @ T_retract_actual
    assert np.allclose(rel_retract_local[:3, 3], [0.0, 0.0, -0.040], atol=1e-4)


def test_tool_frame_approach_with_optional_pre_rotation_deg(tmp_path):
    """配置非零 pre_rotation_deg=5° 时：依次生成 assembly_entry -> assembly_rotate(link6) -> assembly(cartesian_tool)。"""
    methods = _load_runner_methods()
    fixture_path, T_slot_new, q_seed = _make_fixture_file(tmp_path, converged=True, pre_rotation_deg=5.0)
    stage = load_fixture_slot_stage(
        fixture_path, 'row0_col0', root=ROOT, expected_camera_serial='CV2C861000R6', require_converged=True
    )
    stage['planning_gripper_width_m'] = 0.0
    node = _KinematicCartesianNode(methods, T_slot_new, [v + 0.02 for v in q_seed])

    prepared = node.prepare_assembly_approach(stage)
    assert isinstance(prepared, list) and len(prepared) == 2
    entry, rotate = prepared
    assert entry['name'] == 'assembly_entry' and entry['kind'] == 'joint'
    assert rotate['name'] == 'assembly_rotate' and rotate['kind'] == 'cartesian_rot'
    assert rotate['rotation_spec']['frame_id'] == 'link6'
    assert rotate['rotation_spec']['axis'] == 'y'
    assert rotate['rotation_spec']['angle_deg'] == pytest.approx(5.0)
    assert stage['kind'] == 'cartesian_tool'
    assert stage['cartesian_check']['frame'] == 'link6'
    assert stage['cartesian_check']['travel_m'] == pytest.approx(0.030, abs=1e-4)
    assert 'assembly_rotate' in node._cartesian_trajectories
    assert 'assembly' in node._cartesian_trajectories


@pytest.mark.parametrize('fault', ['elbow_flip', 'ik_fail', 'partial_fraction', 'collision_invalid'])
def test_tool_frame_fail_closed_faults(tmp_path, fault):
    """翻肘 IK（>60°）、IK 无解、笛卡尔不完整（<1.0）与碰撞复查失败均须立即 Fail-Closed 抛出 ValueError。"""
    methods = _load_runner_methods()
    fixture_path, T_slot_new, q_seed = _make_fixture_file(tmp_path, converged=True)
    stage = load_fixture_slot_stage(
        fixture_path, 'row0_col0', root=ROOT, expected_camera_serial='CV2C861000R6', require_converged=True
    )
    stage['planning_gripper_width_m'] = 0.0

    kwargs = {}
    if fault == 'elbow_flip':
        kwargs['ik_jump_rad'] = math.radians(75.0)
    elif fault == 'ik_fail':
        kwargs['ik_fail'] = True
    elif fault == 'partial_fraction':
        kwargs['cartesian_fraction'] = 0.85
    elif fault == 'collision_invalid':
        kwargs['fail_validity_on_call'] = 3

    node = _KinematicCartesianNode(methods, T_slot_new, list(q_seed), **kwargs)
    with pytest.raises(ValueError):
        node.prepare_assembly_approach(stage)


# ---------------------------------------------------------------------------
# 2. main() 端到端离线编排：互斥校验、未归零阻断、plan-only、execute 与防篡改
# ---------------------------------------------------------------------------

def _load_offline_main(args, spec, fake_node_cls, saved, *, initialized=None):
    tree = ast.parse(RUNNER_PATH.read_text(encoding='utf-8'))
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {'run_motion_sequence', 'main'}]
    init_list = [] if initialized is None else initialized
    scope = {
        'parser': lambda: SimpleNamespace(parse_args=lambda: args),
        'sha256': sha256,
        'load_recognition': lambda path: (Path(path), {'camera_serial': 'CV2C861000R6', 'grasp_plans': []}),
        'build_motion_spec': lambda *a, **k: copy.deepcopy(spec),
        'load_assembly_target': load_assembly_target,
        'load_fixture_slot_stage': load_fixture_slot_stage,
        'load_start_pose': load_start_pose,
        'SignalHandlerOptions': SimpleNamespace(SIGTERM=2),
        'rclpy': SimpleNamespace(
            init=lambda **kw: init_list.append(True),
            try_shutdown=lambda: None,
        ),
        'WireMoveGroup': fake_node_cls,
        'ROOT': ROOT,
        'sys': sys,
        'datetime': datetime,
        'write_json_exclusive': lambda path, report: saved.append(copy.deepcopy(report)) or path,
    }
    exec(compile(ast.Module(body=funcs, type_ignores=[]), '<offline fixture main>', 'exec'), scope)
    return scope['main'], init_list


class _MainFixtureFakeNode:
    def __init__(self, args, spec, *, tamper_fixture_on=None):
        self.args = args
        self.spec = spec
        self._tamper_fixture_on = tamper_fixture_on
        self._motion_audit = MotionAudit()
        self._joint_positions = dict.fromkeys(JOINT_NAMES, 0.0)
        self.events = []

    def wait_ready(self, execute):
        pass

    def _require_parent_tip_identity(self):
        return {'parent_frame': 'link6', 'tip_link': 'tcp_link', 'translation_m': [0, 0, 0], 'rotation_rad': 0.0}

    def _require_safe_diagnostics(self):
        pass

    def validate_assembly_goal(self, stage):
        if stage.get('joint_positions_rad') is None:
            stage['joint_positions_rad'] = list(stage['seed_joint_positions_rad'])
        return {'ok': True, 'T_base_flange_model': stage['T_base_flange']}

    def validate_start_pose_goal(self, stage):
        return {'ok': True}

    def prepare_assembly_approach(self, stage):
        stage['kind'] = 'cartesian_tool'
        return {
            'name': 'assembly_entry',
            'kind': 'joint',
            'pose': stage['entry_pose'],
            'T_base_flange': stage['T_base_flange_entry'],
            'joint_names': list(JOINT_NAMES),
            'joint_positions_rad': list(stage['joint_positions_rad']),
            'planning_gripper_width_m': stage.get('planning_gripper_width_m', 0.0),
        }

    def prepare_assembly_retract(self, assembly, width):
        return {
            'name': 'assembly_retract',
            'kind': 'cartesian_tool',
            'pose': assembly['retract_pose'],
            'T_base_flange': assembly['T_base_flange_retract'],
            'joint_names': list(JOINT_NAMES),
            'joint_positions_rad': list(assembly['joint_positions_rad']),
            'planning_gripper_width_m': width,
            'retract_spec': {
                'frame_id': 'link6',
                'axis': 'z',
                'direction': -1,
                'distance_m': 0.040,
                'max_speed_m_s': 0.030,
            },
        }

    def command_gripper(self, width, effort, expect_open=False):
        self.events.append('open' if expect_open else 'close')
        return {'commanded_width_m': width, 'expect_open': expect_open}

    def plan_or_execute(self, name, stage, plan_only, start=None, is_diff=True):
        self.events.append(name)
        if self._tamper_fixture_on == name:
            p = Path(self.args.assembly_fixture)
            data = json.loads(p.read_text(encoding='utf-8'))
            data['latest_homing']['mean_corner_error_px'] = 0.77
            p.write_text(json.dumps(data, indent=2), encoding='utf-8')
        return {'name': name, 'ok': True, 'plan_only': plan_only, 'final_joint_positions': [0.1] * 6}

    def wait_actual_pose(self, name, pose):
        return {'name': name}

    def wait_assembly_arrival(self, stage):
        return {'stable_duration_s': 0.5}

    def wait_start_pose_arrival(self, stage):
        return {'stable_duration_s': 0.5}

    def require_held_gripper(self):
        return {'width_m': 0.0}

    def destroy_node(self):
        pass


def _base_spec():
    return {
        'execution_allowed': True,
        'execution_blockers': [],
        'candidate_id': 'C1',
        'camera_serial': 'CV2C861000R6',
        'warnings': [],
        'gripper': {'open_width_m': 0.1, 'close_width_m': 0.0, 'force_n': 1.0},
        'stages': [
            {'name': 'pregrasp', 'pose': {}},
            {'name': 'grasp', 'pose': {}},
            {'name': 'lift', 'pose': {}},
        ],
    }


@pytest.mark.parametrize('case', ['mutual_exclusion', 'unhomed_fixture', 'wrong_serial', 'bad_slot'])
def test_main_rejects_invalid_fixture_configs_before_ros_init(tmp_path, case):
    rec = tmp_path / 'recognition.json'
    rec.write_text('{}', encoding='utf-8')
    start_file = _make_start_pose_file(tmp_path)
    fixture_path, _, _ = _make_fixture_file(
        tmp_path,
        converged=(case != 'unhomed_fixture'),
        camera_serial=('OTHER_SERIAL' if case == 'wrong_serial' else 'CV2C861000R6'),
    )
    args = SimpleNamespace(
        report=None,
        recognition=rec,
        candidate_id='C1',
        base_frame='base_link',
        tip_link='tcp_link',
        expected_parent_frame='link6',
        binding=tmp_path / 'binding.json',
        allow_nominal_urdf_tool=False,
        execute=False,
        joints=list(JOINT_NAMES),
        assembly_target=(ROOT / 'configs/wire_assembly_fixed_20261106.json' if case == 'mutual_exclusion' else None),
        assembly_fixture=fixture_path,
        slot=('missing_slot' if case == 'bad_slot' else 'row0_col0'),
        release_after_assembly=True,
        return_to_start=True,
        start_pose=start_file,
    )
    saved = []
    main_fn, initialized = _load_offline_main(args, _base_spec(), _MainFixtureFakeNode, saved)
    assert main_fn() == 2
    assert not initialized
    assert not saved


@pytest.mark.parametrize('execute', [False, True])
def test_main_fixture_end_to_end_plan_only_and_execute(tmp_path, execute):
    rec = tmp_path / 'recognition.json'
    rec.write_text('{}', encoding='utf-8')
    start_file = _make_start_pose_file(tmp_path)
    fixture_path, _, _ = _make_fixture_file(tmp_path, converged=True)
    report_path = tmp_path / f'report_{"exec" if execute else "plan"}.json'

    args = SimpleNamespace(
        report=report_path,
        recognition=rec,
        candidate_id='C1',
        base_frame='base_link',
        tip_link='tcp_link',
        expected_parent_frame='link6',
        binding=tmp_path / 'binding.json',
        allow_nominal_urdf_tool=False,
        execute=execute,
        joints=list(JOINT_NAMES),
        assembly_target=None,
        assembly_fixture=fixture_path,
        slot='row0_col0',
        release_after_assembly=True,
        return_to_start=True,
        start_pose=start_file,
    )
    created = []

    def _factory(a, s):
        n = _MainFixtureFakeNode(a, s)
        created.append(n)
        return n

    saved = []
    main_fn, initialized = _load_offline_main(args, _base_spec(), _factory, saved)
    assert main_fn() == 0
    assert initialized == [True]
    assert len(saved) == 1
    rep = saved[0]
    assert rep['status'] == ('executed' if execute else 'planned_only')
    assert rep['source_assembly_fixture'] == str(fixture_path.resolve())
    assert rep['assembly_slot_id'] == 'row0_col0'

    node = created[0]
    if execute:
        assert node.events == [
            'open', 'pregrasp', 'grasp', 'close', 'lift',
            'assembly_entry', 'assembly', 'open', 'assembly_retract', 'return_start',
        ]
    else:
        assert node.events == [
            'pregrasp', 'grasp', 'lift', 'assembly_entry', 'assembly', 'assembly_retract', 'return_start',
        ]
        assert rep['physical_motion_performed'] is False


def test_main_aborts_if_fixture_file_tampered_mid_session(tmp_path):
    rec = tmp_path / 'recognition.json'
    rec.write_text('{}', encoding='utf-8')
    start_file = _make_start_pose_file(tmp_path)
    fixture_path, _, _ = _make_fixture_file(tmp_path, converged=True)
    report_path = tmp_path / 'report_tamper.json'

    args = SimpleNamespace(
        report=report_path,
        recognition=rec,
        candidate_id='C1',
        base_frame='base_link',
        tip_link='tcp_link',
        expected_parent_frame='link6',
        binding=tmp_path / 'binding.json',
        allow_nominal_urdf_tool=False,
        execute=True,
        joints=list(JOINT_NAMES),
        assembly_target=None,
        assembly_fixture=fixture_path,
        slot='row0_col0',
        release_after_assembly=True,
        return_to_start=True,
        start_pose=start_file,
    )
    saved = []
    main_fn, _ = _load_offline_main(
        args,
        _base_spec(),
        lambda a, s: _MainFixtureFakeNode(a, s, tamper_fixture_on='lift'),
        saved,
    )
    assert main_fn() == 2
    assert saved[0]['status'] == 'failed'
    assert '改变' in saved[0]['error']


# ---------------------------------------------------------------------------
# 3. Shell 入口与真实工位配置非破坏性检查
# ---------------------------------------------------------------------------

def test_run_auto_wire_grasp_sh_syntax_and_fixture_arg_guards():
    syntax = subprocess.run(['bash', '-n', str(AUTO_SH_PATH)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    help_res = subprocess.run(['bash', str(AUTO_SH_PATH), '--help'], capture_output=True, text=True, check=False)
    assert help_res.returncode == 0
    assert '--assembly-fixture' in help_res.stdout
    assert '--slot' in help_res.stdout

    # 互斥参数拦截测试
    for bad_args in [
        ['--assembly-fixture', 'configs/assembly_fixtures/fixture_left.json', '--assembly-target', 'configs/wire_assembly_fixed_20261106.json'],
        ['--assembly-fixture', 'configs/assembly_fixtures/fixture_left.json', '--no-assembly'],
        ['--slot', 'row0_col0'],
    ]:
        res = subprocess.run(['bash', str(AUTO_SH_PATH), *bad_args], capture_output=True, text=True, check=False)
        assert res.returncode == 2, f'期望互斥报错但返回 {res.returncode}: {bad_args}'


def test_real_fixture_left_file_schema_smoke_if_present():
    real_fixture = ROOT / 'configs/assembly_fixtures/fixture_left.json'
    if not real_fixture.is_file():
        pytest.skip('现场未建档 fixture_left.json')
    loaded = load_assembly_fixture(real_fixture, root=ROOT, require_converged=False)
    assert loaded['fixture_id'] == 'fixture_left'
    assert 'row0_col0' in loaded['slots']
    ins = loaded['slots']['row0_col0']['insertion']
    assert (ins['approach_frame'], ins['approach_axis'], ins['approach_direction']) == ('link6', 'y', -1)
    assert (ins['retract_frame'], ins['retract_axis'], ins['retract_direction']) == ('link6', 'z', -1)
