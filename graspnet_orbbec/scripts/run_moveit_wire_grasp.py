#!/usr/bin/env python3
"""将视觉基座坐标交给官方MoveIt规划；默认只规划，--execute才允许真机动作。"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm.moveit_wire_adapter import (build_motion_spec, flip_parallel_jaw_stages_180,
                                     load_recognition, write_json_exclusive)
from arm.handeye_bridge import sha256
from arm.feedback_safety import MotionAudit, update_joints, require_joints
from arm.assembly_target import (apply_base_y_rotation, flange_lever_bounds, limit_flange_speed,
                                 limit_rotation_speed, load_assembly_target,
                                 validate_runtime_assembly, validate_y_approach,
                                 validate_y_rotation)
from arm.assembly_fixture import (apply_tool_axis_rotation, compute_tool_axis_entry_pose,
                                  compute_tool_axis_retract_pose, load_fixture_slot_stage,
                                  validate_anchor_ik_solution, validate_cartesian_geodesic_motion,
                                  validate_joint_trajectory_monotonic, validate_tool_axis_approach,
                                  validate_tool_axis_rotation)
from arm.start_pose import (DEFAULT_START_POSE_RELPATH, load_start_pose,
                            validate_runtime_start_pose)
from arm.grasp_angle import closing_angle_deg, CLOSING_MIN_DEG
from arm.moveit_wire_adapter import transform_to_pose

import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration as RosDuration
from control_msgs.action import FollowJointTrajectory
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.action import MoveGroup, ExecuteTrajectory
from moveit_msgs.msg import (
    BoundingVolume,
    Constraints,
    JointConstraint,
    MoveItErrorCodes,
    OrientationConstraint,
    PositionConstraint,
    RobotState,
)
from moveit_msgs.srv import GetPositionFK, GetPositionIK, GetCartesianPath, GetStateValidity
from rcl_interfaces.srv import GetParameters
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_srvs.srv import SetBool
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from rosidl_runtime_py.convert import message_to_ordereddict


DEFAULT_JOINTS = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']


def parser():
    node = argparse.ArgumentParser(description=__doc__)
    node.add_argument('--recognition', type=Path, required=True)
    node.add_argument('--binding', type=Path, default=ROOT/'configs/wire_handeye_00R6.json',
                      help='入口独立指定冻结标定，不从recognition选择')
    node.add_argument('--candidate-id')
    node.add_argument('--namespace', default='/piper_x')
    node.add_argument('--group', default='arm')
    node.add_argument('--base-frame', default='base_link')
    node.add_argument('--tip-link', default='tcp_link')
    node.add_argument('--expected-parent-frame', default='link6')
    node.add_argument('--joint-state-topic', default='feedback/joint_states')
    node.add_argument('--tcp-pose-topic', default='feedback/tcp_pose')
    node.add_argument('--control-topic', default='control/joint_states')
    node.add_argument('--gate-service', default='control_enable')
    node.add_argument('--arm-status-topic', default='feedback/arm_status')
    node.add_argument('--motor-status-topic', default='feedback/motor_status')
    node.add_argument('--gripper-status-topic', default='feedback/gripper_status')
    node.add_argument('--joints', nargs='+', default=DEFAULT_JOINTS)
    node.add_argument('--vel', type=float, default=0.05, help='MoveIt速度缩放，最大0.10')
    node.add_argument('--acc', type=float, default=0.05, help='MoveIt加速度缩放，最大0.10')
    node.add_argument('--planning-time', type=float, default=10.0)
    node.add_argument('--planning-attempts', type=int, default=8)
    node.add_argument('--goal-timeout', type=float, default=120.0)
    node.add_argument('--arrival-timeout', type=float, default=20.0)
    node.add_argument('--feedback-timeout', type=float, default=20.0)
    node.add_argument('--position-tolerance-m', type=float, default=0.003)
    node.add_argument('--orientation-tolerance-rad', type=float, default=0.05)
    node.add_argument('--arrival-position-tolerance-m', type=float, default=0.01)
    node.add_argument('--arrival-orientation-tolerance-rad', type=float, default=0.10)
    node.add_argument('--arrival-joint-tolerance-rad', type=float, default=0.02,
                      help='装配六轴到位容差；Y轴末段稳定验收额外收紧至最多0.005rad')
    node.add_argument('--assembly-target', type=Path,
                      help='显式追加固定装配关节目标（Schema v1）；抬升后保持夹持并转移，默认不自动松爪')
    node.add_argument('--assembly-fixture', type=Path,
                      help='显式指定已完成视觉归零收敛的工位配置文件（Schema v2，与 --assembly-target 互斥）')
    node.add_argument('--slot', default='row0_col0',
                      help='Schema v2 工位目标孔位 ID（默认 row0_col0，仅与 --assembly-fixture 同用）')
    node.add_argument('--release-after-assembly', action='store_true',
                      help='到达装配目标并验收后自动松开夹爪；必须同时提供 --assembly-target 或 --assembly-fixture')
    node.add_argument('--return-to-start', action='store_true',
                      help='装配完成后先直线退刀再回开始位置；必须提供带final_approach的装配目标与有效的--start-pose')
    node.add_argument('--start-pose', type=Path, default=ROOT/DEFAULT_START_POSE_RELPATH,
                      help=f'开始/待命位置配置文件（默认 {DEFAULT_START_POSE_RELPATH}）')
    node.add_argument(
        '--allow-nominal-urdf-tool',
        action='store_true',
        help='用户显式授权按URDF名义工具参数执行；不表示该TCP已实测',
    )
    node.add_argument('--execute', action='store_true', help='执行抓取；指定装配目标时抬升后继续转移')
    node.add_argument('--no-daemon', action='store_true', help='禁用常驻 MoveIt 守护，强制冷启动 ROS 2 进程')
    node.add_argument('--report', type=Path, help='完整报告输出路径；默认写入新的时间戳目录')
    return node


def namespaced(namespace, topic):
    prefix = namespace.strip('/')
    suffix = topic.strip('/')
    return f'/{prefix}/{suffix}' if prefix else f'/{suffix}'


def resolved(namespace, topic):
    return topic if topic.startswith('/') else namespaced(namespace, topic)


def matrix_from_parts(position, orientation):
    q = np.array([orientation.x, orientation.y, orientation.z, orientation.w], dtype=float)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError('反馈四元数无效')
    x, y, z, w = q / norm
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = [position.x, position.y, position.z]
    return transform


def matrix_from_pose(pose):
    return matrix_from_parts(pose.position, pose.orientation)


def matrix_from_transform(transform):
    return matrix_from_parts(transform.translation, transform.rotation)


def pose_matrix(value):
    position = value['position']
    orientation = value['orientation']
    pose = Pose()
    pose.position.x = position['x']
    pose.position.y = position['y']
    pose.position.z = position['z']
    pose.orientation.x = orientation['x']
    pose.orientation.y = orientation['y']
    pose.orientation.z = orientation['z']
    pose.orientation.w = orientation['w']
    return pose


def rotation_angle(left, right):
    relative = left.T @ right
    return math.acos(float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)))


def diagnostic_level(value):
    # Humble的本机绑定可能把uint8 level暴露成单字节bytes。
    if isinstance(value, (bytes, bytearray)):
        return int(value[0])
    return int(value)


def validate_cartesian_trajectory(solution, stage, *, label='装配笛卡尔轨迹', expected_start_positions=None):
    trajectory = copy.deepcopy(solution)
    joints = trajectory.joint_trajectory
    if (set(joints.joint_names) != set(stage['joint_names']) or len(joints.points) < 2
            or trajectory.multi_dof_joint_trajectory.points):
        raise ValueError(f'{label}需要完整六轴和至少两个轨迹点')
    times = [p.time_from_start.sec*10**9+p.time_from_start.nanosec for p in joints.points]
    if times[0] != 0 or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError(f'{label}缺少有效递增时间戳')
    previous = None
    for point in joints.points:
        if len(point.positions) != 6 or not np.isfinite(point.positions).all():
            raise ValueError(f'{label}关节值无效')
        for vector in (point.velocities, point.accelerations, point.effort):
            if vector and (len(vector) != 6 or not np.isfinite(vector).all()):
                raise ValueError(f'{label}导数无效')
        if previous is not None and np.max(np.abs(np.array(point.positions)-previous)) > 0.1:
            raise ValueError(f'{label}存在大于0.1rad的关节跳变')
        previous = np.array(point.positions)
    start_ref = stage['joint_positions_rad'] if expected_start_positions is None else expected_start_positions
    expected = [start_ref[stage['joint_names'].index(n)] for n in joints.joint_names]
    if np.max(np.abs(np.array(joints.points[0].positions)-expected)) > 1e-6:
        raise ValueError(f'{label}起点不是预期的六轴构型')
    for point in joints.points:
        point.effort = []
    return trajectory, times


def reverse_cartesian_trajectory(solution, stage):
    trajectory, times = validate_cartesian_trajectory(solution, stage, label='装配笛卡尔轨迹')
    joints = trajectory.joint_trajectory
    for point, ns in zip(joints.points, times):
        point.time_from_start.sec, point.time_from_start.nanosec = divmod(times[-1]-ns, 10**9)
        point.velocities = [-v for v in point.velocities]
        point.effort = []
    joints.points = list(reversed(joints.points))
    return trajectory


class WireMoveGroup(Node):
    def __init__(self, args, spec):
        super().__init__('wire_moveit_pose_adapter')
        self.args = args
        self.spec = spec
        self._joint_positions = {}
        self._tcp_pose = None
        self._joint_seen_at = {}
        self._motion_audit = MotionAudit()
        self._tcp_seen_at = 0.0
        self._diagnostics = {}
        self._diagnostic_seen_at = {}
        self._move = ActionClient(self, MoveGroup, namespaced(args.namespace, 'move_action'))
        self._execute_trajectory = ActionClient(self, ExecuteTrajectory,
                                                namespaced(args.namespace, 'execute_trajectory'))
        self._assembly_cartesian = None
        self._cartesian_trajectories = {}
        self._gripper_action = ActionClient(
            self,
            FollowJointTrajectory,
            namespaced(args.namespace, 'gripper_controller/follow_joint_trajectory'),
        )
        self._gate = self.create_client(SetBool, resolved(args.namespace, args.gate_service))
        # 官方实机驱动持续发布volatile；mock的broadcaster只缓存transient-local首帧。
        joint_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        joint_live_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._joint_qos = joint_qos
        self._joint_sub = self.create_subscription(
            JointState, resolved(args.namespace, args.joint_state_topic), self._joint_callback, joint_live_qos
        )
        self.create_subscription(
            PoseStamped, resolved(args.namespace, args.tcp_pose_topic), self._tcp_callback, 10
        )
        status_topics = {
            'arm_status': args.arm_status_topic,
            'motor_status': args.motor_status_topic,
            'gripper_status': args.gripper_status_topic,
        }
        for name, topic in status_topics.items():
            self.create_subscription(
                DiagnosticArray,
                resolved(args.namespace, topic),
                lambda msg, key=name: self._diagnostic_callback(key, msg),
                10,
            )
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._service_clients = {}
        self._cached_urdf = None
        self._cached_assembly_runtime = None
        self._cancel_event = None

    def reset_for_job(self, args, spec, *, cancel_event=None):
        """常驻守护复用节点前重置单次任务状态；保留话题订阅、TF 缓冲与持久化服务客户端。"""
        self.args = args
        self.spec = spec
        self._motion_audit = MotionAudit()
        self._assembly_cartesian = None
        self._cartesian_trajectories = {}
        self._cached_assembly_runtime = None
        self._cancel_event = cancel_event

    def destroy_node(self):
        for client in list(getattr(self, '_service_clients', {}).values()):
            try:
                self.destroy_client(client)
            except Exception:
                pass
        if hasattr(self, '_service_clients'):
            self._service_clients.clear()
        return super().destroy_node()

    def _sample_time(self, message):
        # 驱动的 header 使用采样时间；转到单调时钟后，重发旧包不会延长有效期。
        stamp = Time.from_msg(message.header.stamp).nanoseconds
        age = (self.get_clock().now().nanoseconds - stamp) * 1e-9
        if stamp <= 0 or age < 0:
            return -math.inf
        return time.monotonic() - age

    def _joint_callback(self, message):
        before = dict(self._joint_positions)
        update_joints(self._joint_positions, self._joint_seen_at, message.name, message.position, self._sample_time(message))
        fresh = {name: self._joint_positions[name] for name in message.name
                 if name in self._joint_positions and time.monotonic() - self._joint_seen_at[name] <= 2.5}
        self._motion_audit.observe(before, fresh)

    def _require_joint_feedback(self, names=None):
        require_joints(self._joint_positions, self._joint_seen_at,
                       self.args.joints if names is None else names, time.monotonic())

    def _tcp_callback(self, message):
        self._tcp_pose = message.pose
        self._tcp_seen_at = self._sample_time(message)

    def _diagnostic_callback(self, name, message):
        self._diagnostics[name] = [
            {
                'name': status.name,
                'level': diagnostic_level(status.level),
                'message': status.message,
                'values': {item.key: item.value for item in status.values},
            }
            for status in message.status
        ]
        self._diagnostic_seen_at[name] = self._sample_time(message)

    def _spin_for(self, seconds, predicate=None, *, check_cancel=True):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if check_cancel:
                ev = getattr(self, '_cancel_event', None)
                if ev is not None and ev.is_set():
                    raise KeyboardInterrupt('操作者取消任务')
            rclpy.spin_once(self, timeout_sec=0.05)
            if predicate is not None and predicate():
                return True
        if check_cancel:
            ev = getattr(self, '_cancel_event', None)
            if ev is not None and ev.is_set():
                raise KeyboardInterrupt('操作者取消任务')
        return predicate() if predicate is not None else True

    def _wait_joint_feedback(self):
        def complete():
            now = time.monotonic()
            return all(joint in self._joint_positions and now - self._joint_seen_at[joint] <= 2.5
                       for joint in self.args.joints)

        started = time.monotonic()
        initial_wait = min(2.0, self.args.feedback_timeout)
        if self._spin_for(initial_wait, complete):
            return True
        # 保留实机 volatile 订阅，让慢启动的驱动在剩余等待时间内仍能匹配。
        self._joint_cached_sub = self.create_subscription(
            JointState,
            resolved(self.args.namespace, self.args.joint_state_topic),
            self._joint_callback,
            self._joint_qos,
        )
        remaining = max(0.0, self.args.feedback_timeout - (time.monotonic() - started))
        return self._spin_for(remaining, complete)

    def wait_ready(self, execute):
        if self.args.vel <= 0 or self.args.vel > 0.10 or self.args.acc <= 0 or self.args.acc > 0.10:
            raise ValueError('速度/加速度缩放必须在(0,0.10]内')
        if self.args.position_tolerance_m <= 0 or self.args.position_tolerance_m > 0.01:
            raise ValueError('位置容差必须在(0,10mm]内')
        if self.args.orientation_tolerance_rad <= 0 or self.args.orientation_tolerance_rad > 0.15:
            raise ValueError('姿态容差必须在(0,0.15rad]内')
        if self.args.arrival_position_tolerance_m <= 0 or self.args.arrival_position_tolerance_m > 0.02:
            raise ValueError('执行后位置验收容差必须在(0,20mm]内')
        if (self.args.arrival_orientation_tolerance_rad <= 0
                or self.args.arrival_orientation_tolerance_rad > 0.15):
            raise ValueError('执行后姿态验收容差必须在(0,0.15rad]内')
        if not 0 < self.args.arrival_joint_tolerance_rad <= 0.05:
            raise ValueError('装配关节到位容差必须在(0,0.05rad]内')
        if not self._wait_joint_feedback():
            missing = [joint for joint in self.args.joints if joint not in self._joint_positions]
            raise RuntimeError(f'未收到完整真实关节反馈，缺少{missing}')
        self._require_joint_feedback()
        if not self._move.wait_for_server(timeout_sec=self.args.feedback_timeout):
            raise RuntimeError(f'MoveGroup Action未就绪：{namespaced(self.args.namespace, "move_action")}')
        self._require_parent_tip_identity()
        if not execute:
            return
        if not self.spec.get('execution_allowed'):
            raise ValueError('视觉目标只允许规划，真机执行阻断：' + ', '.join(self.spec['execution_blockers']))
        if not self._spin_for(5.0, lambda: self._tcp_pose is not None):
            raise RuntimeError('未收到真实TCP位姿反馈')
        if time.monotonic() - self._tcp_seen_at > 2.5:
            raise ValueError('真实TCP位姿反馈陈旧')
        required = ('arm_status', 'motor_status', 'gripper_status')
        if not self._spin_for(5.0, lambda: all(name in self._diagnostics for name in required)):
            missing = [name for name in required if name not in self._diagnostics]
            raise RuntimeError(f'未收到完整安全诊断：{missing}')
        self._require_safe_diagnostics()

    def _require_parent_tip_identity(self):
        deadline = time.monotonic() + 5.0
        error = None
        while time.monotonic() < deadline:
            try:
                transform = self._tf_buffer.lookup_transform(
                    self.args.expected_parent_frame, self.args.tip_link, Time()
                ).transform
                matrix = matrix_from_transform(transform)
                position_error = float(np.linalg.norm(matrix[:3, 3]))
                angle_error = rotation_angle(np.eye(3), matrix[:3, :3])
                if (position_error > self.spec['parent_to_tip_max_position_error_m']
                        or angle_error > self.spec['parent_to_tip_max_rotation_error_rad']):
                    raise ValueError(
                        f'MoveIt末端{self.args.expected_parent_frame}->{self.args.tip_link}非单位偏置：'
                        f'{position_error * 1000:.2f}mm/{math.degrees(angle_error):.2f}deg；'
                        '视觉输出是法兰目标，请用tcp_offset:=0启动或转换目标'
                    )
                return {
                    'parent_frame': self.args.expected_parent_frame,
                    'tip_link': self.args.tip_link,
                    'translation_m': matrix[:3, 3].tolist(),
                    'rotation_rad': angle_error,
                }
            except Exception as exc:  # TF 可能尚未完成首帧
                error = exc
                rclpy.spin_once(self, timeout_sec=0.1)
        raise RuntimeError(f'无法验证MoveIt末端坐标偏置：{error}')

    def _require_safe_diagnostics(self):
        now = time.monotonic()
        for name in ('arm_status', 'motor_status', 'gripper_status'):
            if now - self._diagnostic_seen_at.get(name, 0.0) > 2.5:
                raise ValueError(f'{name}反馈陈旧')
            statuses = self._diagnostics[name]
            if not statuses:
                raise ValueError(f'{name}没有诊断条目')
            ok_level = diagnostic_level(DiagnosticStatus.OK)
            if any(status['level'] != ok_level for status in statuses):
                details = [
                    f"{status['name']}: {status['message']}"
                    for status in statuses if status['level'] != ok_level
                ]
                raise ValueError(f'{name}报告非OK状态：' + '; '.join(details))
        expected = {'arm_status': ['arm'], 'motor_status': DEFAULT_JOINTS, 'gripper_status': ['gripper']}
        for topic, names in expected.items():
            if sorted(s['name'] for s in self._diagnostics[topic]) != sorted(names):
                raise ValueError(f'{topic}诊断条目缺失、重复或名称错误')
        arm = self._diagnostics['arm_status'][0]['values']
        if arm.get('teach_status') not in ('0', '2', '6'):
            raise ValueError('示教状态缺失或仍在记录/回放')
        if arm.get('ctrl_mode') not in ('0', '1'):
            raise ValueError(f"当前控制模式不适合MoveIt执行：ctrl_mode={arm.get('ctrl_mode')}")
        if arm.get('arm_status') != '0':
            raise ValueError(f"机械臂状态非待机：arm_status={arm.get('arm_status')}")
        for status in self._diagnostics['motor_status']:
            if status['values'].get('enabled') != 'true':
                raise ValueError(f"{status['name']}未使能；本程序不会自动使能")
        gripper = self._diagnostics['gripper_status'][0]['values']
        if gripper.get('driver_enable_status') != 'true':
            raise ValueError('夹爪未使能；本程序不会自动使能')

    def _goal(self, stage, plan_only, start_positions=None, start_is_diff=True, *, use_virtual_gripper=None):
        args = self.args
        constraints = Constraints()
        frame_id = self.spec['frame_id']
        target_pose = stage['pose']

        position = PositionConstraint()
        position.header.frame_id = frame_id
        position.link_name = self.spec['tip_link']
        position.target_point_offset.x = 0.0
        position.target_point_offset.y = 0.0
        position.target_point_offset.z = 0.0
        sphere = SolidPrimitive()
        sphere.type = SolidPrimitive.SPHERE
        sphere.dimensions = [args.position_tolerance_m]
        position.constraint_region = BoundingVolume()
        position.constraint_region.primitives.append(sphere)
        primitive_pose = pose_matrix(target_pose)
        primitive_pose.orientation.x = 0.0
        primitive_pose.orientation.y = 0.0
        primitive_pose.orientation.z = 0.0
        primitive_pose.orientation.w = 1.0
        position.constraint_region.primitive_poses.append(primitive_pose)
        position.weight = 1.0
        constraints.position_constraints.append(position)

        orientation = OrientationConstraint()
        orientation.header.frame_id = frame_id
        orientation.link_name = self.spec['tip_link']
        orientation.orientation = pose_matrix(target_pose).orientation
        orientation.absolute_x_axis_tolerance = args.orientation_tolerance_rad
        orientation.absolute_y_axis_tolerance = args.orientation_tolerance_rad
        orientation.absolute_z_axis_tolerance = args.orientation_tolerance_rad
        orientation.parameterization = OrientationConstraint.ROTATION_VECTOR
        orientation.weight = 1.0
        constraints.orientation_constraints.append(orientation)

        if stage.get('kind') == 'joint':
            # 固定关节构型才能复现示教姿态，避免位姿逆解切换到另一套关节解。
            constraints = Constraints()
            for name, value in zip(stage['joint_names'], stage['joint_positions_rad']):
                joint = JointConstraint()
                joint.joint_name = name
                joint.position = float(value)
                joint.tolerance_above = joint.tolerance_below = stage['joint_goal_tolerance_rad']
                joint.weight = 1.0
                constraints.joint_constraints.append(joint)

        goal = MoveGroup.Goal()
        goal.request.group_name = args.group
        if stage.get('name') == 'grasp':
            # LIN 从预抓取末态沿笛卡尔直线到夹持点，禁止退回自由关节路径。
            goal.request.pipeline_id = 'pilz_industrial_motion_planner'
            goal.request.planner_id = 'LIN'
        elif stage.get('pipeline_id'):
            goal.request.pipeline_id = str(stage['pipeline_id'])
            if stage.get('planner_id'):
                goal.request.planner_id = str(stage['planner_id'])
        elif stage.get('kind') == 'joint':
            # 固定六轴关节目标强制使用确定性同步梯形插补 Pilz PTP，杜绝 OMPL 随机采样绕路甩臂。
            goal.request.pipeline_id = 'pilz_industrial_motion_planner'
            goal.request.planner_id = 'PTP'
        else:
            goal.request.pipeline_id = 'ompl'
        goal.request.goal_constraints = [constraints]
        goal.request.num_planning_attempts = args.planning_attempts
        goal.request.allowed_planning_time = args.planning_time
        goal.request.max_velocity_scaling_factor = args.vel
        goal.request.max_acceleration_scaling_factor = args.acc
        goal.request.start_state = RobotState()
        goal.request.start_state.is_diff = start_is_diff
        if start_positions is not None:
            goal.request.start_state.joint_state.name = list(args.joints)
            goal.request.start_state.joint_state.position = [float(value) for value in start_positions]
        apply_virtual_gripper = plan_only if use_virtual_gripper is None else bool(use_virtual_gripper)
        if apply_virtual_gripper:
            if stage.get('name') in ('pregrasp', 'grasp'):
                width = self.spec['gripper']['open_width_m']
            else:
                width = stage.get('planning_gripper_width_m')
            if width is not None:
                goal.request.start_state.joint_state.name.append('gripper')
                goal.request.start_state.joint_state.position.append(width)
        goal.planning_options.plan_only = plan_only
        goal.planning_options.look_around = False
        goal.planning_options.replan = False
        goal.planning_options.planning_scene_diff.is_diff = True
        return goal

    def plan_or_execute(self, name, stage, plan_only, start_positions=None, start_is_diff=True):
        self._require_joint_feedback()
        if stage.get('kind') in ('cartesian_y', 'cartesian_tool', 'cartesian_rot'):
            return self.plan_or_execute_cartesian(stage, plan_only, start_positions)
        started = time.monotonic()
        is_joint_stage = stage.get('kind') == 'joint'
        # 固定关节目标先纯规划并校验单调无绕路，再单独下发 ExecuteTrajectory，确保异常轨迹绝不上真机。
        if is_joint_stage:
            goal = self._goal(
                stage,
                True,
                start_positions,
                start_is_diff,
                use_virtual_gripper=plan_only,
            )
        else:
            goal = self._goal(stage, plan_only, start_positions, start_is_diff)
        if not plan_only:
            self._require_safe_diagnostics()
        send_future = self._move.send_goal_async(goal)
        if not self._spin_for(10.0, send_future.done):
            raise RuntimeError(f'{name}发送超时')
        handle = send_future.result()
        if handle is None or not handle.accepted:
            raise RuntimeError(f'{name}目标未被MoveGroup接受')
        wrapped = self._action_result(handle, self.args.goal_timeout, name, monitor=not plan_only)
        if (wrapped.status != GoalStatus.STATUS_SUCCEEDED
                or wrapped.result.error_code.val != MoveItErrorCodes.SUCCESS):
            raise RuntimeError(
                f'{name}失败：status={wrapped.status}, '
                f'error_code={wrapped.result.error_code.val}'
            )
        trajectory = wrapped.result.planned_trajectory.joint_trajectory
        if not trajectory.points:
            raise RuntimeError(f'{name}返回空轨迹')
        final_positions = list(trajectory.points[-1].positions)
        if len(final_positions) != len(trajectory.joint_names):
            raise RuntimeError(f'{name}轨迹末点关节数不一致')
        final_positions = [final_positions[trajectory.joint_names.index(joint)]
                           for joint in self.args.joints]
        monotonic_check = None
        if is_joint_stage:
            goal_tol = float(stage.get('joint_goal_tolerance_rad', 0.001))
            monotonic_check = validate_joint_trajectory_monotonic(
                trajectory.joint_names,
                [p.positions for p in trajectory.points],
                stage.get('joint_positions_rad'),
                expected_names=self.args.joints,
                max_goal_error_rad=max(0.02, goal_tol * 2.0),
                label=name,
            )
            if not plan_only:
                self._require_joint_feedback()
                self._require_safe_diagnostics()
                start_ref = [trajectory.points[0].positions[trajectory.joint_names.index(j)]
                             for j in self.args.joints]
                actual_now = [self._joint_positions[j] for j in self.args.joints]
                if float(np.max(np.abs(np.array(actual_now) - np.array(start_ref)))) > 0.02:
                    raise RuntimeError(f'{name}执行前实时关节偏离规划起点超过0.02rad，已中止')
                if len(trajectory.points) >= 2:
                    exec_traj = copy.deepcopy(wrapped.result.planned_trajectory)
                    for pt in exec_traj.joint_trajectory.points:
                        pt.effort = []
                    if not self._execute_trajectory.wait_for_server(timeout_sec=5.0):
                        raise RuntimeError('官方ExecuteTrajectory未就绪')
                    self._require_safe_diagnostics()
                    exec_goal = ExecuteTrajectory.Goal()
                    exec_goal.trajectory = exec_traj
                    exec_future = self._execute_trajectory.send_goal_async(exec_goal)
                    if not self._spin_for(10.0, exec_future.done):
                        raise RuntimeError(f'{name}轨迹执行发送超时')
                    exec_handle = exec_future.result()
                    if exec_handle is None or not exec_handle.accepted:
                        raise RuntimeError(f'{name}轨迹执行被拒绝')
                    exec_wrapped = self._action_result(
                        exec_handle, self.args.goal_timeout, name, monitor=True
                    )
                    if (exec_wrapped.status != GoalStatus.STATUS_SUCCEEDED
                            or exec_wrapped.result.error_code.val != MoveItErrorCodes.SUCCESS):
                        raise RuntimeError(
                            f'{name}轨迹执行失败：status={exec_wrapped.status}, '
                            f'error_code={exec_wrapped.result.error_code.val}'
                        )
                else:
                    target_q = np.asarray(stage['joint_positions_rad'], dtype=np.float64)
                    if float(np.max(np.abs(np.array(actual_now) - target_q))) > max(0.005, goal_tol):
                        raise RuntimeError(f'{name}规划仅返回单点轨迹但当前未到位')
        result_doc = {
            'name': name,
            'ok': True,
            'plan_only': plan_only,
            'planner_pipeline': goal.request.pipeline_id,
            'planner_id': goal.request.planner_id,
            'elapsed_s': time.monotonic() - started,
            'planning_time_s': float(wrapped.result.planning_time),
            'trajectory_points': len(trajectory.points),
            'final_joint_positions': [float(value) for value in final_positions],
        }
        if monotonic_check is not None:
            result_doc['monotonic_check'] = monotonic_check
        return result_doc

    def _action_result(self, handle, timeout, name, *, monitor):
        future = handle.get_result_async()
        def finished():
            if monitor:
                self._require_safe_diagnostics()
            return future.done()
        try:
            if not self._spin_for(timeout, finished):
                raise RuntimeError(f'{name}在{timeout:g}s内未返回')
            return future.result()
        except (Exception, KeyboardInterrupt):
            cancellation = handle.cancel_goal_async()
            try:
                self._spin_for(2.0, cancellation.done, check_cancel=False)
            except TypeError:
                self._spin_for(2.0, cancellation.done)
            raise

    def _get_service_client(self, kind, service):
        key = (kind, service)
        clients = getattr(self, '_service_clients', None)
        if clients is not None and key in clients:
            client = clients[key]
            if client.service_is_ready() or client.wait_for_service(timeout_sec=5.0):
                return client
            raise RuntimeError(f'装配校验服务未就绪：{service}')
        client = self.create_client(kind, namespaced(self.args.namespace, service))
        if not client.wait_for_service(timeout_sec=5.0):
            self.destroy_client(client)
            raise RuntimeError(f'装配校验服务未就绪：{service}')
        if clients is not None:
            clients[key] = client
        return client

    def _call_service(self, kind, service, request):
        if getattr(self, '_service_clients', None) is not None:
            client = self._get_service_client(kind, service)
            future = client.call_async(request)
            if not self._spin_for(20.0, future.done) or future.result() is None:
                raise RuntimeError(f'装配校验服务超时：{service}')
            return future.result()
        client = self.create_client(kind, namespaced(self.args.namespace, service))
        try:
            if not client.wait_for_service(timeout_sec=5.0):
                raise RuntimeError(f'装配校验服务未就绪：{service}')
            future = client.call_async(request)
            if not self._spin_for(20.0, future.done) or future.result() is None:
                raise RuntimeError(f'装配校验服务超时：{service}')
            return future.result()
        finally:
            self.destroy_client(client)

    def _call_services_batch(self, kind, service, requests):
        if not requests:
            return []
        if (getattr(self, '_service_clients', None) is not None
                and hasattr(self, '_get_service_client')
                and '_call_service' not in getattr(self, '__dict__', {})):
            # 在单个常驻持久 client 上顺序发送：避免重复 create/destroy_client 的 DDS 发现开销，
            # 同时避免一次性突发几十个并发请求打满 MoveIt 服务队列（ROS 2 ServicesQoS depth=10）导致丢包超时。
            client = self._get_service_client(kind, service)
            results = []
            for req in requests:
                future = client.call_async(req)
                if not self._spin_for(20.0, future.done) or future.result() is None:
                    raise RuntimeError(f'装配校验服务超时：{service}')
                results.append(future.result())
            return results
        return [self._call_service(kind, service, req) for req in requests]

    def _assembly_fk(self, names, positions):
        request = GetPositionFK.Request()
        request.header.frame_id = self.args.base_frame
        request.fk_link_names = ['link6']
        request.robot_state.joint_state.name = list(names)
        request.robot_state.joint_state.position = list(positions)
        response = self._call_service(GetPositionFK, 'compute_fk', request)
        if response.error_code.val != MoveItErrorCodes.SUCCESS or len(response.pose_stamped) != 1:
            raise ValueError('装配目标官方正解校验失败')
        return matrix_from_pose(response.pose_stamped[0].pose)

    def _assembly_fk_batch(self, names, positions_list):
        if not positions_list:
            return []
        reqs = []
        name_list = list(names)
        for positions in positions_list:
            request = GetPositionFK.Request()
            request.header.frame_id = self.args.base_frame
            request.fk_link_names = ['link6']
            request.robot_state.joint_state.name = list(name_list)
            request.robot_state.joint_state.position = list(positions)
            reqs.append(request)
        responses = self._call_services_batch(GetPositionFK, 'compute_fk', reqs)
        transforms = []
        for response in responses:
            if response.error_code.val != MoveItErrorCodes.SUCCESS or len(response.pose_stamped) != 1:
                raise ValueError('装配目标官方正解校验失败')
            transforms.append(matrix_from_pose(response.pose_stamped[0].pose))
        return transforms

    def _build_stage_ik_request(self, pose_dict):
        req = GetPositionIK.Request()
        req.ik_request.group_name = self.args.group
        req.ik_request.ik_link_name = self.args.tip_link
        req.ik_request.avoid_collisions = True
        req.ik_request.timeout.sec = 2
        ps = PoseStamped()
        ps.header.frame_id = self.args.base_frame
        ps.pose = pose_matrix(pose_dict)
        req.ik_request.pose_stamped = ps
        return req

    def check_stage_ik(self, pose_dict):
        req = self._build_stage_ik_request(pose_dict)
        resp = self._call_service(GetPositionIK, 'compute_ik', req)
        ok = resp.error_code.val == MoveItErrorCodes.SUCCESS
        joints = [float(v) for v in resp.solution.joint_state.position[:6]] if ok else []
        return ok, int(resp.error_code.val), joints

    def _check_stages_ik_batch(self, pose_dicts):
        if (getattr(self, '_service_clients', None) is not None
                and hasattr(self, '_call_services_batch')
                and 'check_stage_ik' not in getattr(self, '__dict__', {})):
            reqs = [self._build_stage_ik_request(p) for p in pose_dicts]
            resps = self._call_services_batch(GetPositionIK, 'compute_ik', reqs)
            out = []
            for resp in resps:
                ok = resp.error_code.val == MoveItErrorCodes.SUCCESS
                joints = [float(v) for v in resp.solution.joint_state.position[:6]] if ok else []
                out.append((ok, int(resp.error_code.val), joints))
            return out
        return [self.check_stage_ik(p) for p in pose_dicts]

    def resolve_parallel_jaw_symmetry(self, spec):
        def _eval(candidate_spec):
            smap = {s['name']: s for s in candidate_spec['stages']}
            batch_fn = getattr(self, '_check_stages_ik_batch', None)
            if callable(batch_fn) and 'check_stage_ik' not in getattr(self, '__dict__', {}):
                (pre_ok, pre_code, pre_j), (grp_ok, grp_code, grp_j) = batch_fn(
                    [smap['pregrasp']['pose'], smap['grasp']['pose']]
                )
            else:
                pre_ok, pre_code, pre_j = self.check_stage_ik(smap['pregrasp']['pose'])
                grp_ok, grp_code, grp_j = self.check_stage_ik(smap['grasp']['pose'])
            both = pre_ok and grp_ok
            max_j6 = max(abs(pre_j[5]), abs(grp_j[5])) if both else float('inf')
            return {
                'ok': both,
                'pregrasp_code': pre_code,
                'grasp_code': grp_code,
                'max_abs_j6_rad': round(max_j6, 4) if both else None,
            }, max_j6

        orig_info, orig_j6 = _eval(spec)
        if orig_info['ok'] and orig_j6 <= 2.4:
            return {'applied': False, 'flip_deg': 0, 'orig_ik': orig_info, 'flipped_ik': None}

        flipped_spec = flip_parallel_jaw_stages_180(spec)
        flip_info, flip_j6 = _eval(flipped_spec)
        if flip_info['ok'] and (not orig_info['ok'] or flip_j6 < orig_j6):
            spec['stages'] = flipped_spec['stages']
            spec['grasp_closing_direction_base'] = flipped_spec['grasp_closing_direction_base']
            return {'applied': True, 'flip_deg': 180, 'orig_ik': orig_info, 'flipped_ik': flip_info}
        if orig_info['ok']:
            return {'applied': False, 'flip_deg': 0, 'orig_ik': orig_info, 'flipped_ik': flip_info}
        raise RuntimeError('pregrasp/grasp在0°与180°对称朝向下均无可用IK解，请调整线材摆放或机械臂初始位姿')

    def compute_seeded_ik(self, pose_dict, seed_joints, *, gripper_width_m=None):
        """以示教锚定关节构型作为种子求解 MoveIt IK，保证构型分支一致（防翻肘）。"""
        req = GetPositionIK.Request()
        req.ik_request.group_name = self.args.group
        req.ik_request.ik_link_name = self.args.tip_link
        req.ik_request.avoid_collisions = True
        req.ik_request.timeout.sec = 2
        req.ik_request.robot_state.joint_state.name = list(self.args.joints)
        req.ik_request.robot_state.joint_state.position = [float(v) for v in seed_joints]
        if gripper_width_m is not None:
            req.ik_request.robot_state.joint_state.name.append('gripper')
            req.ik_request.robot_state.joint_state.position.append(float(gripper_width_m))
        elif 'gripper' in self._joint_positions:
            req.ik_request.robot_state.joint_state.name.append('gripper')
            req.ik_request.robot_state.joint_state.position.append(float(self._joint_positions['gripper']))
        ps = PoseStamped()
        ps.header.frame_id = self.args.base_frame
        ps.pose = pose_matrix(pose_dict)
        req.ik_request.pose_stamped = ps
        resp = self._call_service(GetPositionIK, 'compute_ik', req)
        ok = resp.error_code.val == MoveItErrorCodes.SUCCESS
        if not ok:
            return False, int(resp.error_code.val), []
        name_to_val = dict(zip(resp.solution.joint_state.name, resp.solution.joint_state.position))
        joints = [float(name_to_val[n]) for n in self.args.joints]
        return True, int(resp.error_code.val), joints

    def validate_assembly_goal(self, stage):
        if self.args.expected_parent_frame != 'link6':
            raise ValueError('装配目标法兰必须使用 link6')
        urdf = getattr(self, '_cached_urdf', None)
        if urdf is None:
            request = GetParameters.Request()
            request.names = ['robot_description']
            urdf = self._call_service(GetParameters, 'move_group/get_parameters', request).values[0].string_value
            if hasattr(self, '_cached_urdf'):
                self._cached_urdf = urdf
        if stage.get('schema_version') == 2 or stage.get('kind') == 'fixture_slot':
            expected_flange = np.asarray(stage['T_base_flange'], dtype=np.float64)
            seed_joints = stage.get('seed_joint_positions_rad')
            if seed_joints is None:
                raise ValueError(f"工位孔位 {stage.get('target_id')} 缺少 seed_joint_positions_rad 锚定构型")
            if stage.get('joint_positions_rad') is None:
                ok, code, q_sol = self.compute_seeded_ik(
                    stage['pose'],
                    seed_joints,
                    gripper_width_m=stage.get('planning_gripper_width_m'),
                )
                if not ok or len(q_sol) != 6:
                    raise ValueError(
                        f"工位孔位 {stage.get('target_id')} 锚定 IK 求解失败（MoveIt error_code={code}）"
                    )
                actual = self._assembly_fk(stage['joint_names'], q_sol)
                result = validate_anchor_ik_solution(
                    q_sol,
                    seed_joints,
                    urdf,
                    joint_names=stage['joint_names'],
                    max_joint_jump_deg=float(stage.get('max_anchor_ik_jump_deg', 60.0)),
                    actual_flange=actual,
                    expected_flange=expected_flange,
                    label=f"工位孔位({stage.get('target_id')})",
                )
                stage['joint_positions_rad'] = list(q_sol)
                stage['anchor_ik_check'] = dict(result)
            else:
                actual = self._assembly_fk(stage['joint_names'], stage['joint_positions_rad'])
                result = validate_anchor_ik_solution(
                    stage['joint_positions_rad'],
                    seed_joints,
                    urdf,
                    joint_names=stage['joint_names'],
                    max_joint_jump_deg=float(stage.get('max_anchor_ik_jump_deg', 60.0)),
                    actual_flange=actual,
                    expected_flange=expected_flange,
                    label=f"工位孔位({stage.get('target_id')})",
                )
            result['flange_lever_bounds_m'] = dict(
                zip(stage['joint_names'], flange_lever_bounds(urdf, stage['joint_names']))
            )
            result['T_base_flange_model'] = actual.tolist()
            if hasattr(self, '_cached_assembly_runtime'):
                self._cached_assembly_runtime = (
                    id(stage),
                    tuple(float(v) for v in stage['joint_positions_rad']),
                    stage.get('source_sha256'),
                    stage.get('slot_id'),
                    result,
                )
            return result
        actual = self._assembly_fk(stage['joint_names'], stage['joint_positions_rad'])
        result = validate_runtime_assembly(stage, urdf, actual)
        result['flange_lever_bounds_m'] = dict(zip(stage['joint_names'], flange_lever_bounds(urdf, stage['joint_names'])))
        result['T_base_flange_model'] = actual.tolist()
        if hasattr(self, '_cached_assembly_runtime'):
            self._cached_assembly_runtime = (
                id(stage),
                tuple(float(v) for v in stage['joint_positions_rad']),
                stage.get('source_sha256'),
                stage.get('slot_id'),
                result,
            )
        return result

    def validate_start_pose_goal(self, stage):
        if self.args.expected_parent_frame != 'link6':
            raise ValueError('开始位置法兰必须使用 link6')
        urdf = getattr(self, '_cached_urdf', None)
        if urdf is None:
            request = GetParameters.Request()
            request.names = ['robot_description']
            urdf = self._call_service(GetParameters, 'move_group/get_parameters', request).values[0].string_value
            if hasattr(self, '_cached_urdf'):
                self._cached_urdf = urdf
        actual = self._assembly_fk(stage['joint_names'], stage['joint_positions_rad'])
        result = validate_runtime_start_pose(stage, urdf, actual)
        result['T_base_flange_model'] = actual.tolist()
        return result

    def _check_trajectory_state_validity(self, joints, gripper_width_m, *, label='装配直线'):
        requests = []
        joint_names = list(joints.joint_names) + ['gripper']
        grip_val = float(gripper_width_m)
        for point in joints.points:
            request = GetStateValidity.Request()
            request.group_name = self.args.group
            request.robot_state.joint_state.name = list(joint_names)
            request.robot_state.joint_state.position = list(point.positions) + [grip_val]
            requests.append(request)
        batch_fn = getattr(self, '_call_services_batch', None)
        if callable(batch_fn) and '_call_service' not in getattr(self, '__dict__', {}):
            responses = batch_fn(GetStateValidity, 'check_state_validity', requests)
            for checked in responses:
                if not checked.valid:
                    raise ValueError(f'{label}碰撞复查失败')
            return
        for request in requests:
            checked = self._call_service(GetStateValidity, 'check_state_validity', request)
            if not checked.valid:
                raise ValueError(f'{label}碰撞复查失败')

    def _prepare_tool_frame_assembly_approach(self, stage, runtime, goal_matrix, approach):
        """Schema v2 工具系（link6）恒速直线插入（默认 -Y 30 mm, <=10 mm/s）及可选预旋转规划。"""
        axis = str(approach['axis'])
        direction = int(approach['direction'])
        distance_m = float(approach['distance_m'])
        max_speed_m_s = float(approach.get('max_speed_m_s', 0.01))
        gripper_width = float(stage.get('planning_gripper_width_m', 0.0))
        entry_matrix = compute_tool_axis_entry_pose(goal_matrix, axis, direction, distance_m)

        request = GetCartesianPath.Request()
        request.header.frame_id = self.args.base_frame
        request.group_name = self.args.group
        request.link_name = self.args.tip_link
        request.start_state.joint_state.name = list(stage['joint_names']) + ['gripper']
        request.start_state.joint_state.position = list(stage['joint_positions_rad']) + [gripper_width]
        request.waypoints = [pose_matrix(transform_to_pose(entry_matrix))]
        request.max_step = 0.001
        request.jump_threshold = 2.0
        request.revolute_jump_threshold = 0.1
        request.avoid_collisions = True
        request.max_velocity_scaling_factor = self.args.vel
        request.max_acceleration_scaling_factor = self.args.acc
        # 从锚定 IK 终点构型反向求工具系直线，再反转时序，保证终点严格落在锚定构型上。
        response = self._call_service(GetCartesianPath, 'compute_cartesian_path', request)
        if (response.error_code.val != MoveItErrorCodes.SUCCESS or not math.isfinite(response.fraction)
                or response.fraction < 1.0 - 1e-9):
            raise ValueError(
                f'装配工具系 link6/{axis}({direction:+d}) 直线未完整规划：fraction={response.fraction:.6f}'
            )

        pre_rotation_deg = float(approach.get('pre_rotation_deg', 0.0))
        fk_batch = getattr(self, '_assembly_fk_batch', None)
        use_fk_batch = callable(fk_batch) and '_assembly_fk' not in getattr(self, '__dict__', {})
        if abs(pre_rotation_deg) < 1e-9:
            trajectory = reverse_cartesian_trajectory(response.solution, stage)
            joints = trajectory.joint_trajectory
            transforms = (
                fk_batch(joints.joint_names, [point.positions for point in joints.points])
                if use_fk_batch
                else [self._assembly_fk(joints.joint_names, point.positions) for point in joints.points]
            )
            checked = validate_tool_axis_approach(
                transforms, axis, direction, distance_m, reference_transform=goal_matrix, frame_label='link6'
            )
            radii = [runtime['flange_lever_bounds_m'][name] for name in joints.joint_names]
            speed_bound = limit_flange_speed(joints, radii, max_speed_m_s)
            self._check_trajectory_state_validity(joints, gripper_width, label='装配工具系直线')
            self._assembly_cartesian = trajectory
            self._cartesian_trajectories['assembly'] = trajectory
            stage['kind'] = 'cartesian_tool'
            stage['cartesian_check'] = dict(
                checked,
                max_speed_m_s=speed_bound,
                speed_check='spline_upper_bound',
                collision_checked_points=len(joints.points),
                trajectory=message_to_ordereddict(trajectory),
            )
            entry = copy.deepcopy(stage)
            entry.update(
                name='assembly_entry',
                kind='joint',
                final_approach=None,
                joint_names=list(joints.joint_names),
                joint_positions_rad=list(joints.points[0].positions),
                T_base_flange=transforms[0].tolist(),
                pose=transform_to_pose(transforms[0]),
            )
            entry.pop('cartesian_check', None)
            entry.pop('retract_approach', None)
            return entry

        # 可选非零工具系预旋转：先从反向直线取入口构型 q_entry，再依次规划预旋转与前向工具系直线插入。
        ref_trajectory = reverse_cartesian_trajectory(response.solution, stage)
        ref_joints = ref_trajectory.joint_trajectory
        q_entry = [float(ref_joints.points[0].positions[ref_joints.joint_names.index(n)])
                   for n in stage['joint_names']]
        T_entry = self._assembly_fk(stage['joint_names'], q_entry)
        if (float(np.linalg.norm(T_entry[:3, 3] - entry_matrix[:3, 3])) > 0.0002
                or rotation_angle(T_entry[:3, :3], entry_matrix[:3, :3]) > math.radians(0.1)):
            raise ValueError('装配工具系入口正解与预期入口位姿不一致')

        angle_rad = math.radians(pre_rotation_deg)
        pivot = approach.get('rotation_pivot', 'grasp_tcp')
        tool_transform = stage.get('T_flange_grasp')
        steps = max(4, math.ceil(abs(pre_rotation_deg) / 0.5))
        rot_waypoints = [
            pose_matrix(transform_to_pose(
                apply_tool_axis_rotation(
                    T_entry, axis, direction, angle_rad * k / steps,
                    pivot=pivot, tool_transform=tool_transform,
                )
            ))
            for k in range(1, steps + 1)
        ]
        rot_req = GetCartesianPath.Request()
        rot_req.header.frame_id = self.args.base_frame
        rot_req.group_name = self.args.group
        rot_req.link_name = self.args.tip_link
        rot_req.start_state.joint_state.name = list(stage['joint_names']) + ['gripper']
        rot_req.start_state.joint_state.position = list(q_entry) + [gripper_width]
        rot_req.waypoints = rot_waypoints
        rot_req.max_step = 0.001
        rot_req.jump_threshold = 2.0
        rot_req.revolute_jump_threshold = 0.1
        rot_req.avoid_collisions = True
        rot_req.max_velocity_scaling_factor = self.args.vel
        rot_req.max_acceleration_scaling_factor = self.args.acc
        rot_resp = self._call_service(GetCartesianPath, 'compute_cartesian_path', rot_req)
        if (rot_resp.error_code.val != MoveItErrorCodes.SUCCESS or not math.isfinite(rot_resp.fraction)
                or rot_resp.fraction < 1.0 - 1e-9):
            raise ValueError(f'装配工具系预旋转轨迹未完整规划：fraction={rot_resp.fraction:.6f}')
        rot_traj, _ = validate_cartesian_trajectory(
            rot_resp.solution, stage, label='装配工具系预旋转笛卡尔轨迹', expected_start_positions=q_entry
        )
        rot_joints = rot_traj.joint_trajectory
        rot_transforms = (
            fk_batch(rot_joints.joint_names, [p.positions for p in rot_joints.points])
            if use_fk_batch
            else [self._assembly_fk(rot_joints.joint_names, p.positions) for p in rot_joints.points]
        )
        rot_checked = validate_tool_axis_rotation(
            rot_transforms, axis, direction, angle_rad,
            pivot=pivot, tool_transform=tool_transform, frame_label='link6',
        )
        rot_radii = [runtime['flange_lever_bounds_m'][n] for n in rot_joints.joint_names]
        rot_lin_bound, rot_ang_bound = limit_rotation_speed(
            rot_joints, rot_radii, max_speed_m_s,
            math.radians(float(approach.get('max_angular_speed_deg_s', 5.0))),
        )
        self._check_trajectory_state_validity(rot_joints, gripper_width, label='装配工具系预旋转')
        self._cartesian_trajectories['assembly_rotate'] = rot_traj
        q_after_rot = [float(rot_joints.points[-1].positions[rot_joints.joint_names.index(n)])
                       for n in stage['joint_names']]
        T_after_rot = rot_transforms[-1]

        final_matrix = compute_tool_axis_retract_pose(T_after_rot, axis, direction, distance_m)
        lin_req = GetCartesianPath.Request()
        lin_req.header.frame_id = self.args.base_frame
        lin_req.group_name = self.args.group
        lin_req.link_name = self.args.tip_link
        lin_req.start_state.joint_state.name = list(stage['joint_names']) + ['gripper']
        lin_req.start_state.joint_state.position = list(q_after_rot) + [gripper_width]
        lin_req.waypoints = [pose_matrix(transform_to_pose(final_matrix))]
        lin_req.max_step = 0.001
        lin_req.jump_threshold = 2.0
        lin_req.revolute_jump_threshold = 0.1
        lin_req.avoid_collisions = True
        lin_req.max_velocity_scaling_factor = self.args.vel
        lin_req.max_acceleration_scaling_factor = self.args.acc
        lin_resp = self._call_service(GetCartesianPath, 'compute_cartesian_path', lin_req)
        if (lin_resp.error_code.val != MoveItErrorCodes.SUCCESS or not math.isfinite(lin_resp.fraction)
                or lin_resp.fraction < 1.0 - 1e-9):
            raise ValueError(f'装配工具系直线（预旋转后）未完整规划：fraction={lin_resp.fraction:.6f}')
        lin_traj, _ = validate_cartesian_trajectory(
            lin_resp.solution, stage, label='装配工具系笛卡尔轨迹', expected_start_positions=q_after_rot
        )
        lin_joints = lin_traj.joint_trajectory
        lin_transforms = (
            fk_batch(lin_joints.joint_names, [p.positions for p in lin_joints.points])
            if use_fk_batch
            else [self._assembly_fk(lin_joints.joint_names, p.positions) for p in lin_joints.points]
        )
        lin_checked = validate_tool_axis_approach(
            lin_transforms, axis, direction, distance_m, reference_transform=T_after_rot, frame_label='link6'
        )
        lin_radii = [runtime['flange_lever_bounds_m'][n] for n in lin_joints.joint_names]
        lin_speed_bound = limit_flange_speed(lin_joints, lin_radii, max_speed_m_s)
        self._check_trajectory_state_validity(lin_joints, gripper_width, label='装配工具系直线')
        self._assembly_cartesian = lin_traj
        self._cartesian_trajectories['assembly'] = lin_traj

        stage['recorded_joint_positions_rad'] = list(stage['joint_positions_rad'])
        stage['recorded_T_base_flange'] = copy.deepcopy(stage['T_base_flange'])
        q_final = [float(lin_joints.points[-1].positions[lin_joints.joint_names.index(n)])
                   for n in stage['joint_names']]
        stage['kind'] = 'cartesian_tool'
        stage['joint_positions_rad'] = q_final
        stage['T_base_flange'] = lin_transforms[-1].tolist()
        stage['pose'] = transform_to_pose(lin_transforms[-1])
        stage['cartesian_check'] = dict(
            lin_checked,
            max_speed_m_s=lin_speed_bound,
            speed_check='spline_upper_bound',
            collision_checked_points=len(lin_joints.points),
            trajectory=message_to_ordereddict(lin_traj),
        )

        entry = copy.deepcopy(stage)
        entry.update(
            name='assembly_entry',
            kind='joint',
            final_approach=None,
            joint_names=list(stage['joint_names']),
            joint_positions_rad=q_entry,
            T_base_flange=T_entry.tolist(),
            pose=transform_to_pose(T_entry),
        )
        entry.pop('cartesian_check', None)
        entry.pop('retract_approach', None)
        entry.pop('recorded_joint_positions_rad', None)
        entry.pop('recorded_T_base_flange', None)

        rotate = {
            'name': 'assembly_rotate',
            'kind': 'cartesian_rot',
            'joint_names': list(stage['joint_names']),
            'joint_positions_rad': q_after_rot,
            'pose': transform_to_pose(T_after_rot),
            'T_base_flange': T_after_rot.tolist(),
            'planning_gripper_width_m': gripper_width,
            'joint_goal_tolerance_rad': stage.get('joint_goal_tolerance_rad', 0.001),
            'rotation_spec': {
                'frame_id': 'link6',
                'axis': axis,
                'direction': direction,
                'angle_deg': pre_rotation_deg,
                'pivot': pivot,
                'max_angular_speed_deg_s': float(approach.get('max_angular_speed_deg_s', 5.0)),
            },
            'cartesian_check': dict(
                rot_checked,
                max_speed_m_s=rot_lin_bound,
                max_angular_speed_rad_s=rot_ang_bound,
                max_angular_speed_deg_s=math.degrees(rot_ang_bound),
                speed_check='spline_upper_bound',
                collision_checked_points=len(rot_joints.points),
                trajectory=message_to_ordereddict(rot_traj),
            ),
        }
        return [entry, rotate]

    def _prepare_tool_frame_assembly_retract(self, assembly, planning_gripper_width_m, retract_cfg):
        """Schema v2 工具系（link6）直线退刀规划（默认 -Z 40 mm, <=30 mm/s）。"""
        cached = getattr(self, '_cached_assembly_runtime', None)
        q_cur = assembly.get('joint_positions_rad')
        if (cached is not None and q_cur is not None
                and cached[0] == id(assembly)
                and cached[1] == tuple(float(v) for v in q_cur)
                and cached[2] == assembly.get('source_sha256')
                and cached[3] == assembly.get('slot_id')):
            runtime = cached[4]
        else:
            runtime = self.validate_assembly_goal(assembly)
        goal_matrix = np.array(runtime['T_base_flange_model'])
        retract_axis = str(retract_cfg.get('axis', 'z'))
        retract_direction = int(retract_cfg.get('direction', -1))
        retract_distance = float(retract_cfg.get('distance_m', 0.040))
        retract_max_speed = float(retract_cfg.get('max_speed_m_s', 0.030))
        if (retract_axis not in ('x', 'y', 'z') or retract_direction not in (-1, 1)
                or not 0.005 <= retract_distance <= 0.15 or not 0 < retract_max_speed <= 0.05):
            raise ValueError('工具系装配退刀参数无效：需要 link6 轴、5–150mm长度与<=50mm/s限速')
        retract_matrix = compute_tool_axis_retract_pose(
            goal_matrix, retract_axis, retract_direction, retract_distance
        )
        request = GetCartesianPath.Request()
        request.header.frame_id = self.args.base_frame
        request.group_name = self.args.group
        request.link_name = self.args.tip_link
        request.start_state.joint_state.name = list(assembly['joint_names']) + ['gripper']
        request.start_state.joint_state.position = (
            list(assembly['joint_positions_rad']) + [float(planning_gripper_width_m)]
        )
        request.waypoints = [pose_matrix(transform_to_pose(retract_matrix))]
        request.max_step = 0.001
        request.jump_threshold = 2.0
        request.revolute_jump_threshold = 0.1
        request.avoid_collisions = True
        request.max_velocity_scaling_factor = self.args.vel
        request.max_acceleration_scaling_factor = self.args.acc
        response = self._call_service(GetCartesianPath, 'compute_cartesian_path', request)
        if (response.error_code.val != MoveItErrorCodes.SUCCESS or not math.isfinite(response.fraction)
                or response.fraction < 1.0 - 1e-9):
            raise ValueError(
                f'装配工具系 link6/{retract_axis}({retract_direction:+d}) 直线退刀未完整规划：'
                f'fraction={response.fraction:.6f}'
            )
        trajectory, _ = validate_cartesian_trajectory(response.solution, assembly, label='装配工具系退刀笛卡尔轨迹')
        joints = trajectory.joint_trajectory
        fk_batch = getattr(self, '_assembly_fk_batch', None)
        if callable(fk_batch) and '_assembly_fk' not in getattr(self, '__dict__', {}):
            transforms = fk_batch(joints.joint_names, [point.positions for point in joints.points])
        else:
            transforms = [self._assembly_fk(joints.joint_names, point.positions) for point in joints.points]
        checked = validate_tool_axis_approach(
            transforms, retract_axis, retract_direction, retract_distance,
            reference_transform=goal_matrix, frame_label='link6',
        )
        radii = [runtime['flange_lever_bounds_m'][name] for name in joints.joint_names]
        speed_bound = limit_flange_speed(joints, radii, retract_max_speed)
        self._check_trajectory_state_validity(joints, planning_gripper_width_m, label='装配工具系退刀直线')
        self._cartesian_trajectories['assembly_retract'] = trajectory
        return {
            'name': 'assembly_retract',
            'kind': 'cartesian_tool',
            'joint_names': list(joints.joint_names),
            'joint_positions_rad': list(joints.points[-1].positions),
            'pose': transform_to_pose(transforms[-1]),
            'T_base_flange': transforms[-1].tolist(),
            'planning_gripper_width_m': float(planning_gripper_width_m),
            'joint_goal_tolerance_rad': 0.001,
            'retract_spec': {
                'frame_id': 'link6',
                'axis': retract_axis,
                'direction': retract_direction,
                'distance_m': retract_distance,
                'max_speed_m_s': retract_max_speed,
            },
            'cartesian_check': dict(
                checked,
                max_speed_m_s=speed_bound,
                speed_check='spline_upper_bound',
                collision_checked_points=len(joints.points),
                trajectory=message_to_ordereddict(trajectory),
            ),
        }

    def prepare_assembly_approach(self, stage):
        cached = getattr(self, '_cached_assembly_runtime', None)
        q_cur = stage.get('joint_positions_rad')
        if (cached is not None and q_cur is not None
                and cached[0] == id(stage)
                and cached[1] == tuple(float(v) for v in q_cur)
                and cached[2] == stage.get('source_sha256')
                and cached[3] == stage.get('slot_id')):
            runtime = cached[4]
        else:
            runtime = self.validate_assembly_goal(stage)
        goal_matrix = np.array(runtime['T_base_flange_model'])
        approach = stage['final_approach']
        approach_frame = approach.get('frame_id', 'base_link')
        if approach_frame == 'link6':
            return self._prepare_tool_frame_assembly_approach(stage, runtime, goal_matrix, approach)
        if approach_frame != 'base_link':
            raise ValueError(f'不支持的装配插入参考系：{approach_frame!r}')
        entry_matrix = goal_matrix.copy()
        entry_matrix[1, 3] -= approach['direction'] * approach['distance_m']
        request = GetCartesianPath.Request()
        request.header.frame_id = self.args.base_frame
        request.group_name = self.args.group
        request.link_name = self.args.tip_link
        request.start_state.joint_state.name = list(stage['joint_names']) + ['gripper']
        request.start_state.joint_state.position = list(stage['joint_positions_rad']) + [0.0]
        request.waypoints = [pose_matrix(transform_to_pose(entry_matrix))]
        request.max_step = 0.001
        request.jump_threshold = 2.0
        request.revolute_jump_threshold = 0.1
        request.avoid_collisions = True
        request.max_velocity_scaling_factor = self.args.vel
        request.max_acceleration_scaling_factor = self.args.acc
        # 从固定六轴目标反向求直线，再反转时序，保证终点仍为同一套示教关节解。
        response = self._call_service(GetCartesianPath, 'compute_cartesian_path', request)
        if (response.error_code.val != MoveItErrorCodes.SUCCESS or not math.isfinite(response.fraction)
                or response.fraction < 1.0-1e-9):
            raise ValueError(f'装配Y轴直线未完整规划：fraction={response.fraction:.6f}')
        pre_rotation_deg = float(approach.get('pre_rotation_deg', 0.0))
        fk_batch = getattr(self, '_assembly_fk_batch', None)
        use_fk_batch = callable(fk_batch) and '_assembly_fk' not in getattr(self, '__dict__', {})
        if abs(pre_rotation_deg) < 1e-9:
            trajectory = reverse_cartesian_trajectory(response.solution, stage)
            joints = trajectory.joint_trajectory
            transforms = (
                fk_batch(joints.joint_names, [point.positions for point in joints.points])
                if use_fk_batch
                else [self._assembly_fk(joints.joint_names, point.positions) for point in joints.points]
            )
            checked = validate_y_approach(transforms, approach['direction'], approach['distance_m'])
            radii = [runtime['flange_lever_bounds_m'][name] for name in joints.joint_names]
            speed_bound = limit_flange_speed(joints, radii, float(approach.get('max_speed_m_s', 0.01)))
            self._assembly_cartesian = trajectory
            self._cartesian_trajectories['assembly'] = trajectory
            stage['kind'] = 'cartesian_y'
            stage['cartesian_check'] = dict(checked, max_speed_m_s=speed_bound, speed_check="spline_upper_bound",
                                             trajectory=message_to_ordereddict(trajectory))
            entry = copy.deepcopy(stage)
            entry.update(name='assembly_entry', kind='joint', final_approach=None,
                         joint_names=list(joints.joint_names),
                         joint_positions_rad=list(joints.points[0].positions),
                         T_base_flange=transforms[0].tolist(), pose=transform_to_pose(transforms[0]))
            entry.pop('cartesian_check', None)
            return entry

        # 有预旋转时：先从反向直线获得示教姿态入口构型 q_entry，再依次规划预旋转与前向 -Y 直线。
        ref_trajectory = reverse_cartesian_trajectory(response.solution, stage)
        ref_joints = ref_trajectory.joint_trajectory
        q_entry = [float(ref_joints.points[0].positions[ref_joints.joint_names.index(n)])
                   for n in stage['joint_names']]
        T_entry = self._assembly_fk(stage['joint_names'], q_entry)
        if (float(np.linalg.norm(T_entry[:3, 3] - entry_matrix[:3, 3])) > 0.0002
                or rotation_angle(T_entry[:3, :3], entry_matrix[:3, :3]) > math.radians(0.1)):
            raise ValueError('装配入口正解与预期入口位姿不一致')

        angle_rad = math.radians(pre_rotation_deg)
        pivot = approach.get('rotation_pivot', 'flange')
        tool_transform = stage.get('T_flange_grasp')
        steps = max(4, math.ceil(abs(pre_rotation_deg) / 0.5))
        rot_waypoints = [
            pose_matrix(transform_to_pose(
                apply_base_y_rotation(T_entry, approach['direction'], angle_rad * k / steps,
                                      pivot=pivot, tool_transform=tool_transform)
            ))
            for k in range(1, steps + 1)
        ]
        rot_req = GetCartesianPath.Request()
        rot_req.header.frame_id = self.args.base_frame
        rot_req.group_name = self.args.group
        rot_req.link_name = self.args.tip_link
        rot_req.start_state.joint_state.name = list(stage['joint_names']) + ['gripper']
        rot_req.start_state.joint_state.position = list(q_entry) + [0.0]
        rot_req.waypoints = rot_waypoints
        rot_req.max_step = 0.001
        rot_req.jump_threshold = 2.0
        rot_req.revolute_jump_threshold = 0.1
        rot_req.avoid_collisions = True
        rot_req.max_velocity_scaling_factor = self.args.vel
        rot_req.max_acceleration_scaling_factor = self.args.acc
        rot_resp = self._call_service(GetCartesianPath, 'compute_cartesian_path', rot_req)
        if (rot_resp.error_code.val != MoveItErrorCodes.SUCCESS or not math.isfinite(rot_resp.fraction)
                or rot_resp.fraction < 1.0 - 1e-9):
            raise ValueError(f'装配预旋转轨迹未完整规划：fraction={rot_resp.fraction:.6f}')
        rot_traj, _ = validate_cartesian_trajectory(
            rot_resp.solution, stage, label='装配预旋转笛卡尔轨迹', expected_start_positions=q_entry)
        rot_joints = rot_traj.joint_trajectory
        rot_transforms = (
            fk_batch(rot_joints.joint_names, [p.positions for p in rot_joints.points])
            if use_fk_batch
            else [self._assembly_fk(rot_joints.joint_names, p.positions) for p in rot_joints.points]
        )
        rot_checked = validate_y_rotation(
            rot_transforms, approach['direction'], angle_rad, pivot=pivot, tool_transform=tool_transform)
        rot_radii = [runtime['flange_lever_bounds_m'][n] for n in rot_joints.joint_names]
        rot_lin_bound, rot_ang_bound = limit_rotation_speed(
            rot_joints, rot_radii,
            float(approach.get('max_speed_m_s', 0.01)),
            math.radians(float(approach.get('max_angular_speed_deg_s', 5.0))),
        )
        self._check_trajectory_state_validity(rot_joints, 0.0, label='装配预旋转')
        self._cartesian_trajectories['assembly_rotate'] = rot_traj
        q_after_rot = [float(rot_joints.points[-1].positions[rot_joints.joint_names.index(n)])
                       for n in stage['joint_names']]
        T_after_rot = rot_transforms[-1]

        final_matrix = T_after_rot.copy()
        final_matrix[1, 3] += approach['direction'] * approach['distance_m']
        lin_req = GetCartesianPath.Request()
        lin_req.header.frame_id = self.args.base_frame
        lin_req.group_name = self.args.group
        lin_req.link_name = self.args.tip_link
        lin_req.start_state.joint_state.name = list(stage['joint_names']) + ['gripper']
        lin_req.start_state.joint_state.position = list(q_after_rot) + [0.0]
        lin_req.waypoints = [pose_matrix(transform_to_pose(final_matrix))]
        lin_req.max_step = 0.001
        lin_req.jump_threshold = 2.0
        lin_req.revolute_jump_threshold = 0.1
        lin_req.avoid_collisions = True
        lin_req.max_velocity_scaling_factor = self.args.vel
        lin_req.max_acceleration_scaling_factor = self.args.acc
        lin_resp = self._call_service(GetCartesianPath, 'compute_cartesian_path', lin_req)
        if (lin_resp.error_code.val != MoveItErrorCodes.SUCCESS or not math.isfinite(lin_resp.fraction)
                or lin_resp.fraction < 1.0 - 1e-9):
            raise ValueError(f'装配Y轴直线（预旋转后）未完整规划：fraction={lin_resp.fraction:.6f}')
        lin_traj, _ = validate_cartesian_trajectory(
            lin_resp.solution, stage, label='装配笛卡尔轨迹', expected_start_positions=q_after_rot)
        lin_joints = lin_traj.joint_trajectory
        lin_transforms = (
            fk_batch(lin_joints.joint_names, [p.positions for p in lin_joints.points])
            if use_fk_batch
            else [self._assembly_fk(lin_joints.joint_names, p.positions) for p in lin_joints.points]
        )
        lin_checked = validate_y_approach(lin_transforms, approach['direction'], approach['distance_m'])
        lin_radii = [runtime['flange_lever_bounds_m'][n] for n in lin_joints.joint_names]
        lin_speed_bound = limit_flange_speed(lin_joints, lin_radii, float(approach.get('max_speed_m_s', 0.01)))
        self._check_trajectory_state_validity(lin_joints, 0.0, label='装配直线')
        self._assembly_cartesian = lin_traj
        self._cartesian_trajectories['assembly'] = lin_traj

        stage['recorded_joint_positions_rad'] = list(stage['joint_positions_rad'])
        stage['recorded_T_base_flange'] = copy.deepcopy(stage['T_base_flange'])
        q_final = [float(lin_joints.points[-1].positions[lin_joints.joint_names.index(n)])
                   for n in stage['joint_names']]
        stage['kind'] = 'cartesian_y'
        stage['joint_positions_rad'] = q_final
        stage['T_base_flange'] = lin_transforms[-1].tolist()
        stage['pose'] = transform_to_pose(lin_transforms[-1])
        stage['cartesian_check'] = dict(
            lin_checked,
            max_speed_m_s=lin_speed_bound,
            speed_check='spline_upper_bound',
            collision_checked_points=len(lin_joints.points),
            trajectory=message_to_ordereddict(lin_traj),
        )

        entry = copy.deepcopy(stage)
        entry.update(
            name='assembly_entry',
            kind='joint',
            final_approach=None,
            joint_names=list(stage['joint_names']),
            joint_positions_rad=q_entry,
            T_base_flange=T_entry.tolist(),
            pose=transform_to_pose(T_entry),
        )
        entry.pop('cartesian_check', None)
        entry.pop('recorded_joint_positions_rad', None)
        entry.pop('recorded_T_base_flange', None)

        rotate = {
            'name': 'assembly_rotate',
            'kind': 'cartesian_rot',
            'joint_names': list(stage['joint_names']),
            'joint_positions_rad': q_after_rot,
            'pose': transform_to_pose(T_after_rot),
            'T_base_flange': T_after_rot.tolist(),
            'planning_gripper_width_m': stage.get('planning_gripper_width_m', 0.0),
            'joint_goal_tolerance_rad': stage.get('joint_goal_tolerance_rad', 0.001),
            'rotation_spec': {
                'frame_id': 'base_link',
                'axis': 'y',
                'direction': int(approach['direction']),
                'angle_deg': pre_rotation_deg,
                'pivot': pivot,
                'max_angular_speed_deg_s': float(approach.get('max_angular_speed_deg_s', 5.0)),
            },
            'cartesian_check': dict(
                rot_checked,
                max_speed_m_s=rot_lin_bound,
                max_angular_speed_rad_s=rot_ang_bound,
                max_angular_speed_deg_s=math.degrees(rot_ang_bound),
                speed_check='spline_upper_bound',
                collision_checked_points=len(rot_joints.points),
                trajectory=message_to_ordereddict(rot_traj),
            ),
        }
        return [entry, rotate]

    def prepare_assembly_retract(self, assembly, planning_gripper_width_m):
        retract_cfg = assembly.get('retract_approach')
        if retract_cfg is not None:
            retract_frame = retract_cfg.get('frame_id', 'base_link')
            if retract_frame == 'link6':
                return self._prepare_tool_frame_assembly_retract(
                    assembly, planning_gripper_width_m, retract_cfg
                )
            if retract_frame != 'base_link':
                raise ValueError(f'不支持的装配退刀参考系：{retract_frame!r}')
        approach = assembly.get('final_approach')
        if not approach:
            raise ValueError('装配退刀需要有效的 assembly.final_approach 直线定义')
        cached = getattr(self, '_cached_assembly_runtime', None)
        q_cur = assembly.get('joint_positions_rad')
        if (cached is not None and q_cur is not None
                and cached[0] == id(assembly)
                and cached[1] == tuple(float(v) for v in q_cur)
                and cached[2] == assembly.get('source_sha256')
                and cached[3] == assembly.get('slot_id')):
            runtime = cached[4]
        else:
            runtime = self.validate_assembly_goal(assembly)
        goal_matrix = np.array(runtime['T_base_flange_model'])
        retract_direction = -int(approach['direction'])
        retract_distance = float(approach['distance_m'])
        retract_max_speed = float(approach.get('max_speed_m_s', 0.01))
        if retract_direction not in (-1, 1) or not 0.005 <= retract_distance <= 0.1 or not 0 < retract_max_speed <= 0.01:
            raise ValueError('装配退刀参数无效：需要 base_link Y轴、5–100mm长度与<=10mm/s限速')
        retract_matrix = goal_matrix.copy()
        retract_matrix[1, 3] += retract_direction * retract_distance
        request = GetCartesianPath.Request()
        request.header.frame_id = self.args.base_frame
        request.group_name = self.args.group
        request.link_name = self.args.tip_link
        request.start_state.joint_state.name = list(assembly['joint_names']) + ['gripper']
        request.start_state.joint_state.position = list(assembly['joint_positions_rad']) + [float(planning_gripper_width_m)]
        request.waypoints = [pose_matrix(transform_to_pose(retract_matrix))]
        request.max_step = 0.001
        request.jump_threshold = 2.0
        request.revolute_jump_threshold = 0.1
        request.avoid_collisions = True
        request.max_velocity_scaling_factor = self.args.vel
        request.max_acceleration_scaling_factor = self.args.acc
        # 从装配固定六轴构型沿反向Y轴（当前+Y）直线退刀，严禁回退普通关节规划。
        response = self._call_service(GetCartesianPath, 'compute_cartesian_path', request)
        if (response.error_code.val != MoveItErrorCodes.SUCCESS or not math.isfinite(response.fraction)
                or response.fraction < 1.0-1e-9):
            raise ValueError(f'装配退刀Y轴直线未完整规划：fraction={response.fraction:.6f}')
        trajectory, _ = validate_cartesian_trajectory(response.solution, assembly, label='装配退刀笛卡尔轨迹')
        joints = trajectory.joint_trajectory
        fk_batch = getattr(self, '_assembly_fk_batch', None)
        if callable(fk_batch) and '_assembly_fk' not in getattr(self, '__dict__', {}):
            transforms = fk_batch(joints.joint_names, [point.positions for point in joints.points])
        else:
            transforms = [self._assembly_fk(joints.joint_names, point.positions) for point in joints.points]
        checked = validate_y_approach(transforms, retract_direction, retract_distance)
        radii = [runtime['flange_lever_bounds_m'][name] for name in joints.joint_names]
        speed_bound = limit_flange_speed(joints, radii, retract_max_speed)
        self._check_trajectory_state_validity(joints, planning_gripper_width_m, label='装配退刀直线')
        self._cartesian_trajectories['assembly_retract'] = trajectory
        return {
            'name': 'assembly_retract',
            'kind': 'cartesian_y',
            'joint_names': list(joints.joint_names),
            'joint_positions_rad': list(joints.points[-1].positions),
            'pose': transform_to_pose(transforms[-1]),
            'T_base_flange': transforms[-1].tolist(),
            'planning_gripper_width_m': float(planning_gripper_width_m),
            'joint_goal_tolerance_rad': 0.001,
            'retract_spec': {
                'frame_id': 'base_link',
                'axis': 'y',
                'direction': retract_direction,
                'distance_m': retract_distance,
                'max_speed_m_s': retract_max_speed,
            },
            'cartesian_check': dict(
                checked,
                max_speed_m_s=speed_bound,
                speed_check='spline_upper_bound',
                collision_checked_points=len(joints.points),
                trajectory=message_to_ordereddict(trajectory),
            ),
        }

    def plan_or_execute_cartesian(self, stage, plan_only, start_positions):
        stage_name = stage.get('name', 'assembly')
        trajectories = getattr(self, '_cartesian_trajectories', {})
        trajectory = trajectories.get(stage_name)
        if trajectory is None and stage_name == 'assembly':
            trajectory = self._assembly_cartesian
        if trajectory is None:
            raise ValueError(f'{stage_name}笛卡尔直线尚未准备')
        joints = trajectory.joint_trajectory
        expected = [joints.points[0].positions[joints.joint_names.index(n)] for n in self.args.joints]
        actual = start_positions if plan_only else [self._joint_positions[n] for n in self.args.joints]
        if actual is None or np.max(np.abs(np.array(actual)-expected)) > 0.005:
            raise ValueError(f'{stage_name}直线入口六轴偏差超过0.005rad，拒绝拼接')
        if plan_only:
            if stage_name in ('assembly_retract', 'assembly_rotate'):
                width = stage.get('planning_gripper_width_m', self.spec['gripper']['close_width_m'])
                label = '装配退刀直线' if stage_name == 'assembly_retract' else '装配预旋转'
                self._check_trajectory_state_validity(joints, width, label=label)
        else:
            self._require_joint_feedback(['gripper'])
            if stage_name == 'assembly_retract':
                pre_label = '装配退刀直线执行前'
            elif stage_name == 'assembly_rotate':
                pre_label = '装配预旋转执行前'
            else:
                pre_label = '装配直线执行前'
            self._check_trajectory_state_validity(
                joints,
                self._joint_positions['gripper'],
                label=pre_label,
            )
            self._require_safe_diagnostics()
            if stage_name == 'assembly_retract' and getattr(self.args, 'release_after_assembly', False):
                self.require_released_gripper()
            else:
                self.require_held_gripper()
            self._require_joint_feedback()
            actual = [self._joint_positions[n] for n in self.args.joints]
            if np.max(np.abs(np.array(actual)-expected)) > 0.005:
                raise ValueError(f'{stage_name}直线执行前入口状态发生变化')
            if not self._execute_trajectory.wait_for_server(timeout_sec=5.0):
                raise RuntimeError('官方ExecuteTrajectory未就绪')
            self._require_safe_diagnostics()
            goal = ExecuteTrajectory.Goal()
            goal.trajectory = trajectory
            future = self._execute_trajectory.send_goal_async(goal)
            if not self._spin_for(10.0, future.done):
                raise RuntimeError(f'{stage_name}直线发送超时')
            handle = future.result()
            if handle is None or not handle.accepted:
                raise RuntimeError(f'{stage_name}直线执行被拒绝')
            wrapped = self._action_result(
                handle,
                self.args.goal_timeout,
                '装配退刀直线' if stage_name == 'assembly_retract' else ('装配预旋转' if stage_name == 'assembly_rotate' else '装配直线'),
                monitor=True,
            )
            if wrapped.status != GoalStatus.STATUS_SUCCEEDED or wrapped.result.error_code.val != MoveItErrorCodes.SUCCESS:
                raise RuntimeError(f'{stage_name}直线执行失败')
        return {'name': stage_name, 'ok': True, 'plan_only': plan_only,
                'trajectory_points': len(joints.points), 'cartesian_check': stage['cartesian_check'],
                'final_joint_positions': [joints.points[-1].positions[joints.joint_names.index(n)]
                                          for n in self.args.joints]}

    def plan_and_execute_cartesian_line(
        self,
        name,
        start_joints,
        target_T,
        *,
        plan_only,
        urdf_text=None,
        max_speed_m_s=0.030,
        max_angular_speed_deg_s=15.0,
        max_step_m=0.002,
        max_joint_jump_deg=35.0,
        label=None,
    ):
        """通用短距笛卡尔直线规划与执行：经 FK 测地校验、防翻肘校验、限速与逐点碰撞检查后下发。"""
        step_label = label or f'笛卡尔直线({name})'
        started = time.monotonic()
        self._require_joint_feedback()
        if not plan_only:
            self._require_safe_diagnostics()

        if urdf_text is None:
            urdf_text = getattr(self, '_cached_urdf', None)
            if urdf_text is None:
                req_p = GetParameters.Request()
                req_p.names = ['robot_description']
                urdf_text = self._call_service(GetParameters, 'move_group/get_parameters', req_p).values[0].string_value
                if hasattr(self, '_cached_urdf'):
                    self._cached_urdf = urdf_text

        q_start = list(start_joints) if plan_only else [self._joint_positions[n] for n in self.args.joints]
        if not plan_only and start_joints is not None:
            if float(np.max(np.abs(np.array(q_start) - np.array(start_joints)))) > 0.02:
                raise RuntimeError(f'{step_label}执行前当前关节与预期起点偏差超过0.02rad')
        T_start_fk = self._assembly_fk(self.args.joints, q_start)
        gripper_width = float(self._joint_positions['gripper']) if 'gripper' in self._joint_positions else 0.0

        req = GetCartesianPath.Request()
        req.header.frame_id = self.args.base_frame
        req.group_name = self.args.group
        req.link_name = self.args.tip_link
        req.start_state.joint_state.name = list(self.args.joints) + ['gripper']
        req.start_state.joint_state.position = list(q_start) + [gripper_width]
        req.waypoints = [pose_matrix(transform_to_pose(target_T))]
        req.max_step = float(max_step_m)
        req.jump_threshold = 2.0
        req.revolute_jump_threshold = 0.1
        req.avoid_collisions = True
        req.max_velocity_scaling_factor = self.args.vel
        req.max_acceleration_scaling_factor = self.args.acc
        resp = self._call_service(GetCartesianPath, 'compute_cartesian_path', req)
        if (resp.error_code.val != MoveItErrorCodes.SUCCESS or not math.isfinite(resp.fraction)
                or resp.fraction < 1.0 - 1e-9):
            raise ValueError(f'{step_label}笛卡尔直线未完整规划：fraction={resp.fraction:.6f}')

        stage_stub = {'joint_names': list(self.args.joints), 'joint_positions_rad': list(q_start)}
        trajectory, _ = validate_cartesian_trajectory(
            resp.solution, stage_stub, label=step_label, expected_start_positions=q_start
        )
        joints = trajectory.joint_trajectory
        fk_batch = getattr(self, '_assembly_fk_batch', None)
        if callable(fk_batch) and '_assembly_fk' not in getattr(self, '__dict__', {}):
            transforms = fk_batch(joints.joint_names, [p.positions for p in joints.points])
        else:
            transforms = [self._assembly_fk(joints.joint_names, p.positions) for p in joints.points]
        geodesic = validate_cartesian_geodesic_motion(
            transforms, T_start_fk, target_T, label=step_label
        )
        q_end = [float(joints.points[-1].positions[joints.joint_names.index(n)]) for n in self.args.joints]
        ik_check = validate_anchor_ik_solution(
            q_end,
            q_start,
            urdf_text,
            joint_names=self.args.joints,
            max_joint_jump_deg=max_joint_jump_deg,
            actual_flange=transforms[-1],
            expected_flange=target_T,
            label=step_label,
        )
        lever_bounds = dict(zip(self.args.joints, flange_lever_bounds(urdf_text, self.args.joints)))
        radii = [lever_bounds[n] for n in joints.joint_names]
        lin_bound, ang_bound = limit_rotation_speed(
            joints,
            radii,
            float(max_speed_m_s),
            math.radians(float(max_angular_speed_deg_s)),
        )
        self._check_trajectory_state_validity(joints, gripper_width, label=step_label)

        if not plan_only:
            self._require_joint_feedback()
            self._require_safe_diagnostics()
            actual_now = [self._joint_positions[n] for n in self.args.joints]
            if float(np.max(np.abs(np.array(actual_now) - np.array(q_start)))) > 0.005:
                raise RuntimeError(f'{step_label}执行前起点状态发生变化')
            if not self._execute_trajectory.wait_for_server(timeout_sec=5.0):
                raise RuntimeError('官方ExecuteTrajectory未就绪')
            self._require_safe_diagnostics()
            goal = ExecuteTrajectory.Goal()
            goal.trajectory = trajectory
            future = self._execute_trajectory.send_goal_async(goal)
            if not self._spin_for(10.0, future.done):
                raise RuntimeError(f'{step_label}发送超时')
            handle = future.result()
            if handle is None or not handle.accepted:
                raise RuntimeError(f'{step_label}执行被拒绝')
            wrapped = self._action_result(handle, self.args.goal_timeout, step_label, monitor=True)
            if wrapped.status != GoalStatus.STATUS_SUCCEEDED or wrapped.result.error_code.val != MoveItErrorCodes.SUCCESS:
                raise RuntimeError(
                    f'{step_label}执行失败：status={wrapped.status}, '
                    f'error_code={wrapped.result.error_code.val}'
                )

        return {
            'name': name,
            'ok': True,
            'plan_only': plan_only,
            'kind': 'cartesian_line',
            'elapsed_s': time.monotonic() - started,
            'trajectory_points': len(joints.points),
            'final_joint_positions': q_end,
            'final_T_base_flange': transforms[-1].tolist(),
            'cartesian_check': dict(
                geodesic,
                max_speed_m_s=lin_bound,
                max_angular_speed_rad_s=ang_bound,
                max_angular_speed_deg_s=math.degrees(ang_bound),
                speed_check='spline_upper_bound',
                collision_checked_points=len(joints.points),
            ),
            'ik_check': ik_check,
        }

    def require_held_gripper(self):
        self._require_joint_feedback(['gripper'])
        width = self._joint_positions['gripper']
        if not 0 <= width <= 0.01:
            raise ValueError(f'装配转移前夹爪未保持闭合：{width:.4f}m')
        return {'width_m': width, 'note': '闭合反馈不等于独立确认夹持成功'}

    def require_released_gripper(self):
        self._require_joint_feedback(['gripper'])
        width = self._joint_positions['gripper']
        open_width = float(self.spec['gripper']['open_width_m'])
        if width < open_width - 0.01:
            raise ValueError(f'装配退刀前夹爪未保持打开：width={width:.4f}m, expected>={open_width - 0.01:.4f}m')
        return {'width_m': width, 'expected_open_width_m': open_width}

    def require_control_gate_ready(self):
        if not self._gate.wait_for_service(timeout_sec=5.0):
            raise RuntimeError('官方控制门控服务未就绪')
        return {'gate_service': resolved(self.args.namespace, self.args.gate_service), 'ready': True}

    def wait_actual_joints(self, stage):
        errors = {}
        def arrived():
            check_diag = getattr(self, '_require_safe_diagnostics', None)
            if callable(check_diag):
                check_diag()
            self._require_joint_feedback(stage['joint_names'])
            errors.update({name: abs(self._joint_positions[name] - value)
                           for name, value in zip(stage['joint_names'], stage['joint_positions_rad'])})
            return max(errors.values()) <= self.args.arrival_joint_tolerance_rad
        if not self._spin_for(self.args.arrival_timeout, arrived):
            raise RuntimeError(f'装配六轴到位超时：{errors}')
        return {'joint_errors_rad': dict(errors),
                'tolerance_rad': self.args.arrival_joint_tolerance_rad}

    def _wait_stable_arrival(self, stage, *, label='装配'):
        target = np.array(stage['T_base_flange'])
        stable_since = None
        measured = {}
        def stable():
            nonlocal stable_since, measured
            now = time.monotonic()
            check_diag = getattr(self, '_require_safe_diagnostics', None)
            if callable(check_diag):
                check_diag()
            self._require_joint_feedback(stage['joint_names'])
            if self._tcp_pose is None or now-self._tcp_seen_at > 0.1:
                stable_since = None
                return False
            actual = matrix_from_pose(self._tcp_pose)
            errors = {n: abs(self._joint_positions[n]-q)
                      for n, q in zip(stage['joint_names'], stage['joint_positions_rad'])}
            measured = {'position_error_m': float(np.linalg.norm(actual[:3,3]-target[:3,3])),
                        'rotation_error_rad': rotation_angle(actual[:3,:3], target[:3,:3]),
                        'joint_errors_rad': errors,
                        'actual_joint_positions_rad': [self._joint_positions[n] for n in stage['joint_names']],
                        'actual_T_base_flange': actual.tolist()}
            # 同一轮反馈同时满足关节、位置及姿态，持续0.5秒后才报告到位。
            good = (measured['position_error_m'] <= 0.002 and measured['rotation_error_rad'] <= 0.01
                    and max(errors.values()) <= min(self.args.arrival_joint_tolerance_rad, 0.005))
            if not good:
                stable_since = None
                return False
            stable_since = now if stable_since is None else stable_since
            return now-stable_since >= 0.5
        if not self._spin_for(self.args.arrival_timeout, stable):
            raise RuntimeError(f'{label}稳定到位超时（2mm/0.01rad/0.005rad，持续0.5s）：{measured}')
        return dict(measured, stable_duration_s=0.5)

    def wait_assembly_arrival(self, stage):
        return WireMoveGroup._wait_stable_arrival(self, stage, label='装配')

    def wait_start_pose_arrival(self, stage):
        return WireMoveGroup._wait_stable_arrival(self, stage, label='开始位置')

    def wait_grasp_angle(self):
        review = self.spec['closing_angle_review']
        tangent = review['wire_tangent_base']
        plan = next(s for s in self.spec['stages'] if s['name'] == 'grasp')
        flange = np.array(plan['T_base_flange'])[:3,:3]
        # 从已验收的目标轴得到工具旋转偏置，真实闭合轴随法兰反馈更新。
        goal_closing = np.array(self.spec['grasp_closing_direction_base'])
        closing_in_flange = flange.T @ goal_closing
        result = {}
        def valid():
            check_diag = getattr(self, '_require_safe_diagnostics', None)
            if callable(check_diag):
                check_diag()
            if self._tcp_pose is None or time.monotonic()-self._tcp_seen_at > 0.1:
                return False
            angle = closing_angle_deg(matrix_from_pose(self._tcp_pose)[:3,:3] @ closing_in_flange, tangent)
            result['actual_closing_angle_deg'] = angle
            return angle >= CLOSING_MIN_DEG-1e-8
        if not self._spin_for(self.args.arrival_timeout, valid):
            raise ValueError(f'闭合前真实夹角不满足85–90度：{result}')
        return result

    def wait_actual_pose(self, name, target_pose, timeout=None):
        timeout = self.args.arrival_timeout if timeout is None else timeout
        target = matrix_from_pose(pose_matrix(target_pose))
        expected_at = time.monotonic() + timeout
        best = None
        while time.monotonic() < expected_at:
            rclpy.spin_once(self, timeout_sec=0.05)
            check_diag = getattr(self, '_require_safe_diagnostics', None)
            if callable(check_diag):
                check_diag()
            if self._tcp_pose is None:
                continue
            if time.monotonic() - self._tcp_seen_at > 1.0:
                continue
            actual = matrix_from_pose(self._tcp_pose)
            position_error = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
            angle_error = rotation_angle(actual[:3, :3], target[:3, :3])
            best = (position_error, angle_error)
            if (position_error <= self.args.arrival_position_tolerance_m
                    and angle_error <= self.args.arrival_orientation_tolerance_rad):
                return {
                    'name': name,
                    'position_error_m': position_error,
                    'rotation_error_rad': angle_error,
                    'tcp_feedback_age_s': time.monotonic() - self._tcp_seen_at,
                }
        if best is None:
            raise RuntimeError(f'{name}执行后没有收到真实TCP反馈')
        raise RuntimeError(
            f'{name}执行后真实TCP未到目标：'
            f'{best[0] * 1000:.2f}mm/{math.degrees(best[1]):.2f}deg'
        )

    def call_gate(self, enabled):
        if not self._gate.wait_for_service(timeout_sec=5.0):
            raise RuntimeError('官方控制门控服务未就绪')
        request = SetBool.Request()
        request.data = bool(enabled)
        future = self._gate.call_async(request)
        if not enabled:
            try:
                done = self._spin_for(5.0, future.done, check_cancel=False)
            except TypeError:
                done = self._spin_for(5.0, future.done)
        else:
            done = self._spin_for(5.0, future.done)
        if not done:
            raise RuntimeError('控制门控服务响应超时')
        response = future.result()
        if response is None or not response.success:
            raise RuntimeError(f'控制门控调用失败：{getattr(response, "message", "")}')

    def command_gripper(self, width, effort, *, expect_open=False, duration_s=None):
        self._require_joint_feedback(list(self.args.joints)+['gripper'])
        preclose = self._joint_positions.get('gripper')
        self._require_safe_diagnostics()
        try:
            self.call_gate(True)
            if not self._gripper_action.wait_for_server(timeout_sec=self.args.feedback_timeout):
                raise RuntimeError(
                    '官方夹爪FollowJointTrajectory Action未就绪：'
                    f'{namespaced(self.args.namespace, "gripper_controller/follow_joint_trajectory")}'
                )
            point = JointTrajectoryPoint()
            point.positions = [float(width)]
            # 官方JTC明确拒绝effort字段；夹持力使用驱动的gripper_default_effort。
            dur = 2.0 if duration_s is None else max(0.1, float(duration_s))
            dur_sec = int(dur)
            dur_nsec = int(round((dur - dur_sec) * 1e9))
            if dur_nsec >= 1_000_000_000:
                dur_sec += 1
                dur_nsec -= 1_000_000_000
            point.time_from_start = RosDuration(sec=dur_sec, nanosec=dur_nsec)
            trajectory = JointTrajectory()
            trajectory.joint_names = ['gripper']
            trajectory.points = [point]
            goal = FollowJointTrajectory.Goal()
            goal.trajectory = trajectory
            self._require_safe_diagnostics()
            send_future = self._gripper_action.send_goal_async(goal)
            if not self._spin_for(10.0, send_future.done):
                raise RuntimeError('夹爪轨迹发送超时')
            handle = send_future.result()
            if handle is None or not handle.accepted:
                raise RuntimeError('夹爪轨迹未被官方控制器接受')
            wrapped = self._action_result(handle, 15.0, '夹爪轨迹', monitor=True)
            if (wrapped.status != GoalStatus.STATUS_SUCCEEDED
                    or wrapped.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL):
                raise RuntimeError(
                    f'夹爪轨迹执行失败：status={wrapped.status}, '
                    f'error_code={wrapped.result.error_code}'
                )
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=0.05)
                if time.monotonic()-self._joint_seen_at.get('gripper', -math.inf) > 1.:
                    continue
                actual = self._joint_positions.get('gripper')
                if actual is None:
                    continue
                if expect_open and actual >= width - 0.01:
                    break
                if not expect_open and actual <= 0.01:
                    break
            self._require_joint_feedback(['gripper'])
            actual = self._joint_positions.get('gripper')
            if actual is None or (expect_open and actual < width - 0.01):
                raise RuntimeError(f'夹爪未达到开口目标：requested={width}, actual={actual}')
            if not expect_open and actual > 0.01:
                raise RuntimeError(f'夹爪闭合反馈未下降：before={preclose}, actual={actual}')
            return {
                'commanded_width_m': float(width),
                'commanded_force_n': float(effort),
                'width_before_m': preclose,
                'width_after_m': self._joint_positions.get('gripper'),
            }
        finally:
            self.call_gate(False)

    def ensure_gripper_open(self, width, effort, *, skip_tolerance_m=0.005):
        """起动前确认夹爪已张开：偏差<=5mm直接0s跳过并记录审计，否则按行程快速张开（0.4–0.8s）。"""
        self._require_joint_feedback(list(self.args.joints) + ['gripper'])
        preclose = self._joint_positions.get('gripper')
        self._require_safe_diagnostics()
        target_width = float(width)
        if preclose is not None and float(preclose) >= target_width - float(skip_tolerance_m):
            return {
                'commanded_width_m': target_width,
                'commanded_force_n': float(effort),
                'width_before_m': float(preclose),
                'width_after_m': float(preclose),
                'skipped_already_open': True,
                'trajectory_duration_s': 0.0,
            }
        delta = max(0.0, target_width - float(preclose or 0.0))
        open_duration_s = max(0.4, min(0.8, 0.3 + (delta / 0.10) * 0.5))
        res = self.command_gripper(target_width, effort, expect_open=True, duration_s=open_duration_s)
        res['skipped_already_open'] = False
        res['trajectory_duration_s'] = round(open_duration_s, 3)
        return res


def run_motion_sequence(node, args, spec, report, recheck_source):
    """成功完成闭合及抬升后才转移；按显式参数执行装配后松爪与安全退回开始位置，任一异常直接中断。"""
    import time as _time

    timing_ms = report.setdefault('timing_ms', {})
    if hasattr(node, 'resolve_parallel_jaw_symmetry'):
        t_ik0 = _time.perf_counter()
        report['feedback_checks']['parallel_jaw_ik_symmetry'] = node.resolve_parallel_jaw_symmetry(spec)
        timing_ms['parallel_jaw_ik_ms'] = round((_time.perf_counter() - t_ik0) * 1000.0, 1)
    assembly = next((stage for stage in spec['stages'] if stage['name'] == 'assembly'), None)
    release_after_assembly = bool(getattr(args, 'release_after_assembly', False))
    return_to_start = bool(getattr(args, 'return_to_start', False))
    if args.execute:
        recheck_source()
        node._motion_audit.attempt('gripper_open')
        t_open0 = _time.perf_counter()
        if hasattr(node, 'ensure_gripper_open'):
            open_res = node.ensure_gripper_open(
                spec['gripper']['open_width_m'],
                spec['gripper']['force_n'],
            )
        else:
            open_res = node.command_gripper(
                spec['gripper']['open_width_m'],
                spec['gripper']['force_n'],
                expect_open=True,
            )
        report['gripper_results'].append(open_res)
        timing_ms['gripper_open_ms'] = round((_time.perf_counter() - t_open0) * 1000.0, 1)
    start_positions, start_is_diff = None, True
    for name in ('pregrasp', 'grasp'):
        if args.execute:
            recheck_source()
            node._motion_audit.attempt(name)
        if name == 'pregrasp':
            t_main_start = report.get('_t_main_start')
            if t_main_start is not None:
                timing_ms['pre_motion_total_ms'] = round((_time.perf_counter() - t_main_start) * 1000.0, 1)
                print(
                    f"[耗时] MoveIt起动前总计 {timing_ms['pre_motion_total_ms']:.0f}ms "
                    f"(加载与来源复验 {timing_ms.get('load_and_spec_ms', 0):.0f}ms + "
                    f"ROS就绪 {timing_ms.get('ros_init_and_wait_ready_ms', 0):.0f}ms + "
                    f"装配校验 {timing_ms.get('assembly_prepare_ms', 0):.0f}ms + "
                    f"对称IK {timing_ms.get('parallel_jaw_ik_ms', 0):.0f}ms + "
                    f"预开爪 {timing_ms.get('gripper_open_ms', 0):.0f}ms)",
                    flush=True,
                )
        stage = next(item for item in spec['stages'] if item['name'] == name)
        result = node.plan_or_execute(name, stage, not args.execute, start_positions, start_is_diff)
        report['motion_results'].append(result)
        if args.execute:
            report['feedback_checks'][f'{name}_arrival'] = node.wait_actual_pose(name, stage['pose'])
        else:
            start_positions, start_is_diff = result['final_joint_positions'], False
    if args.execute:
        recheck_source()
        if spec.get('closing_angle_review', {}).get('passed'):
            report['feedback_checks']['grasp_closing_angle'] = node.wait_grasp_angle()
        node._motion_audit.attempt('gripper_close')
        report['gripper_results'].append(
            node.command_gripper(spec['gripper']['close_width_m'], spec['gripper']['force_n']))
    if args.execute or assembly is not None:
        lift = next(item for item in spec['stages'] if item['name'] == 'lift')
        if args.execute:
            recheck_source()
            node._motion_audit.attempt('lift')
        result = node.plan_or_execute('lift', lift, not args.execute, start_positions, start_is_diff)
        report['motion_results'].append(result)
        if args.execute:
            report['feedback_checks']['lift_arrival'] = node.wait_actual_pose('lift', lift['pose'])
        else:
            start_positions, start_is_diff = result['final_joint_positions'], False
    if assembly is not None:
        if args.execute:
            recheck_source()
            node._require_safe_diagnostics()
            report['feedback_checks']['assembly_runtime'] = node.validate_assembly_goal(assembly)
            report['feedback_checks']['assembly_gripper_before'] = node.require_held_gripper()
        entry = next((s for s in spec['stages'] if s['name'] == 'assembly_entry'), None)
        if entry is not None:
            if args.execute:
                recheck_source()
                node._motion_audit.attempt('assembly_entry')
            result = node.plan_or_execute('assembly_entry', entry, not args.execute, start_positions, start_is_diff)
            report['motion_results'].append(result)
            if args.execute:
                report['feedback_checks']['assembly_entry_arrival'] = node.wait_assembly_arrival(entry)
                recheck_source()
                node._require_safe_diagnostics()
                node.require_held_gripper()
            else:
                start_positions, start_is_diff = result['final_joint_positions'], False
        rotate = next((s for s in spec['stages'] if s['name'] == 'assembly_rotate'), None)
        if rotate is not None:
            if rotate.get('kind') != 'cartesian_rot':
                raise ValueError('assembly_rotate 必须使用笛卡尔预旋转轨迹，禁止回退普通关节规划')
            if args.execute:
                recheck_source()
                node._require_safe_diagnostics()
                node.require_held_gripper()
                node._motion_audit.attempt('assembly_rotate')
            rotate_result = node.plan_or_execute(
                'assembly_rotate', rotate, not args.execute, start_positions, start_is_diff)
            report['motion_results'].append(rotate_result)
            if args.execute:
                report['feedback_checks']['assembly_rotate_arrival'] = node.wait_assembly_arrival(rotate)
                recheck_source()
                node._require_safe_diagnostics()
                node.require_held_gripper()
            else:
                start_positions, start_is_diff = rotate_result['final_joint_positions'], False
        if args.execute:
            node._motion_audit.attempt('assembly')
        assembly_result = node.plan_or_execute(
            'assembly', assembly, not args.execute, start_positions, start_is_diff)
        report['motion_results'].append(assembly_result)
        if args.execute:
            if assembly.get('final_approach'):
                report['feedback_checks']['assembly_arrival'] = node.wait_assembly_arrival(assembly)
            else:
                report['feedback_checks']['assembly_joint_arrival'] = node.wait_actual_joints(assembly)
                report['feedback_checks']['assembly_arrival'] = node.wait_actual_pose('assembly', assembly['pose'])
            report['feedback_checks']['assembly_gripper_after'] = node.require_held_gripper()
        else:
            start_positions, start_is_diff = assembly_result['final_joint_positions'], False

        if release_after_assembly:
            if args.execute:
                recheck_source()
                node._require_safe_diagnostics()
                node._motion_audit.attempt('gripper_release')
                release_result = node.command_gripper(
                    spec['gripper']['open_width_m'],
                    spec['gripper']['force_n'],
                    expect_open=True,
                )
                release_result['stage'] = 'release_after_assembly'
                report['gripper_results'].append(release_result)
                report['feedback_checks']['assembly_gripper_release'] = release_result
            else:
                report['feedback_checks']['assembly_gripper_release_planned'] = {
                    'planned_width_m': float(spec['gripper']['open_width_m']),
                    'executed': False,
                }

        retract = next((s for s in spec['stages'] if s['name'] == 'assembly_retract'), None)
        return_start = next((s for s in spec['stages'] if s['name'] == 'return_start'), None)
        if return_to_start or retract is not None or return_start is not None:
            if retract is None or return_start is None:
                raise ValueError('回开始位置缺少 assembly_retract 直线退刀或 return_start 阶段')
            if retract.get('kind') not in ('cartesian_y', 'cartesian_tool'):
                raise ValueError('assembly_retract 必须使用笛卡尔Y轴直线退刀（或工具系直线退刀），禁止回退普通关节规划')
            if args.execute:
                recheck_source()
                node._require_safe_diagnostics()
                if not release_after_assembly:
                    report['feedback_checks']['assembly_retract_gripper_before'] = node.require_held_gripper()
                node._motion_audit.attempt('assembly_retract')
            retract_result = node.plan_or_execute(
                'assembly_retract', retract, not args.execute, start_positions, start_is_diff)
            report['motion_results'].append(retract_result)
            if args.execute:
                report['feedback_checks']['assembly_retract_arrival'] = node.wait_assembly_arrival(retract)
            else:
                start_positions, start_is_diff = retract_result['final_joint_positions'], False

            if args.execute:
                recheck_source()
                node._require_safe_diagnostics()
                report['feedback_checks']['return_start_runtime'] = node.validate_start_pose_goal(return_start)
                node._motion_audit.attempt('return_start')
            return_result = node.plan_or_execute(
                'return_start', return_start, not args.execute, start_positions, start_is_diff)
            report['motion_results'].append(return_result)
            if args.execute:
                wait_return = getattr(node, 'wait_start_pose_arrival', node.wait_assembly_arrival)
                report['feedback_checks']['return_start_arrival'] = wait_return(return_start)
    report['status'] = 'executed' if args.execute else 'planned_only'


def main():
    import json as _json
    import time as _time
    from pathlib import Path as _Path

    t_main0 = _time.perf_counter()
    args = parser().parse_args()
    release_after_assembly = bool(getattr(args, 'release_after_assembly', False))
    return_to_start = bool(getattr(args, 'return_to_start', False))
    start_pose_path = getattr(args, 'start_pose', None)
    assembly_fixture_path = getattr(args, 'assembly_fixture', None)
    assembly_slot = getattr(args, 'slot', 'row0_col0')
    try:
        if args.report is not None and args.report.exists():
            raise ValueError(f'报告路径已存在，拒绝覆盖：{args.report}')
        if args.assembly_target is not None and assembly_fixture_path is not None:
            raise ValueError('--assembly-target 与 --assembly-fixture 互斥，不可同时指定')
        has_assembly = (args.assembly_target is not None) or (assembly_fixture_path is not None)
        if release_after_assembly and not has_assembly:
            raise ValueError('开启 --release-after-assembly 必须同时提供 --assembly-target 或 --assembly-fixture')
        if return_to_start and not has_assembly:
            raise ValueError('开启 --return-to-start 必须同时提供有效的 --assembly-target 或 --assembly-fixture')
        source, recognition = load_recognition(args.recognition)
        source_hash = sha256(source)
        spec = build_motion_spec(
            recognition,
            args.candidate_id,
            frame_id=args.base_frame,
            tip_link=args.tip_link,
            expected_parent_frame=args.expected_parent_frame,
            allow_nominal_urdf_tool=args.allow_nominal_urdf_tool,
            binding_file=args.binding,
        )
        assembly = None
        start_pose = None
        post_assembly_gripper_width = None
        if args.assembly_target is not None:
            assembly = load_assembly_target(args.assembly_target, root=ROOT,
                                            frame_id=args.base_frame, joints=args.joints)
            assembly['planning_gripper_width_m'] = spec['gripper']['close_width_m']
            next(s for s in spec['stages'] if s['name'] == 'lift')['planning_gripper_width_m'] = spec['gripper']['close_width_m']
            spec['stages'].append(assembly)
            spec['warnings'] = list(dict.fromkeys(spec.get('warnings', []) + assembly['warnings']))
        elif assembly_fixture_path is not None:
            expected_serial = spec.get('camera_serial') or recognition.get('camera_serial')
            assembly = load_fixture_slot_stage(
                assembly_fixture_path,
                assembly_slot,
                root=ROOT,
                frame_id=args.base_frame,
                joints=args.joints,
                expected_camera_serial=expected_serial,
                require_converged=True,
            )
            assembly['planning_gripper_width_m'] = spec['gripper']['close_width_m']
            next(s for s in spec['stages'] if s['name'] == 'lift')['planning_gripper_width_m'] = spec['gripper']['close_width_m']
            spec['stages'].append(assembly)
            spec['warnings'] = list(dict.fromkeys(spec.get('warnings', []) + assembly['warnings']))
        if return_to_start:
            if assembly is None or not assembly.get('final_approach'):
                raise ValueError('开启 --return-to-start 需要装配目标包含有效的 final_approach 直线定义')
            if start_pose_path is None:
                raise ValueError('开启 --return-to-start 必须提供有效的 --start-pose')
            start_pose = load_start_pose(start_pose_path, root=ROOT,
                                         frame_id=args.base_frame, joints=args.joints)
            post_assembly_gripper_width = (
                spec['gripper']['open_width_m']
                if release_after_assembly
                else spec['gripper']['close_width_m']
            )
            start_pose['planning_gripper_width_m'] = post_assembly_gripper_width
            spec['stages'].append(start_pose)
            extra_warnings = list(start_pose['warnings'])
            if not release_after_assembly:
                extra_warnings.append('returning_to_start_with_gripper_closed')
            spec['warnings'] = list(dict.fromkeys(spec.get('warnings', []) + extra_warnings))
        if args.execute and not spec['execution_allowed']:
            raise ValueError('真机执行阻断：'+', '.join(spec['execution_blockers']))
    except (OSError, ValueError) as exc:
        print(f'视觉抓取适配失败：{exc}', file=sys.stderr)
        return 2
    load_and_spec_ms = round((_time.perf_counter() - t_main0) * 1000.0, 1)

    # 首次 build_motion_spec 已完成完整来源重算验证；收集所有底层依赖文件的 SHA-256，
    # 供同会话后续阶段快速校验未篡改，避免每阶段重复解码 PNG 和重跑平面拟合。
    provenance_hashes = []
    if spec.get('execution_allowed') and isinstance(recognition, dict):
        pol = recognition.get('grasp_policy') or {}
        prov = pol.get('source_provenance') if isinstance(pol, dict) else None
        if isinstance(prov, dict) and prov.get('schema_version') == 1 and isinstance(prov.get('files'), dict):
            try:
                snap_root = _Path(prov['snapshot']).resolve(strict=True)
                for rel_name, expected_sha in prov['files'].items():
                    provenance_hashes.append((snap_root / rel_name, str(expected_sha), rel_name))
                for key_label in ('tool', 'fixed_plane'):
                    fc = prov.get(key_label)
                    if isinstance(fc, dict) and fc.get('path') and fc.get('sha256'):
                        provenance_hashes.append((_Path(fc['path']).resolve(strict=True), str(fc['sha256']), key_label))
                binding_p = _Path(args.binding or (ROOT / 'configs/wire_handeye_00R6.json')).resolve(strict=True)
                provenance_hashes.append((binding_p, sha256(binding_p), 'binding'))
                bdoc = _json.loads(binding_p.read_text(encoding='utf-8'))
                he_root = _Path(bdoc['handeye_root'])
                if not he_root.is_absolute():
                    he_root = (ROOT / he_root).resolve(strict=True)
                rep_dir = he_root / bdoc['calibration_report']
                bsha = bdoc.get('sha256') or {}
                for k_name, fname in (('result', 'result.json'), ('camera', 'camera_used.json'), ('session', 'config_used.json')):
                    if k_name in bsha:
                        provenance_hashes.append((rep_dir / fname, str(bsha[k_name]), f'calibration/{fname}'))
                if bdoc.get('rgbd_parameter_file') and 'rgbd_parameters' in bsha:
                    provenance_hashes.append(
                        ((he_root / bdoc['rgbd_parameter_file']).resolve(strict=True), str(bsha['rgbd_parameters']), 'rgbd_parameters')
                    )
            except (OSError, KeyError, TypeError, ValueError):
                provenance_hashes = []

    # Ctrl+C 先交给 Python 保存报告和关闭门控，最后再释放 ROS 上下文。
    t_ros0 = _time.perf_counter()
    rclpy.init(signal_handler_options=SignalHandlerOptions.SIGTERM)
    node = WireMoveGroup(args, spec)
    def recheck_source():
        if assembly is not None:
            if assembly.get('schema_version') == 2:
                current = load_fixture_slot_stage(
                    assembly['source'],
                    assembly['slot_id'],
                    root=ROOT,
                    frame_id=args.base_frame,
                    joints=args.joints,
                    expected_camera_serial=assembly.get('camera_serial'),
                    require_converged=True,
                )
            else:
                current = load_assembly_target(assembly['source'], root=ROOT,
                                               frame_id=args.base_frame, joints=args.joints)
            if current['source_sha256'] != assembly['source_sha256']:
                raise ValueError('装配目标文件在会话期间改变')
        if start_pose is not None:
            current_start = load_start_pose(start_pose['source'], root=ROOT,
                                            frame_id=args.base_frame, joints=args.joints)
            if current_start['source_sha256'] != start_pose['source_sha256']:
                raise ValueError('开始位置文件在会话期间改变')
        if sha256(source) != source_hash:
            raise ValueError('识别文件在会话期间改变')
        if provenance_hashes:
            for dep_path, expected_sha, label in provenance_hashes:
                if sha256(dep_path) != expected_sha:
                    raise ValueError(f'执行前来源文件在会话期间改变：{label}')
            return
        checked = build_motion_spec(recognition, args.candidate_id, frame_id=args.base_frame,
                                    tip_link=args.tip_link, expected_parent_frame=args.expected_parent_frame,
                                    allow_nominal_urdf_tool=args.allow_nominal_urdf_tool, binding_file=args.binding)
        if not checked['execution_allowed']:
            raise ValueError('执行前来源或视觉门控复验失败：'+', '.join(checked['execution_blockers']))
    report = {
        'schema_version': 2,
        'status': 'started',
        'execute_requested': bool(args.execute),
        'release_after_assembly': release_after_assembly,
        'return_to_start': return_to_start,
        'source_recognition': str(source),
        'motion_spec': spec,
        'warnings': list(spec.get('warnings', [])),
        'feedback_checks': {},
        'motion_results': [],
        'gripper_results': [],
        'physical_motion_performed': False,
        'timing_ms': {'load_and_spec_ms': load_and_spec_ms},
        '_t_main_start': t_main0,
    }
    if assembly is not None and assembly.get('schema_version') == 2:
        report['source_assembly_fixture'] = assembly['source']
        report['assembly_slot_id'] = assembly['slot_id']
    if start_pose is not None:
        report['source_start_pose'] = start_pose['source']
    try:
        node.wait_ready(args.execute)
        report['feedback_checks']['parent_tip'] = node._require_parent_tip_identity()
        report['feedback_checks']['initial_joint_positions'] = {
            joint: node._joint_positions[joint] for joint in args.joints
        }
        report['timing_ms']['ros_init_and_wait_ready_ms'] = round((_time.perf_counter() - t_ros0) * 1000.0, 1)
        t_asm0 = _time.perf_counter()
        if assembly is not None:
            report['feedback_checks']['assembly_runtime_initial'] = node.validate_assembly_goal(assembly)
            if assembly.get('final_approach'):
                prepared = node.prepare_assembly_approach(assembly)
                pre_stages = prepared if isinstance(prepared, list) else [prepared]
                assembly_idx = spec['stages'].index(assembly)
                for offset, pre_stage in enumerate(pre_stages):
                    spec['stages'].insert(assembly_idx + offset, pre_stage)
            if assembly.get('schema_version') == 2:
                app = assembly.get('final_approach') or {}
                axis_tag = f"{'+' if int(app.get('direction', -1)) > 0 else '-'}{str(app.get('axis', 'y')).upper()}"
                print(
                    f"已启用视觉归零工位装配 [{assembly.get('target_id')}]："
                    f"锚定IK后沿 {app.get('frame_id', 'link6')} {axis_tag} "
                    f"直线插入 {float(app.get('distance_m', 0.03))*1000:.1f}mm（现场路径由操作者监护）。"
                )
            else:
                print('已启用固定装配转移：抬升后到示教六轴目标；现场路径由操作者测试。')
        if start_pose is not None:
            report['feedback_checks']['return_start_runtime_initial'] = node.validate_start_pose_goal(start_pose)
            retract = node.prepare_assembly_retract(assembly, post_assembly_gripper_width)
            assembly_idx = spec['stages'].index(assembly)
            spec['stages'].insert(assembly_idx + 1, retract)
            rspec = retract['retract_spec']
            retract_frame = rspec.get('frame_id', 'base_link')
            retract_axis_tag = f"{'+' if rspec['direction'] > 0 else '-'}{str(rspec.get('axis', 'y')).upper()}"
            print(
                f"已启用安全退回开始位置：装配后沿 {retract_frame} {retract_axis_tag} "
                f"直线退刀 {rspec['distance_m']*1000:.1f}mm 后回到 {start_pose.get('target_id')}"
            )
        report['timing_ms']['assembly_prepare_ms'] = round((_time.perf_counter() - t_asm0) * 1000.0, 1)
        run_motion_sequence(node, args, spec, report, recheck_source)
    except KeyboardInterrupt:
        report['status'] = 'interrupted'
        report['error'] = '操作者中断'
        exit_code = 130
    except Exception as exc:
        report['status'] = 'failed'
        report['error'] = str(exc)
        print(f'视觉抓取适配失败：{exc}', file=sys.stderr)
        exit_code = 2
    else:
        exit_code = 0
        print(
            f"{'执行完成' if args.execute else '规划完成'}："
            f"candidate={spec['candidate_id']} stages={len(report['motion_results'])}"
        )
    finally:
        report.pop('_t_main_start', None)
        report.setdefault('timing_ms', {})['total_ms'] = round((_time.perf_counter() - t_main0) * 1000.0, 1)
        report['warnings'] = list(spec.get('warnings', []))
        report.update(node._motion_audit.report())
        report['completed_at'] = datetime.now().astimezone().isoformat()
        report_path = args.report or (
            ROOT / 'output/wire_grasp' /
            f"moveit_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{spec['candidate_id']}" /
            'report.json'
        )
        try:
            written = write_json_exclusive(report_path, report)
            print(f'报告：{written}')
        finally:
            node.destroy_node()
            rclpy.try_shutdown()
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
