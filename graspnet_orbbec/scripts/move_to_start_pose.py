#!/usr/bin/env python3
"""独立回开始/拍照待命位置入口；默认仅 MoveIt 规划(plan_only)，加 --execute 才允许真机运动。"""

from __future__ import annotations

import argparse
from datetime import datetime
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm.moveit_wire_adapter import write_json_exclusive
from arm.start_pose import DEFAULT_START_POSE_RELPATH, load_start_pose
from scripts.run_moveit_wire_grasp import DEFAULT_JOINTS, WireMoveGroup

import rclpy
from rclpy.signals import SignalHandlerOptions


def parser():
    node = argparse.ArgumentParser(description=__doc__)
    node.add_argument(
        '--start-pose',
        type=Path,
        default=ROOT / DEFAULT_START_POSE_RELPATH,
        help=f'开始/待命位置配置文件（默认 {DEFAULT_START_POSE_RELPATH}）',
    )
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
                      help='六轴到位容差；稳定验收额外收紧至最多0.005rad')
    node.add_argument('--execute', action='store_true', help='允许真机执行回开始位置；默认仅规划')
    node.add_argument('--report', type=Path, help='完整报告输出路径；默认写入新的时间戳目录且不覆盖已有文件')
    return node


def build_start_pose_spec(start_stage, *, frame_id, tip_link, expected_parent_frame):
    return {
        'schema_version': 1,
        'status': 'moveit_ready',
        'frame_id': frame_id,
        'tip_link': tip_link,
        'expected_parent_frame': expected_parent_frame,
        'parent_to_tip_max_position_error_m': 0.0005,
        'parent_to_tip_max_rotation_error_rad': math.radians(0.1),
        'stages': [start_stage],
        'planning_allowed': True,
        'execution_allowed': True,
        'execution_blockers': [],
        'warnings': list(start_stage.get('warnings', [])),
    }


def run_start_pose_sequence(node, args, start_stage, report, recheck_start_pose):
    """校验运行模型、安全诊断与控制门控后执行或规划回到开始位置。

    当机械臂当前处于外伸工作位且跨越较大 J1 方位角时，自动插入两段式安全退回：
    先锁定 J1、将 J2..J6 收拢至开始位收拢构型（远离白板与侧方支架），再单轴转回开始位。
    """
    from arm.assembly_fixture import plan_safe_joint_transit_waypoint, transform_to_pose

    joint_names = list(start_stage.get('joint_names', args.joints))
    joints_map = getattr(node, '_joint_positions', None) or {}
    transit = None
    if all(j in joints_map for j in joint_names):
        q_curr = [float(joints_map[j]) for j in joint_names]
        T_curr = None
        fk_fn = getattr(node, '_assembly_fk', None)
        if callable(fk_fn):
            T_curr = fk_fn(joint_names, q_curr)
        candidate = plan_safe_joint_transit_waypoint(
            q_curr,
            start_stage['joint_positions_rad'],
            T_curr=T_curr,
            T_goal=start_stage.get('T_base_flange'),
        )
        if candidate is not None and candidate.get('mode') == 'retract_then_yaw':
            transit = candidate

    if args.execute:
        recheck_start_pose()
        node._require_safe_diagnostics()
        report['feedback_checks']['control_gate'] = node.require_control_gate_ready()
        report['feedback_checks']['start_pose_runtime'] = node.validate_start_pose_goal(start_stage)

    start_positions = None
    start_is_diff = True
    if transit is not None:
        q_mid = list(transit['joint_positions_rad'])
        fk_fn = getattr(node, '_assembly_fk', None)
        if callable(fk_fn):
            T_mid = fk_fn(joint_names, q_mid)
            retract_T = T_mid.tolist()
            retract_pose = transform_to_pose(T_mid, 'return_start_retract')
        else:
            retract_T = start_stage['T_base_flange']
            retract_pose = start_stage['pose']
        retract_stage = {
            'name': 'return_start_retract',
            'kind': 'joint',
            'target_id': f"{start_stage.get('target_id', 'start')}:safe_retract",
            'joint_names': joint_names,
            'joint_positions_rad': q_mid,
            'T_base_flange': retract_T,
            'pose': retract_pose,
            'joint_goal_tolerance_rad': 0.002,
        }
        report['feedback_checks']['safe_transit'] = {
            **transit,
            'stage_name': 'return_start_retract',
            'T_base_flange': retract_T,
        }
        validate_fn = getattr(node, 'validate_start_pose_goal', None)
        if callable(validate_fn):
            report['feedback_checks']['return_start_retract_runtime'] = validate_fn(retract_stage)
        if args.execute:
            node._require_safe_diagnostics()
            node._motion_audit.attempt('return_start_retract')
        retract_res = node.plan_or_execute('return_start_retract', retract_stage, not args.execute)
        report['motion_results'].append(retract_res)
        if args.execute:
            report['feedback_checks']['return_start_retract_arrival'] = node.wait_start_pose_arrival(retract_stage)
            recheck_start_pose()
            node._require_safe_diagnostics()
        else:
            start_positions = retract_res.get('final_joint_positions', q_mid)
            start_is_diff = False

    if args.execute:
        node._motion_audit.attempt('return_start')
    if start_positions is not None:
        result = node.plan_or_execute(
            'return_start', start_stage, not args.execute, start_positions, start_is_diff
        )
    else:
        result = node.plan_or_execute('return_start', start_stage, not args.execute)
    report['motion_results'].append(result)
    if args.execute:
        report['feedback_checks']['return_start_arrival'] = node.wait_start_pose_arrival(start_stage)
    report['status'] = 'executed' if args.execute else 'planned_only'


def main():
    args = parser().parse_args()
    try:
        if args.report is not None and args.report.exists():
            raise ValueError(f'报告路径已存在，拒绝覆盖：{args.report}')
        start_stage = load_start_pose(
            args.start_pose,
            root=ROOT,
            frame_id=args.base_frame,
            joints=args.joints,
        )
        spec = build_start_pose_spec(
            start_stage,
            frame_id=args.base_frame,
            tip_link=args.tip_link,
            expected_parent_frame=args.expected_parent_frame,
        )
    except (OSError, ValueError) as exc:
        print(f'回开始位置校验失败：{exc}', file=sys.stderr)
        return 2

    rclpy.init(signal_handler_options=SignalHandlerOptions.SIGTERM)
    node = WireMoveGroup(args, spec)

    def recheck_start_pose():
        current = load_start_pose(
            start_stage['source'],
            root=ROOT,
            frame_id=args.base_frame,
            joints=args.joints,
        )
        if current['source_sha256'] != start_stage['source_sha256']:
            raise ValueError('开始位置文件在会话期间改变')

    report = {
        'schema_version': 1,
        'kind': 'move_to_start_pose',
        'status': 'started',
        'execute_requested': bool(args.execute),
        'source_start_pose': start_stage['source'],
        'start_pose_id': start_stage.get('target_id'),
        'motion_spec': spec,
        'warnings': list(spec.get('warnings', [])),
        'feedback_checks': {},
        'motion_results': [],
        'physical_motion_performed': False,
    }
    try:
        node.wait_ready(args.execute)
        report['feedback_checks']['parent_tip'] = node._require_parent_tip_identity()
        report['feedback_checks']['initial_joint_positions'] = {
            joint: node._joint_positions[joint] for joint in args.joints
        }
        report['feedback_checks']['start_pose_runtime_initial'] = node.validate_start_pose_goal(start_stage)
        run_start_pose_sequence(node, args, start_stage, report, recheck_start_pose)
    except KeyboardInterrupt:
        report['status'] = 'interrupted'
        report['error'] = '操作者中断'
        exit_code = 130
    except Exception as exc:
        report['status'] = 'failed'
        report['error'] = str(exc)
        print(f'回开始位置失败：{exc}', file=sys.stderr)
        exit_code = 2
    else:
        exit_code = 0
        print(
            f"{'回开始位置执行完成' if args.execute else '回开始位置规划完成'}："
            f"target_id={start_stage.get('target_id')}"
        )
    finally:
        report.update(node._motion_audit.report())
        report['completed_at'] = datetime.now().astimezone().isoformat()
        report_path = args.report or (
            ROOT / 'output/wire_grasp'
            / f"move_to_start_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
            / 'report.json'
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
