#!/usr/bin/env python3
"""独立一键台面视觉归零脚本（ROS 2 Humble + MoveIt 2；默认仅规划 --plan-only，显式 --execute 才发真机运动）。

架构与安全原则：
- 本脚本运行于干净的系统 /usr/bin/python3 + ROS 2 Humble 环境；
- 所有 OpenCV 4.10 ChArUco 检测与 PnP 通过子进程调用 .conda/bin/python scripts/charuco_detect_cli.py，
  与 ROS 2 环境硬隔离；
- 遵守 Fail-Closed：单步硬上限 80 mm / 15°、单步平滑限幅 25 mm / 6°、锚定 IK 防翻肘跳变 <= 35°、
  笛卡尔直线低速步进（<= 30 mm/s）、最大 12 步、连续 2 步像素误差不降或 MoveIt 规划失败时立即中止，
  绝不覆盖原有 latest_homing。
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm.assembly_fixture import (
    DEFAULT_CONVERGED_MAX_PX,
    DEFAULT_CONVERGED_MEAN_PX,
    DEFAULT_FIXTURES_DIR_REL,
    HARD_MAX_CONVERGED_MAX_PX,
    HARD_MAX_CONVERGED_MEAN_PX,
    JOINT_NAMES,
    compute_slot_goal_transform,
    load_assembly_fixture,
    plan_safe_joint_transit_waypoint,
    transform_to_pose,
    update_fixture_homing_atomic,
    validate_anchor_ik_solution,
    validate_urdf_joint_limits,
)
from arm.charuco_homing import (
    HomingGateConfig,
    HomingSession,
    generate_search_grid_poses,
    rigid_transform,
    rotation_angle_rad,
)


DEFAULT_BINDING_REL = 'configs/wire_handeye_00R6.json'
HOMING_MAX_STEP_JOINT_JUMP_DEG = 35.0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--fixture',
        type=Path,
        default=ROOT / DEFAULT_FIXTURES_DIR_REL / 'fixture_left.json',
        help='Schema v2 工位配置文件路径（默认 configs/assembly_fixtures/fixture_left.json）',
    )
    p.add_argument('--binding', type=Path, default=ROOT / DEFAULT_BINDING_REL)
    p.add_argument('--namespace', default='/piper_x')
    p.add_argument('--group', default='arm')
    p.add_argument('--base-frame', default='base_link')
    p.add_argument('--tip-link', default='tcp_link')
    p.add_argument('--expected-parent-frame', default='link6')
    p.add_argument('--joint-state-topic', default='feedback/joint_states')
    p.add_argument('--tcp-pose-topic', default='feedback/tcp_pose')
    p.add_argument('--control-topic', default='control/joint_states')
    p.add_argument('--gate-service', default='control_enable')
    p.add_argument('--arm-status-topic', default='feedback/arm_status')
    p.add_argument('--motor-status-topic', default='feedback/motor_status')
    p.add_argument('--gripper-status-topic', default='feedback/gripper_status')
    p.add_argument('--joints', nargs='+', default=list(JOINT_NAMES))
    p.add_argument('--vel', type=float, default=0.05, help='MoveIt 速度缩放，最大 0.10')
    p.add_argument('--acc', type=float, default=0.05, help='MoveIt 加速度缩放，最大 0.10')
    p.add_argument('--planning-time', type=float, default=10.0)
    p.add_argument('--planning-attempts', type=int, default=8)
    p.add_argument('--goal-timeout', type=float, default=120.0)
    p.add_argument('--arrival-timeout', type=float, default=20.0)
    p.add_argument('--feedback-timeout', type=float, default=20.0)
    p.add_argument('--position-tolerance-m', type=float, default=0.003)
    p.add_argument('--orientation-tolerance-rad', type=float, default=0.05)
    p.add_argument('--arrival-position-tolerance-m', type=float, default=0.01)
    p.add_argument('--arrival-orientation-tolerance-rad', type=float, default=0.10)
    p.add_argument('--arrival-joint-tolerance-rad', type=float, default=0.02)

    # Visual Homing 参数
    p.add_argument('--frames-per-step', type=int, default=5, help='每步静止采样帧数（中位数滤波，默认 5）')
    p.add_argument('--damping', type=float, default=0.7, help='SE(3) 阻尼系数 λ（默认 0.7）')
    p.add_argument(
        '--mean-px-tol',
        type=float,
        default=DEFAULT_CONVERGED_MEAN_PX,
        help=f'收敛均值像素误差阈值（默认 {DEFAULT_CONVERGED_MEAN_PX:.2f} px，安全硬顶 {HARD_MAX_CONVERGED_MEAN_PX:.2f} px）',
    )
    p.add_argument(
        '--max-px-tol',
        type=float,
        default=DEFAULT_CONVERGED_MAX_PX,
        help=f'收敛最大像素误差阈值（默认 {DEFAULT_CONVERGED_MAX_PX:.2f} px，安全硬顶 {HARD_MAX_CONVERGED_MAX_PX:.2f} px）',
    )
    p.add_argument('--max-iterations', type=int, default=12, help='最大迭代步数（默认 12）')
    p.add_argument('--max-step-mm', type=float, default=80.0, help='单步平移安全硬上限 mm（超限立即中止，默认 80）')
    p.add_argument('--max-step-deg', type=float, default=15.0, help='单步旋转安全硬上限 deg（超限立即中止，默认 15）')
    p.add_argument('--step-clamp-mm', type=float, default=25.0, help='单步平移平滑限幅 mm（0 禁用，默认 25.0）')
    p.add_argument('--step-clamp-deg', type=float, default=6.0, help='单步旋转平滑限幅 deg（0 禁用，默认 6.0）')
    p.add_argument('--cartesian-speed-mm-s', type=float, default=30.0, help='视觉归零单步笛卡尔直线限速 mm/s（默认 30.0）')
    p.add_argument('--settle-s', type=float, default=1.00, help='到位稳态后再采图的静置等待秒数（默认 1.00）')
    p.add_argument(
        '--max-jitter-px',
        type=float,
        default=0.60,
        help='单次 5 帧采图抖动阈值 px；超限时自动追加静置重采（默认 0.60，设为 0 禁用）',
    )
    p.add_argument('--max-settle-retries', type=int, default=3, help='余震抖动超限时的最大追加静置重采次数（默认 3）')
    p.add_argument('--no-search-grid', action='store_true', help='禁用超视野 3x3 平面微搜寻')
    p.add_argument('--search-step-mm', type=float, default=35.0, help='3x3 搜寻网格步长 mm（默认 35）')
    p.add_argument('--no-daemon', action='store_true', help='传递给视觉子进程：禁用 camera_daemon')
    p.add_argument('--probe-vision-in-plan-only', action='store_true',
                   help='在 --plan-only 模式下同时做一次只读相机检测并试算首步规划')
    p.add_argument('--plan-only', action='store_true', help='显式仅规划模式（默认即仅规划）')
    p.add_argument('--execute', action='store_true', help='允许真机执行视觉归零并原子更新 latest_homing')
    p.add_argument('--report', type=Path, help='完整报告输出路径；默认写入新时间戳目录且绝不覆盖已有文件')
    return p


def _write_json_exclusive(path: Path, value: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x', encoding='utf-8') as out:
        json.dump(value, out, ensure_ascii=False, indent=2)
        out.write('\n')
    return target


def load_binding_handeye_meta(binding_path: Path, root: Path = ROOT) -> Dict[str, Any]:
    """纯 JSON 读取冻结手眼标定外参 T_flange_cam 与相机序列号（零 cv2 依赖）。"""
    bp = Path(binding_path).resolve(strict=True)
    settings = json.loads(bp.read_text(encoding='utf-8'))
    he_root = Path(settings['handeye_root'])
    if not he_root.is_absolute():
        he_root = (root / he_root).resolve(strict=True)
    report_dir = he_root / settings['calibration_report']
    result_doc = json.loads((report_dir / 'result.json').read_text(encoding='utf-8'))
    method = settings['method']
    T_flange_cam = rigid_transform(result_doc['methods'][method]['T_gripper_rgb'], 'T_flange_cam')
    return {
        'camera_serial': str(settings['camera_serial']),
        'method': str(method),
        'T_flange_cam': T_flange_cam,
        'binding_path': str(bp),
    }


def build_photo_joint_stage(fixture: Dict[str, Any]) -> Dict[str, Any]:
    """构造飞至名义拍照位 T_photo0 的关节目标阶段。"""
    ref = fixture['homing_reference']
    T_photo0 = rigid_transform(ref['T_base_flange_photo0'], 'T_base_flange_photo0')
    return {
        'name': 'homing_photo0',
        'kind': 'joint',
        'target_id': f"{fixture['fixture_id']}:photo0",
        'joint_names': list(JOINT_NAMES),
        'joint_positions_rad': list(ref['joint_positions_rad_photo0']),
        'T_base_flange': T_photo0.tolist(),
        'pose': transform_to_pose(T_photo0, 'T_base_flange_photo0'),
        'joint_goal_tolerance_rad': 0.001,
    }


def build_homing_spec(photo_stage: Dict[str, Any], *, frame_id: str, tip_link: str, expected_parent_frame: str) -> Dict[str, Any]:
    return {
        'schema_version': 1,
        'status': 'moveit_ready',
        'frame_id': frame_id,
        'tip_link': tip_link,
        'expected_parent_frame': expected_parent_frame,
        'parent_to_tip_max_position_error_m': 0.0005,
        'parent_to_tip_max_rotation_error_rad': math.radians(0.1),
        'stages': [photo_stage],
        'planning_allowed': True,
        'execution_allowed': True,
        'execution_blockers': [],
        'warnings': ['operator_requested_fixture_visual_homing'],
    }


def make_conda_vision_probe(
    *,
    binding_path: Path,
    fixture_path: Path,
    frames_per_step: int,
    work_dir: Path,
    no_daemon: bool = False,
    root: Path = ROOT,
) -> Callable[[str], Dict[str, Any]]:
    """构造通过 .conda/bin/python 子进程执行 ChArUco 检测与 PnP 的回调函数。"""
    conda_py = Path(root) / '.conda' / 'bin' / 'python'
    worker_script = Path(root) / 'scripts' / 'charuco_detect_cli.py'

    def _probe(step_tag: str) -> Dict[str, Any]:
        if not conda_py.is_file():
            raise RuntimeError(f'缺少 .conda 视觉 Python 解释器：{conda_py}')
        step_dir = Path(work_dir) / step_tag
        cmd = [
            str(conda_py),
            str(worker_script),
            '--binding',
            str(binding_path),
            '--fixture-json',
            str(fixture_path),
            '--frames',
            str(max(1, int(frames_per_step))),
            '--out-dir',
            str(step_dir),
        ]
        if no_daemon:
            cmd.append('--no-daemon')

        env = {
            k: v
            for k, v in os.environ.items()
            if k not in (
                'PYTHONPATH', 'PYTHONHOME', 'AMENT_PREFIX_PATH', 'COLCON_PREFIX_PATH',
                'CMAKE_PREFIX_PATH', 'LD_LIBRARY_PATH', 'ROS_DISTRO', 'ROS_VERSION',
            )
        }
        env['PYTHONNOUSERSITE'] = '1'
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        env['PYTHONPATH'] = str(root)
        proc = subprocess.run(
            cmd,
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            timeout=45.0,
            check=False,
        )
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        if not lines:
            raise RuntimeError(
                f'ChArUco 视觉子进程无输出（exit={proc.returncode}）：{proc.stderr.strip()}'
            )
        payload = json.loads(lines[-1])
        if proc.returncode == 2 and not payload.get('ok'):
            raise RuntimeError(f"ChArUco 视觉子进程异常：{payload.get('reason') or proc.stderr.strip()}")
        return payload

    return _probe


def _move_to_joint_stage(
    node: Any,
    args: Any,
    stage: Dict[str, Any],
    report: Dict[str, Any],
    recheck_fixture: Callable[[], None],
    *,
    start_positions: Optional[Sequence[float]] = None,
    start_is_diff: bool = True,
    settle: bool = True,
) -> Dict[str, Any]:
    """通过 MoveIt 规划或执行一个关节目标阶段，并在真机执行时做严格稳态验收。"""
    execute = bool(args.execute)
    if execute:
        recheck_fixture()
        refresh = getattr(node, 'refresh_feedback', None)
        if callable(refresh):
            refresh()
        node._require_safe_diagnostics()
        node._motion_audit.attempt(stage['name'])
    if start_positions is not None:
        result = node.plan_or_execute(stage['name'], stage, not execute, start_positions, start_is_diff)
    else:
        result = node.plan_or_execute(stage['name'], stage, not execute)
    report['motion_results'].append(result)
    if execute:
        arrival = node.wait_homing_arrival(stage)
        report['arrivals'].append({'stage': stage['name'], **arrival})
        if settle and float(args.settle_s) > 0:
            spin_sleep = getattr(node, 'spin_sleep', None)
            if callable(spin_sleep):
                spin_sleep(float(args.settle_s))
            else:
                time.sleep(float(args.settle_s))
        return arrival
    return {
        'actual_joint_positions_rad': list(result['final_joint_positions']),
        'actual_T_base_flange': stage['T_base_flange'],
    }


def _solve_and_move_pose(
    node: Any,
    args: Any,
    *,
    name: str,
    target_T: np.ndarray,
    seed_joints: Sequence[float],
    urdf_text: str,
    report: Dict[str, Any],
    recheck_fixture: Callable[[], None],
    max_joint_jump_deg: float = HOMING_MAX_STEP_JOINT_JUMP_DEG,
) -> Dict[str, Any]:
    """锚定当前构型做 IK 防翻肘预检 -> 优先走经校验的低速笛卡尔直线规划/执行（离线桩回退关节步进）。"""
    target_mat = rigid_transform(target_T, f'{name}目标法兰')
    pose_dict = transform_to_pose(target_mat, f'{name}目标位姿')
    ok, code, q_sol = node.compute_seeded_ik(pose_dict, list(seed_joints))
    if not ok or len(q_sol) != 6:
        raise RuntimeError(f'{name} 锚定 IK 求解失败（MoveIt error_code={code}）')
    fk_mat = node.compute_fk_matrix(list(args.joints), q_sol)
    ik_check = validate_anchor_ik_solution(
        q_sol,
        seed_joints,
        urdf_text,
        joint_names=args.joints,
        max_joint_jump_deg=max_joint_jump_deg,
        actual_flange=fk_mat,
        expected_flange=target_mat,
        label=f'视觉归零({name})',
    )

    cart_fn = getattr(node, 'plan_and_execute_cartesian_line', None)
    if callable(cart_fn):
        execute = bool(args.execute)
        if execute:
            recheck_fixture()
            refresh = getattr(node, 'refresh_feedback', None)
            if callable(refresh):
                refresh()
            node._require_safe_diagnostics()
            node._motion_audit.attempt(name)
        max_speed_m_s = float(getattr(args, 'cartesian_speed_mm_s', 30.0)) * 0.001
        cart_res = cart_fn(
            name,
            list(seed_joints),
            target_mat,
            plan_only=not execute,
            urdf_text=urdf_text,
            max_speed_m_s=max_speed_m_s,
            max_joint_jump_deg=max_joint_jump_deg,
            label=f'视觉归零({name})',
        )
        report['motion_results'].append(cart_res)
        final_q = list(cart_res['final_joint_positions'])
        final_T = rigid_transform(cart_res['final_T_base_flange'], f'{name}笛卡尔终点')
        stage = {
            'name': name,
            'kind': 'cartesian_line',
            'joint_names': list(args.joints),
            'joint_positions_rad': final_q,
            'T_base_flange': final_T.tolist(),
            'pose': transform_to_pose(final_T, name),
            'joint_goal_tolerance_rad': 0.001,
        }
        if execute:
            arrival = node.wait_homing_arrival(stage)
            report['arrivals'].append({'stage': name, **arrival})
            if float(args.settle_s) > 0:
                spin_sleep = getattr(node, 'spin_sleep', None)
                if callable(spin_sleep):
                    spin_sleep(float(args.settle_s))
                else:
                    time.sleep(float(args.settle_s))
        else:
            arrival = {
                'actual_joint_positions_rad': final_q,
                'actual_T_base_flange': final_T.tolist(),
            }
        return {'stage': stage, 'ik_check': cart_res.get('ik_check', ik_check), 'arrival': arrival}

    stage = {
        'name': name,
        'kind': 'joint',
        'joint_names': list(args.joints),
        'joint_positions_rad': list(q_sol),
        'T_base_flange': fk_mat.tolist(),
        'pose': transform_to_pose(fk_mat, name),
        'joint_goal_tolerance_rad': 0.001,
    }
    arrival = _move_to_joint_stage(node, args, stage, report, recheck_fixture)
    return {'stage': stage, 'ik_check': ik_check, 'arrival': arrival}


def run_visual_homing(
    node: Any,
    args: Any,
    fixture: Dict[str, Any],
    handeye_meta: Dict[str, Any],
    vision_probe: Callable[[str], Dict[str, Any]],
    report: Dict[str, Any],
    recheck_fixture: Callable[[], None],
    *,
    root: Path = ROOT,
) -> Dict[str, Any]:
    """执行完整 Visual Homing 闭环（默认 plan-only，显式 --execute 才发真机运动并原子更新配置）。"""
    urdf_text = node.get_urdf_text()
    photo_stage = build_photo_joint_stage(fixture)
    T_photo0 = rigid_transform(fixture['homing_reference']['T_base_flange_photo0'], 'T_base_flange_photo0')
    T_flange_cam = rigid_transform(handeye_meta['T_flange_cam'], 'T_flange_cam')

    # 运行前校验拍照位与运行模型 URDF 限位和 FK 一致
    fk_photo0 = node.compute_fk_matrix(list(args.joints), photo_stage['joint_positions_rad'])
    report['feedback_checks']['photo0_runtime'] = validate_anchor_ik_solution(
        photo_stage['joint_positions_rad'],
        photo_stage['joint_positions_rad'],
        urdf_text,
        joint_names=args.joints,
        max_joint_jump_deg=1.0,
        actual_flange=fk_photo0,
        expected_flange=T_photo0,
        label='名义拍照位T_photo0',
    )

    if args.execute:
        report['feedback_checks']['control_gate'] = node.require_control_gate_ready()

    step_clamp_mm = float(getattr(args, 'step_clamp_mm', 25.0))
    step_clamp_deg = float(getattr(args, 'step_clamp_deg', 6.0))
    step_clamp_trans_m = (step_clamp_mm * 0.001) if step_clamp_mm > 0.0 else None
    step_clamp_rot_deg = step_clamp_deg if step_clamp_deg > 0.0 else None

    # 1. 若当前构型与拍照位之间跨越较大 J1 且存在明显伸展/收拢差，先走两段式柱面安全过渡点
    photo_start_positions: Optional[List[float]] = None
    photo_start_is_diff = True
    joints_map = getattr(node, '_joint_positions', None) or {}
    if all(j in joints_map for j in args.joints):
        q_init = [float(joints_map[j]) for j in args.joints]
        T_init = node.compute_fk_matrix(list(args.joints), q_init)
        transit = plan_safe_joint_transit_waypoint(
            q_init,
            photo_stage['joint_positions_rad'],
            T_curr=T_init,
            T_goal=T_photo0,
        )
        if transit is not None:
            q_mid = list(transit['joint_positions_rad'])
            validate_urdf_joint_limits(urdf_text, args.joints, q_mid, label='拍照位安全过渡点')
            T_mid = node.compute_fk_matrix(list(args.joints), q_mid)
            transit_stage = {
                'name': 'homing_photo0_transit',
                'kind': 'joint',
                'target_id': f"{fixture['fixture_id']}:photo0_transit",
                'joint_names': list(args.joints),
                'joint_positions_rad': q_mid,
                'T_base_flange': T_mid.tolist(),
                'pose': transform_to_pose(T_mid, 'homing_photo0_transit'),
                'joint_goal_tolerance_rad': 0.002,
            }
            report['feedback_checks']['photo0_safe_transit'] = {
                **transit,
                'stage_name': 'homing_photo0_transit',
                'T_base_flange': T_mid.tolist(),
            }
            transit_arrival = _move_to_joint_stage(
                node, args, transit_stage, report, recheck_fixture, settle=False
            )
            if not args.execute:
                photo_start_positions = list(transit_arrival['actual_joint_positions_rad'])
                photo_start_is_diff = False

    # 飞至（或仅规划至）名义拍照位 T_photo0
    arrival0 = _move_to_joint_stage(
        node,
        args,
        photo_stage,
        report,
        recheck_fixture,
        start_positions=photo_start_positions,
        start_is_diff=photo_start_is_diff,
    )
    q_curr = list(arrival0['actual_joint_positions_rad'])
    T_curr = rigid_transform(arrival0['actual_T_base_flange'], 'T_curr')

    if not args.execute:
        # --plan-only 默认不驱动真机，亦绝不修改工位文件
        if getattr(args, 'probe_vision_in_plan_only', False):
            probe = vision_probe('plan_only_probe')
            report['vision_steps'].append({'tag': 'plan_only_probe', 'ok': probe.get('ok'), 'reason': probe.get('reason')})
            if probe.get('ok') and probe.get('T_cam_board') and probe.get('T_cam_board_ref'):
                gate = HomingGateConfig(
                    damping=args.damping,
                    mean_error_threshold_px=args.mean_px_tol,
                    max_error_threshold_px=args.max_px_tol,
                    max_iterations=args.max_iterations,
                    max_step_translation_m=args.max_step_mm * 0.001,
                    max_step_rotation_deg=args.max_step_deg,
                    step_clamp_translation_m=step_clamp_trans_m,
                    step_clamp_rotation_deg=step_clamp_rot_deg,
                )
                sess = HomingSession(
                    T_base_flange_photo0=T_photo0,
                    T_cam_board_ref=np.asarray(probe['T_cam_board_ref'], dtype=np.float64),
                    reference_corners_px=fixture['homing_reference']['reference_corners_px'],
                    T_flange_cam=T_flange_cam,
                    board_spec=fixture['charuco'],
                    gate=gate,
                )
                decision = sess.step(
                    T_curr,
                    probe['corners_px'],
                    np.asarray(probe['T_cam_board'], dtype=np.float64),
                )
                report['plan_only_probe_decision'] = {
                    'action': decision['action'],
                    'reason': decision.get('reason'),
                    'mean_corner_error_px': decision.get('mean_corner_error_px'),
                    'max_corner_error_px': decision.get('max_corner_error_px'),
                    'step_translation_m': decision.get('step_translation_m'),
                    'step_rotation_deg': decision.get('step_rotation_deg'),
                    'step_clamped': bool(decision.get('step_clamped', False)),
                }
                if decision['action'] == 'move':
                    _solve_and_move_pose(
                        node,
                        args,
                        name='homing_step_01_plan_preview',
                        target_T=decision['T_base_flange_next'],
                        seed_joints=q_curr,
                        urdf_text=urdf_text,
                        report=report,
                        recheck_fixture=recheck_fixture,
                    )
        report['status'] = 'planned_only'
        return report

    # 2. --execute 模式：检测标定片；若不在视野内，执行 3x3 平面微搜寻
    max_jitter_px = float(getattr(args, 'max_jitter_px', 0.60))
    max_settle_retries = max(0, int(getattr(args, 'max_settle_retries', 3)))

    def _needs_resettle(res: Dict[str, Any]) -> bool:
        if res.get('jitter_exceeded'):
            return True
        jitter = res.get('max_jitter_px')
        return bool(
            res.get('ok')
            and max_jitter_px > 0.0
            and jitter is not None
            and float(jitter) > max_jitter_px
        )

    def _probe_settled(tag: str, *, extra_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        result = vision_probe(tag)
        entry = {
            'tag': tag,
            'ok': result.get('ok'),
            'jitter_exceeded': bool(result.get('jitter_exceeded', False)),
            'corner_count': result.get('corner_count', 0),
            'max_jitter_px': result.get('max_jitter_px'),
            'reason': result.get('reason'),
        }
        if extra_meta:
            entry.update(extra_meta)
        report['vision_steps'].append(entry)

        best_ok: Optional[Dict[str, Any]] = result if result.get('ok') else None
        best_jitter = (
            float(result['max_jitter_px'])
            if (best_ok is not None and result.get('max_jitter_px') is not None)
            else float('inf')
        )

        attempt = 0
        while _needs_resettle(result) and attempt < max_settle_retries:
            attempt += 1
            cur_jitter = result.get('max_jitter_px')
            retry_wait = max(float(args.settle_s), 1.0)
            jitter_desc = f'{float(cur_jitter):.3f} px' if cur_jitter is not None else '超限'
            print(
                f'  [{tag}] 检测到停稳余震 jitter={jitter_desc}（第 {attempt}/{max_settle_retries} 次），'
                f'追加静置 {retry_wait:.2f} s 后重采...',
                flush=True,
            )
            if float(args.settle_s) > 0:
                spin_sleep = getattr(node, 'spin_sleep', None)
                if callable(spin_sleep):
                    spin_sleep(retry_wait)
                else:
                    time.sleep(retry_wait)
            retry_tag = f'{tag}_resettled' if attempt == 1 else f'{tag}_resettled_{attempt}'
            retry_res = vision_probe(retry_tag)
            retry_entry = {
                'tag': retry_tag,
                'ok': retry_res.get('ok'),
                'jitter_exceeded': bool(retry_res.get('jitter_exceeded', False)),
                'corner_count': retry_res.get('corner_count', 0),
                'max_jitter_px': retry_res.get('max_jitter_px'),
                'reason': retry_res.get('reason'),
                'resettled_from': tag,
                'retry_attempt': attempt,
            }
            if extra_meta:
                retry_entry.update(extra_meta)
            report['vision_steps'].append(retry_entry)
            result = retry_res
            if retry_res.get('ok'):
                r_jitter = retry_res.get('max_jitter_px')
                r_val = float(r_jitter) if r_jitter is not None else 0.0
                if best_ok is None or r_val <= best_jitter:
                    best_ok = retry_res
                    best_jitter = r_val

        if best_ok is not None:
            return best_ok
        if result.get('jitter_exceeded'):
            raise RuntimeError(
                f'[{tag}] 标定板在视野内但连续 {max_settle_retries} 次追加静置重采后角点抖动仍超限'
                f'（{result.get("reason")}），已 Fail-Closed 中止（不进入网格搜寻，原配置未被修改）。'
            )
        return result

    probe = _probe_settled('iter_00_photo0')

    if not probe.get('ok'):
        if args.no_search_grid:
            raise RuntimeError(
                f'名义拍照位未检出足够 ChArUco 角点（{probe.get("reason")}），且已禁用网格搜寻；'
                '请检查标定片或手动点动入镜后重试，原有工位配置未被修改。'
            )
        grid_poses = generate_search_grid_poses(
            T_photo0,
            step_m=float(args.search_step_mm) * 0.001,
            grid_radius=1,
            T_flange_cam=T_flange_cam,
        )
        found = False
        for g_idx, item in enumerate(grid_poses, start=1):
            tag = f'search_grid_{g_idx:02d}'
            try:
                moved = _solve_and_move_pose(
                    node,
                    args,
                    name=tag,
                    target_T=item['T_base_flange'],
                    seed_joints=q_curr,
                    urdf_text=urdf_text,
                    report=report,
                    recheck_fixture=recheck_fixture,
                )
            except Exception as exc:
                report['vision_steps'].append({'tag': tag, 'ok': False, 'reason': f'网格位不可达/跳过: {exc}'})
                continue
            q_curr = list(moved['arrival']['actual_joint_positions_rad'])
            T_curr = rigid_transform(moved['arrival']['actual_T_base_flange'], tag)
            probe = _probe_settled(tag, extra_meta={'grid_xy': item['grid_xy']})
            if probe.get('ok'):
                found = True
                break
        if not found:
            raise RuntimeError(
                '3x3 平面微搜寻后仍未检出目标 ChArUco 标定片，已 Fail-Closed 中止；'
                '请检查台面偏移范围或手动点动入镜后重试，原有工位配置未被修改。'
            )

    # 3. 确定参考位姿 T_cam_board_ref（优先使用视觉子进程用同一组 K/D 从 reference_corners_px 现算的结果）
    T_cb_ref_raw = probe.get('T_cam_board_ref') or fixture['data']['homing_reference'].get('T_cam_board_photo0')
    if T_cb_ref_raw is None:
        raise ValueError('缺少参考拍照位标定板位姿 T_cam_board_ref')
    T_cb_ref = rigid_transform(T_cb_ref_raw, 'T_cam_board_ref')

    gate = HomingGateConfig(
        damping=float(args.damping),
        mean_error_threshold_px=float(args.mean_px_tol),
        max_error_threshold_px=float(args.max_px_tol),
        consecutive_converged_frames=2,
        min_common_corners=6,
        max_step_translation_m=float(args.max_step_mm) * 0.001,
        max_step_rotation_deg=float(args.max_step_deg),
        step_clamp_translation_m=step_clamp_trans_m,
        step_clamp_rotation_deg=step_clamp_rot_deg,
        max_iterations=int(args.max_iterations),
        max_non_decreasing_steps=2,
    )
    session = HomingSession(
        T_base_flange_photo0=T_photo0,
        T_cam_board_ref=T_cb_ref,
        reference_corners_px=fixture['homing_reference']['reference_corners_px'],
        T_flange_cam=T_flange_cam,
        board_spec=fixture['charuco'],
        gate=gate,
    )

    verify_round = 0
    while True:
        if not probe.get('ok'):
            raise RuntimeError(f'归零迭代中丢失标定片角点：{probe.get("reason")}（原配置未被修改）')
        T_cb_curr = rigid_transform(probe['T_cam_board'], 'T_cam_board_curr')
        decision = session.step(T_curr, probe['corners_px'], T_cb_curr)
        step_log = {
            'action': decision['action'],
            'iterations': decision.get('iterations'),
            'mean_corner_error_px': decision.get('mean_corner_error_px'),
            'max_corner_error_px': decision.get('max_corner_error_px'),
            'step_translation_m': decision.get('step_translation_m'),
            'step_rotation_deg': decision.get('step_rotation_deg'),
            'step_clamped': bool(decision.get('step_clamped', False)),
            'reason': decision.get('reason'),
        }
        report['homing_iterations'].append(step_log)

        if decision['action'] == 'converged':
            now_iso = datetime.now(ZoneInfo('Asia/Taipei')).isoformat()
            latest_homing = {
                'status': 'converged',
                'homed_at': now_iso,
                'T_base_flange_photo_new': decision['T_base_flange_photo_new'].tolist(),
                'mean_corner_error_px': float(decision['mean_corner_error_px']),
                'max_corner_error_px': float(decision['max_corner_error_px']),
                'iterations': int(decision['iterations']),
                'board_shift_mm': float(decision['board_shift_mm']),
                'board_rot_deg': float(decision['board_rot_deg']),
            }
            recheck_fixture()
            update_res = update_fixture_homing_atomic(
                fixture['source'],
                latest_homing,
                root=root,
                create_backup=True,
                max_mean_error_px=float(args.mean_px_tol),
                max_corner_error_px=float(args.max_px_tol),
            )
            reloaded = load_assembly_fixture(
                fixture['source'],
                root=root,
                require_converged=True,
                max_mean_error_px=float(args.mean_px_tol),
                max_corner_error_px=float(args.max_px_tol),
            )
            slot_previews = {}
            for sid in reloaded['slots']:
                T_slot_new, _ = compute_slot_goal_transform(reloaded, sid, require_converged=True)
                slot_previews[sid] = {
                    'flange_xyz_mm': (T_slot_new[:3, 3] * 1000.0).tolist(),
                    'tcp_xyz_mm': ((T_slot_new @ reloaded['T_flange_grasp'])[:3, 3] * 1000.0).tolist(),
                }
            report['homing_result'] = {
                **latest_homing,
                'fixture_backup': update_res['backup'],
                'updated_slots_preview': slot_previews,
            }
            report['status'] = 'converged'
            return report

        if decision['action'] == 'abort':
            raise RuntimeError(
                f"Visual Homing 触发 Fail-Closed 门控中止：{decision['reason']}（原有工位配置未被修改）"
            )

        if decision['action'] == 'hold_verify':
            verify_round += 1
            print(
                f"  [收敛复验 {verify_round}] mean={decision['mean_corner_error_px']:.3f} px, "
                f"max={decision['max_corner_error_px']:.3f} px，原地静止再采一帧确认...",
                flush=True,
            )
            if float(args.settle_s) > 0:
                spin_sleep = getattr(node, 'spin_sleep', None)
                if callable(spin_sleep):
                    spin_sleep(float(args.settle_s))
                else:
                    time.sleep(float(args.settle_s))
            tag = f'verify_{verify_round:02d}'
            probe = _probe_settled(tag)
            continue

        # action == 'move'
        step_name = f"homing_step_{decision['iterations']:02d}"
        clamp_tag = ' (已限幅)' if decision.get('step_clamped') else ''
        print(
            f"  [{step_name}] mean={decision['mean_corner_error_px']:.3f} px, "
            f"max={decision['max_corner_error_px']:.3f} px -> "
            f"step={decision['step_translation_m']*1000:.2f} mm / {decision['step_rotation_deg']:.2f}°{clamp_tag}",
            flush=True,
        )
        moved = _solve_and_move_pose(
            node,
            args,
            name=step_name,
            target_T=decision['T_base_flange_next'],
            seed_joints=q_curr,
            urdf_text=urdf_text,
            report=report,
            recheck_fixture=recheck_fixture,
        )
        q_curr = list(moved['arrival']['actual_joint_positions_rad'])
        T_curr = rigid_transform(moved['arrival']['actual_T_base_flange'], step_name)
        probe = _probe_settled(step_name)


def _create_ros_homing_node(args: Any, spec: Dict[str, Any]):
    """在系统 /usr/bin/python3 + ROS 2 Humble 环境下实例化 MoveIt 归零节点。"""
    from geometry_msgs.msg import PoseStamped
    from moveit_msgs.msg import MoveItErrorCodes
    from moveit_msgs.srv import GetPositionIK
    from rcl_interfaces.srv import GetParameters
    from scripts.run_moveit_wire_grasp import WireMoveGroup, matrix_from_pose, pose_matrix

    class FixtureHomingNode(WireMoveGroup):
        def __init__(self, node_args, node_spec):
            super().__init__(node_args, node_spec)
            self._cached_urdf: Optional[str] = None

        def get_urdf_text(self) -> str:
            if self._cached_urdf is None:
                req = GetParameters.Request()
                req.names = ['robot_description']
                resp = self._call_service(GetParameters, 'move_group/get_parameters', req)
                self._cached_urdf = resp.values[0].string_value
            return self._cached_urdf

        def compute_fk_matrix(self, joint_names: Sequence[str], positions: Sequence[float]) -> np.ndarray:
            return self._assembly_fk(joint_names, positions)

        def compute_seeded_ik(self, pose_dict: Dict[str, Any], seed_joints: Sequence[float]):
            req = GetPositionIK.Request()
            req.ik_request.group_name = self.args.group
            req.ik_request.ik_link_name = self.args.tip_link
            req.ik_request.avoid_collisions = True
            req.ik_request.timeout.sec = 2
            req.ik_request.robot_state.joint_state.name = list(self.args.joints)
            req.ik_request.robot_state.joint_state.position = [float(v) for v in seed_joints]
            if 'gripper' in self._joint_positions:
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

        def spin_sleep(self, seconds: float) -> None:
            """静置等待期间持续 spin ROS 2 回调，防止诊断/位姿话题时间戳过期。"""
            if seconds > 0.0:
                self._spin_for(float(seconds))

        def refresh_feedback(self, timeout_s: float = 2.0) -> None:
            """视觉子进程阻塞结束后，刷新并等待最新一帧关节/TCP/诊断消息。"""
            since = time.monotonic()
            required_diag = ('arm_status', 'motor_status', 'gripper_status')

            def _fresh() -> bool:
                now = time.monotonic()
                joints_ok = all(
                    j in self._joint_positions
                    and self._joint_seen_at.get(j, 0.0) >= since - 0.5
                    and now - self._joint_seen_at.get(j, 0.0) <= 1.5
                    for j in self.args.joints
                )
                tcp_ok = (
                    self._tcp_pose is not None
                    and self._tcp_seen_at >= since - 0.5
                    and now - self._tcp_seen_at <= 1.5
                )
                diag_ok = all(
                    name in self._diagnostics
                    and self._diagnostic_seen_at.get(name, 0.0) >= since - 0.5
                    and now - self._diagnostic_seen_at.get(name, 0.0) <= 1.5
                    for name in required_diag
                )
                return joints_ok and tcp_ok and diag_ok

            self._spin_for(timeout_s, _fresh)

        def wait_homing_arrival(self, stage: Dict[str, Any]) -> Dict[str, Any]:
            res = self._wait_stable_arrival(stage, label=f"视觉归零({stage['name']})")
            # 交叉核对实时 tcp_pose 与 MoveIt FK 一致性
            fk_mat = self.compute_fk_matrix(stage['joint_names'], res['actual_joint_positions_rad'])
            tcp_mat = np.asarray(res['actual_T_base_flange'], dtype=np.float64)
            fk_tcp_pos = float(np.linalg.norm(fk_mat[:3, 3] - tcp_mat[:3, 3]))
            fk_tcp_ori = rotation_angle_rad(fk_mat[:3, :3], tcp_mat[:3, :3])
            res['fk_vs_tcp_position_diff_m'] = fk_tcp_pos
            res['fk_vs_tcp_rotation_diff_rad'] = fk_tcp_ori
            res['actual_T_base_flange_fk'] = fk_mat.tolist()
            return res

    return FixtureHomingNode(args, spec)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.plan_only and args.execute:
        print('参数冲突：--plan-only 与 --execute 不能同时指定', file=sys.stderr)
        return 2
    if args.mean_px_tol > HARD_MAX_CONVERGED_MEAN_PX or args.max_px_tol > HARD_MAX_CONVERGED_MAX_PX:
        print(
            f'收敛阈值超出安全硬顶：--mean-px-tol <= {HARD_MAX_CONVERGED_MEAN_PX}, '
            f'--max-px-tol <= {HARD_MAX_CONVERGED_MAX_PX}',
            file=sys.stderr,
        )
        return 2

    try:
        if args.report is not None and args.report.exists():
            raise ValueError(f'报告路径已存在，拒绝覆盖：{args.report}')
        handeye_meta = load_binding_handeye_meta(args.binding, root=ROOT)
        fixture = load_assembly_fixture(
            args.fixture,
            root=ROOT,
            frame_id=args.base_frame,
            expected_camera_serial=handeye_meta['camera_serial'],
            require_converged=False,
        )
        photo_stage = build_photo_joint_stage(fixture)
        spec = build_homing_spec(
            photo_stage,
            frame_id=args.base_frame,
            tip_link=args.tip_link,
            expected_parent_frame=args.expected_parent_frame,
        )
    except (OSError, ValueError) as exc:
        print(f'台面视觉归零前置校验失败：{exc}', file=sys.stderr)
        return 2

    import rclpy
    from rclpy.signals import SignalHandlerOptions

    stamp = datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f')
    if args.report is not None:
        report_path = args.report
        work_dir = report_path.parent
    else:
        work_dir = ROOT / 'output/wire_grasp' / f"home_fixture_{fixture['fixture_id']}_{stamp}"
        report_path = work_dir / 'report.json'

    rclpy.init(signal_handler_options=SignalHandlerOptions.SIGTERM)
    node = _create_ros_homing_node(args, spec)

    def recheck_fixture() -> None:
        current = load_assembly_fixture(
            fixture['source'],
            root=ROOT,
            frame_id=args.base_frame,
            expected_camera_serial=handeye_meta['camera_serial'],
            require_converged=False,
        )
        if current['source_sha256'] != fixture['source_sha256']:
            raise ValueError('工位配置文件在归零会话期间被外部修改，拒绝继续')

    vision_probe = make_conda_vision_probe(
        binding_path=args.binding,
        fixture_path=Path(fixture['source']),
        frames_per_step=args.frames_per_step,
        work_dir=work_dir / 'vision',
        no_daemon=args.no_daemon,
        root=ROOT,
    )

    report: Dict[str, Any] = {
        'schema_version': 1,
        'kind': 'home_assembly_fixture',
        'status': 'started',
        'fixture_id': fixture['fixture_id'],
        'source_fixture': fixture['source'],
        'execute_requested': bool(args.execute),
        'feedback_checks': {},
        'motion_results': [],
        'arrivals': [],
        'vision_steps': [],
        'homing_iterations': [],
        'homing_result': None,
        'physical_motion_performed': False,
    }

    try:
        node.wait_ready(args.execute)
        report['feedback_checks']['parent_tip'] = node._require_parent_tip_identity()
        report['feedback_checks']['initial_joint_positions'] = {
            joint: node._joint_positions[joint] for joint in args.joints
        }
        run_visual_homing(
            node, args, fixture, handeye_meta, vision_probe, report, recheck_fixture, root=ROOT
        )
    except KeyboardInterrupt:
        report['status'] = 'interrupted'
        report['error'] = '操作者中断'
        exit_code = 130
    except Exception as exc:
        report['status'] = 'failed'
        report['error'] = str(exc)
        print(f'台面视觉归零失败：{exc}', file=sys.stderr)
        exit_code = 2
    else:
        exit_code = 0
        if args.execute:
            hr = report['homing_result']
            print(
                f"台面视觉归零收敛完成 [{fixture['fixture_id']}]："
                f"迭代 {hr['iterations']} 步，均值误差 {hr['mean_corner_error_px']:.3f} px "
                f"(最大 {hr['max_corner_error_px']:.3f} px)，"
                f"台面平移 {hr['board_shift_mm']:.2f} mm / 旋转 {hr['board_rot_deg']:.2f}°"
            )
        else:
            print(f"台面视觉归零仅规划验收通过 [{fixture['fixture_id']}]（未下发真机运动，加 --execute 执行真机归零）")
    finally:
        report.update(node._motion_audit.report())
        report['completed_at'] = datetime.now(ZoneInfo('Asia/Taipei')).isoformat()
        try:
            written = _write_json_exclusive(report_path, report)
            print(f'报告：{written}')
        finally:
            node.destroy_node()
            rclpy.try_shutdown()
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
