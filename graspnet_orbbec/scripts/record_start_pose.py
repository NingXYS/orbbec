#!/usr/bin/env python3
"""被动读取两次CAN反馈并记录固定开始/拍照待命位置；不使能、不发送控制帧。"""

import argparse
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.read_wire_robot_state import load_binding, receive_state
from arm.assembly_target import JOINT_NAMES, validate_urdf_joint_limits
from arm.moveit_wire_adapter import matrix_to_quaternion, rigid_transform
from arm.start_pose import DEFAULT_START_POSE_RELPATH, load_start_pose
from arm.wire_geometry import flange_transform


LIMITS_SOURCE = Path('../agilex_official_ws/src/agx_arm_ros/src/agx_arm_description/'
                     'agx_arm_urdf/piper_x/urdf/piper_x_description.urdf')
DEFAULT_TOOL_RELPATH = 'configs/wire_tool_piper_x_135mm_00R6.json'


def _load_tool_block(tool_path, *, root):
    root_resolved = Path(root).resolve()
    candidate = Path(tool_path)
    if not candidate.is_absolute():
        candidate = root_resolved / candidate
    resolved_tool = candidate.resolve(strict=True)
    tool_raw = resolved_tool.read_bytes()
    tool_data = json.loads(tool_raw)
    tool_matrix = rigid_transform(tool_data['T_flange_grasp'], '开始位置工具偏置')
    rel_tool = Path(os.path.relpath(resolved_tool, root_resolved)).as_posix()
    return {
        'file': rel_tool,
        'sha256': hashlib.sha256(tool_raw).hexdigest(),
        'T_flange_grasp': tool_matrix.tolist(),
        'limitations': list(tool_data.get('limitations') or []),
    }, tool_matrix


def build_start_pose_record(samples, *, root, report_dir, template=None, tool_path=None):
    """基于两次被动CAN采样生成或更新规范开始位置配置；不保留过期验证结论。"""
    matrices, joints = [], []
    for sample in samples:
        q = np.asarray(sample['joint_angles_rad'], float)
        if (sample['application_frames_sent'] != 0 or sample['complete_pose_count'] < 10
                or q.shape != (6,) or not np.isfinite(q).all()):
            raise ValueError('缺少可靠的被动六轴反馈')
        matrices.append(flange_transform(sample['flange_pose_m_rad']))
        joints.append(q)
    if len(samples) != 2:
        raise ValueError('需要两次独立采样')
    angle = lambda a, b: float(np.arccos(np.clip((np.trace(a[:3, :3] @ b[:3, :3].T) - 1) / 2, -1, 1)))
    deltas = {
        'position_m': float(np.linalg.norm(matrices[0][:3, 3] - matrices[1][:3, 3])),
        'orientation_rad': angle(*matrices),
        'max_joint_rad': float(np.max(np.abs(joints[0] - joints[1]))),
    }
    if (deltas['position_m'] > 0.0005
            or deltas['orientation_rad'] > np.deg2rad(0.1)
            or deltas['max_joint_rad'] > np.deg2rad(0.1)):
        raise ValueError(f'两次采样位姿不一致，请停稳后重新记录：{deltas}')

    current = samples[-1]
    urdf_text = (Path(root) / LIMITS_SOURCE).read_text(encoding='utf-8')
    validate_urdf_joint_limits(urdf_text, JOINT_NAMES, joints[-1], label='开始位置')

    if template is not None:
        if template.get('joint_names') != JOINT_NAMES or template.get('reference_frame') != 'base_link':
            raise ValueError('模板不是官方六轴base_link合同')

    if tool_path is not None:
        tool_block, tool = _load_tool_block(tool_path, root=root)
    elif template is not None:
        tpl_tool_path = (Path(root) / template['tool']['file']).resolve(strict=True)
        tool_raw = tpl_tool_path.read_bytes()
        if hashlib.sha256(tool_raw).hexdigest() != template['tool']['sha256']:
            raise ValueError('工具配置已变化，不能沿用旧TCP合同')
        tool = rigid_transform(json.loads(tool_raw)['T_flange_grasp'], '开始位置工具偏置')
        if not np.allclose(tool, template['tool']['T_flange_grasp'], atol=1e-9, rtol=0):
            raise ValueError('模板工具变换不一致')
        tool_block = copy.deepcopy(template['tool'])
    else:
        tool_block, tool = _load_tool_block(DEFAULT_TOOL_RELPATH, root=root)

    def pose(matrix):
        return {
            'position_m': matrix[:3, 3].tolist(),
            'position_mm': (matrix[:3, 3] * 1000.0).tolist(),
            'quaternion_xyzw': matrix_to_quaternion(matrix[:3, :3]).tolist(),
            'rpy_rad': list(current['flange_pose_m_rad'][3:]),
            'rpy_deg': np.degrees(current['flange_pose_m_rad'][3:]).tolist(),
            'T_base_frame': matrix.tolist(),
        }

    stamp = datetime.fromtimestamp(current['observed_wall_time_s'], ZoneInfo('Asia/Taipei'))
    result = copy.deepcopy(template) if template is not None else {
        'schema_version': 1,
        'purpose': '线材抓取拍照与装配结束后退回的固定开始/待命位置',
        'robot_model': 'piper_x',
        'reference_frame': 'base_link',
        'joint_names': list(JOINT_NAMES),
        'orientation_convention': 'R = Rz(yaw) @ Ry(pitch) @ Rx(roll); quaternion order xyzw',
    }
    result.update(
        schema_version=1,
        target_id='wire_start_pose_' + stamp.strftime('%Y%m%d_%H%M%S_%f'),
        purpose=result.get('purpose', '线材抓取拍照与装配结束后退回的固定开始/待命位置'),
        recorded_at=stamp.isoformat(),
        status='recorded_pending_moveit_validation',
        robot_model='piper_x',
        reference_frame='base_link',
        joint_names=list(JOINT_NAMES),
        joint_positions_rad=joints[-1].tolist(),
        joint_positions_deg=np.degrees(joints[-1]).tolist(),
        flange_goal=pose(matrices[-1]),
        grasp_tcp_goal=pose(matrices[-1] @ tool),
        orientation_convention='R = Rz(yaw) @ Ry(pitch) @ Rx(roll); quaternion order xyzw',
        tool=tool_block,
    )
    for key in ('latest_control_state_check', 'latest_planning_validation',
                'latest_pose_comparison', 'integration_validation'):
        result.pop(key, None)
    result['integration_validation'] = {'status': 'pending_for_recorded_start_pose'}

    observation = {
        'source': 'passive_socketcan_official_sdk_decoder',
        'application_frames_sent': 0,
        'sdk_session_connected': False,
        'initial_report': str(report_dir / 'state_01.json'),
        'verification_report': str(report_dir / 'state_02.json'),
        'initial_sha256': hashlib.sha256((report_dir / 'state_01.json').read_bytes()).hexdigest(),
        'verification_sha256': hashlib.sha256((report_dir / 'state_02.json').read_bytes()).hexdigest(),
        'sample_deltas': deltas,
        'continuous_stability_validated': False,
        'ctrl_mode': current['arm_status']['ctrl_mode'],
        'teach_status': current['arm_status']['teach_status'],
    }
    gripper_status = current.get('gripper_status')
    if isinstance(gripper_status, dict) and 'width' in gripper_status:
        observation['gripper_width_m'] = gripper_status['width']
    result['observation'] = observation

    blockers = ['physical_obstacles_and_camera_mount_not_in_planning_scene']
    if current['arm_status']['ctrl_mode'] not in (0, 1) or current['arm_status']['teach_status'] == 1:
        blockers.insert(0, 'operator_must_exit_teaching_mode')
    result['planning_contract'] = {
        'preferred_goal': 'recorded_joint_configuration_to_preserve_arm_posture',
        'pose_goal_reference': 'flange_goal when tcp_link coincides with link6',
        'gripper_policy': '记录开始位置不改变夹爪状态；回起始位需显式确认夹爪策略',
        'execution_allowed': False,
        'joint_limit_violations': [],
        'limits_source': str(LIMITS_SOURCE),
        'blockers': blockers,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', type=Path, default=ROOT / DEFAULT_START_POSE_RELPATH)
    parser.add_argument('--binding', type=Path, default=ROOT / 'configs/wire_handeye_00R6.json')
    parser.add_argument('--tool', type=Path, default=None,
                        help=f'工具配置文件；首次创建默认 {DEFAULT_TOOL_RELPATH}')
    args = parser.parse_args()

    target = args.target.resolve(strict=False)
    original = None
    template = None
    if target.exists():
        original = target.read_bytes()
        template = json.loads(original)
        load_start_pose(target, root=ROOT, frame_id='base_link', joints=JOINT_NAMES)
    else:
        # 首次创建时预先校验工具配置存在且有效，避免采样后才失败。
        _load_tool_block(args.tool if args.tool is not None else DEFAULT_TOOL_RELPATH, root=ROOT)

    stamp = datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f')
    report_dir = ROOT / 'output/wire_grasp' / ('start_pose_record_' + stamp)
    report_dir.mkdir(parents=True, exist_ok=False)

    samples = []
    binding = load_binding(args.binding)
    print('保持机械臂静止，正在被动采样两次（约6秒），不发送运动。', flush=True)
    for index in (1, 2):
        sample = receive_state(binding)
        with (report_dir / f'state_{index:02d}.json').open('x', encoding='utf-8') as out:
            json.dump(sample, out, ensure_ascii=False, indent=2)
        samples.append(sample)

    updated = build_start_pose_record(
        samples,
        root=ROOT,
        report_dir=report_dir,
        template=template,
        tool_path=args.tool,
    )

    target.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if original is not None:
        backup = target.with_name(target.stem + '_backup_' + stamp + '.json')
        updated['supersedes'] = str(backup)
        if not target.exists() or target.read_bytes() != original:
            raise ValueError('采样期间目标文件已改变，拒绝覆盖')
        with backup.open('xb') as out:
            out.write(original)

    with tempfile.NamedTemporaryFile(
        mode='w', encoding='utf-8', dir=target.parent, suffix='.json', delete=False
    ) as out:
        pending = Path(out.name)
        json.dump(updated, out, ensure_ascii=False, indent=2)
        out.write('\n')

    try:
        load_start_pose(pending, root=ROOT, frame_id='base_link', joints=JOINT_NAMES)
        if original is not None:
            if not target.exists() or target.read_bytes() != original:
                raise ValueError('保存前目标文件已改变，拒绝覆盖')
            os.replace(pending, target)
        else:
            try:
                os.link(pending, target)
            except FileExistsError as exc:
                raise ValueError('采样期间目标文件已创建，拒绝覆盖') from exc
    finally:
        pending.unlink(missing_ok=True)

    with (report_dir / 'start_pose_record.json').open('x', encoding='utf-8') as out:
        json.dump(updated, out, ensure_ascii=False, indent=2)
    print(f'已保存开始位置：{target}')
    if backup is not None:
        print(f'旧开始位置备份：{backup}')
    print(f'采样报告：{report_dir}')
    print('夹持TCP XYZ(mm)：', updated['grasp_tcp_goal']['position_mm'])
    print('RPY(deg)：', updated['flange_goal']['rpy_deg'])
    print('执行前请退出示教，并先用 move_to_start_pose.sh 做 plan_only 规划验收。')


if __name__ == '__main__':
    main()
