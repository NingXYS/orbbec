#!/usr/bin/env python3
"""装配工位被动只读建档工具（运行于 .conda/bin/python；不使能、不发送任何控制帧）。

支持两种示教模式：
1. --mode photo：在标定片前 22-25 cm（建议相对法向微倾 15-20°）连续采集 10 帧 ChArUco 角点中位数
   并被动双采样 CAN 法兰位姿，建立工位基准 `homing_reference`。
2. --mode slot：反向夹持示教法（手工插好真实端子并自然贴合轻夹导线），被动双采样 CAN 记录
   `T_slot0` 与 `seed_joint_positions_rad`，自动计算并保存不变刚体偏置 `T_delta = inv(T_photo0) @ T_slot0`。
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm.assembly_fixture import (
    DEFAULT_FIXTURES_DIR_REL,
    FIXTURE_SCHEMA_VERSION,
    JOINT_NAMES,
    load_assembly_fixture,
    validate_urdf_joint_limits,
)
from arm.charuco_homing import (
    FIXTURE_CHARUCO_PRESETS,
    compute_photo_to_slot_delta,
    rotation_angle_rad,
    validate_charuco_spec,
)
from arm.handeye_bridge import HandeyeBundle, read_json
from arm.wire_geometry import flange_transform
from scripts.charuco_detect_cli import analyze_charuco_images, capture_rgb_burst
from scripts.read_wire_robot_state import load_binding, receive_state


LIMITS_SOURCE = Path(
    '../agilex_official_ws/src/agx_arm_ros/src/agx_arm_description/'
    'agx_arm_urdf/piper_x/urdf/piper_x_description.urdf'
)
DEFAULT_BINDING_REL = 'configs/wire_handeye_00R6.json'
DEFAULT_TOOL_REL = 'configs/wire_tool_piper_x_135mm_00R6.json'


def validate_passive_dual_samples(
    samples: Sequence[Mapping[str, Any]],
    *,
    urdf_text: str,
    label: str = '示教采样',
) -> Dict[str, Any]:
    """校验两次被动 CAN 采样的一致性、零发送帧与 URDF 六轴限位。"""
    if len(samples) != 2:
        raise ValueError(f'{label}需要两次独立被动采样')
    matrices: List[np.ndarray] = []
    joints: List[np.ndarray] = []
    for sample in samples:
        q = np.asarray(sample.get('joint_angles_rad'), dtype=np.float64)
        if (
            sample.get('application_frames_sent') != 0
            or int(sample.get('complete_pose_count', 0)) < 10
            or q.shape != (6,)
            or not np.isfinite(q).all()
            or sample.get('flange_pose_m_rad') is None
        ):
            raise ValueError(f'{label}缺少可靠的被动六轴或法兰反馈')
        matrices.append(flange_transform(sample['flange_pose_m_rad']))
        joints.append(q)

    deltas = {
        'position_m': float(np.linalg.norm(matrices[0][:3, 3] - matrices[1][:3, 3])),
        'orientation_rad': rotation_angle_rad(matrices[0][:3, :3], matrices[1][:3, :3]),
        'max_joint_rad': float(np.max(np.abs(joints[0] - joints[1]))),
    }
    if (
        deltas['position_m'] > 0.0005
        or deltas['orientation_rad'] > math.radians(0.1)
        or deltas['max_joint_rad'] > math.radians(0.1)
    ):
        raise ValueError(f'{label}两次采样位姿不一致，请停稳后重试：{deltas}')

    validate_urdf_joint_limits(urdf_text, JOINT_NAMES, joints[-1].tolist(), label=label)
    return {
        'T_base_flange': matrices[-1],
        'joint_positions_rad': joints[-1].tolist(),
        'sample_deltas': deltas,
        'latest_sample': samples[-1],
    }


def _relative_to_root(path: Path, root: Path) -> str:
    resolved = Path(path).resolve(strict=True)
    try:
        return str(resolved.relative_to(Path(root).resolve()))
    except ValueError:
        return str(resolved)


def build_photo_fixture_record(
    *,
    fixture_id: str,
    charuco_spec: Mapping[str, Any],
    tool_path: Path,
    camera_serial: str,
    image_size_wh: Sequence[int],
    vision_result: Mapping[str, Any],
    dual_sample_info: Mapping[str, Any],
    root: Path,
    report_dir: Path,
) -> Dict[str, Any]:
    """构造完整的 Schema v2 工位拍照位建档记录（latest_homing 初始为 unhomed，遵守 Fail-Closed）。"""
    if not vision_result.get('ok'):
        raise ValueError(f"ChArUco 拍照位视觉检测未通过：{vision_result.get('reason')}")
    norm_charuco = validate_charuco_spec(charuco_spec)
    tool_resolved = Path(tool_path).resolve(strict=True)
    tool_raw = tool_resolved.read_bytes()
    tool_doc = json.loads(tool_raw)
    if tool_doc.get('camera_serial') and tool_doc['camera_serial'] != camera_serial:
        raise ValueError(
            f'工具文件绑定相机 {tool_doc["camera_serial"]} 与当前拍照相机 {camera_serial} 不一致'
        )

    now_iso = datetime.now(ZoneInfo('Asia/Taipei')).isoformat()
    T_photo0 = np.asarray(dual_sample_info['T_base_flange'], dtype=np.float64)
    return {
        'schema_version': FIXTURE_SCHEMA_VERSION,
        'fixture_id': fixture_id,
        'robot_model': 'piper_x',
        'reference_frame': 'base_link',
        'recorded_at': now_iso,
        'tool': {
            'file': _relative_to_root(tool_resolved, root),
            'sha256': hashlib.sha256(tool_raw).hexdigest(),
        },
        'charuco': {
            'dictionary': norm_charuco['dictionary'],
            'squares_x': norm_charuco['squares_x'],
            'squares_y': norm_charuco['squares_y'],
            'square_length_m': norm_charuco['square_length_m'],
            'marker_length_m': norm_charuco['marker_length_m'],
            'id_offset': norm_charuco['id_offset'],
            'expected_corner_count': norm_charuco['expected_corner_count'],
        },
        'homing_reference': {
            'T_base_flange_photo0': T_photo0.tolist(),
            'joint_positions_rad_photo0': list(dual_sample_info['joint_positions_rad']),
            'reference_corners_px': dict(vision_result['corners_px']),
            'camera_serial': str(camera_serial),
            'image_size_wh': [int(image_size_wh[0]), int(image_size_wh[1])],
            'T_cam_board_photo0': vision_result.get('T_cam_board'),
            'reproj_rms_px': vision_result.get('reproj_rms_px'),
            'max_jitter_px': vision_result.get('max_jitter_px'),
            'frame_count': vision_result.get('valid_frame_count'),
            'teach_report_dir': str(report_dir),
        },
        'slots': {},
        'latest_homing': {
            'status': 'unhomed',
            'homed_at': None,
            'T_base_flange_photo_new': None,
            'mean_corner_error_px': None,
            'max_corner_error_px': None,
            'iterations': 0,
            'board_shift_mm': None,
            'board_rot_deg': None,
        },
        'teaching_observation': {
            'photo_sample_deltas': dual_sample_info['sample_deltas'],
            'photo_report_dir': str(report_dir),
            'application_frames_sent': 0,
            'sdk_session_connected': False,
        },
    }


def update_fixture_slot_record(
    fixture_data: Mapping[str, Any],
    *,
    slot_id: str,
    dual_sample_info: Mapping[str, Any],
    insertion_spec: Mapping[str, Any],
    fine_offset_tool_m: Sequence[float] = (0.0, 0.0, 0.0),
    from_latest_homing: bool = False,
    report_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """使用反向夹持示教采样计算 T_delta = inv(T_photo_ref) @ T_slot0 并更新指定孔位。"""
    updated = copy.deepcopy(dict(fixture_data))
    if from_latest_homing:
        homing = updated.get('latest_homing') or {}
        if homing.get('status') != 'converged' or homing.get('T_base_flange_photo_new') is None:
            raise ValueError('指定 --from-latest-homing 但当前工位尚未收敛归零')
        T_photo_ref = np.asarray(homing['T_base_flange_photo_new'], dtype=np.float64)
    else:
        T_photo_ref = np.asarray(
            updated['homing_reference']['T_base_flange_photo0'], dtype=np.float64
        )

    T_slot0 = np.asarray(dual_sample_info['T_base_flange'], dtype=np.float64)
    T_delta = compute_photo_to_slot_delta(T_photo_ref, T_slot0)
    now_iso = datetime.now(ZoneInfo('Asia/Taipei')).isoformat()

    updated.setdefault('slots', {})
    updated['slots'][slot_id] = {
        'T_photo0_flange_slot': T_delta.tolist(),
        'seed_joint_positions_rad': list(dual_sample_info['joint_positions_rad']),
        'fine_offset_tool_m': [float(v) for v in fine_offset_tool_m],
        'insertion': dict(insertion_spec),
        'taught_at': now_iso,
        'taught_from_latest_homing': bool(from_latest_homing),
        'teach_sample_deltas': dual_sample_info['sample_deltas'],
        'teach_report_dir': str(report_dir) if report_dir is not None else None,
    }
    return updated


def write_fixture_atomic(
    target: Path,
    payload: Mapping[str, Any],
    *,
    root: Path,
    require_converged: bool = False,
) -> Optional[Path]:
    """严格自检后原子写入工位配置；若目标已存在则先创建时间戳备份。"""
    target = Path(target).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    original_bytes = target.read_bytes() if target.exists() else None

    with tempfile.NamedTemporaryFile(
        mode='w', encoding='utf-8', dir=target.parent, suffix='.json', delete=False
    ) as tmp:
        pending = Path(tmp.name)
        json.dump(payload, tmp, ensure_ascii=False, indent=2)
        tmp.write('\n')

    backup_path: Optional[Path] = None
    try:
        load_assembly_fixture(pending, root=root, require_converged=require_converged)
        if original_bytes is not None:
            if target.read_bytes() != original_bytes:
                raise ValueError('保存前工位文件被外部修改，拒绝覆盖')
            stamp = datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f')
            backup_path = target.with_name(f'{target.stem}_backup_{stamp}.json')
            with backup_path.open('xb') as bak:
                bak.write(original_bytes)
        os.replace(pending, target)
    finally:
        pending.unlink(missing_ok=True)
    return backup_path


def _sample_can_twice(binding_path: Path, report_dir: Path) -> List[Dict[str, Any]]:
    binding = load_binding(binding_path)
    samples: List[Dict[str, Any]] = []
    print('保持机械臂静止，正在被动 CAN 采样两次（约 6 秒），绝不发送任何控制帧...', flush=True)
    for idx in (1, 2):
        sample = receive_state(binding)
        with (report_dir / f'state_{idx:02d}.json').open('x', encoding='utf-8') as out:
            json.dump(sample, out, ensure_ascii=False, indent=2)
        samples.append(sample)
    return samples


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', required=True, choices=['photo', 'slot'], help='示教模式：photo(拍照位) 或 slot(反向夹持孔位)')
    p.add_argument('--fixture-id', default='fixture_left', choices=list(FIXTURE_CHARUCO_PRESETS),
                   help='工位 ID（默认 fixture_left，ID 0-7）')
    p.add_argument('--fixture', type=Path, help='工位 JSON 路径（默认 configs/assembly_fixtures/<fixture_id>.json）')
    p.add_argument('--binding', type=Path, default=ROOT / DEFAULT_BINDING_REL)
    p.add_argument('--tool', type=Path, default=ROOT / DEFAULT_TOOL_REL)
    p.add_argument('--frames', type=int, default=10, help='photo 模式采图帧数（默认 10 帧取中位数）')
    p.add_argument('--no-daemon', action='store_true', help='禁用 camera_daemon，强制走单会话 v2 采图')
    p.add_argument('--overwrite-photo', action='store_true',
                   help='当工位文件已存在已示教孔位时，显式允许重建拍照位（原文件将自动备份）')
    p.add_argument('--slot', default='row0_col0', help='slot 模式孔位名称（默认 row0_col0）')
    p.add_argument('--from-latest-homing', action='store_true',
                   help='slot 模式基于最近一次已收敛的 T_photo_new 计算偏置（用于移台后追加新孔位）')
    p.add_argument('--approach-distance-mm', type=float, default=30.0)
    p.add_argument('--max-speed-mm-s', type=float, default=10.0)
    p.add_argument('--pre-rotation-deg', type=float, default=0.0)
    p.add_argument('--rotation-pivot', default='grasp_tcp', choices=['flange', 'grasp_tcp'])
    p.add_argument('--retract-distance-mm', type=float, default=40.0)
    p.add_argument('--retract-speed-mm-s', type=float, default=30.0)
    p.add_argument('--fine-offset-mm', nargs=3, type=float, default=[0.0, 0.0, 0.0],
                   metavar=('DX', 'DY', 'DZ'), help='工具系精调偏置（mm，默认 0 0 0）')
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    fixture_path = args.fixture or (ROOT / DEFAULT_FIXTURES_DIR_REL / f'{args.fixture_id}.json')
    stamp = datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_%f')
    report_dir = ROOT / 'output/wire_grasp' / f'fixture_teach_{args.mode}_{args.fixture_id}_{stamp}'
    report_dir.mkdir(parents=True, exist_ok=False)
    urdf_text = (ROOT / LIMITS_SOURCE).read_text(encoding='utf-8')

    try:
        if args.mode == 'photo':
            if fixture_path.exists():
                existing = read_json(fixture_path)
                if existing.get('slots') and not args.overwrite_photo:
                    raise ValueError(
                        f'{fixture_path} 已存在已示教孔位 {sorted(existing["slots"])}；'
                        '重拍基准位会令旧孔位偏置失效，如确需重拍请显式传入 --overwrite-photo'
                    )
            bundle = HandeyeBundle(args.binding)
            charuco_spec = FIXTURE_CHARUCO_PRESETS[args.fixture_id]
            print(f'[{args.fixture_id}] 正在连续采集 {args.frames} 帧原始 RGB 并检测 ChArUco (IDs {charuco_spec["id_offset"]}-{charuco_spec["id_offset"]+7})...', flush=True)
            images, camera_doc, backend = capture_rgb_burst(
                bundle,
                count=max(5, int(args.frames)),
                out_dir=report_dir / 'frames',
                use_daemon=not args.no_daemon,
            )
            vision = analyze_charuco_images(
                images,
                charuco_spec,
                camera_matrix=bundle.k,
                dist_coeffs=bundle.d,
                expected_size_wh=bundle.size,
                min_corners=6,
                save_annotated_path=report_dir / 'photo0_charuco_overlay.png',
            )
            if not vision['ok']:
                raise ValueError(f'拍照位 ChArUco 检测失败：{vision["reason"]}')

            # 打印视角与距离诊断建议（建议 20-26 cm、微倾 15-20°）
            T_cb = np.asarray(vision['T_cam_board'], dtype=np.float64)
            dist_cm = float(T_cb[2, 3]) * 100.0
            tilt_deg = math.degrees(math.acos(float(np.clip(abs(T_cb[2, 2]), 0.0, 1.0))))
            print(
                f'视觉建档通过（{backend}）：检出 {vision["corner_count"]}/9 角点，'
                f'重投影 RMS={vision["reproj_rms_px"]:.3f}px，多帧最大抖动={vision["max_jitter_px"]:.3f}px，'
                f'板距={dist_cm:.1f}cm，视角倾角={tilt_deg:.1f}°',
                flush=True,
            )
            if tilt_deg < 8.0:
                print('提示：当前相机几乎垂直正对标定片，建议略带 15°-20° 倾角以进一步降低法向 PnP 噪声与反光。', flush=True)

            samples = _sample_can_twice(args.binding, report_dir)
            dual_info = validate_passive_dual_samples(samples, urdf_text=urdf_text, label='拍照位建档')
            record = build_photo_fixture_record(
                fixture_id=args.fixture_id,
                charuco_spec=charuco_spec,
                tool_path=args.tool,
                camera_serial=camera_doc['serial'],
                image_size_wh=bundle.size,
                vision_result=vision,
                dual_sample_info=dual_info,
                root=ROOT,
                report_dir=report_dir,
            )
            backup = write_fixture_atomic(fixture_path, record, root=ROOT, require_converged=False)
            (report_dir / 'fixture_record.json').write_text(
                json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
            )
            print(f'拍照位建档完成：{fixture_path}')
            if backup:
                print(f'旧配置已备份：{backup}')
            print(f'诊断叠加图：{report_dir / "photo0_charuco_overlay.png"}')
            print(f'下一步请使用反向夹持示教法记录孔位：./scripts/teach_assembly_fixture.sh --mode slot --fixture {fixture_path} --slot {args.slot}')
            return 0

        # --mode slot（反向夹持示教法）
        if not fixture_path.is_file():
            raise ValueError(f'工位文件不存在：{fixture_path}，请先执行 --mode photo 完成拍照位建档')
        loaded = load_assembly_fixture(fixture_path, root=ROOT, require_converged=False)
        samples = _sample_can_twice(args.binding, report_dir)
        dual_info = validate_passive_dual_samples(samples, urdf_text=urdf_text, label=f'孔位({args.slot})反向夹持示教')

        insertion_spec = {
            'approach_frame': 'link6',
            'approach_axis': 'y',
            'approach_direction': -1,
            'approach_distance_m': float(args.approach_distance_mm) * 0.001,
            'max_speed_m_s': float(args.max_speed_mm_s) * 0.001,
            'pre_rotation_deg': float(args.pre_rotation_deg),
            'rotation_pivot': str(args.rotation_pivot),
            'max_angular_speed_deg_s': 5.0,
            'retract_frame': 'link6',
            'retract_axis': 'z',
            'retract_direction': -1,
            'retract_distance_m': float(args.retract_distance_mm) * 0.001,
            'retract_speed_m_s': float(args.retract_speed_mm_s) * 0.001,
        }
        fine_offset_m = [float(v) * 0.001 for v in args.fine_offset_mm]
        updated = update_fixture_slot_record(
            loaded['data'],
            slot_id=args.slot,
            dual_sample_info=dual_info,
            insertion_spec=insertion_spec,
            fine_offset_tool_m=fine_offset_m,
            from_latest_homing=bool(args.from_latest_homing),
            report_dir=report_dir,
        )
        backup = write_fixture_atomic(fixture_path, updated, root=ROOT, require_converged=False)
        (report_dir / 'fixture_record.json').write_text(
            json.dumps(updated, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
        )
        T_slot0 = dual_info['T_base_flange']
        tool_mat = loaded['T_flange_grasp']
        tcp_mm = (T_slot0 @ tool_mat)[:3, 3] * 1000.0
        insert_dir_base = -T_slot0[:3, 1]
        retract_dir_base = -T_slot0[:3, 2]
        print(f'孔位 {args.slot} 反向夹持示教完成：{fixture_path}')
        if backup:
            print(f'旧配置已备份：{backup}')
        print(f'  夹持 TCP XYZ (mm): {[round(float(v), 2) for v in tcp_mm]}')
        print(f'  工具系 -Y 插入方向 (base_link): {[round(float(v), 3) for v in insert_dir_base]}')
        print(f'  工具系 -Z 退刀方向 (base_link): {[round(float(v), 3) for v in retract_dir_base]}')
        print(f'下一步请退出示教模式并先只规划验收归零：./scripts/home_assembly_fixture.sh --fixture {fixture_path}')
        return 0
    except Exception as exc:
        print(f'工位建档失败：{exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
