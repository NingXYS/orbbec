"""Phase 1 离线单元测试：被动建档（photo/slot）、ChArUco 视觉子进程与 Visual Homing 闭环控制。"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm.assembly_fixture import (
    JOINT_NAMES,
    compute_slot_goal_transform,
    load_assembly_fixture,
)
from arm.charuco_homing import (
    FIXTURE_CHARUCO_PRESETS,
    build_charuco_board,
    compute_photo_to_slot_delta,
    estimate_board_pose,
    project_board_corners,
    rotation_angle_rad,
    se3_log,
    so3_exp,
)
from arm.feedback_safety import MotionAudit
from arm.handeye_bridge import HandeyeBundle
from arm.wire_geometry import flange_transform
from scripts.charuco_detect_cli import analyze_charuco_images, main as detect_cli_main
from scripts.home_assembly_fixture import (
    build_parser as home_build_parser,
    load_binding_handeye_meta,
    run_visual_homing,
)
from scripts.teach_assembly_fixture import (
    LIMITS_SOURCE,
    build_photo_fixture_record,
    update_fixture_slot_record,
    validate_passive_dual_samples,
    write_fixture_atomic,
)


URDF_TEXT = (ROOT / LIMITS_SOURCE).read_text(encoding='utf-8')
TOOL_PATH = ROOT / 'configs/wire_tool_piper_x_135mm_00R6.json'


def _make_synthetic_binding(tmp_path: Path):
    """在 tmp_path 内构造完整自包含的冻结 HandeyeBundle，保证离线测试不依赖工作区外路径。"""
    he_root = tmp_path / 'handeye_repo'
    report_dir = he_root / 'reports' / 'sim_calib_01'
    report_dir.mkdir(parents=True, exist_ok=True)
    K = [[912.5, 0.0, 642.0], [0.0, 911.8, 398.5], [0.0, 0.0, 1.0]]
    D = [-0.045, 0.022, -0.0005, 0.0004, -0.005]
    T_fc = _make_transform([2.0, -3.0, 90.0], [0.035, -0.025, 0.065])

    camera_doc = {
        'serial': 'CV2C861000R6',
        'geometry_verified': True,
        'geometry_scope': 'rgb_only',
        'rgb': {
            'width': 1280,
            'height': 800,
            'K': K,
            'D': D,
            'image_mode': 'raw_distorted',
            'model': 'brown_conrady',
        },
    }
    session_doc = {
        'calibration_mode': 'eye_in_hand',
        'camera': {'serial': 'CV2C861000R6'},
        'robot': {
            'translation_unit': 'm',
            'angle_unit': 'rad',
            'representation': 'euler',
            'reference': 'base_flange',
            'euler_convention': 'extrinsic_xyz_RzRyRx',
            'firmware_version': 'sim',
            'audited_source_sha': '0' * 40,
        },
        'board': {'squares_x': 4, 'squares_y': 4, 'square_length_m': 0.016},
    }
    result_doc = {
        'methods': {
            'TSAI': {
                'T_gripper_rgb': T_fc.tolist(),
                'validation': {'translation_rms_m': 0.0062, 'translation_max_m': 0.0108},
            }
        }
    }
    files = {
        'camera': report_dir / 'camera_used.json',
        'session': report_dir / 'config_used.json',
        'result': report_dir / 'result.json',
    }
    files['camera'].write_text(json.dumps(camera_doc), encoding='utf-8')
    files['session'].write_text(json.dumps(session_doc), encoding='utf-8')
    files['result'].write_text(json.dumps(result_doc), encoding='utf-8')

    binding_doc = {
        'schema_version': 1,
        'handeye_root': str(he_root),
        'calibration_report': 'reports/sim_calib_01',
        'camera_serial': 'CV2C861000R6',
        'method': 'TSAI',
        'localization_mode': 'board_plane',
        'channel': 'can0',
        'sha256': {
            name: hashlib.sha256(p.read_bytes()).hexdigest()
            for name, p in files.items()
        },
    }
    binding_path = tmp_path / 'wire_handeye_sim.json'
    binding_path.write_text(json.dumps(binding_doc, indent=2), encoding='utf-8')
    return binding_path


def _make_transform(rotvec_deg, trans_m):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = so3_exp(np.deg2rad(np.asarray(rotvec_deg, dtype=np.float64)))
    T[:3, 3] = np.asarray(trans_m, dtype=np.float64)
    return T


def _pose_m_rad_from_sample(pos_m, rpy_rad):
    return [float(v) for v in pos_m] + [float(v) for v in rpy_rad]


def _make_can_sample(pos_m, rpy_rad, joints_rad, *, sent=0, count=20):
    return {
        'application_frames_sent': sent,
        'complete_pose_count': count,
        'flange_pose_m_rad': _pose_m_rad_from_sample(pos_m, rpy_rad),
        'joint_angles_rad': [float(q) for q in joints_rad],
        'arm_status': {'ctrl_mode': 2, 'teach_status': 2},
    }


def _default_insertion_spec():
    return {
        'approach_frame': 'link6',
        'approach_axis': 'y',
        'approach_direction': -1,
        'approach_distance_m': 0.030,
        'max_speed_m_s': 0.010,
        'pre_rotation_deg': 0.0,
        'rotation_pivot': 'grasp_tcp',
        'max_angular_speed_deg_s': 5.0,
        'retract_frame': 'link6',
        'retract_axis': 'z',
        'retract_direction': -1,
        'retract_distance_m': 0.040,
        'retract_speed_m_s': 0.030,
    }


# ---------------------------------------------------------------------------
# 1. teach_assembly_fixture 被动建档测试（photo & slot 模式）
# ---------------------------------------------------------------------------

def test_teach_passive_dual_samples_validation():
    q = [0.6, 0.5, -0.5, 0.3, 0.0, 0.2]
    s1 = _make_can_sample([0.15, 0.12, 0.30], [-1.8, 0.2, -0.9], q)
    s2 = _make_can_sample([0.1501, 0.12, 0.30], [-1.8, 0.2, -0.9], q)
    info = validate_passive_dual_samples([s1, s2], urdf_text=URDF_TEXT)
    assert info['sample_deltas']['position_m'] == pytest.approx(0.0001, abs=1e-7)

    # 拒绝非零发送帧
    bad_sent = _make_can_sample([0.15, 0.12, 0.30], [-1.8, 0.2, -0.9], q, sent=1)
    with pytest.raises(ValueError, match='可靠的被动'):
        validate_passive_dual_samples([s1, bad_sent], urdf_text=URDF_TEXT)

    # 拒绝未停稳（位移 2 mm > 0.5 mm）
    moved = _make_can_sample([0.152, 0.12, 0.30], [-1.8, 0.2, -0.9], q)
    with pytest.raises(ValueError, match='不一致'):
        validate_passive_dual_samples([s1, moved], urdf_text=URDF_TEXT)

    # 拒绝超出 URDF 限位
    q_over = [0.6, 0.5, -0.5, math.radians(95.0), 0.0, 0.2]
    over1 = _make_can_sample([0.15, 0.12, 0.30], [-1.8, 0.2, -0.9], q_over)
    with pytest.raises(ValueError, match='限位'):
        validate_passive_dual_samples([over1, over1], urdf_text=URDF_TEXT)


def test_teach_photo_then_slot_and_from_latest_homing(tmp_path):
    q_photo0 = [0.5, 0.4, -0.4, 0.2, 0.0, 0.1]
    s_photo = _make_can_sample([0.18, 0.14, 0.34], [-1.85, 0.22, -0.90], q_photo0)
    dual_photo = validate_passive_dual_samples([s_photo, s_photo], urdf_text=URDF_TEXT)

    ref_corners = {
        str(r * 3 + c): [480.0 + c * 95.0, 290.0 + r * 95.0]
        for r in range(3)
        for c in range(3)
    }
    vision_ok = {
        'ok': True,
        'corners_px': ref_corners,
        'T_cam_board': _make_transform([15.0, -5.0, 0.0], [-0.032, -0.032, 0.23]).tolist(),
        'reproj_rms_px': 0.12,
        'max_jitter_px': 0.06,
        'valid_frame_count': 10,
    }
    record = build_photo_fixture_record(
        fixture_id='fixture_left',
        charuco_spec=FIXTURE_CHARUCO_PRESETS['fixture_left'],
        tool_path=TOOL_PATH,
        camera_serial='CV2C861000R6',
        image_size_wh=[1280, 800],
        vision_result=vision_ok,
        dual_sample_info=dual_photo,
        root=ROOT,
        report_dir=tmp_path / 'photo_report',
    )
    fixture_path = tmp_path / 'fixture_left.json'
    bak0 = write_fixture_atomic(fixture_path, record, root=ROOT, require_converged=False)
    assert bak0 is None
    loaded0 = load_assembly_fixture(fixture_path, root=ROOT, require_converged=False)
    assert loaded0['latest_homing']['status'] == 'unhomed'

    # 反向夹持示教 row0_col0
    q_slot0 = [0.70, 0.56, -0.51, 0.36, -0.01, 0.25]
    s_slot = _make_can_sample([0.121, 0.103, 0.304], [-1.91, 0.24, -0.94], q_slot0)
    dual_slot = validate_passive_dual_samples([s_slot, s_slot], urdf_text=URDF_TEXT)
    updated = update_fixture_slot_record(
        loaded0['data'],
        slot_id='row0_col0',
        dual_sample_info=dual_slot,
        insertion_spec=_default_insertion_spec(),
        report_dir=tmp_path / 'slot_report',
    )
    bak1 = write_fixture_atomic(fixture_path, updated, root=ROOT, require_converged=False)
    assert bak1 is not None and bak1.is_file()

    loaded1 = load_assembly_fixture(fixture_path, root=ROOT, require_converged=False, require_slots=True)
    T_photo0 = dual_photo['T_base_flange']
    T_slot0 = dual_slot['T_base_flange']
    expected_delta = compute_photo_to_slot_delta(T_photo0, T_slot0)
    assert np.allclose(loaded1['slots']['row0_col0']['T_photo0_flange_slot'], expected_delta, atol=1e-9)

    # 模拟移台并收敛后，用 --from-latest-homing 追加示教新孔位 row0_col1，刚体不变性应严格成立
    M = _make_transform([1.0, -2.0, 7.0], [0.03, -0.02, 0.005])
    T_photo_new = M @ T_photo0
    T_slot1_moved = M @ T_slot0  # 与 row0_col0 同一物理孔位经 M 刚体移动后
    data_homed = copy.deepcopy(loaded1['data'])
    data_homed['latest_homing'] = {
        'status': 'converged',
        'homed_at': '2026-12-15T17:00:00+08:00',
        'T_base_flange_photo_new': T_photo_new.tolist(),
        'mean_corner_error_px': 0.11,
        'max_corner_error_px': 0.21,
        'iterations': 4,
        'board_shift_mm': 36.4,
        'board_rot_deg': 7.35,
    }
    dual_slot1 = {
        'T_base_flange': T_slot1_moved,
        'joint_positions_rad': q_slot0,
        'sample_deltas': dual_slot['sample_deltas'],
    }
    updated2 = update_fixture_slot_record(
        data_homed,
        slot_id='row0_col1',
        dual_sample_info=dual_slot1,
        insertion_spec=_default_insertion_spec(),
        from_latest_homing=True,
    )
    assert np.allclose(
        updated2['slots']['row0_col1']['T_photo0_flange_slot'],
        expected_delta,
        atol=1e-9,
    )


# ---------------------------------------------------------------------------
# 2. charuco_detect_cli 离线图像模式与 ID 隔离测试
# ---------------------------------------------------------------------------

def test_charuco_detect_cli_offline_images_with_real_bundle(tmp_path):
    binding_path = _make_synthetic_binding(tmp_path)
    bundle = HandeyeBundle(binding_path)
    spec_l = FIXTURE_CHARUCO_PRESETS['fixture_left']
    spec_c = FIXTURE_CHARUCO_PRESETS['fixture_center']
    b_l, _, _ = build_charuco_board(spec_l)
    b_c, _, _ = build_charuco_board(spec_c)

    # 构造 1280x800 图像，同帧放入 fixture_left (0-7) 与 fixture_center (10-17)
    w, h = bundle.size
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    img_l = cv2.cvtColor(b_l.generateImage((280, 280), marginSize=20, borderBits=1), cv2.COLOR_GRAY2BGR)
    img_c = cv2.cvtColor(b_c.generateImage((280, 280), marginSize=20, borderBits=1), cv2.COLOR_GRAY2BGR)
    canvas[260:540, 220:500] = img_l
    canvas[260:540, 740:1020] = img_c

    img_paths = []
    for idx in range(3):
        p = tmp_path / f'frame_{idx}.png'
        cv2.imwrite(str(p), canvas)
        img_paths.append(p)

    out_dir = tmp_path / 'cli_out'
    rc = detect_cli_main([
        '--binding', str(binding_path),
        '--fixture-id', 'fixture_left',
        '--images', *[str(p) for p in img_paths],
        '--out-dir', str(out_dir),
    ])
    assert rc == 0
    res = json.loads((out_dir / 'charuco_result.json').read_text(encoding='utf-8'))
    assert res['ok'] is True
    assert res['corner_count'] == 9
    assert res['rejected_foreign_marker_ids'] == list(range(10, 18))
    assert (out_dir / 'charuco_overlay.png').is_file()


# ---------------------------------------------------------------------------
# 3. home_assembly_fixture 闭环测试（Plan-Only / 大手眼误差收敛 / 3x3搜寻 / Fail-Closed）
# ---------------------------------------------------------------------------

class _FakeHomingNode:
    """用可逆解析运动学（q <-> SE(3)）模拟 MoveIt 节点，用于纯离线闭环测试。"""

    def __init__(self, T_photo0: np.ndarray, q_photo0: list[float], *, fail_ik_jump: bool = False):
        self.T_photo0 = T_photo0.copy()
        self.q_photo0 = list(q_photo0)
        self.fail_ik_jump = fail_ik_jump
        self.q_current = list(q_photo0)
        self.T_current = T_photo0.copy()
        self._motion_audit = MotionAudit()
        self._pose_by_q: dict[tuple[float, ...], np.ndarray] = {
            tuple(round(v, 7) for v in q_photo0): T_photo0.copy()
        }
        self.plan_only_calls: list[bool] = []

    def get_urdf_text(self) -> str:
        return URDF_TEXT

    def require_control_gate_ready(self):
        return {'gate_service': '/piper_x/control_enable', 'ready': True}

    def _require_safe_diagnostics(self):
        return None

    def _q_for_transform(self, T_target: np.ndarray) -> list[float]:
        # 将 SE(3) 相对 T_photo0 的微小位移线性映射到关节空间小偏移，保持在 URDF 限位内
        xi = se3_log(np.linalg.inv(self.T_photo0) @ T_target)
        scale = np.array([1.2, 1.2, 1.2, 0.35, 0.35, 0.35])
        dq = xi * scale
        if self.fail_ik_jump:
            dq[3] += math.radians(45.0)  # 人为制造 45° > 35° 防翻肘跳变
        q = [float(a + b) for a, b in zip(self.q_photo0, dq)]
        self._pose_by_q[tuple(round(v, 7) for v in q)] = T_target.copy()
        return q

    def compute_seeded_ik(self, pose_dict, seed_joints):
        p = pose_dict['position']
        o = pose_dict['orientation']
        x, y, z, w = o['x'], o['y'], o['z'], o['w']
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [p['x'], p['y'], p['z']]
        q = self._q_for_transform(T)
        return True, 1, q

    def compute_fk_matrix(self, joint_names, positions):
        key = tuple(round(float(v), 7) for v in positions)
        if key in self._pose_by_q:
            return self._pose_by_q[key].copy()
        return self.T_photo0.copy()

    def plan_or_execute(self, name, stage, plan_only, start_positions=None, start_is_diff=True):
        self.plan_only_calls.append(bool(plan_only))
        if not plan_only:
            self.q_current = list(stage['joint_positions_rad'])
            self.T_current = np.asarray(stage['T_base_flange'], dtype=np.float64)
            self._motion_audit.observe({'joint1': 0.0}, {'joint1': 0.1})
        return {
            'name': name,
            'ok': True,
            'plan_only': plan_only,
            'final_joint_positions': list(stage['joint_positions_rad']),
        }

    def wait_homing_arrival(self, stage):
        return {
            'actual_joint_positions_rad': list(self.q_current),
            'actual_T_base_flange': self.T_current.tolist(),
            'position_error_m': 0.0,
            'rotation_error_rad': 0.0,
        }


def _setup_homing_fixture_env(tmp_path, *, initial_converged: bool = False):
    binding_path = _make_synthetic_binding(tmp_path)
    bundle = HandeyeBundle(binding_path)
    K, D = bundle.k, bundle.d
    spec = FIXTURE_CHARUCO_PRESETS['fixture_left']

    T_fc_true = bundle.t_flange_rgb.copy()
    # 故意施加 10 mm 平移 + 5° 旋转的大手眼误差给控制器使用！
    err_axis = np.array([1.0, -1.5, 1.0], dtype=np.float64)
    err_axis /= np.linalg.norm(err_axis)
    t_dir = np.array([0.6, -0.5, 0.6245], dtype=np.float64)
    t_dir /= np.linalg.norm(t_dir)
    T_fc_est = T_fc_true @ _make_transform(err_axis * 5.0, t_dir * 0.010)

    q_photo0 = [0.5, 0.4, -0.4, 0.2, 0.0, 0.1]
    T_photo0 = _make_transform([-105.0, 12.0, -48.0], [0.18, 0.14, 0.34])
    T_cam0_board0 = _make_transform([15.0, -6.0, 0.0], [-0.032, -0.032, 0.235])
    T_base_board0 = T_photo0 @ T_fc_true @ T_cam0_board0
    T_slot0 = T_photo0 @ _make_transform([15.0, -10.0, 20.0], [0.06, -0.05, 0.07])
    T_delta = compute_photo_to_slot_delta(T_photo0, T_slot0)

    ref_corners = project_board_corners(T_cam0_board0, spec, K, D)
    ref_pnp = estimate_board_pose(ref_corners, spec, K, D)

    tool_sha = hashlib.sha256(TOOL_PATH.read_bytes()).hexdigest()
    fixture_doc = {
        'schema_version': 2,
        'fixture_id': 'fixture_left',
        'robot_model': 'piper_x',
        'reference_frame': 'base_link',
        'tool': {'file': 'configs/wire_tool_piper_x_135mm_00R6.json', 'sha256': tool_sha},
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
            'joint_positions_rad_photo0': q_photo0,
            'reference_corners_px': ref_corners,
            'camera_serial': bundle.camera['serial'],
            'image_size_wh': list(bundle.size),
            'T_cam_board_photo0': ref_pnp['T_cam_board'].tolist(),
        },
        'slots': {
            'row0_col0': {
                'T_photo0_flange_slot': T_delta.tolist(),
                'seed_joint_positions_rad': [0.70, 0.56, -0.51, 0.36, -0.01, 0.25],
                'fine_offset_tool_m': [0.0, 0.0, 0.0],
                'insertion': _default_insertion_spec(),
            }
        },
        'latest_homing': (
            {
                'status': 'converged',
                'homed_at': '2026-12-15T16:00:00+08:00',
                'T_base_flange_photo_new': T_photo0.tolist(),
                'mean_corner_error_px': 0.05,
                'max_corner_error_px': 0.09,
                'iterations': 2,
                'board_shift_mm': 0.0,
                'board_rot_deg': 0.0,
            }
            if initial_converged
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
        ),
    }
    fixture_path = tmp_path / 'fixture_left.json'
    fixture_path.write_text(json.dumps(fixture_doc, indent=2) + '\n', encoding='utf-8')
    fixture = load_assembly_fixture(fixture_path, root=ROOT, require_converged=False)
    handeye_meta = {
        'camera_serial': bundle.camera['serial'],
        'method': bundle.method,
        'T_flange_cam': T_fc_est,
    }
    return {
        'K': K,
        'D': D,
        'spec': spec,
        'T_fc_true': T_fc_true,
        'T_fc_est': T_fc_est,
        'T_photo0': T_photo0,
        'q_photo0': q_photo0,
        'T_base_board0': T_base_board0,
        'T_slot0': T_slot0,
        'ref_pnp': ref_pnp,
        'fixture_path': fixture_path,
        'fixture': fixture,
        'handeye_meta': handeye_meta,
    }


def _empty_report(fixture):
    return {
        'status': 'started',
        'feedback_checks': {},
        'motion_results': [],
        'arrivals': [],
        'vision_steps': [],
        'homing_iterations': [],
        'homing_result': None,
    }


def test_home_assembly_fixture_plan_only_does_not_move_or_modify(tmp_path):
    env = _setup_homing_fixture_env(tmp_path, initial_converged=False)
    before_bytes = env['fixture_path'].read_bytes()
    node = _FakeHomingNode(env['T_photo0'], env['q_photo0'])
    args = home_build_parser().parse_args(['--fixture', str(env['fixture_path']), '--settle-s', '0'])
    assert args.execute is False

    report = _empty_report(env['fixture'])
    run_visual_homing(
        node, args, env['fixture'], env['handeye_meta'],
        lambda _tag: {'ok': False}, report, lambda: None, root=ROOT,
    )
    assert report['status'] == 'planned_only'
    assert node.plan_only_calls == [True]
    assert node._motion_audit.report()['physical_motion_performed'] is False
    assert env['fixture_path'].read_bytes() == before_bytes


def test_home_assembly_fixture_execute_converges_and_updates_atomically(tmp_path):
    env = _setup_homing_fixture_env(tmp_path, initial_converged=False)
    M_shift = _make_transform([2.0, -2.5, 9.0], [0.038, -0.028, 0.010])
    T_base_board_new = M_shift @ env['T_base_board0']
    T_slot_gt = M_shift @ env['T_slot0']

    node = _FakeHomingNode(env['T_photo0'], env['q_photo0'])
    args = home_build_parser().parse_args([
        '--fixture', str(env['fixture_path']), '--execute', '--settle-s', '0',
        '--mean-px-tol', '0.30', '--max-px-tol', '0.50',
    ])

    def fake_probe(_tag):
        T_cb = np.linalg.inv(node.T_current @ env['T_fc_true']) @ T_base_board_new
        corners = project_board_corners(T_cb, env['spec'], env['K'], env['D'])
        pnp = estimate_board_pose(corners, env['spec'], env['K'], env['D'])
        return {
            'ok': True,
            'corners_px': corners,
            'corner_count': len(corners),
            'T_cam_board': pnp['T_cam_board'].tolist(),
            'T_cam_board_ref': env['ref_pnp']['T_cam_board'].tolist(),
        }

    report = _empty_report(env['fixture'])
    run_visual_homing(
        node, args, env['fixture'], env['handeye_meta'],
        fake_probe, report, lambda: None, root=ROOT,
    )
    assert report['status'] == 'converged'
    assert report['homing_result']['iterations'] <= 6
    assert report['homing_result']['mean_corner_error_px'] < 0.30
    assert Path(report['homing_result']['fixture_backup']).is_file()

    # 重新加载工位并验证传递后的装配位姿误差 < 0.15 mm（完全抵消 10 mm / 5° 手眼误差）
    reloaded = load_assembly_fixture(env['fixture_path'], root=ROOT, require_converged=True)
    T_slot_new, _ = compute_slot_goal_transform(reloaded, 'row0_col0', require_converged=True)
    pos_err_mm = float(np.linalg.norm(T_slot_new[:3, 3] - T_slot_gt[:3, 3])) * 1000.0
    ori_err_deg = math.degrees(rotation_angle_rad(T_slot_new[:3, :3], T_slot_gt[:3, :3]))
    assert pos_err_mm < 0.15
    assert ori_err_deg < 0.05


def test_home_assembly_fixture_search_grid_recovery(tmp_path):
    """名义拍照位未入镜时，自动执行 3x3 网格搜寻找到标定片并闭环收敛。"""
    env = _setup_homing_fixture_env(tmp_path, initial_converged=False)
    M_shift = _make_transform([0.0, 0.0, 4.0], [0.025, 0.015, 0.003])
    T_base_board_new = M_shift @ env['T_base_board0']

    node = _FakeHomingNode(env['T_photo0'], env['q_photo0'])
    args = home_build_parser().parse_args([
        '--fixture', str(env['fixture_path']), '--execute', '--settle-s', '0',
        '--mean-px-tol', '0.30', '--max-px-tol', '0.50',
    ])

    call_count = {'n': 0}

    def fake_probe(tag):
        call_count['n'] += 1
        # 前两次（名义位 + 网格位 1）模拟目标在视野外，网格位 2 起进入视野
        if call_count['n'] <= 2:
            return {'ok': False, 'corner_count': 0, 'reason': '目标暂不在视野内'}
        T_cb = np.linalg.inv(node.T_current @ env['T_fc_true']) @ T_base_board_new
        corners = project_board_corners(T_cb, env['spec'], env['K'], env['D'])
        pnp = estimate_board_pose(corners, env['spec'], env['K'], env['D'])
        return {
            'ok': True,
            'corners_px': corners,
            'corner_count': len(corners),
            'T_cam_board': pnp['T_cam_board'].tolist(),
            'T_cam_board_ref': env['ref_pnp']['T_cam_board'].tolist(),
        }

    report = _empty_report(env['fixture'])
    run_visual_homing(
        node, args, env['fixture'], env['handeye_meta'],
        fake_probe, report, lambda: None, root=ROOT,
    )
    assert report['status'] == 'converged'
    tags = [step['tag'] for step in report['vision_steps']]
    assert 'search_grid_01' in tags and 'search_grid_02' in tags


@pytest.mark.parametrize('failure_kind', ['grid_exhausted', 'step_over_limit', 'elbow_flip'])
def test_home_assembly_fixture_fail_closed_preserves_existing_homing(tmp_path, failure_kind):
    """任何门控/搜寻/IK 失败均立即 Fail-Closed 中止，绝不覆盖原有已收敛的 latest_homing。"""
    env = _setup_homing_fixture_env(tmp_path, initial_converged=True)
    before_bytes = env['fixture_path'].read_bytes()

    node = _FakeHomingNode(
        env['T_photo0'], env['q_photo0'], fail_ik_jump=(failure_kind == 'elbow_flip')
    )
    args = home_build_parser().parse_args([
        '--fixture', str(env['fixture_path']), '--execute', '--settle-s', '0',
        '--mean-px-tol', '0.30', '--max-px-tol', '0.50',
    ])

    if failure_kind == 'grid_exhausted':
        probe = lambda _tag: {'ok': False, 'corner_count': 0, 'reason': '未检测到码'}
    else:
        # step_over_limit: 台面移动 160 mm（0.7 * 160 = 112 mm > 80 mm 门控）
        # elbow_flip: 正常移动 30 mm，但 IK 产生 45° > 35° 防翻肘跳变
        shift_x = 0.160 if failure_kind == 'step_over_limit' else 0.030
        T_base_board_new = _make_transform([0.0, 0.0, 0.0], [shift_x, 0.0, 0.0]) @ env['T_base_board0']

        def probe(_tag):
            T_cb = np.linalg.inv(node.T_current @ env['T_fc_true']) @ T_base_board_new
            corners = project_board_corners(T_cb, env['spec'], env['K'], env['D'])
            pnp = estimate_board_pose(corners, env['spec'], env['K'], env['D'])
            return {
                'ok': True,
                'corners_px': corners,
                'corner_count': len(corners),
                'T_cam_board': pnp['T_cam_board'].tolist(),
                'T_cam_board_ref': env['ref_pnp']['T_cam_board'].tolist(),
            }

    report = _empty_report(env['fixture'])
    with pytest.raises((RuntimeError, ValueError)):
        run_visual_homing(
            node, args, env['fixture'], env['handeye_meta'],
            probe, report, lambda: None, root=ROOT,
        )
    # 关键验收：原工位文件字节 100% 未被修改！
    assert env['fixture_path'].read_bytes() == before_bytes


def test_load_binding_handeye_meta_reads_real_config(tmp_path):
    binding_path = _make_synthetic_binding(tmp_path)
    meta = load_binding_handeye_meta(binding_path, root=ROOT)
    assert meta['camera_serial'] == 'CV2C861000R6'
    assert meta['T_flange_cam'].shape == (4, 4)


def test_home_assembly_fixture_resettles_on_high_jitter_and_converges_default_tol(tmp_path):
    """验证默认真机门控（1.50/2.20 px）下，停稳余震 jitter > 0.60 px 会自动重采，且 ~1.0 px 残差稳定收敛。"""
    env = _setup_homing_fixture_env(tmp_path, initial_converged=False)
    # 模拟台面仅偏移 ~0.30 mm（对应画面 ~1.0 px），首帧叠加 0.90 px 余震抖动，重采后恢复 0.12 px
    M_shift = _make_transform([0.0, 0.0, 0.0], [0.0003, -0.0002, 0.0])
    T_base_board_new = M_shift @ env['T_base_board0']

    node = _FakeHomingNode(env['T_photo0'], env['q_photo0'])
    args = home_build_parser().parse_args([
        '--fixture', str(env['fixture_path']), '--execute', '--settle-s', '0',
    ])
    assert args.mean_px_tol == pytest.approx(1.50)
    assert args.max_px_tol == pytest.approx(2.20)

    seen_tags = []

    def fake_probe(tag):
        seen_tags.append(tag)
        T_cb = np.linalg.inv(node.T_current @ env['T_fc_true']) @ T_base_board_new
        corners = project_board_corners(T_cb, env['spec'], env['K'], env['D'])
        pnp = estimate_board_pose(corners, env['spec'], env['K'], env['D'])
        jitter = 0.90 if tag == 'iter_00_photo0' else 0.12
        return {
            'ok': True,
            'corners_px': corners,
            'corner_count': len(corners),
            'max_jitter_px': jitter,
            'T_cam_board': pnp['T_cam_board'].tolist(),
            'T_cam_board_ref': env['ref_pnp']['T_cam_board'].tolist(),
        }

    report = _empty_report(env['fixture'])
    run_visual_homing(
        node, args, env['fixture'], env['handeye_meta'],
        fake_probe, report, lambda: None, root=ROOT,
    )
    assert report['status'] == 'converged'
    assert 'iter_00_photo0_resettled' in seen_tags
    assert report['homing_result']['mean_corner_error_px'] < 1.50
    reloaded = load_assembly_fixture(env['fixture_path'], root=ROOT, require_converged=True)
    assert reloaded['latest_homing']['status'] == 'converged'


def test_charuco_detect_cli_returns_recoverable_jitter_exceeded_exit_1(tmp_path):
    """验证余震抖动 > 1.5 px 时 charuco_detect_cli 返回结构化 jitter_exceeded=True 与退出码 1（不硬崩溃）。"""
    binding_path = _make_synthetic_binding(tmp_path)
    bundle = HandeyeBundle(binding_path)
    spec_l = FIXTURE_CHARUCO_PRESETS['fixture_left']
    b_l, _, _ = build_charuco_board(spec_l)
    w, h = bundle.size
    board_bgr = cv2.cvtColor(b_l.generateImage((280, 280), marginSize=20, borderBits=1), cv2.COLOR_GRAY2BGR)

    # 3 帧中第 3 帧整体平移 3 px（模拟停稳余震），超过 1.5 px 阈值
    img_paths = []
    for idx, shift_x in enumerate([0, 0, 3]):
        canvas = np.full((h, w, 3), 255, dtype=np.uint8)
        canvas[260:540, 220 + shift_x:500 + shift_x] = board_bgr
        p = tmp_path / f'jitter_frame_{idx}.png'
        cv2.imwrite(str(p), canvas)
        img_paths.append(p)

    out_dir = tmp_path / 'cli_jitter_out'
    rc = detect_cli_main([
        '--binding', str(binding_path),
        '--fixture-id', 'fixture_left',
        '--images', *[str(p) for p in img_paths],
        '--out-dir', str(out_dir),
    ])
    assert rc == 1
    res = json.loads((out_dir / 'charuco_result.json').read_text(encoding='utf-8'))
    assert res['ok'] is False
    assert res['jitter_exceeded'] is True
    assert res['corner_count'] == 9
    assert res['max_jitter_px'] > 1.5
    assert (out_dir / 'charuco_overlay.png').is_file()


def test_home_assembly_fixture_retries_hard_jitter_without_entering_search_grid(tmp_path):
    """验证标定板在视野内但抖动 > 1.5 px（jitter_exceeded=True）时多次静置重试并收敛，绝不误入 3x3 网格搜寻。"""
    env = _setup_homing_fixture_env(tmp_path, initial_converged=True)
    M_shift = _make_transform([0.0, 0.0, 1.5], [0.045, -0.050, 0.004])
    T_base_board_new = M_shift @ env['T_base_board0']

    node = _FakeHomingNode(env['T_photo0'], env['q_photo0'])
    args = home_build_parser().parse_args([
        '--fixture', str(env['fixture_path']), '--execute', '--settle-s', '0',
    ])
    assert args.step_clamp_mm == pytest.approx(25.0)
    assert args.search_step_mm == pytest.approx(35.0)
    assert args.max_settle_retries == 3

    seen_tags = []

    def fake_probe(tag):
        seen_tags.append(tag)
        # 前两次在 photo0 模拟余震抖动 2.1 px / 1.7 px（与 12/17 现场完全一致），第 3 次稳态恢复
        if tag == 'iter_00_photo0':
            return {'ok': False, 'jitter_exceeded': True, 'corner_count': 9, 'max_jitter_px': 2.1, 'reason': '抖动超限'}
        if tag == 'iter_00_photo0_resettled':
            return {'ok': False, 'jitter_exceeded': True, 'corner_count': 9, 'max_jitter_px': 1.7, 'reason': '抖动超限'}
        T_cb = np.linalg.inv(node.T_current @ env['T_fc_true']) @ T_base_board_new
        corners = project_board_corners(T_cb, env['spec'], env['K'], env['D'])
        pnp = estimate_board_pose(corners, env['spec'], env['K'], env['D'])
        return {
            'ok': True,
            'jitter_exceeded': False,
            'corners_px': corners,
            'corner_count': len(corners),
            'max_jitter_px': 0.20,
            'T_cam_board': pnp['T_cam_board'].tolist(),
            'T_cam_board_ref': env['ref_pnp']['T_cam_board'].tolist(),
        }

    report = _empty_report(env['fixture'])
    run_visual_homing(
        node, args, env['fixture'], env['handeye_meta'],
        fake_probe, report, lambda: None, root=ROOT,
    )
    assert report['status'] == 'converged'
    assert 'iter_00_photo0_resettled' in seen_tags
    assert 'iter_00_photo0_resettled_2' in seen_tags
    assert not any(t.startswith('search_grid') for t in seen_tags)
    assert any(step.get('step_clamped') for step in report['homing_iterations'])

    # 若连续 3 次重试后抖动仍超限，必须直接报错中止且严禁进入 search_grid 或修改配置
    before_bytes = env['fixture_path'].read_bytes()
    search_tags = []

    def always_jitter(tag):
        search_tags.append(tag)
        return {'ok': False, 'jitter_exceeded': True, 'corner_count': 9, 'max_jitter_px': 2.3, 'reason': '持续振动'}

    report2 = _empty_report(env['fixture'])
    with pytest.raises(RuntimeError, match='不进入网格搜寻'):
        run_visual_homing(
            _FakeHomingNode(env['T_photo0'], env['q_photo0']),
            args, env['fixture'], env['handeye_meta'],
            always_jitter, report2, lambda: None, root=ROOT,
        )
    assert search_tags == [
        'iter_00_photo0',
        'iter_00_photo0_resettled',
        'iter_00_photo0_resettled_2',
        'iter_00_photo0_resettled_3',
    ]
    assert env['fixture_path'].read_bytes() == before_bytes


def test_home_assembly_fixture_safe_transit_and_cartesian_line_steps(tmp_path):
    """验证从收拢开始位飞向拍照位自动插入两段式安全过渡，且归零步进优先走笛卡尔直线通道。"""
    env = _setup_homing_fixture_env(tmp_path, initial_converged=False)
    M_shift = _make_transform([0.0, 0.0, 2.0], [0.020, -0.015, 0.005])
    T_base_board_new = M_shift @ env['T_base_board0']

    class _CartesianTransitNode(_FakeHomingNode):
        def __init__(self, T_photo0, q_photo0, q_start, T_start):
            super().__init__(T_photo0, q_photo0)
            self._joint_positions = dict(zip(JOINT_NAMES, q_start))
            self._pose_by_q[tuple(round(v, 7) for v in q_start)] = T_start.copy()
            q_mid = [q_photo0[0], *q_start[1:6]]
            T_mid = T_start.copy()
            self._pose_by_q[tuple(round(v, 7) for v in q_mid)] = T_mid
            self.stages_seen = []
            self.cartesian_calls = []

        def plan_or_execute(self, name, stage, plan_only, start_positions=None, start_is_diff=True):
            self.stages_seen.append((name, plan_only, start_positions))
            return super().plan_or_execute(name, stage, plan_only, start_positions, start_is_diff)

        def plan_and_execute_cartesian_line(
            self, name, start_joints, target_T, *, plan_only, urdf_text=None,
            max_speed_m_s=0.030, max_joint_jump_deg=35.0, label=None,
        ):
            self.cartesian_calls.append((name, plan_only, max_speed_m_s))
            q_end = self._q_for_transform(target_T)
            if not plan_only:
                self.q_current = list(q_end)
                self.T_current = target_T.copy()
                self._motion_audit.observe({'joint1': 0.0}, {'joint1': 0.1})
            return {
                'name': name,
                'ok': True,
                'plan_only': plan_only,
                'kind': 'cartesian_line',
                'final_joint_positions': list(q_end),
                'final_T_base_flange': target_T.tolist(),
                'cartesian_check': {'max_speed_m_s': max_speed_m_s},
            }

    # 模拟初始位于收拢开始位（与 photo0 存在大 J1 跨度及明显半径差 r_photo0 > r_start + 80mm）
    q_start = [-0.70, 0.72, -0.67, 0.83, -0.58, 0.36]
    T_start = _make_transform([0.0, 0.0, 0.0], [0.060, -0.050, 0.250])

    node = _CartesianTransitNode(env['T_photo0'], env['q_photo0'], q_start, T_start)
    args = home_build_parser().parse_args([
        '--fixture', str(env['fixture_path']), '--execute', '--settle-s', '0',
    ])

    def fake_probe(_tag):
        T_cb = np.linalg.inv(node.T_current @ env['T_fc_true']) @ T_base_board_new
        corners = project_board_corners(T_cb, env['spec'], env['K'], env['D'])
        pnp = estimate_board_pose(corners, env['spec'], env['K'], env['D'])
        return {
            'ok': True,
            'corners_px': corners,
            'corner_count': len(corners),
            'max_jitter_px': 0.10,
            'T_cam_board': pnp['T_cam_board'].tolist(),
            'T_cam_board_ref': env['ref_pnp']['T_cam_board'].tolist(),
        }

    report = _empty_report(env['fixture'])
    run_visual_homing(
        node, args, env['fixture'], env['handeye_meta'],
        fake_probe, report, lambda: None, root=ROOT,
    )
    assert report['status'] == 'converged'
    assert [s[0] for s in node.stages_seen] == ['homing_photo0_transit', 'homing_photo0']
    assert report['feedback_checks']['photo0_safe_transit']['mode'] == 'yaw_then_extend'
    assert len(node.cartesian_calls) >= 1
    assert all(spd == pytest.approx(0.030) for _, _, spd in node.cartesian_calls)
