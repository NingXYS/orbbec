"""Schema v2 工位配置校验、工具系（link6）任意姿态 -Y/-Z 轨迹验证、防翻肘 IK 与双 Python 隔离单测。"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm.assembly_fixture import (
    apply_tool_axis_rotation,
    compute_slot_goal_transform,
    compute_tool_axis_entry_pose,
    compute_tool_axis_retract_pose,
    interpolate_linear_slots,
    load_assembly_fixture,
    load_fixture_slot_stage,
    update_fixture_homing_atomic,
    validate_anchor_ik_solution,
    validate_tool_axis_approach,
    validate_tool_axis_rotation,
)
from arm.assembly_target import JOINT_NAMES, load_assembly_target
from arm.charuco_homing import compute_photo_to_slot_delta, so3_exp


URDF_PATH = (
    ROOT.parent
    / 'agilex_official_ws/src/agx_arm_ros/src/agx_arm_description/'
    'agx_arm_urdf/piper_x/urdf/piper_x_description.urdf'
)
TOOL_REL = 'configs/wire_tool_piper_x_135mm_00R6.json'


def _make_transform(rotvec_deg, trans_m):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = so3_exp(np.deg2rad(np.asarray(rotvec_deg, dtype=np.float64)))
    T[:3, 3] = np.asarray(trans_m, dtype=np.float64)
    return T


def _sample_fixture_dict(*, converged: bool = True):
    tool_path = ROOT / TOOL_REL
    tool_sha = hashlib.sha256(tool_path.read_bytes()).hexdigest()
    T_photo0 = _make_transform([-105.0, 12.0, -48.0], [0.18, 0.15, 0.32])
    T_slot0 = _make_transform([-109.0, 14.0, -54.0], [0.121, 0.103, 0.304])
    T_delta = compute_photo_to_slot_delta(T_photo0, T_slot0)
    M_shift = _make_transform([1.0, -1.5, 6.0], [0.025, -0.015, 0.004])
    T_photo_new = M_shift @ T_photo0

    ref_corners = {
        str(r * 3 + c): [480.0 + c * 95.0, 290.0 + r * 95.0]
        for r in range(3)
        for c in range(3)
    }
    latest_homing = (
        {
            'status': 'converged',
            'homed_at': '2026-12-15T16:30:00+08:00',
            'T_base_flange_photo_new': T_photo_new.tolist(),
            'mean_corner_error_px': 0.14,
            'max_corner_error_px': 0.27,
            'iterations': 4,
            'board_shift_mm': 29.4,
            'board_rot_deg': 6.26,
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
    return {
        'schema_version': 2,
        'fixture_id': 'fixture_left',
        'robot_model': 'piper_x',
        'reference_frame': 'base_link',
        'tool': {
            'file': TOOL_REL,
            'sha256': tool_sha,
        },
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
            'joint_positions_rad_photo0': [0.5, 0.4, -0.4, 0.2, 0.0, 0.1],
            'reference_corners_px': ref_corners,
            'camera_serial': 'CV2C861000R6',
            'image_size_wh': [1280, 800],
        },
        'slots': {
            'row0_col0': {
                'T_photo0_flange_slot': T_delta.tolist(),
                'seed_joint_positions_rad': [0.70, 0.56, -0.51, 0.36, -0.01, 0.25],
                'fine_offset_tool_m': [0.0, 0.0, 0.0],
                'insertion': {
                    'approach_frame': 'link6',
                    'approach_axis': 'y',
                    'approach_direction': -1,
                    'approach_distance_m': 0.030,
                    'max_speed_m_s': 0.010,
                    'pre_rotation_deg': 0.0,
                    'rotation_pivot': 'grasp_tcp',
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


# ---------------------------------------------------------------------------
# 1. Schema v2 工位配置校验与 Fail-Closed 门控
# ---------------------------------------------------------------------------

def test_load_fixture_slot_stage_and_pose_transfer(tmp_path):
    cfg = _sample_fixture_dict(converged=True)
    path = tmp_path / 'fixture_left.json'
    path.write_text(json.dumps(cfg))

    stage = load_fixture_slot_stage(
        path, 'row0_col0', root=ROOT, expected_camera_serial='CV2C861000R6', require_converged=True
    )
    assert stage['kind'] == 'fixture_slot'
    assert stage['target_id'] == 'fixture_left:row0_col0'
    assert stage['final_approach']['frame_id'] == 'link6'
    assert stage['final_approach']['axis'] == 'y'
    assert stage['final_approach']['direction'] == -1
    assert stage['retract_approach']['axis'] == 'z'
    assert stage['retract_approach']['direction'] == -1

    # 校验 T_entry_new = T_slot_new @ Trans(0, +0.030, 0) 且 T_retract_new = T_slot_new @ Trans(0, 0, -0.040)
    T_slot = np.asarray(stage['T_base_flange'])
    T_entry = np.asarray(stage['T_base_flange_entry'])
    T_retract = np.asarray(stage['T_base_flange_retract'])
    entry_local = np.linalg.inv(T_slot) @ T_entry
    retract_local = np.linalg.inv(T_slot) @ T_retract
    assert np.allclose(entry_local[:3, 3], [0.0, 0.030, 0.0], atol=1e-9)
    assert np.allclose(retract_local[:3, 3], [0.0, 0.0, -0.040], atol=1e-9)


@pytest.mark.parametrize(
    'fault',
    [
        'unhomed',
        'high_mean_px',
        'high_max_px',
        'missing_homed_at',
        'bad_tool_sha',
        'wrong_camera_serial',
        'fine_offset_too_large',
        'approach_speed_too_high',
        'wrong_approach_frame',
        'collinear_ref_corners',
    ],
)
def test_fixture_fail_closed_rejections(tmp_path, fault):
    cfg = _sample_fixture_dict(converged=(fault != 'unhomed'))
    if fault == 'high_mean_px':
        cfg['latest_homing']['mean_corner_error_px'] = 1.60
    elif fault == 'high_max_px':
        cfg['latest_homing']['max_corner_error_px'] = 2.30
    elif fault == 'missing_homed_at':
        cfg['latest_homing']['homed_at'] = ''
    elif fault == 'bad_tool_sha':
        cfg['tool']['sha256'] = '0' * 64
    elif fault == 'fine_offset_too_large':
        cfg['slots']['row0_col0']['fine_offset_tool_m'] = [0.0, 0.05, 0.0]
    elif fault == 'approach_speed_too_high':
        cfg['slots']['row0_col0']['insertion']['max_speed_m_s'] = 0.025
    elif fault == 'wrong_approach_frame':
        cfg['slots']['row0_col0']['insertion']['approach_frame'] = 'world'
    elif fault == 'collinear_ref_corners':
        cfg['homing_reference']['reference_corners_px'] = {
            str(i): [100.0 + i * 20.0, 200.0] for i in range(6)
        }

    path = tmp_path / 'bad_fixture.json'
    path.write_text(json.dumps(cfg))
    serial = 'OTHER_SERIAL' if fault == 'wrong_camera_serial' else 'CV2C861000R6'
    with pytest.raises(ValueError):
        load_fixture_slot_stage(
            path, 'row0_col0', root=ROOT, expected_camera_serial=serial, require_converged=True
        )


def test_update_fixture_homing_atomic_never_overwrites_on_failure(tmp_path):
    cfg = _sample_fixture_dict(converged=True)
    path = tmp_path / 'fixture_left.json'
    path.write_text(json.dumps(cfg, indent=2))
    original_bytes = path.read_bytes()

    # 未收敛的 latest_homing 必须被拒绝且原文件字节完全不变
    bad_homing = copy.deepcopy(cfg['latest_homing'])
    bad_homing['status'] = 'aborted'
    with pytest.raises(ValueError):
        update_fixture_homing_atomic(path, bad_homing, root=ROOT)
    assert path.read_bytes() == original_bytes

    # 残差超标同样拒绝且原文件不变
    bad_err = copy.deepcopy(cfg['latest_homing'])
    bad_err['mean_corner_error_px'] = 1.65
    with pytest.raises(ValueError):
        update_fixture_homing_atomic(path, bad_err, root=ROOT)
    assert path.read_bytes() == original_bytes

    # 合法收敛结果原子替换并创建备份
    good_homing = copy.deepcopy(cfg['latest_homing'])
    good_homing['mean_corner_error_px'] = 0.09
    good_homing['max_corner_error_px'] = 0.16
    good_homing['iterations'] = 3
    res = update_fixture_homing_atomic(path, good_homing, root=ROOT)
    assert Path(res['backup']).is_file()
    reloaded = load_assembly_fixture(path, root=ROOT, require_converged=True)
    assert reloaded['latest_homing']['mean_corner_error_px'] == pytest.approx(0.09)


# ---------------------------------------------------------------------------
# 2. 工具系（link6）任意 3D 倾斜姿态下的 -Y 插入与 -Z 退刀直线验证
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    'rotvec_deg',
    [
        [0.0, 0.0, 0.0],
        [-109.36, 14.0, -54.0],   # 接近真实装配示教姿态
        [37.0, -62.0, 128.0],     # 任意大倾角三维姿态
        [-45.0, 85.0, -135.0],
    ],
)
def test_tool_frame_minus_y_approach_and_minus_z_retract_arbitrary_orientations(rotvec_deg):
    T_goal = _make_transform(rotvec_deg, [0.15, -0.18, 0.28])

    # 沿工具系 link6 -Y 直线插入 30 mm
    T_entry = compute_tool_axis_entry_pose(T_goal, 'y', -1, 0.030)
    approach_pts = []
    for alpha in np.linspace(0.0, 1.0, 10):
        T_local = np.eye(4)
        T_local[1, 3] = 0.030 * (1.0 - alpha)
        approach_pts.append(T_goal @ T_local)
    assert np.allclose(approach_pts[0], T_entry, atol=1e-9)
    assert np.allclose(approach_pts[-1], T_goal, atol=1e-9)

    app_res = validate_tool_axis_approach(
        approach_pts, 'y', -1, 0.030, reference_transform=T_goal
    )
    assert app_res['travel_m'] == pytest.approx(0.030, abs=1e-9)
    assert app_res['max_lateral_error_m'] < 1e-9
    assert app_res['max_orientation_error_deg'] < 1e-6

    # 沿工具系 link6 -Z 垂直退刀 40 mm
    T_retract = compute_tool_axis_retract_pose(T_goal, 'z', -1, 0.040)
    retract_pts = []
    for alpha in np.linspace(0.0, 1.0, 10):
        T_local = np.eye(4)
        T_local[2, 3] = -0.040 * alpha
        retract_pts.append(T_goal @ T_local)
    assert np.allclose(retract_pts[-1], T_retract, atol=1e-9)

    ret_res = validate_tool_axis_approach(
        retract_pts, 'z', -1, 0.040, reference_transform=T_goal
    )
    assert ret_res['travel_m'] == pytest.approx(0.040, abs=1e-9)
    assert ret_res['max_lateral_error_m'] < 1e-9


@pytest.mark.parametrize('fault', ['lateral_x', 'lateral_z', 'orientation', 'reverse', 'length', 'non_monotonic'])
def test_validate_tool_axis_approach_rejects_faults_in_tilted_frame(fault):
    T_goal = _make_transform([-109.0, 22.0, -61.0], [0.14, 0.11, 0.29])
    pts = []
    for y in (0.030, 0.020, 0.010, 0.000):
        T_local = np.eye(4)
        T_local[1, 3] = y
        pts.append(T_goal @ T_local)

    if fault == 'lateral_x':
        drift = np.eye(4)
        drift[0, 3] = 0.0005  # 0.5 mm > 0.2 mm
        pts[1] = pts[1] @ drift
    elif fault == 'lateral_z':
        drift = np.eye(4)
        drift[2, 3] = -0.0005
        pts[2] = pts[2] @ drift
    elif fault == 'orientation':
        rot_err = np.eye(4)
        rot_err[:3, :3] = so3_exp(np.deg2rad([0.3, 0.0, 0.0]))  # 0.3° > 0.1°
        pts[1] = pts[1] @ rot_err
    elif fault == 'reverse':
        pts.reverse()
    elif fault == 'length':
        extra = np.eye(4)
        extra[1, 3] = 0.002  # 32 mm != 30 mm
        pts[0] = pts[0] @ extra
    elif fault == 'non_monotonic':
        pts[1], pts[2] = pts[2], pts[1]

    with pytest.raises(ValueError, match='工具系'):
        validate_tool_axis_approach(pts, 'y', -1, 0.030, reference_transform=T_goal)


@pytest.mark.parametrize('pivot', ['flange', 'grasp_tcp'])
def test_tool_axis_pre_rotation_arbitrary_pose(pivot):
    T_entry = _make_transform([-95.0, 28.0, -40.0], [0.16, 0.12, 0.31])
    tool = np.eye(4)
    tool[2, 3] = 0.135
    target_rad = math.radians(4.0)
    mats = [
        apply_tool_axis_rotation(T_entry, 'y', -1, math.radians(a), pivot=pivot, tool_transform=tool)
        for a in (0.0, 1.5, 3.0, 4.0)
    ]
    res = validate_tool_axis_rotation(mats, 'y', -1, target_rad, pivot=pivot, tool_transform=tool)
    assert res['angle_deg'] == pytest.approx(4.0, abs=1e-6)
    assert res['max_position_error_m'] < 1e-9

    if pivot == 'grasp_tcp':
        tcp0 = (T_entry @ tool)[:3, 3]
        for m in mats:
            assert np.allclose((m @ tool)[:3, 3], tcp0, atol=1e-9)


# ---------------------------------------------------------------------------
# 3. 锚定种子构型 IK 防翻肘校验、多孔位阵列扩展、旧版兼容性与双 Python 隔离
# ---------------------------------------------------------------------------

def test_validate_anchor_ik_solution_anti_elbow_flip():
    urdf_text = URDF_PATH.read_text()
    seed = [0.70, 0.56, -0.51, 0.36, -0.01, 0.25]
    q_good = [0.75, 0.60, -0.48, 0.40, 0.02, 0.30]
    T_exp = _make_transform([-105.0, 12.0, -48.0], [0.15, 0.12, 0.30])
    res = validate_anchor_ik_solution(
        q_good, seed, urdf_text, actual_flange=T_exp, expected_flange=T_exp
    )
    assert res['max_joint_jump_deg'] < 60.0

    # 单轴跳变 65° -> 触发防翻肘保护
    q_flip = list(seed)
    q_flip[3] += math.radians(65.0)
    with pytest.raises(ValueError, match='防翻肘'):
        validate_anchor_ik_solution(q_flip, seed, urdf_text)

    # 超出 URDF 限位 -> 拒绝
    q_over = list(seed)
    q_over[3] = math.radians(95.0)
    with pytest.raises(ValueError, match='限位'):
        validate_anchor_ik_solution(q_over, seed, urdf_text)

    # FK 与目标位姿不一致 -> 拒绝
    T_bad = T_exp.copy()
    T_bad[0, 3] += 0.005
    with pytest.raises(ValueError, match='偏差过大'):
        validate_anchor_ik_solution(
            q_good, seed, urdf_text, actual_flange=T_bad, expected_flange=T_exp
        )


def test_interpolate_linear_slots_multi_slot_extension(tmp_path):
    cfg = _sample_fixture_dict(converged=True)
    slot0 = cfg['slots']['row0_col0']
    slot3 = copy.deepcopy(slot0)
    T0 = np.asarray(slot0['T_photo0_flange_slot'])
    shift = np.eye(4)
    shift[0, 3] = 0.012  # 4 孔总跨度 12 mm（间距 4 mm）
    slot3['T_photo0_flange_slot'] = (T0 @ shift).tolist()
    slot3['seed_joint_positions_rad'] = [q + 0.03 for q in slot0['seed_joint_positions_rad']]

    cfg['slots'] = interpolate_linear_slots(slot0, slot3, count=4, id_prefix='row0_col')
    path = tmp_path / 'multi_slot_fixture.json'
    path.write_text(json.dumps(cfg))

    fixture = load_assembly_fixture(path, root=ROOT, require_converged=True)
    assert sorted(fixture['slots']) == ['row0_col0', 'row0_col1', 'row0_col2', 'row0_col3']
    goals = [compute_slot_goal_transform(fixture, f'row0_col{i}')[0] for i in range(4)]
    for i in range(3):
        pitch_mm = float(np.linalg.norm(goals[i + 1][:3, 3] - goals[i][:3, 3])) * 1000.0
        assert pitch_mm == pytest.approx(4.0, abs=1e-6)


def test_legacy_v1_fixed_assembly_target_remains_100_percent_compatible():
    stage = load_assembly_target(
        ROOT / 'configs/wire_assembly_fixed_20261106.json',
        root=ROOT,
        frame_id='base_link',
        joints=JOINT_NAMES,
    )
    assert stage['kind'] == 'joint'
    assert stage['final_approach']['frame_id'] == 'base_link'


def test_system_python3_can_import_pure_math_without_cv2():
    """验证双 Python 隔离：/usr/bin/python3（ROS 2 层）可无 cv2 导入 assembly_fixture 与 charuco_homing 纯数学接口。"""
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r}); "
        "import arm.assembly_fixture as af; "
        "import arm.charuco_homing as ch; "
        "assert 'cv2' not in sys.modules; "
        "T = ch.se3_exp(ch.se3_log([[1,0,0,0.01],[0,1,0,-0.02],[0,0,1,0.03],[0,0,0,1]])); "
        "assert abs(T[0,3] - 0.01) < 1e-9; "
        "print('OK')"
    )
    proc = subprocess.run(
        ['/usr/bin/python3', '-c', code],
        env={'PATH': '/usr/bin:/bin'},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f'system python3 import failed: {proc.stderr}'
    assert proc.stdout.strip() == 'OK'
