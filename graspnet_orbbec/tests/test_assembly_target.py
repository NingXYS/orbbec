"""装配目标拒绝失配和越界数据；不连接 ROS 或真机。"""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from arm.assembly_target import (apply_base_y_rotation, base_y_rotation_matrix,
                                 limit_rotation_speed, load_assembly_target,
                                 validate_runtime_assembly, validate_y_approach,
                                 validate_y_rotation)


def load(path):
    return load_assembly_target(path, root=ROOT, frame_id='base_link',
                                joints=[f'joint{i}' for i in range(1, 7)])


def test_saved_assembly_target_matches_runtime_model():
    stage = load(ROOT/'configs/wire_assembly_fixed_20261106.json')
    urdf = ROOT.parent/'agilex_official_ws/src/agx_arm_ros/src/agx_arm_description/agx_arm_urdf/piper_x/urdf/piper_x_description.urdf'
    assert stage['kind'] == 'joint'
    result = validate_runtime_assembly(stage, urdf.read_text(), stage['T_base_flange'])
    assert result['position_error_m'] == pytest.approx(0)
    stage['joint_positions_rad'][3] = np.deg2rad(89.407)
    with pytest.raises(ValueError, match='超出运行模型限位'):
        validate_runtime_assembly(stage, urdf.read_text(), stage['T_base_flange'])


@pytest.mark.parametrize('fault', ['tool_hash', 'tool_transform', 'tcp', 'nan', 'joint_order', 'frame'])
def test_reject_changed_or_inconsistent_target(tmp_path, fault):
    data = json.loads((ROOT/'configs/wire_assembly_fixed_20261106.json').read_text())
    if fault == 'tool_hash':
        data['tool']['sha256'] = '0'*64
    elif fault == 'tool_transform':
        data['tool']['T_flange_grasp'][2][3] += 0.01
    elif fault == 'tcp':
        data['grasp_tcp_goal']['T_base_frame'][0][3] += 0.01
    elif fault == 'nan':
        data['joint_positions_rad'][0] = float('nan')
    elif fault == 'joint_order':
        data['joint_names'].reverse()
    else:
        data['reference_frame'] = 'world'
    path = tmp_path/'target.json'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load(path)


def test_reject_joint_pose_mismatch():
    stage = load(ROOT/'configs/wire_assembly_fixed_20261106.json')
    urdf = '<robot>' + ''.join(f'<joint name="joint{i}"><limit lower="-4" upper="4"/></joint>' for i in range(1,7)) + '</robot>'
    actual = np.array(stage['T_base_flange']);actual[0,3] += 0.01
    with pytest.raises(ValueError, match='正解与保存法兰不一致'):
        validate_runtime_assembly(stage, urdf, actual)


def y_path():
    matrices = [np.eye(4) for _ in range(4)]
    for t, y in zip(matrices, [.03, .02, .01, 0.]):
        t[1,3] = y
    return matrices


def test_y_approach_keeps_x_z_and_orientation():
    result = validate_y_approach(y_path(), -1, .03)
    assert result['travel_m'] == pytest.approx(.03)
    assert result['max_lateral_error_m'] == 0


@pytest.mark.parametrize('fault', ['lateral', 'rotation', 'reverse', 'length'])
def test_reject_nonstraight_or_wrong_direction_final_path(fault):
    matrices = y_path()
    if fault == 'lateral':
        matrices[1][0,3] += .001
    elif fault == 'rotation':
        a=.01
        matrices[1][:3,:3] = [[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]]
    elif fault == 'reverse':
        matrices.reverse()
    else:
        matrices[0][1,3] += .01
    with pytest.raises(ValueError, match='单调Y轴直线'):
        validate_y_approach(matrices, -1, .03)


def test_base_y_rotation_matrix_and_pivots():
    # direction=-1, +4 deg (right-hand around -Y, clockwise looking along -Y) == -4 deg around +Y
    R = base_y_rotation_matrix(-1, np.deg2rad(4.0))
    # [0, 0, -1] rotated by -4 deg around +Y moves toward +X
    v = R @ np.array([0.0, 0.0, -1.0])
    assert v[0] == pytest.approx(np.sin(np.deg2rad(4.0)), abs=1e-9)
    assert v[1] == pytest.approx(0.0, abs=1e-9)
    assert v[2] == pytest.approx(-np.cos(np.deg2rad(4.0)), abs=1e-9)

    T_entry = np.eye(4)
    T_entry[:3, 3] = [0.15, -0.28, 0.21]
    T_entry[:3, :3] = np.diag([-1.0, 1.0, -1.0])  # tool +Z pointing along base -Z, det=+1
    tool = np.eye(4)
    tool[2, 3] = 0.135

    T_flange = apply_base_y_rotation(T_entry, -1, np.deg2rad(4.0), pivot='flange')
    assert np.allclose(T_flange[:3, 3], T_entry[:3, 3], atol=1e-9)
    tcp_shift = np.linalg.norm((T_flange @ tool)[:3, 3] - (T_entry @ tool)[:3, 3])
    assert tcp_shift == pytest.approx(2 * 0.135 * np.sin(np.deg2rad(2.0)), abs=1e-4)

    T_tcp_pivoted = apply_base_y_rotation(T_entry, -1, np.deg2rad(4.0), pivot='grasp_tcp', tool_transform=tool)
    assert np.allclose((T_tcp_pivoted @ tool)[:3, 3], (T_entry @ tool)[:3, 3], atol=1e-9)
    assert np.linalg.norm(T_tcp_pivoted[:3, 3] - T_entry[:3, 3]) > 0.009


@pytest.mark.parametrize('pivot', ['flange', 'grasp_tcp'])
def test_validate_y_rotation_passes_and_rejects_faults(pivot):
    T_entry = np.eye(4)
    T_entry[:3, 3] = [0.15, -0.28, 0.21]
    tool = np.eye(4)
    tool[2, 3] = 0.135
    mats = [apply_base_y_rotation(T_entry, -1, np.deg2rad(a), pivot=pivot, tool_transform=tool)
            for a in (0.0, 1.5, 3.0, 4.0)]
    res = validate_y_rotation(mats, -1, np.deg2rad(4.0), pivot=pivot, tool_transform=tool)
    assert res['angle_deg'] == pytest.approx(4.0, abs=1e-6)
    assert res['pivot'] == pivot
    assert res['max_position_error_m'] < 1e-9

    # Fault: position drift > 0.2mm
    bad_pos = [m.copy() for m in mats]
    bad_pos[1][0, 3] += 0.001
    with pytest.raises(ValueError, match='装配预旋转'):
        validate_y_rotation(bad_pos, -1, np.deg2rad(4.0), pivot=pivot, tool_transform=tool)

    # Fault: off-axis rotation > 0.1 deg
    bad_axis = [m.copy() for m in mats]
    a = np.deg2rad(0.5)
    bad_axis[1][:3, :3] = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]) @ bad_axis[1][:3, :3]
    with pytest.raises(ValueError, match='装配预旋转'):
        validate_y_rotation(bad_axis, -1, np.deg2rad(4.0), pivot=pivot, tool_transform=tool)

    # Fault: wrong final angle
    with pytest.raises(ValueError, match='装配预旋转'):
        validate_y_rotation(mats[:-1], -1, np.deg2rad(4.0), pivot=pivot, tool_transform=tool)

    # Fault: reversed direction
    with pytest.raises(ValueError, match='装配预旋转'):
        validate_y_rotation(list(reversed(mats)), -1, np.deg2rad(4.0), pivot=pivot, tool_transform=tool)


@pytest.mark.parametrize('bad_field', ['angle', 'pivot', 'ang_speed'])
def test_load_assembly_target_validates_rotation_fields(tmp_path, bad_field):
    data = json.loads((ROOT/'configs/wire_assembly_fixed_20261106.json').read_text())
    if bad_field == 'angle':
        data['final_approach']['pre_rotation_deg'] = 60.0
    elif bad_field == 'pivot':
        data['final_approach']['rotation_pivot'] = 'unknown'
    else:
        data['final_approach']['max_angular_speed_deg_s'] = 20.0
    path = tmp_path/'bad_rot.json'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load(path)


def test_limit_rotation_speed_enforces_angular_bound():
    from types import SimpleNamespace
    pts = [
        SimpleNamespace(positions=[0.0]*6, velocities=[0.0]*6, accelerations=[0.0]*6,
                        time_from_start=SimpleNamespace(sec=0, nanosec=0)),
        SimpleNamespace(positions=[0.0, 0.0, 0.0, 0.0, 0.0, np.deg2rad(4.0)], velocities=[0.0]*6, accelerations=[0.0]*6,
                        time_from_start=SimpleNamespace(sec=0, nanosec=200_000_000)),
    ]
    joints = SimpleNamespace(points=pts)
    radii = np.array([0.5, 0.4, 0.3, 0.1, 0.05, 0.0])  # joint6 lever arm is 0!
    ang_limit = np.deg2rad(5.0)
    lin_b, ang_b = limit_rotation_speed(joints, radii, 0.01, ang_limit)
    assert lin_b <= 0.01
    assert ang_b <= ang_limit
    dur = pts[-1].time_from_start.sec + pts[-1].time_from_start.nanosec * 1e-9
    # Quintic midpoint velocity is 1.875 * delta / dur
    assert 1.875 * np.deg2rad(4.0) / dur <= ang_limit
