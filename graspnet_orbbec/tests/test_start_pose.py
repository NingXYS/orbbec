"""开始/拍照待命位置的记录与校验离线测试；不打开 CAN、不连 ROS、不触碰真机。"""

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm.assembly_target import JOINT_NAMES
from arm.start_pose import load_start_pose, validate_runtime_start_pose

_spec = importlib.util.spec_from_file_location('record_start_pose_test', ROOT / 'scripts/record_start_pose.py')
recorder = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(recorder)


def _setup_workspace(tmp_path):
    assembly_ref = json.loads((ROOT / 'configs/wire_assembly_fixed_20261106.json').read_text())
    model = tmp_path / recorder.LIMITS_SOURCE
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes((ROOT / recorder.LIMITS_SOURCE).read_bytes())

    tool_rel = Path(recorder.DEFAULT_TOOL_RELPATH)
    tool_dst = tmp_path / tool_rel
    tool_dst.parent.mkdir(parents=True, exist_ok=True)
    tool_dst.write_bytes((ROOT / tool_rel).read_bytes())

    sample = {
        'joint_angles_rad': list(assembly_ref['joint_positions_rad']),
        'flange_pose_m_rad': (
            list(assembly_ref['flange_goal']['position_m'])
            + list(assembly_ref['flange_goal']['rpy_rad'])
        ),
        'application_frames_sent': 0,
        'complete_pose_count': 600,
        'observed_wall_time_s': 1793935879.993318,
        'arm_status': {'ctrl_mode': 2, 'teach_status': 2},
        'gripper_status': {'width': 0.08},
    }
    return model, tool_dst, sample


def test_first_time_record_creates_valid_start_pose_without_template(tmp_path, monkeypatch):
    model, _, sample = _setup_workspace(tmp_path)
    target = tmp_path / 'configs/wire_start_pose.json'
    assert not target.exists()

    monkeypatch.setattr(recorder, 'ROOT', tmp_path)
    monkeypatch.setattr(recorder, 'load_binding', lambda path: None)
    monkeypatch.setattr(recorder, 'receive_state', lambda binding: copy.deepcopy(sample))
    monkeypatch.setattr(sys, 'argv', ['record_start_pose', '--target', str(target)])

    recorder.main()

    assert target.exists()
    assert not list(target.parent.glob('*backup*'))
    data = json.loads(target.read_text())
    assert data['schema_version'] == 1
    assert data['robot_model'] == 'piper_x'
    assert data['reference_frame'] == 'base_link'
    assert data['joint_names'] == JOINT_NAMES
    assert data['joint_positions_rad'] == sample['joint_angles_rad']
    assert data['planning_contract']['execution_allowed'] is False
    assert 'operator_must_exit_teaching_mode' in data['planning_contract']['blockers']
    assert data['observation']['application_frames_sent'] == 0
    assert data['observation']['gripper_width_m'] == pytest.approx(0.08)

    report_dirs = list((tmp_path / 'output/wire_grasp').glob('start_pose_record_*'))
    assert len(report_dirs) == 1
    assert (report_dirs[0] / 'state_01.json').exists()
    assert (report_dirs[0] / 'state_02.json').exists()
    assert (report_dirs[0] / 'start_pose_record.json').exists()

    stage = load_start_pose(target, root=tmp_path, frame_id='base_link', joints=JOINT_NAMES)
    assert stage['name'] == 'return_start'
    assert stage['kind'] == 'joint'
    checked = validate_runtime_start_pose(stage, model.read_text(), stage['T_base_flange'])
    assert checked['position_error_m'] == pytest.approx(0.0)
    assert checked['orientation_error_rad'] == pytest.approx(0.0)


def test_update_existing_start_pose_backs_up_and_replaces_atomically(tmp_path, monkeypatch):
    _, _, sample = _setup_workspace(tmp_path)
    target = tmp_path / 'configs/wire_start_pose.json'
    monkeypatch.setattr(recorder, 'ROOT', tmp_path)
    monkeypatch.setattr(recorder, 'load_binding', lambda path: None)
    monkeypatch.setattr(recorder, 'receive_state', lambda binding: copy.deepcopy(sample))
    monkeypatch.setattr(sys, 'argv', ['record_start_pose', '--target', str(target)])
    recorder.main()

    original_bytes = target.read_bytes()
    updated_sample = copy.deepcopy(sample)
    updated_sample['joint_angles_rad'][0] += 0.01
    updated_sample['observed_wall_time_s'] += 10.0
    monkeypatch.setattr(recorder, 'receive_state', lambda binding: copy.deepcopy(updated_sample))
    recorder.main()

    result = json.loads(target.read_text())
    backup = Path(result['supersedes'])
    assert backup.exists()
    assert backup.name.startswith('wire_start_pose_backup_')
    assert backup.read_bytes() == original_bytes
    assert result['joint_positions_rad'] == updated_sample['joint_angles_rad']
    assert result['integration_validation']['status'] == 'pending_for_recorded_start_pose'


@pytest.mark.parametrize('fault', ['position', 'orientation', 'joint'])
def test_moving_arm_rejected_without_writing_or_backup(tmp_path, monkeypatch, fault):
    _, _, sample = _setup_workspace(tmp_path)
    target = tmp_path / 'configs/wire_start_pose.json'
    changed = copy.deepcopy(sample)
    if fault == 'position':
        changed['flange_pose_m_rad'][0] += 0.001  # 1mm > 0.5mm
    elif fault == 'orientation':
        changed['flange_pose_m_rad'][3] += np.deg2rad(0.2)  # 0.2deg > 0.1deg
    else:
        changed['joint_angles_rad'][2] += np.deg2rad(0.2)  # 0.2deg > 0.1deg
    iterator = iter([sample, changed])

    monkeypatch.setattr(recorder, 'ROOT', tmp_path)
    monkeypatch.setattr(recorder, 'load_binding', lambda path: None)
    monkeypatch.setattr(recorder, 'receive_state', lambda binding: next(iterator))
    monkeypatch.setattr(sys, 'argv', ['record_start_pose', '--target', str(target)])
    with pytest.raises(ValueError, match='停稳'):
        recorder.main()
    assert not target.exists()
    assert not list(target.parent.glob('*backup*'))


def test_out_of_limit_joint_rejected_by_recorder_and_runtime_validator(tmp_path, monkeypatch):
    model, _, sample = _setup_workspace(tmp_path)
    bad_sample = copy.deepcopy(sample)
    bad_sample['joint_angles_rad'][3] = np.deg2rad(120.0)
    target = tmp_path / 'configs/wire_start_pose.json'

    monkeypatch.setattr(recorder, 'ROOT', tmp_path)
    monkeypatch.setattr(recorder, 'load_binding', lambda path: None)
    monkeypatch.setattr(recorder, 'receive_state', lambda binding: copy.deepcopy(bad_sample))
    monkeypatch.setattr(sys, 'argv', ['record_start_pose', '--target', str(target)])
    with pytest.raises(ValueError, match='超出运行模型限位'):
        recorder.main()
    assert not target.exists()

    # 运行时校验同样拒绝越界和 FK 失配
    monkeypatch.setattr(recorder, 'receive_state', lambda binding: copy.deepcopy(sample))
    recorder.main()
    stage = load_start_pose(target, root=tmp_path, frame_id='base_link', joints=JOINT_NAMES)
    bad_stage = copy.deepcopy(stage)
    bad_stage['joint_positions_rad'][3] = np.deg2rad(120.0)
    with pytest.raises(ValueError, match='超出运行模型限位'):
        validate_runtime_start_pose(bad_stage, model.read_text(), stage['T_base_flange'])

    shifted = np.array(stage['T_base_flange'])
    shifted[0, 3] += 0.005
    with pytest.raises(ValueError, match='正解与保存法兰不一致'):
        validate_runtime_start_pose(stage, model.read_text(), shifted)


def test_concurrent_modification_during_sampling_is_refused(tmp_path, monkeypatch):
    _, _, sample = _setup_workspace(tmp_path)
    target = tmp_path / 'configs/wire_start_pose.json'

    monkeypatch.setattr(recorder, 'ROOT', tmp_path)
    monkeypatch.setattr(recorder, 'load_binding', lambda path: None)

    def create_during_sampling(binding):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('created concurrently')
        return copy.deepcopy(sample)

    monkeypatch.setattr(recorder, 'receive_state', create_during_sampling)
    monkeypatch.setattr(sys, 'argv', ['record_start_pose', '--target', str(target)])
    with pytest.raises(ValueError, match='已创建|已改变'):
        recorder.main()
    assert target.read_text() == 'created concurrently'


@pytest.mark.parametrize('fault', ['schema', 'robot', 'frame', 'joint_order', 'nan', 'tool_hash', 'tool_transform', 'tcp'])
def test_load_start_pose_rejects_corrupted_fields(tmp_path, monkeypatch, fault):
    _, _, sample = _setup_workspace(tmp_path)
    target = tmp_path / 'configs/wire_start_pose.json'
    monkeypatch.setattr(recorder, 'ROOT', tmp_path)
    monkeypatch.setattr(recorder, 'load_binding', lambda path: None)
    monkeypatch.setattr(recorder, 'receive_state', lambda binding: copy.deepcopy(sample))
    monkeypatch.setattr(sys, 'argv', ['record_start_pose', '--target', str(target)])
    recorder.main()

    data = json.loads(target.read_text())
    if fault == 'schema':
        data['schema_version'] = 2
    elif fault == 'robot':
        data['robot_model'] = 'piper'
    elif fault == 'frame':
        data['reference_frame'] = 'world'
    elif fault == 'joint_order':
        data['joint_names'].reverse()
    elif fault == 'nan':
        data['joint_positions_rad'][1] = float('nan')
    elif fault == 'tool_hash':
        data['tool']['sha256'] = '0' * 64
    elif fault == 'tool_transform':
        data['tool']['T_flange_grasp'][2][3] += 0.01
    else:
        data['grasp_tcp_goal']['T_base_frame'][0][3] += 0.01
    bad_file = tmp_path / 'bad_start_pose.json'
    bad_file.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_start_pose(bad_file, root=tmp_path, frame_id='base_link', joints=JOINT_NAMES)


def test_shell_entrypoints_syntax_and_env_isolation():
    for rel in ('scripts/record_start_pose.sh', 'scripts/move_to_start_pose.sh', 'scripts/run_auto_wire_grasp.sh'):
        script = ROOT / rel
        res = subprocess.run(['bash', '-n', str(script)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr

    move_sh = (ROOT / 'scripts/move_to_start_pose.sh').read_text()
    assert 'unset PYTHONPATH PYTHONHOME' in move_sh
    assert 'CONDA_PREFIX' in move_sh
    assert 'LD_LIBRARY_PATH' in move_sh
    assert 'source /opt/ros/humble/setup.bash' in move_sh
    assert 'install_humble/setup.bash' in move_sh
    assert 'ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-93}"' in move_sh
    assert 'ROS_LOCALHOST_ONLY=1' in move_sh
    assert 'RMW_IMPLEMENTATION=rmw_fastrtps_cpp' in move_sh
    assert 'exec /usr/bin/python3' in move_sh

    for bad_flag in ('--release-after-assembly', '--return-to-start'):
        res = subprocess.run(
            ['bash', str(ROOT / 'scripts/run_auto_wire_grasp.sh'), '--no-assembly', bad_flag],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 2
        assert '不可与 --no-assembly 同时使用' in res.stderr
