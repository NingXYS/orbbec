"""装配后松爪、+Y直线退刀与回开始位置离线测试；不连真机。"""

import ast
from copy import deepcopy
from datetime import datetime
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm.assembly_target import (
    JOINT_NAMES,
    load_assembly_target,
    validate_y_approach,
)
from arm.feedback_safety import MotionAudit
from arm.handeye_bridge import sha256
from arm.start_pose import load_start_pose

_HAS_RCLPY = importlib.util.find_spec('rclpy') is not None


def _extract_functions(script_path, names):
    tree = ast.parse(Path(script_path).read_text(encoding='utf-8'))
    funcs = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            funcs.append(node)
    return ast.Module(body=funcs, type_ignores=[])


def _make_start_pose_file(tmp_path):
    """基于已有装配配置生成一个严格合法的开始位置 JSON 文件。"""
    ref = json.loads((ROOT / 'configs/wire_assembly_fixed_20261106.json').read_text())
    ref['target_id'] = 'wire_start_pose_test_001'
    ref.pop('final_approach', None)
    path = tmp_path / 'wire_start_pose.json'
    path.write_text(json.dumps(ref))
    return path


def _make_assembly_without_approach(tmp_path):
    ref = json.loads((ROOT / 'configs/wire_assembly_fixed_20261106.json').read_text())
    ref.pop('final_approach', None)
    path = tmp_path / 'assembly_no_approach.json'
    path.write_text(json.dumps(ref))
    return path


def _load_offline_sequence():
    mod = _extract_functions(ROOT / 'scripts/run_moveit_wire_grasp.py', {'run_motion_sequence'})
    scope = {}
    exec(compile(mod, '<offline run_motion_sequence>', 'exec'), scope)
    return scope['run_motion_sequence']


def _load_offline_main(args, spec, fake_node_cls, saved, *, initialized=None):
    mod = _extract_functions(ROOT / 'scripts/run_moveit_wire_grasp.py', {'run_motion_sequence', 'main'})
    init_list = [] if initialized is None else initialized
    scope = {
        'parser': lambda: SimpleNamespace(parse_args=lambda: args),
        'sha256': sha256,
        'load_recognition': lambda path: (Path(path), {'grasp_plans': []}),
        'build_motion_spec': lambda *a, **k: deepcopy(spec),
        'load_assembly_target': load_assembly_target,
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
        'write_json_exclusive': lambda path, report: saved.append(deepcopy(report)) or path,
    }
    exec(compile(mod, '<offline main>', 'exec'), scope)
    return scope['main'], init_list


class FakeSequenceNode:
    def __init__(self, fail=None):
        self.events = []
        self.calls = []
        self.fail = fail
        self._motion_audit = MotionAudit()

    def command_gripper(self, width, effort, expect_open=False):
        self.events.append('open' if expect_open else 'close')
        self.calls.append(('gripper', width, expect_open))
        if self.fail == 'gripper_release' and expect_open and self.events.count('open') > 1:
            raise RuntimeError('release failed')
        return {'commanded_width_m': width, 'expect_open': expect_open}

    def plan_or_execute(self, name, stage, plan_only, start=None, is_diff=True):
        self.events.append(name)
        self.calls.append((name, plan_only, start, is_diff, stage.get('planning_gripper_width_m')))
        if self.fail == name:
            raise RuntimeError(f'{name} failed')
        if plan_only and name != 'pregrasp':
            assert start is not None and is_diff is False
        return {'name': name, 'ok': True, 'final_joint_positions': [float(len(self.events))] * 6}

    def wait_actual_pose(self, name, pose):
        if self.fail == f'{name}_arrival':
            raise RuntimeError(f'{name} arrival failed')
        return {'name': name}

    def _require_safe_diagnostics(self):
        pass

    def validate_assembly_goal(self, stage):
        return {'ok': True}

    def validate_start_pose_goal(self, stage):
        self.calls.append(('validate_start_pose_goal', stage['name']))
        if self.fail == 'return_start_runtime':
            raise ValueError('start pose urdf mismatch')
        return {'position_error_m': 0.0, 'orientation_error_rad': 0.0}

    def require_held_gripper(self):
        if self.fail == 'holding':
            raise ValueError('gripper not closed')
        return {'width_m': 0.0}

    def wait_actual_joints(self, stage):
        return {}

    def wait_assembly_arrival(self, stage):
        if self.fail == f"{stage['name']}_arrival":
            raise RuntimeError(f"{stage['name']} arrival failed")
        return {'stable_duration_s': 0.5}

    def wait_start_pose_arrival(self, stage):
        self.calls.append(('wait_start_pose_arrival', stage['name']))
        if self.fail == 'return_start_arrival':
            raise RuntimeError('start pose arrival failed')
        return {'stable_duration_s': 0.5}


def _make_sequence_fixture(*, execute=True, release=True, return_start=True, fail=None):
    node = FakeSequenceNode(fail=fail)
    gripper_width = 0.1 if release else 0.0
    stages = [
        {'name': 'pregrasp', 'pose': {}},
        {'name': 'grasp', 'pose': {}},
        {'name': 'lift', 'pose': {}},
        {'name': 'assembly_entry', 'kind': 'joint', 'pose': {}, 'planning_gripper_width_m': 0.0},
        {
            'name': 'assembly',
            'kind': 'cartesian_y',
            'pose': {},
            'final_approach': {'frame_id': 'base_link', 'axis': 'y', 'direction': -1, 'distance_m': 0.03, 'max_speed_m_s': 0.01},
            'planning_gripper_width_m': 0.0,
        },
    ]
    if return_start:
        stages.extend([
            {
                'name': 'assembly_retract',
                'kind': 'cartesian_y',
                'pose': {},
                'planning_gripper_width_m': gripper_width,
            },
            {
                'name': 'return_start',
                'kind': 'joint',
                'pose': {},
                'planning_gripper_width_m': gripper_width,
            },
        ])
    spec = {
        'stages': stages,
        'gripper': {'open_width_m': 0.1, 'close_width_m': 0.0, 'force_n': 1.0},
    }
    report = {'gripper_results': [], 'motion_results': [], 'feedback_checks': {}}
    args = SimpleNamespace(
        execute=execute,
        release_after_assembly=release,
        return_to_start=return_start,
    )
    return node, args, spec, report


def test_y_retract_plus_y_validation_passes_and_rejects_faults():
    matrices = [np.eye(4) for _ in range(4)]
    for mat, y in zip(matrices, [0.0, 0.01, 0.02, 0.03]):
        mat[1, 3] = y
    res = validate_y_approach(matrices, +1, 0.03)
    assert res['direction'] == 1
    assert res['travel_m'] == pytest.approx(0.03)
    assert res['max_lateral_error_m'] == pytest.approx(0.0)

    # 反向(-Y)应被拒绝
    reversed_mats = list(reversed(matrices))
    with pytest.raises(ValueError, match='单调Y轴直线'):
        validate_y_approach(reversed_mats, +1, 0.03)

    # 横向偏移 > 0.2mm 应被拒绝
    lateral_bad = deepcopy(matrices)
    lateral_bad[1][0, 3] += 0.0005
    with pytest.raises(ValueError, match='单调Y轴直线'):
        validate_y_approach(lateral_bad, +1, 0.03)

    # 姿态偏移 > 0.1deg 应被拒绝
    rot_bad = deepcopy(matrices)
    a = math.radians(0.2)
    rot_bad[1][:3, :3] = [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
    with pytest.raises(ValueError, match='单调Y轴直线'):
        validate_y_approach(rot_bad, +1, 0.03)


def test_execute_release_retract_and_return_to_start_full_sequence():
    run_seq = _load_offline_sequence()
    node, args, spec, report = _make_sequence_fixture(execute=True, release=True, return_start=True)
    run_seq(node, args, spec, report, lambda: None)

    assert node.events == [
        'open', 'pregrasp', 'grasp', 'close', 'lift',
        'assembly_entry', 'assembly', 'open', 'assembly_retract', 'return_start',
    ]
    assert report['status'] == 'executed'
    assert 'assembly_gripper_release' in report['feedback_checks']
    assert 'assembly_retract_arrival' in report['feedback_checks']
    assert 'return_start_runtime' in report['feedback_checks']
    assert 'return_start_arrival' in report['feedback_checks']
    assert node._motion_audit.attempts == [
        'gripper_open', 'pregrasp', 'grasp', 'gripper_close', 'lift',
        'assembly_entry', 'assembly', 'gripper_release', 'assembly_retract', 'return_start',
    ]


def test_plan_only_chains_assembly_retract_and_return_without_gripper_commands():
    run_seq = _load_offline_sequence()
    node, args, spec, report = _make_sequence_fixture(execute=False, release=True, return_start=True)
    run_seq(node, args, spec, report, lambda: None)

    assert node.events == [
        'pregrasp', 'grasp', 'lift', 'assembly_entry', 'assembly', 'assembly_retract', 'return_start',
    ]
    assert report['status'] == 'planned_only'
    assert report['gripper_results'] == []
    assert report['feedback_checks']['assembly_gripper_release_planned']['planned_width_m'] == pytest.approx(0.1)
    # 确认 plan_only 下 assembly -> assembly_retract -> return_start 关节末态连续串联
    retract_call = next(c for c in node.calls if c[0] == 'assembly_retract')
    return_call = next(c for c in node.calls if c[0] == 'return_start')
    assert retract_call[2] == [5.0] * 6 and retract_call[3] is False and retract_call[4] == pytest.approx(0.1)
    assert return_call[2] == [6.0] * 6 and return_call[3] is False and return_call[4] == pytest.approx(0.1)


def test_return_to_start_without_release_keeps_gripper_closed():
    run_seq = _load_offline_sequence()
    node, args, spec, report = _make_sequence_fixture(execute=True, release=False, return_start=True)
    run_seq(node, args, spec, report, lambda: None)

    assert node.events == [
        'open', 'pregrasp', 'grasp', 'close', 'lift',
        'assembly_entry', 'assembly', 'assembly_retract', 'return_start',
    ]
    assert node.events.count('open') == 1
    assert 'assembly_retract_gripper_before' in report['feedback_checks']
    assert 'assembly_gripper_release' not in report['feedback_checks']


def test_release_only_without_return_to_start():
    run_seq = _load_offline_sequence()
    node, args, spec, report = _make_sequence_fixture(execute=True, release=True, return_start=False)
    run_seq(node, args, spec, report, lambda: None)

    assert node.events == ['open', 'pregrasp', 'grasp', 'close', 'lift', 'assembly_entry', 'assembly', 'open']
    assert report['status'] == 'executed'


@pytest.mark.parametrize('fail', ['assembly_arrival', 'assembly_retract', 'assembly_retract_arrival'])
def test_failure_stops_before_subsequent_release_or_return(fail):
    run_seq = _load_offline_sequence()
    node, args, spec, report = _make_sequence_fixture(execute=True, release=True, return_start=True, fail=fail)
    with pytest.raises(RuntimeError):
        run_seq(node, args, spec, report, lambda: None)
    assert 'return_start' not in node.events
    if fail == 'assembly_arrival':
        assert node.events.count('open') == 1
        assert 'assembly_retract' not in node.events


def test_retract_refuses_non_cartesian_joint_fallback():
    run_seq = _load_offline_sequence()
    node, args, spec, report = _make_sequence_fixture(execute=False, release=True, return_start=True)
    for stage in spec['stages']:
        if stage['name'] == 'assembly_retract':
            stage['kind'] = 'joint'
    with pytest.raises(ValueError, match='笛卡尔Y轴直线退刀'):
        run_seq(node, args, spec, report, lambda: None)
    assert 'assembly_retract' not in node.events
    assert 'return_start' not in node.events


@pytest.mark.parametrize('case', ['release_no_assembly', 'return_no_assembly', 'return_no_approach', 'return_missing_start'])
def test_cli_parameter_validation_rejects_invalid_combinations_before_ros_init(tmp_path, case):
    rec = tmp_path / 'recognition.json'
    rec.write_text('{}')
    start_file = _make_start_pose_file(tmp_path)
    no_approach = _make_assembly_without_approach(tmp_path)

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
        assembly_target=ROOT / 'configs/wire_assembly_fixed_20261106.json',
        release_after_assembly=False,
        return_to_start=False,
        start_pose=start_file,
    )
    if case == 'release_no_assembly':
        args.assembly_target = None
        args.release_after_assembly = True
    elif case == 'return_no_assembly':
        args.assembly_target = None
        args.return_to_start = True
    elif case == 'return_no_approach':
        args.assembly_target = no_approach
        args.return_to_start = True
    else:
        args.return_to_start = True
        args.start_pose = tmp_path / 'missing_start_pose.json'

    spec = {
        'execution_allowed': True,
        'execution_blockers': [],
        'candidate_id': 'C1',
        'warnings': [],
        'gripper': {'open_width_m': 0.1, 'close_width_m': 0.0, 'force_n': 1.0},
        'stages': [{'name': 'pregrasp'}, {'name': 'grasp'}, {'name': 'lift'}],
    }
    saved = []
    main_fn, initialized = _load_offline_main(args, spec, FakeSequenceNode, saved)
    assert main_fn() == 2
    assert not initialized
    assert not saved


@pytest.mark.parametrize('release', [False, True])
def test_main_warning_and_virtual_gripper_width_for_return_to_start(tmp_path, release):
    rec = tmp_path / 'recognition.json'
    rec.write_text('{}')
    start_file = _make_start_pose_file(tmp_path)
    report_path = tmp_path / 'report.json'

    args = SimpleNamespace(
        report=report_path,
        recognition=rec,
        candidate_id='C1',
        base_frame='base_link',
        tip_link='tcp_link',
        expected_parent_frame='link6',
        binding=tmp_path / 'binding.json',
        allow_nominal_urdf_tool=False,
        execute=False,
        joints=list(JOINT_NAMES),
        assembly_target=ROOT / 'configs/wire_assembly_fixed_20261106.json',
        release_after_assembly=release,
        return_to_start=True,
        start_pose=start_file,
    )
    spec = {
        'execution_allowed': True,
        'execution_blockers': [],
        'candidate_id': 'C1',
        'warnings': [],
        'gripper': {'open_width_m': 0.1, 'close_width_m': 0.0, 'force_n': 1.0},
        'stages': [{'name': 'pregrasp', 'pose': {}}, {'name': 'grasp', 'pose': {}}, {'name': 'lift', 'pose': {}}],
    }
    captured = {}

    class MainFakeNode(FakeSequenceNode):
        def __init__(self, a, s):
            super().__init__()
            self._joint_positions = dict.fromkeys(JOINT_NAMES, 0.0)
            captured['spec'] = s

        def wait_ready(self, execute):
            pass

        def _require_parent_tip_identity(self):
            return {}

        def prepare_assembly_approach(self, assembly):
            return {'name': 'assembly_entry', 'kind': 'joint', 'pose': {}, 'planning_gripper_width_m': 0.0}

        def prepare_assembly_retract(self, assembly, width):
            captured['retract_width'] = width
            return {
                'name': 'assembly_retract',
                'kind': 'cartesian_y',
                'pose': {},
                'planning_gripper_width_m': width,
                'retract_spec': {'frame_id': 'base_link', 'axis': 'y', 'direction': 1, 'distance_m': 0.03, 'max_speed_m_s': 0.01},
            }

        def destroy_node(self):
            pass

    saved = []
    main_fn, _ = _load_offline_main(args, spec, MainFakeNode, saved)
    assert main_fn() == 0
    assert len(saved) == 1
    rep = saved[0]
    assert rep['status'] == 'planned_only'
    assert rep['physical_motion_performed'] is False
    stage_names = [s['name'] for s in rep['motion_spec']['stages']]
    assert stage_names == [
        'pregrasp', 'grasp', 'lift', 'assembly_entry', 'assembly', 'assembly_retract', 'return_start',
    ]
    expected_width = 0.1 if release else 0.0
    assert captured['retract_width'] == pytest.approx(expected_width)
    return_stage = next(s for s in rep['motion_spec']['stages'] if s['name'] == 'return_start')
    assert return_stage['planning_gripper_width_m'] == pytest.approx(expected_width)
    if release:
        assert 'returning_to_start_with_gripper_closed' not in rep['warnings']
        assert 'returning_to_start_with_gripper_closed' not in rep['motion_spec']['warnings']
    else:
        assert 'returning_to_start_with_gripper_closed' in rep['warnings']
        assert 'returning_to_start_with_gripper_closed' in rep['motion_spec']['warnings']


def test_recheck_source_blocks_tampered_start_pose_mid_session(tmp_path):
    rec = tmp_path / 'recognition.json'
    rec.write_text('{}')
    start_file = _make_start_pose_file(tmp_path)
    report_path = tmp_path / 'report.json'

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
        assembly_target=ROOT / 'configs/wire_assembly_fixed_20261106.json',
        release_after_assembly=True,
        return_to_start=True,
        start_pose=start_file,
    )
    spec = {
        'execution_allowed': True,
        'execution_blockers': [],
        'candidate_id': 'C1',
        'warnings': [],
        'gripper': {'open_width_m': 0.1, 'close_width_m': 0.0, 'force_n': 1.0},
        'stages': [{'name': 'pregrasp', 'pose': {}}, {'name': 'grasp', 'pose': {}}, {'name': 'lift', 'pose': {}}],
    }

    class TamperFakeNode(FakeSequenceNode):
        def __init__(self, a, s):
            super().__init__()
            self._joint_positions = dict.fromkeys(JOINT_NAMES, 0.0)

        def wait_ready(self, execute):
            pass

        def _require_parent_tip_identity(self):
            return {}

        def prepare_assembly_approach(self, assembly):
            return {'name': 'assembly_entry', 'kind': 'joint', 'pose': {}}

        def prepare_assembly_retract(self, assembly, width):
            return {
                'name': 'assembly_retract',
                'kind': 'cartesian_y',
                'pose': {},
                'planning_gripper_width_m': width,
                'retract_spec': {'frame_id': 'base_link', 'axis': 'y', 'direction': 1, 'distance_m': 0.03, 'max_speed_m_s': 0.01},
            }

        def plan_or_execute(self, name, stage, plan_only, start=None, is_diff=True):
            res = super().plan_or_execute(name, stage, plan_only, start, is_diff)
            if name == 'assembly_retract':
                data = json.loads(start_file.read_text())
                data['target_id'] = 'tampered_start_pose'
                start_file.write_text(json.dumps(data))
            return res

        def destroy_node(self):
            pass

    saved = []
    main_fn, _ = _load_offline_main(args, spec, TamperFakeNode, saved)
    assert main_fn() == 2
    assert saved[0]['status'] == 'failed'
    assert '开始位置文件在会话期间改变' in saved[0]['error']
    assert 'return_start' not in saved[0]['motion_commands_attempted']


@pytest.mark.parametrize('execute', [False, True])
def test_move_to_start_pose_script_offline(tmp_path, execute):
    start_file = _make_start_pose_file(tmp_path)
    report_path = tmp_path / 'move_start_report.json'

    mod = _extract_functions(
        ROOT / 'scripts/move_to_start_pose.py',
        {'build_start_pose_spec', 'run_start_pose_sequence', 'main'},
    )
    args = SimpleNamespace(
        start_pose=start_file,
        base_frame='base_link',
        tip_link='tcp_link',
        expected_parent_frame='link6',
        joints=list(JOINT_NAMES),
        execute=execute,
        report=report_path,
    )
    calls = []

    class FakeStartNode:
        def __init__(self, a, s):
            self._motion_audit = MotionAudit()
            self._joint_positions = dict.fromkeys(JOINT_NAMES, 0.0)

        def wait_ready(self, ex):
            calls.append(('wait_ready', ex))

        def _require_parent_tip_identity(self):
            return {'ok': True}

        def _require_safe_diagnostics(self):
            calls.append(('diagnostics',))

        def require_control_gate_ready(self):
            calls.append(('control_gate',))
            return {'ready': True}

        def validate_start_pose_goal(self, stage):
            calls.append(('validate_runtime', stage['name']))
            return {'position_error_m': 0.0, 'orientation_error_rad': 0.0}

        def plan_or_execute(self, name, stage, plan_only):
            calls.append(('plan_or_execute', name, plan_only))
            return {'name': name, 'ok': True, 'plan_only': plan_only}

        def wait_start_pose_arrival(self, stage):
            calls.append(('arrival', stage['name']))
            return {'stable_duration_s': 0.5}

        def destroy_node(self):
            pass

    saved = []
    scope = {
        'parser': lambda: SimpleNamespace(parse_args=lambda: args),
        'load_start_pose': load_start_pose,
        'SignalHandlerOptions': SimpleNamespace(SIGTERM=2),
        'rclpy': SimpleNamespace(init=lambda **kw: None, try_shutdown=lambda: None),
        'WireMoveGroup': FakeStartNode,
        'ROOT': ROOT,
        'math': math,
        'sys': sys,
        'datetime': datetime,
        'write_json_exclusive': lambda path, report: saved.append(deepcopy(report)) or path,
    }
    exec(compile(mod, '<offline move_to_start>', 'exec'), scope)
    assert scope['main']() == 0
    assert len(saved) == 1
    rep = saved[0]
    if execute:
        assert rep['status'] == 'executed'
        assert ('diagnostics',) in calls
        assert ('control_gate',) in calls
        assert ('plan_or_execute', 'return_start', False) in calls
        assert ('arrival', 'return_start') in calls
    else:
        assert rep['status'] == 'planned_only'
        assert rep['physical_motion_performed'] is False
        assert ('diagnostics',) not in calls
        assert ('control_gate',) not in calls
        assert ('plan_or_execute', 'return_start', True) in calls
        assert ('arrival', 'return_start') not in calls


def test_move_to_start_pose_refuses_existing_report_before_ros_init(tmp_path):
    start_file = _make_start_pose_file(tmp_path)
    report_path = tmp_path / 'existing.json'
    report_path.write_text('{}')

    mod = _extract_functions(
        ROOT / 'scripts/move_to_start_pose.py',
        {'build_start_pose_spec', 'run_start_pose_sequence', 'main'},
    )
    args = SimpleNamespace(
        start_pose=start_file,
        base_frame='base_link',
        tip_link='tcp_link',
        expected_parent_frame='link6',
        joints=list(JOINT_NAMES),
        execute=False,
        report=report_path,
    )
    initialized = []
    scope = {
        'parser': lambda: SimpleNamespace(parse_args=lambda: args),
        'load_start_pose': load_start_pose,
        'SignalHandlerOptions': SimpleNamespace(SIGTERM=2),
        'rclpy': SimpleNamespace(init=lambda **kw: initialized.append(True)),
        'ROOT': ROOT,
        'math': math,
        'sys': sys,
    }
    exec(compile(mod, '<offline move_to_start_overwrite>', 'exec'), scope)
    assert scope['main']() == 2
    assert not initialized


@pytest.mark.skipif(not _HAS_RCLPY, reason='requires system Python ROS 2 Humble rclpy')
def test_prepare_assembly_retract_and_cartesian_checks_with_ros_msgs():
    spec_mod = importlib.util.spec_from_file_location('wire_runner_retract_test', ROOT / 'scripts/run_moveit_wire_grasp.py')
    runner = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(runner)

    from moveit_msgs.msg import MoveItErrorCodes, RobotTrajectory
    from trajectory_msgs.msg import JointTrajectoryPoint

    assembly = load_assembly_target(
        ROOT / 'configs/wire_assembly_fixed_20261106.json',
        root=ROOT,
        frame_id='base_link',
        joints=JOINT_NAMES,
    )
    urdf_text = (
        ROOT.parent
        / 'agilex_official_ws/src/agx_arm_ros/src/agx_arm_description/agx_arm_urdf/piper_x/urdf/piper_x_description.urdf'
    ).read_text()

    base_mat = np.array(assembly['T_base_flange'])
    q0 = list(assembly['joint_positions_rad'])
    traj = RobotTrajectory()
    traj.joint_trajectory.joint_names = list(JOINT_NAMES)
    fk_map = {}
    for i in range(4):
        q = [v + i * 0.005 for v in q0]
        p = JointTrajectoryPoint()
        p.positions = q
        p.velocities = [0.005] * 6
        p.accelerations = [0.0] * 6
        p.time_from_start.sec = i
        traj.joint_trajectory.points.append(p)
        mat = base_mat.copy()
        mat[1, 3] += i * 0.01  # +Y 30mm total
        fk_map[tuple(round(x, 6) for x in q)] = mat

    validity_calls = []

    def fake_call_service(kind, service, request):
        if service == 'move_group/get_parameters':
            return SimpleNamespace(values=[SimpleNamespace(string_value=urdf_text)])
        if service == 'compute_cartesian_path':
            # 验证目标路点是沿 +Y 移动 30mm
            wp = request.waypoints[0]
            assert wp.position.y == pytest.approx(base_mat[1, 3] + 0.03, abs=1e-6)
            assert request.start_state.joint_state.name[-1] == 'gripper'
            assert request.start_state.joint_state.position[-1] == pytest.approx(0.1)
            return SimpleNamespace(
                error_code=SimpleNamespace(val=MoveItErrorCodes.SUCCESS),
                fraction=1.0,
                solution=traj,
            )
        if service == 'check_state_validity':
            validity_calls.append(request.robot_state.joint_state.position[-1])
            return SimpleNamespace(valid=True)
        raise AssertionError(f'unexpected service {service}')

    args = runner.parser().parse_args(['--recognition', 'unused.json', '--release-after-assembly', '--return-to-start'])
    node = SimpleNamespace(
        args=args,
        spec={'frame_id': 'base_link', 'tip_link': 'tcp_link', 'gripper': {'open_width_m': 0.1, 'close_width_m': 0.0}},
        _cartesian_trajectories={},
        _assembly_cartesian=None,
        _call_service=fake_call_service,
        _assembly_fk=lambda names, pos: fk_map[tuple(round(x, 6) for x in pos)],
    )
    node.validate_assembly_goal = lambda stage: runner.WireMoveGroup.validate_assembly_goal(node, stage)
    node._check_trajectory_state_validity = lambda j, w, label='': runner.WireMoveGroup._check_trajectory_state_validity(
        node, j, w, label=label
    )

    retract_stage = runner.WireMoveGroup.prepare_assembly_retract(node, assembly, 0.1)
    assert retract_stage['name'] == 'assembly_retract'
    assert retract_stage['kind'] == 'cartesian_y'
    assert retract_stage['retract_spec']['direction'] == 1
    assert retract_stage['cartesian_check']['travel_m'] == pytest.approx(0.03)
    assert retract_stage['cartesian_check']['max_speed_m_s'] <= 0.01
    assert len(validity_calls) == 4
    assert all(w == pytest.approx(0.1) for w in validity_calls)

    # plan_only 下也复核逐点碰撞与末点返回
    res = runner.WireMoveGroup.plan_or_execute_cartesian(node, retract_stage, True, q0)
    assert res['name'] == 'assembly_retract'
    assert res['ok'] is True
    assert len(validity_calls) == 8

    # return_start 的 _goal 使用 6 轴 JointConstraint 与正确的虚拟夹爪宽度
    start_stage = {
        'name': 'return_start',
        'kind': 'joint',
        'pose': assembly['pose'],
        'joint_names': list(JOINT_NAMES),
        'joint_positions_rad': list(q0),
        'joint_goal_tolerance_rad': 0.001,
        'planning_gripper_width_m': 0.1,
    }
    goal = runner.WireMoveGroup._goal(node, start_stage, True, res['final_joint_positions'], False)
    assert len(goal.request.goal_constraints[0].joint_constraints) == 6
    assert goal.request.start_state.joint_state.name[-1] == 'gripper'
    assert goal.request.start_state.joint_state.position[-1] == pytest.approx(0.1)

    # 验证独立入口 move_to_start_pose.py 在系统 ROS 2 Humble 下可干净导入与解析参数
    mts_spec = importlib.util.spec_from_file_location('move_to_start_test', ROOT / 'scripts/move_to_start_pose.py')
    mts = importlib.util.module_from_spec(mts_spec)
    mts_spec.loader.exec_module(mts)
    mts_args = mts.parser().parse_args([])
    assert mts_args.execute is False
    assert mts_args.start_pose == ROOT / 'configs/wire_start_pose.json'


def _urdf_fk_tip(urdf_path: Path, q_rad, T_flange_tip):
    """轻量纯 NumPy Piper X URDF 正解，用于离线碰撞包络回归检验。"""
    import xml.etree.ElementTree as ET
    from arm.charuco_homing import so3_exp

    def _rpy_matrix(rpy):
        rx, ry, rz = rpy
        return so3_exp([0.0, 0.0, rz]) @ so3_exp([0.0, ry, 0.0]) @ so3_exp([rx, 0.0, 0.0])

    root = ET.fromstring(urdf_path.read_text(encoding='utf-8'))
    joints = {j.attrib['name']: j for j in root.findall('joint')}
    T = np.eye(4, dtype=np.float64)
    for jname, angle in zip(JOINT_NAMES, q_rad):
        j = joints[jname]
        orig = j.find('origin')
        xyz = [float(v) for v in orig.attrib['xyz'].split()]
        rpy = [float(v) for v in orig.attrib['rpy'].split()]
        axis = np.array([float(v) for v in j.find('axis').attrib['xyz'].split()], dtype=np.float64)
        Tj = np.eye(4, dtype=np.float64)
        Tj[:3, :3] = _rpy_matrix(rpy)
        Tj[:3, 3] = xyz
        Tr = np.eye(4, dtype=np.float64)
        Tr[:3, :3] = so3_exp(axis * float(angle))
        T = T @ Tj @ Tr
    return T, T @ T_flange_tip


def test_safe_joint_transit_clears_bracket_on_real_piper_x_urdf():
    """基于真实 Piper X URDF 复现 12/17 事故位姿，验证两段式柱面过渡彻底避开白板与侧方支架。"""
    from arm.start_pose import plan_safe_joint_transit_waypoint, validate_joint_trajectory_monotonic

    urdf_path = (
        ROOT.parent
        / 'agilex_official_ws/src/agx_arm_ros/src/agx_arm_description/agx_arm_urdf/piper_x/urdf/piper_x_description.urdf'
    )
    tool_doc = json.loads((ROOT / 'configs/wire_tool_piper_x_135mm_00R6.json').read_text(encoding='utf-8'))
    T_flange_tip = np.asarray(tool_doc['T_flange_grasp'], dtype=np.float64)
    start_doc = json.loads((ROOT / 'configs/wire_start_pose.json').read_text(encoding='utf-8'))
    fixture_doc = json.loads((ROOT / 'configs/assembly_fixtures/fixture_left.json').read_text(encoding='utf-8'))

    q_start = list(start_doc['joint_positions_rad'])
    q_photo0 = list(fixture_doc['homing_reference']['joint_positions_rad_photo0'])
    # 12/17 20:26:35 move_to_start_pose 起点实测六轴（来自 homing_step_01 末态）
    q_step01 = [0.79396773, 1.59713335, -1.80175575, 0.23897048, 0.87922706, 0.46738172]

    T_start, _ = _urdf_fk_tip(urdf_path, q_start, T_flange_tip)
    T_photo0, _ = _urdf_fk_tip(urdf_path, q_photo0, T_flange_tip)
    T_step01, _ = _urdf_fk_tip(urdf_path, q_step01, T_flange_tip)

    # 1) homing_step_01 -> return_start 必须生成 retract_then_yaw
    ret = plan_safe_joint_transit_waypoint(q_step01, q_start, T_curr=T_step01, T_goal=T_start)
    assert ret is not None and ret['mode'] == 'retract_then_yaw'
    q_mid_ret = ret['joint_positions_rad']
    assert q_mid_ret[0] == pytest.approx(q_step01[0])
    assert q_mid_ret[1:] == pytest.approx(q_start[1:])

    # 检验两段式全轨迹均不进入侧方支架碰撞区（X > 0.34 m 且 Y in [0.10, 0.22] m）
    for seg_a, seg_b in [(q_step01, q_mid_ret), (q_mid_ret, q_start)]:
        for alpha in np.linspace(0.0, 1.0, 21):
            q = (1.0 - alpha) * np.array(seg_a) + alpha * np.array(seg_b)
            _, T_tip = _urdf_fk_tip(urdf_path, q, T_flange_tip)
            x_tip, y_tip = float(T_tip[0, 3]), float(T_tip[1, 3])
            if 0.10 <= y_tip <= 0.22:
                assert x_tip < 0.32, f'退回轨迹在支架方位 Y={y_tip:.3f}m 处前探过深 X={x_tip:.3f}m'

    # 2) return_start -> photo0 必须生成 yaw_then_extend，且全轨迹避开支架碰撞区
    app = plan_safe_joint_transit_waypoint(q_start, q_photo0, T_curr=T_start, T_goal=T_photo0)
    assert app is not None and app['mode'] == 'yaw_then_extend'
    q_mid_app = app['joint_positions_rad']
    assert q_mid_app[0] == pytest.approx(q_photo0[0])
    assert q_mid_app[1:] == pytest.approx(q_start[1:])
    for seg_a, seg_b in [(q_start, q_mid_app), (q_mid_app, q_photo0)]:
        for alpha in np.linspace(0.0, 1.0, 21):
            q = (1.0 - alpha) * np.array(seg_a) + alpha * np.array(seg_b)
            _, T_tip = _urdf_fk_tip(urdf_path, q, T_flange_tip)
            x_tip, y_tip = float(T_tip[0, 3]), float(T_tip[1, 3])
            if 0.10 <= y_tip <= 0.22:
                assert x_tip < 0.32, f'接近拍照位轨迹在支架方位 Y={y_tip:.3f}m 处前探过深 X={x_tip:.3f}m'

    # 3) photo0 -> homing_step_01 小幅微调（ΔJ1 < 20°）不需要两段过渡
    assert plan_safe_joint_transit_waypoint(q_photo0, q_step01, T_curr=T_photo0, T_goal=T_step01) is None

    # 4) 单调防绕路守卫必须拦截 12/17 OMPL J4 反向甩臂（+13.7° -> -4.9° -> +47.7°）
    detour_pts = [
        q_step01,
        [0.0, 1.1, -1.2, math.radians(-4.9), 0.1, -0.4],
        q_start,
    ]
    with pytest.raises(ValueError, match='防绕路保护'):
        validate_joint_trajectory_monotonic(JOINT_NAMES, detour_pts, q_start, label='return_start')
    mono_pts = [(1.0 - a) * np.array(q_step01) + a * np.array(q_mid_ret) for a in np.linspace(0.0, 1.0, 5)]
    ok_res = validate_joint_trajectory_monotonic(JOINT_NAMES, mono_pts, q_mid_ret, label='return_start_retract')
    assert ok_res['max_detour_deg'] < 1e-6


@pytest.mark.parametrize('execute', [False, True])
def test_move_to_start_pose_triggers_two_stage_safe_retract_from_extended_pose(tmp_path, execute):
    """验证从外伸拍照/归零位调用 move_to_start_pose 时先执行 return_start_retract 再执行 return_start。"""
    start_path = ROOT / 'configs/wire_start_pose.json'
    report_path = tmp_path / 'safe_retract_report.json'
    mod = _extract_functions(
        ROOT / 'scripts/move_to_start_pose.py',
        {'build_start_pose_spec', 'run_start_pose_sequence', 'main'},
    )
    args = SimpleNamespace(
        start_pose=start_path,
        base_frame='base_link',
        tip_link='tcp_link',
        expected_parent_frame='link6',
        joints=list(JOINT_NAMES),
        execute=execute,
        report=report_path,
    )
    q_step01 = [0.79396773, 1.59713335, -1.80175575, 0.23897048, 0.87922706, 0.46738172]
    calls = []

    class ExtendedFakeStartNode:
        def __init__(self, a, s):
            self._motion_audit = MotionAudit()
            self._joint_positions = dict(zip(JOINT_NAMES, q_step01))

        def wait_ready(self, ex):
            pass

        def _require_parent_tip_identity(self):
            return {'ok': True}

        def _require_safe_diagnostics(self):
            calls.append(('diagnostics',))

        def require_control_gate_ready(self):
            return {'ready': True}

        def _assembly_fk(self, names, pos):
            T = np.eye(4, dtype=np.float64)
            # 伸展态放 X=0.36, Y=0.21；收拢过渡态放 X=0.14, Y=0.09
            if pos[1] > 1.0:
                T[:3, 3] = [0.36, 0.21, 0.49]
            else:
                T[:3, 3] = [0.14, 0.09, 0.29]
            return T

        def validate_start_pose_goal(self, stage):
            calls.append(('validate_runtime', stage['name']))
            return {'position_error_m': 0.0, 'orientation_error_rad': 0.0}

        def plan_or_execute(self, name, stage, plan_only, start_positions=None, start_is_diff=True):
            calls.append(('plan_or_execute', name, plan_only, start_positions is not None, start_is_diff))
            return {
                'name': name,
                'ok': True,
                'plan_only': plan_only,
                'final_joint_positions': list(stage['joint_positions_rad']),
            }

        def wait_start_pose_arrival(self, stage):
            calls.append(('arrival', stage['name']))
            return {'stable_duration_s': 0.5}

        def destroy_node(self):
            pass

    saved = []
    scope = {
        'parser': lambda: SimpleNamespace(parse_args=lambda: args),
        'load_start_pose': load_start_pose,
        'SignalHandlerOptions': SimpleNamespace(SIGTERM=2),
        'rclpy': SimpleNamespace(init=lambda **kw: None, try_shutdown=lambda: None),
        'WireMoveGroup': ExtendedFakeStartNode,
        'ROOT': ROOT,
        'math': math,
        'sys': sys,
        'datetime': datetime,
        'write_json_exclusive': lambda path, report: saved.append(deepcopy(report)) or path,
    }
    exec(compile(mod, '<offline move_to_start_safe>', 'exec'), scope)
    assert scope['main']() == 0
    rep = saved[0]
    assert rep['feedback_checks']['safe_transit']['mode'] == 'retract_then_yaw'
    motion_names = [m['name'] for m in rep['motion_results']]
    assert motion_names == ['return_start_retract', 'return_start']
    if execute:
        assert ('arrival', 'return_start_retract') in calls
        assert ('arrival', 'return_start') in calls
        assert rep['motion_commands_attempted'] == ['return_start_retract', 'return_start']
    else:
        # plan_only 模式中第二段必须显式串联第一段末点（start_is_diff=False）
        assert ('plan_or_execute', 'return_start', True, True, False) in calls

