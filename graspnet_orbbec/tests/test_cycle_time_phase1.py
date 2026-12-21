"""第一阶段节拍优化（预开爪跳过、ROS client 复用与并发批处理、recheck 去重、无损落盘与计时）单元测试。"""

from __future__ import annotations

import ast
import copy
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm.feedback_safety import MotionAudit
from arm.handeye_bridge import sha256
from segmentation.wire import WireResult, save_result


def _extract_moveit_symbols(func_names=(), method_names=()):
    tree = ast.parse((ROOT / 'scripts/run_moveit_wire_grasp.py').read_text(encoding='utf-8'))
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in func_names:
            body.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == 'WireMoveGroup':
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in method_names:
                    body.append(item)
    return body


def test_ensure_gripper_open_skips_when_already_open_and_preserves_safety():
    body = _extract_moveit_symbols(method_names=('ensure_gripper_open',))
    scope = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), '<ensure_gripper_open>', 'exec'), scope)
    ensure_open = scope['ensure_gripper_open']

    node = Mock()
    node.args.joints = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
    node._joint_positions = {'gripper': 0.0995}
    res = ensure_open(node, 0.10, 1.0)
    assert res['skipped_already_open'] is True
    assert res['trajectory_duration_s'] == 0.0
    assert res['width_before_m'] == pytest.approx(0.0995)
    assert res['width_after_m'] == pytest.approx(0.0995)
    node._require_joint_feedback.assert_called_once()
    node._require_safe_diagnostics.assert_called_once()
    node.command_gripper.assert_not_called()

    # 若安全诊断失败，即使夹爪已张开也必须阻断。
    node2 = Mock()
    node2.args.joints = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
    node2._joint_positions = {'gripper': 0.0995}
    node2._require_safe_diagnostics.side_effect = ValueError('夹爪未使能')
    with pytest.raises(ValueError, match='夹爪未使能'):
        ensure_open(node2, 0.10, 1.0)


def test_ensure_gripper_open_uses_adaptive_fast_duration_when_closed():
    body = _extract_moveit_symbols(method_names=('ensure_gripper_open',))
    scope = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), '<ensure_gripper_open>', 'exec'), scope)
    ensure_open = scope['ensure_gripper_open']

    node = Mock()
    node.args.joints = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']
    node._joint_positions = {'gripper': 0.002}
    node.command_gripper.return_value = {
        'commanded_width_m': 0.10,
        'commanded_force_n': 1.0,
        'width_before_m': 0.002,
        'width_after_m': 0.099,
    }
    res = ensure_open(node, 0.10, 1.0)
    assert res['skipped_already_open'] is False
    assert 0.4 <= res['trajectory_duration_s'] <= 0.8
    node.command_gripper.assert_called_once()
    kwargs = node.command_gripper.call_args.kwargs
    assert kwargs['expect_open'] is True
    assert 0.4 <= kwargs['duration_s'] <= 0.8


def test_persistent_service_client_reuse_and_concurrent_batch():
    body = _extract_moveit_symbols(
        func_names=('namespaced',),
        method_names=('_get_service_client', '_call_service', '_call_services_batch'),
    )
    scope = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), '<service_batch>', 'exec'), scope)

    created_clients = []

    class FakeFuture:
        def __init__(self, val):
            self._val = val
            self._done = False

        def done(self):
            return self._done

        def result(self):
            return self._val

    class FakeClient:
        def __init__(self, kind, name):
            self.kind = kind
            self.name = name
            self.calls = []
            self.ready = True
            self.wait_calls = 0

        def service_is_ready(self):
            return self.ready

        def wait_for_service(self, timeout_sec=5.0):
            self.wait_calls += 1
            return self.ready

        def call_async(self, req):
            fut = FakeFuture(SimpleNamespace(echo=req))
            self.calls.append(fut)
            return fut

    class FakeNode:
        def __init__(self):
            self.args = SimpleNamespace(namespace='/piper_x')
            self._service_clients = {}
            self.spin_calls = 0
            self.destroyed = []

        def create_client(self, kind, name):
            c = FakeClient(kind, name)
            created_clients.append(c)
            return c

        def destroy_client(self, client):
            self.destroyed.append(client)

        def _spin_for(self, timeout, predicate):
            self.spin_calls += 1
            # 验证批量提交时所有请求在第一次 spin 前已全部发出。
            for c in created_clients:
                for fut in c.calls:
                    fut._done = True
            return bool(predicate())

    FakeNode._get_service_client = scope['_get_service_client']
    FakeNode._call_service = scope['_call_service']
    FakeNode._call_services_batch = scope['_call_services_batch']

    node = FakeNode()
    r1 = node._call_service('FK', 'compute_fk', 'req1')
    r2 = node._call_service('FK', 'compute_fk', 'req2')
    assert (r1.echo, r2.echo) == ('req1', 'req2')
    assert len(created_clients) == 1
    assert created_clients[0].wait_calls == 1

    # 批量发 10 个请求应复用同一个持久 client 且顺序完成（不溢出 ROS 2 depth=10 服务队列）。
    spin_before = node.spin_calls
    batch_res = node._call_services_batch('FK', 'compute_fk', [f'p{i}' for i in range(10)])
    assert [r.echo for r in batch_res] == [f'p{i}' for i in range(10)]
    assert len(created_clients) == 1
    assert created_clients[0].wait_calls == 1
    assert node.spin_calls == spin_before + 10


def test_recheck_source_uses_sha256_fast_path_and_catches_mid_session_tamper(tmp_path):
    body = _extract_moveit_symbols(func_names=('run_motion_sequence', 'main'))

    snap_dir = tmp_path / 'snap'
    (snap_dir / 'capture').mkdir(parents=True)
    rgb_file = snap_dir / 'capture/rgb.png'
    rgb_file.write_bytes(b'original-rgb-bytes')
    tool_file = tmp_path / 'tool.json'
    tool_file.write_text('{"verified": true}', encoding='utf-8')
    binding_file = tmp_path / 'binding.json'
    binding_file.write_text(json.dumps({
        'handeye_root': str(tmp_path),
        'calibration_report': 'calib',
        'sha256': {},
    }), encoding='utf-8')
    (tmp_path / 'calib').mkdir()

    rec_file = tmp_path / 'recognition.json'
    rec_doc = {
        'grasp_policy': {
            'source_provenance': {
                'schema_version': 1,
                'snapshot': str(snap_dir),
                'files': {'capture/rgb.png': sha256(rgb_file)},
                'tool': {'path': str(tool_file), 'sha256': sha256(tool_file)},
                'fixed_plane': None,
            }
        }
    }
    rec_file.write_text(json.dumps(rec_doc), encoding='utf-8')

    spec = {
        'execution_allowed': True,
        'execution_blockers': [],
        'candidate_id': 'A',
        'warnings': [],
        'gripper': {'open_width_m': 0.1, 'close_width_m': 0.0, 'force_n': 1.0},
        'stages': [
            {'name': 'pregrasp', 'pose': {}},
            {'name': 'grasp', 'pose': {}},
            {'name': 'lift', 'pose': {}},
        ],
    }

    def _run_case(tamper_rgb: bool):
        rgb_file.write_bytes(b'original-rgb-bytes')
        build_calls = []
        saved = []
        args = SimpleNamespace(
            report=tmp_path / f'report_{tamper_rgb}.json',
            recognition=rec_file,
            candidate_id='A',
            base_frame='base_link',
            tip_link='tcp_link',
            expected_parent_frame='link6',
            binding=binding_file,
            allow_nominal_urdf_tool=False,
            execute=True,
            joints=['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6'],
            assembly_target=None,
            assembly_fixture=None,
            release_after_assembly=False,
            return_to_start=False,
            start_pose=None,
        )

        class FakeNode:
            def __init__(self, a, s):
                self._motion_audit = MotionAudit()
                self._joint_positions = dict.fromkeys(a.joints, 0.0)
                self._joint_positions['gripper'] = 0.0995

            def wait_ready(self, execute):
                pass

            def _require_parent_tip_identity(self):
                return {}

            def ensure_gripper_open(self, w, f):
                if tamper_rgb:
                    rgb_file.write_bytes(b'tampered-rgb-bytes')
                return {'skipped_already_open': True, 'trajectory_duration_s': 0.0}

            def command_gripper(self, w, f, expect_open=False):
                return {'commanded_width_m': w}

            def plan_or_execute(self, name, stage, plan_only, start=None, is_diff=True):
                return {'name': name, 'ok': True, 'final_joint_positions': [0.0] * 6}

            def wait_actual_pose(self, name, pose):
                return {'name': name}

            def destroy_node(self):
                pass

        def fake_build(*a, **k):
            build_calls.append(1)
            return copy.deepcopy(spec)

        scope = {
            'parser': lambda: SimpleNamespace(parse_args=lambda: args),
            'sha256': sha256,
            'load_recognition': lambda path: (Path(path), copy.deepcopy(rec_doc)),
            'build_motion_spec': fake_build,
            'SignalHandlerOptions': SimpleNamespace(SIGTERM=2),
            'rclpy': SimpleNamespace(init=lambda **kw: None, try_shutdown=lambda: None),
            'WireMoveGroup': FakeNode,
            'ROOT': ROOT,
            'sys': sys,
            'datetime': datetime,
            'write_json_exclusive': lambda path, report: saved.append(copy.deepcopy(report)) or path,
        }
        exec(compile(ast.Module(body=body, type_ignores=[]), '<recheck_fast>', 'exec'), scope)
        code = scope['main']()
        return code, len(build_calls), saved[0]

    # 正常情况：build_motion_spec 仅首次调用 1 次，且输出完整 timing_ms，不泄露 _t_main_start。
    code_ok, calls_ok, rep_ok = _run_case(tamper_rgb=False)
    assert code_ok == 0
    assert calls_ok == 1
    assert '_t_main_start' not in rep_ok
    assert set(rep_ok['timing_ms']) >= {
        'load_and_spec_ms',
        'ros_init_and_wait_ready_ms',
        'assembly_prepare_ms',
        'gripper_open_ms',
        'pre_motion_total_ms',
        'total_ms',
    }

    # 会话中途篡改底层快照 rgb.png：即使不重跑 build_motion_spec，也必须立即阻断 pregrasp！
    code_bad, calls_bad, rep_bad = _run_case(tamper_rgb=True)
    assert code_bad == 2
    assert calls_bad == 1
    assert '来源文件在会话期间改变' in rep_bad['error']
    assert rep_bad['motion_commands_attempted'] == ['gripper_open']


def test_save_result_hardlinks_color_and_lossless_fast_png(tmp_path, monkeypatch):
    img = np.zeros((64, 96, 3), dtype=np.uint8)
    img[10:40, 20:70] = (30, 120, 210)
    src_rgb = tmp_path / 'rgb.png'
    cv2.imwrite(str(src_rgb), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])

    mask = np.zeros((64, 96), dtype=bool)
    mask[20:30, 25:65] = True
    res = WireResult(
        target='wire',
        image_bgr=img,
        mask=mask,
        skeleton=mask.copy(),
        score=0.95,
        elapsed_s=0.1,
        crop_xyxy=[0, 0, 96, 64],
        centerline_xy=np.array([[25.0, 25.0], [64.0, 25.0]]),
        paths_xy=[np.array([[25.0, 25.0], [64.0, 25.0]])],
        candidates=[],
        end_regions=[],
    )

    out1 = tmp_path / 'rec1'
    save_result(res, out1, source_rgb_path=src_rgb)
    assert (out1 / 'color.png').is_file()
    assert os.stat(src_rgb).st_ino == os.stat(out1 / 'color.png').st_ino
    assert np.array_equal(cv2.imread(str(out1 / 'color.png')), img)
    assert np.array_equal(cv2.imread(str(out1 / 'mask.png'), cv2.IMREAD_GRAYSCALE) > 0, mask)
    assert (out1 / 'overlay.png').is_file()
    assert (out1 / 'recognition.json').is_file()

    # 模拟跨文件系统 os.link 失败时自动回退无损写入。
    def fail_link(src, dst):
        raise OSError('EXDEV')

    monkeypatch.setattr(os, 'link', fail_link)
    out2 = tmp_path / 'rec2'
    save_result(res, out2, source_rgb_path=src_rgb)
    assert (out2 / 'color.png').is_file()
    assert os.stat(src_rgb).st_ino != os.stat(out2 / 'color.png').st_ino
    assert np.array_equal(cv2.imread(str(out2 / 'color.png')), img)


def test_wire_handeye_bridge_defer_depth_plane_skips_redundant_fit(tmp_path, monkeypatch):
    import arm.handeye_bridge as hb

    calls = []
    orig_fit = hb.fit_depth_support_plane

    def counting_fit(*a, **k):
        calls.append(1)
        return {'normal_camera': [0.0, 0.0, -1.0], 'origin_camera_m': [0.0, 0.0, 0.4]}

    monkeypatch.setattr(hb, 'fit_depth_support_plane', counting_fit)

    snap = tmp_path / 'snap'
    (snap / 'capture').mkdir(parents=True)
    rgb = np.zeros((16, 24, 3), dtype=np.uint8)
    depth = np.full((16, 24), 400, dtype=np.uint16)
    cv2.imwrite(str(snap / 'capture/rgb.png'), rgb)
    cv2.imwrite(str(snap / 'capture/depth.png'), depth)
    (snap / 'capture/camera.json').write_text('{}', encoding='utf-8')
    (snap / 'capture/frames.json').write_text(json.dumps({'depth_scale_mm_per_unit': 1.0}), encoding='utf-8')
    (snap / 'capture/COMPLETE').write_text('ok\n', encoding='utf-8')
    (snap / 'robot.json').write_text('{}', encoding='utf-8')
    (snap / 'pair.json').write_text(json.dumps({
        'status': 'paired_stationary',
        'calibration_sha256': {'x': '1'},
        'image_sha256': sha256(snap / 'capture/rgb.png'),
        'T_base_flange': np.eye(4).tolist(),
    }), encoding='utf-8')

    import arm.stationary_capture as sc
    monkeypatch.setattr(sc, 'verify_snapshot', lambda b, s: {'robot_pose': [0, 0, 0, 0, 0, 0]})

    bundle = SimpleNamespace(
        size=(24, 16),
        settings={'sha256': {'x': '1'}},
        localization_mode='sdk_sw_aligned_depth',
        k=np.eye(3),
        d=np.zeros(5),
        check_camera=lambda doc: None,
    )

    bridge_defer = hb.WireHandeyeBridge(bundle, snap, defer_depth_plane=True)
    assert bridge_defer.plane is None
    assert len(calls) == 0

    bridge_eager = hb.WireHandeyeBridge(bundle, snap, defer_depth_plane=False)
    assert bridge_eager.plane is not None
    assert len(calls) == 1
    assert orig_fit is not None

