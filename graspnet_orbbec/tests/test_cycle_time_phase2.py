"""第二阶段节拍优化（camera_daemon 按需对齐、yolo 拆分推理、常驻 moveit_daemon 与并行采图识别流水线）测试。"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm.camera_daemon import FrameSlot
from arm.feedback_safety import MotionAudit
from arm.handeye_bridge import sha256
from arm.moveit_daemon import MoveItDaemonService, resolve_argv_paths
from common import daemon_ipc
from scripts import moveit_daemon_client
from scripts import run_auto_wire_grasp


def test_camera_frame_slot_on_demand_alignment():
    slot = FrameSlot()
    assert slot.needs_aligned() is True

    slot.put({'tag': 'warmup_frame'})
    assert slot.seq == 1
    assert slot.needs_aligned() is False

    prev_updated = slot.updated
    time.sleep(0.01)
    slot.heartbeat()
    assert slot.updated > prev_updated
    assert slot.seq == 1
    assert slot.needs_aligned() is False

    result_box = {}
    entered = threading.Event()

    def waiter():
        entered.set()
        result_box['out'] = slot.wait_newer(slot.seq, 2.0)

    t = threading.Thread(target=waiter)
    t.start()
    entered.wait(1.0)
    deadline = time.monotonic() + 1.0
    while not slot.needs_aligned() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert slot.needs_aligned() is True

    slot.put({'tag': 'fresh_snapshot'})
    t.join(timeout=2.0)
    assert result_box['out'] == (2, {'tag': 'fresh_snapshot'})
    assert slot.needs_aligned() is False


def test_daemon_ipc_streaming_ndjson(tmp_path):
    sock = str(tmp_path / 'stream.sock')

    def dispatch(msg):
        if msg.get('cmd') == 'stream_test':
            def gen():
                yield {'event': 'log', 'stream': 'stdout', 'line': 'line-1'}
                yield {'event': 'log', 'stream': 'stderr', 'line': 'line-2'}
                yield {'event': 'done', 'ok': True, 'exit_code': 0}
            return gen()
        return {'ok': True}

    server = daemon_ipc.JsonUnixServer(sock, dispatch)
    server.serve_in_thread()
    try:
        seen = []
        done = daemon_ipc.request_stream(sock, {'cmd': 'stream_test'}, on_event=seen.append)
        assert done == {'event': 'done', 'ok': True, 'exit_code': 0}
        assert [e.get('line') for e in seen if e.get('event') == 'log'] == ['line-1', 'line-2']
    finally:
        server.cleanup()


def test_resolve_argv_paths(tmp_path):
    argv = [
        '--recognition', 'rel/rec.json',
        '--report=rel/out/report.json',
        '--binding', '/abs/binding.json',
        '--execute',
    ]
    resolved = resolve_argv_paths(argv, tmp_path)
    assert resolved[1] == str((tmp_path / 'rel/rec.json').resolve())
    assert resolved[2] == '--report=' + str((tmp_path / 'rel/out/report.json').resolve())
    assert resolved[4] == '/abs/binding.json'
    assert resolved[5] == '--execute'


def _make_stub_moveit_runner(tmp_path, *, block_event=None, started_event=None):
    import argparse

    def make_parser():
        p = argparse.ArgumentParser()
        p.add_argument('--recognition', type=Path, required=True)
        p.add_argument('--binding', type=Path, default=tmp_path / 'binding.json')
        p.add_argument('--candidate-id', default='A')
        p.add_argument('--namespace', default='/piper_x')
        p.add_argument('--base-frame', default='base_link')
        p.add_argument('--tip-link', default='tcp_link')
        p.add_argument('--expected-parent-frame', default='link6')
        p.add_argument('--joint-state-topic', default='feedback/joint_states')
        p.add_argument('--tcp-pose-topic', default='feedback/tcp_pose')
        p.add_argument('--gate-service', default='control_enable')
        p.add_argument('--arm-status-topic', default='feedback/arm_status')
        p.add_argument('--motor-status-topic', default='feedback/motor_status')
        p.add_argument('--gripper-status-topic', default='feedback/gripper_status')
        p.add_argument('--joints', nargs='+', default=['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6'])
        p.add_argument('--assembly-target', type=Path, default=None)
        p.add_argument('--assembly-fixture', type=Path, default=None)
        p.add_argument('--slot', default='row0_col0')
        p.add_argument('--release-after-assembly', action='store_true')
        p.add_argument('--return-to-start', action='store_true')
        p.add_argument('--start-pose', type=Path, default=None)
        p.add_argument('--allow-nominal-urdf-tool', action='store_true')
        p.add_argument('--execute', action='store_true')
        p.add_argument('--no-daemon', action='store_true')
        p.add_argument('--report', type=Path, default=None)
        return p

    spec_tpl = {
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

    def run_motion_sequence(node, args, spec, report, recheck_source):
        recheck_source()
        print('开始执行 pregrasp', flush=True)
        if started_event is not None:
            started_event.set()
        if block_event is not None:
            deadline = time.monotonic() + 5.0
            while not block_event.is_set() and time.monotonic() < deadline:
                if node._cancel_event is not None and node._cancel_event.is_set():
                    raise KeyboardInterrupt('cancelled')
                time.sleep(0.01)
        report['motion_results'].append({'name': 'pregrasp', 'ok': True})
        report['status'] = 'executed' if args.execute else 'planned_only'

    def write_json_exclusive(path, data):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        return p

    runner = SimpleNamespace(
        ROOT=ROOT,
        parser=make_parser,
        load_recognition=lambda p: (Path(p), {}),
        sha256=sha256,
        build_motion_spec=lambda *a, **k: copy.deepcopy(spec_tpl),
        run_motion_sequence=run_motion_sequence,
        write_json_exclusive=write_json_exclusive,
    )

    class StubNode:
        def __init__(self, args):
            self.args = args
            self.spec = {}
            self._motion_audit = MotionAudit()
            self._joint_positions = dict.fromkeys(args.joints, 0.0)
            self._joint_seen_at = dict.fromkeys(args.joints, time.monotonic())
            self._cancel_event = None
            self._move = SimpleNamespace(server_is_ready=lambda: True)

        def reset_for_job(self, args, spec, *, cancel_event=None):
            self.args = args
            self.spec = spec
            self._motion_audit = MotionAudit()
            self._cancel_event = cancel_event

        def wait_ready(self, execute):
            pass

        def _require_parent_tip_identity(self):
            return {'parent_frame': 'link6', 'tip_link': 'tcp_link'}

        def destroy_node(self):
            pass

    return runner, StubNode


def test_moveit_daemon_roundtrip_cancel_and_fallback(tmp_path):
    rec_file = tmp_path / 'recognition.json'
    rec_file.write_text('{}', encoding='utf-8')
    sock = str(tmp_path / 'moveit.sock')

    block_ev = threading.Event()
    started_ev = threading.Event()
    runner, StubNode = _make_stub_moveit_runner(tmp_path, block_event=block_ev, started_event=started_ev)
    service = MoveItDaemonService(
        runner_module=runner,
        node_factory=StubNode,
        spin_once_fn=lambda n, timeout_sec=0.05: time.sleep(0.01),
        start_bg_thread=False,
    )
    server = daemon_ipc.JsonUnixServer(sock, service.dispatch)
    server.serve_in_thread()
    try:
        # 1) 正常执行往返：写入 report.json 且标记 execution_backend == moveit_daemon
        block_ev.set()
        rep1 = tmp_path / 'rep1/report.json'
        rc1 = moveit_daemon_client.run_via_moveit_daemon(
            ['--recognition', str(rec_file), '--candidate-id', 'A', '--report', str(rep1), '--execute'],
            cwd=tmp_path,
            sock=sock,
        )
        assert rc1 == 0
        doc1 = json.loads(rep1.read_text(encoding='utf-8'))
        assert doc1['status'] == 'executed'
        assert doc1['execution_backend'] == 'moveit_daemon'
        assert 'load_and_spec_ms' in doc1['timing_ms']

        # 2) --no-daemon 与非默认命名空间返回回退码 75
        assert moveit_daemon_client.run_via_moveit_daemon(
            ['--recognition', str(rec_file), '--no-daemon'], cwd=tmp_path, sock=sock
        ) == moveit_daemon_client.FALLBACK_EXIT_CODE
        assert moveit_daemon_client.run_via_moveit_daemon(
            ['--recognition', str(rec_file), '--namespace', '/other_arm'], cwd=tmp_path, sock=sock
        ) == moveit_daemon_client.FALLBACK_EXIT_CODE

        # 3) 并发 cancel 立即中断运行中的运动任务并返回 130 + 保存 interrupted 报告
        block_ev.clear()
        started_ev.clear()
        rep2 = tmp_path / 'rep2/report.json'
        rc_box = {}

        def run_job():
            rc_box['rc'] = moveit_daemon_client.run_via_moveit_daemon(
                ['--recognition', str(rec_file), '--candidate-id', 'A', '--report', str(rep2), '--execute'],
                cwd=tmp_path,
                sock=sock,
            )

        t = threading.Thread(target=run_job)
        t.start()
        assert started_ev.wait(timeout=2.0)
        assert moveit_daemon_client.send_cancel(sock) is True
        t.join(timeout=3.0)
        assert rc_box['rc'] == 130
        doc2 = json.loads(rep2.read_text(encoding='utf-8'))
        assert doc2['status'] == 'interrupted'
    finally:
        server.cleanup()
        service.cleanup()


def test_parallel_capture_and_recognize_overlaps_can_and_yolo(tmp_path, monkeypatch):
    cam_sock = str(tmp_path / 'cam.sock')
    can_sock = str(tmp_path / 'can.sock')
    yolo_sock = str(tmp_path / 'yolo.sock')

    rgb_img = np.zeros((32, 48, 3), dtype=np.uint8)
    depth_img = np.full((32, 48), 400, dtype=np.uint16)

    def cam_dispatch(msg):
        if msg.get('cmd') == 'snapshot':
            out = Path(msg['output_dir'])
            out.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / 'rgb.png'), rgb_img)
            cv2.imwrite(str(out / 'depth.png'), depth_img)
            (out / 'camera.json').write_text('{}', encoding='utf-8')
            (out / 'frames.json').write_text('{}', encoding='utf-8')
            (out / 'COMPLETE').write_text('ok\n', encoding='utf-8')
            return {'ok': True, 'rgb_host_receive_s': 100.0, 'depth_host_receive_s': 100.001}
        return {'ok': True, 'ready': True}

    def can_dispatch(msg):
        cmd = msg.get('cmd')
        if cmd == 'wait_stationary':
            return {'ok': True}
        if cmd == 'export_window':
            time.sleep(0.18)  # 模拟 0.18s CAN 后窗等待
            Path(msg['output_path']).write_text('{}', encoding='utf-8')
            return {'ok': True}
        return {'ok': True, 'ready': True}

    infer_calls = []

    def yolo_dispatch(msg):
        cmd = msg.get('cmd')
        if cmd == 'infer_image':
            time.sleep(0.18)  # 模拟 0.18s YOLO 推理
            infer_calls.append(msg['rgb_path'])
            return {'ok': True, 'infer_token': 'tok-123', 'recognize_s': 0.18}
        if cmd == 'finalize_recognize':
            assert msg['infer_token'] == 'tok-123'
            assert (Path(msg['snapshot']) / 'pair.json').is_file()
            out = Path(msg['out'])
            out.mkdir(parents=True, exist_ok=True)
            (out / 'recognition.json').write_text('{}', encoding='utf-8')
            return {
                'ok': True,
                'saved': str(out),
                'chosen_id': 'A',
                'selection_meta': {'candidate_id': 'A', 'stage': 'stage1', 'terminal_confidence': 0.9, 'ready_count': 1, 'grasp_base_m': [0.3, 0.0, 0.2]},
                'timing_s': {'bridge_init_s': 0.02, 'bridge_s': 0.03, 'save_s': 0.04},
            }
        return {'ok': True, 'ready': True}

    s_cam = daemon_ipc.JsonUnixServer(cam_sock, cam_dispatch)
    s_can = daemon_ipc.JsonUnixServer(can_sock, can_dispatch)
    s_yolo = daemon_ipc.JsonUnixServer(yolo_sock, yolo_dispatch)
    for s in (s_cam, s_can, s_yolo):
        s.serve_in_thread()

    monkeypatch.setenv('ORBBEC_CAMERA_DAEMON_SOCK', cam_sock)
    monkeypatch.setenv('ORBBEC_CAN_DAEMON_SOCK', can_sock)
    monkeypatch.setenv('ORBBEC_YOLO_DAEMON_SOCK', yolo_sock)

    import arm.handeye_bridge as hb
    import arm.stationary_capture as sc

    monkeypatch.setattr(hb, 'HandeyeBundle', lambda p: SimpleNamespace(settings={'sha256': {'x': '1'}}))
    monkeypatch.setattr(sc, 'verify_snapshot', lambda b, d: {'robot_pose': [0, 0, 0, 0, 0, 0]})

    try:
        snap_dir = tmp_path / 'real_001'
        rec_dir = tmp_path / 'recognition_001'
        res = run_auto_wire_grasp.run_parallel_capture_and_recognize(
            binding_abs=str(tmp_path / 'binding.json'),
            config_abs=str(tmp_path / 'cfg.yaml'),
            tool_abs=str(tmp_path / 'tool.json'),
            snap_dir=snap_dir,
            rec_dir=rec_dir,
            candidate_id='',
        )
        assert res['chosen_id'] == 'A'
        assert len(infer_calls) == 1
        assert (snap_dir / 'pair.json').is_file()
        assert (rec_dir / 'recognition.json').is_file()
        # CAN 180ms 与 YOLO 180ms 并发重叠，总并行段应显著小于串行 360ms。
        assert res['pipeline_timing_ms']['parallel_can_and_infer_ms'] < 310.0
    finally:
        for s in (s_cam, s_can, s_yolo):
            s.cleanup()


def test_process_manager_estop_and_cancel_notify_moveit_daemon(tmp_path, monkeypatch):
    from web_ui.process_manager import ProcessManager

    moveit_sock = str(tmp_path / 'moveit_pm.sock')
    cancel_hits = []

    def dispatch(msg):
        if msg.get('cmd') == 'cancel':
            cancel_hits.append(1)
            return {'ok': True}
        return {'ok': True, 'ready': True}

    srv = daemon_ipc.JsonUnixServer(moveit_sock, dispatch)
    srv.serve_in_thread()
    monkeypatch.setenv('ORBBEC_MOVEIT_DAEMON_SOCK', moveit_sock)
    try:
        pm = ProcessManager(ROOT, enable_ros_bridge=False, enable_vision_daemons=False)
        status = pm.get_vision_daemons_status()
        assert status['moveit_daemon'] is True
        pm.emergency_stop()
        assert len(cancel_hits) >= 1
    finally:
        srv.cleanup()


def test_yolo_daemon_infer_and_finalize_reuse_and_mismatch_fallback(tmp_path, monkeypatch):
    from segmentation import yolo_daemon
    from segmentation.wire import WireResult

    snap = tmp_path / 'real_snap'
    (snap / 'capture').mkdir(parents=True)
    rgb = np.zeros((32, 48, 3), dtype=np.uint8)
    depth = np.full((32, 48), 400, dtype=np.uint16)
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

    rec_calls = []

    class FakeRecognizer:
        def __init__(self, cfg):
            self.yolo_seg_model = None

        def _load_yolo_seg_model(self):
            return object()

        def recognize(self, image):
            rec_calls.append(image.shape)
            mask = np.zeros(image.shape[:2], dtype=bool)
            mask[10:20, 10:35] = True
            return WireResult(
                image_bgr=image,
                mask=mask,
                skeleton=mask.copy(),
                centerline_xy=np.array([[10.0, 15.0], [34.0, 15.0]]),
                candidates=[],
                score=0.9,
                elapsed_s=0.05,
                crop_xyxy=[0, 0, image.shape[1], image.shape[0]],
                automation={'method': 'yolo_seg'},
            )

    class FakeBridge:
        def __init__(self, bundle, snapshot, **kw):
            self.snapshot = Path(snapshot).resolve()
            self.image = cv2.imread(str(self.snapshot / 'capture/rgb.png'))

        def apply(self, result, cfg):
            result.grasp_plans = [
                {'candidate_id': 'A', 'status': 'base_frame_preview_ready', 'grasp_base_m': [0.3, 0.0, 0.2], 'readiness_blockers': []}
            ]

    monkeypatch.setattr(yolo_daemon, 'AutomaticWireRecognizer', FakeRecognizer)
    monkeypatch.setattr(yolo_daemon, 'HandeyeBundle', lambda p: SimpleNamespace(camera={'serial': 'S1'}, settings={}))
    monkeypatch.setattr(yolo_daemon, 'WireHandeyeBridge', FakeBridge)
    monkeypatch.setattr(yolo_daemon, 'apply_grasp_policy', lambda *a, **k: None)

    svc = yolo_daemon.YoloRecognitionService(ROOT / 'configs/gemini305_yolo_seg.yaml', model_factory=lambda w, c: object())
    rec_calls.clear()  # 忽略 warmup 的 1 次调用

    r1 = svc.dispatch({'cmd': 'infer_image', 'rgb_path': str(snap / 'capture/rgb.png'), 'config': str(ROOT / 'configs/gemini305_yolo_seg.yaml')})
    assert r1['ok'] is True
    assert len(rec_calls) == 1

    out1 = tmp_path / 'rec_reuse'
    r2 = svc.dispatch({
        'cmd': 'finalize_recognize',
        'infer_token': r1['infer_token'],
        'binding': str(tmp_path / 'binding.json'),
        'config': str(ROOT / 'configs/gemini305_yolo_seg.yaml'),
        'snapshot': str(snap),
        'same_installation_confirmed': True,
        'tool': None,
        'out': str(out1),
        'quiet': True,
        'select_candidate': True,
        'candidate_id': 'A',
    })
    assert r2['ok'] is True
    assert r2['infer_reused'] is True
    assert r2['chosen_id'] == 'A'
    # 复用缓存推理，不重复调用 recognize()
    assert len(rec_calls) == 1

    # 无效 token 自动安全回退重新推理
    out2 = tmp_path / 'rec_fallback'
    r3 = svc.dispatch({
        'cmd': 'finalize_recognize',
        'infer_token': 'invalid-token',
        'binding': str(tmp_path / 'binding.json'),
        'config': str(ROOT / 'configs/gemini305_yolo_seg.yaml'),
        'snapshot': str(snap),
        'same_installation_confirmed': True,
        'tool': None,
        'out': str(out2),
        'quiet': True,
    })
    assert r3['ok'] is True
    assert r3['infer_reused'] is False
    assert len(rec_calls) == 2

