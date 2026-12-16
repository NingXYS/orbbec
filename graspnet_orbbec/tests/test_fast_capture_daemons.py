"""常驻相机与 CAN 环形缓冲快速采图守护的离线单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm import stationary_capture as single
from arm.camera_daemon import CameraService, FrameSlot
from arm.can_feedback_daemon import CanFeedbackBuffer, CanFeedbackService, check_stationary
from arm.handeye_bridge import HandeyeBundle, WireHandeyeBridge
from arm.source_validation import execution_source_review
from common import daemon_ipc
from common.config import Config
from segmentation.wire import analyze_mask
import tests.test_gemini305_depth_grasp as depth_test


def _make_sample(t_wall: float, t_mono: float, pose=None):
    return {
        "pose_m_rad": list(pose or [0.25, -0.05, 0.22, -2.5, 0.02, -1.7]),
        "host_kernel_timestamp_s": t_wall,
        "arrival_monotonic_s": t_mono,
        "group_spread_s": 0.0002,
        "arrival_group_spread_s": 0.0002,
        "oldest_group_age_s": 0.0003,
        "frames": [],
    }


def test_can_ring_buffer_wait_stationary_and_export(tmp_path):
    buf = CanFeedbackBuffer(maxlen=500)
    now_w = time.time()
    now_m = time.monotonic()
    # 先写入一段运动中样本，再写入停稳样本
    for i in range(25):
        t_off = -0.50 + i * 0.005
        buf.append(_make_sample(now_w + t_off, now_m + t_off, [0.20 + i * 0.002, 0.0, 0.2, 0, 0, 0]))
    for i in range(60):
        t_off = -0.30 + i * 0.005
        buf.append(_make_sample(now_w + t_off, now_m + t_off))

    svc = CanFeedbackService(
        buf,
        channel="can0",
        firmware_version="S-V1.9-1",
        sdk_profile="v189",
        source_sha="sha_test",
    )
    sock = tmp_path / "can.sock"
    server = daemon_ipc.JsonUnixServer(sock, svc.dispatch)
    server.serve_in_thread()
    try:
        h = daemon_ipc.request(sock, {"cmd": "health"})
        assert h["ok"] and h["ready"] and h["is_stationary"]

        w = daemon_ipc.request(sock, {"cmd": "wait_stationary", "window_s": 0.20, "timeout_s": 1.0})
        assert w["ok"] is True

        # 导出窗口 [now_w - 0.15, now_w - 0.14]，尾部已有覆盖
        out_json = tmp_path / "robot.json"
        exp = daemon_ipc.request(
            sock,
            {
                "cmd": "export_window",
                "min_image_s": now_w - 0.22,
                "max_image_s": now_w - 0.21,
                "pre_s": 0.08,
                "post_s": 0.18,
                "stationary_window_s": 0.20,
                "output_path": str(out_json),
            },
        )
        assert exp["ok"] is True
        rep = json.loads(out_json.read_text(encoding="utf-8"))
        assert rep["capture_mode"] == "fast_ring_buffer"
        assert rep["stationary_window_s"] == pytest.approx(0.20)
        assert rep["application_frames_sent_by_tool"] == 0
        assert rep["sdk_session_connected"] is False
    finally:
        server.cleanup()


def test_fast_daemon_capture_passes_verify_and_source_review(tmp_path, monkeypatch):
    bundle, binding_path, _old_snap, tool_path, image, wire_mask = depth_test._make_depth_snapshot_bundle(tmp_path)
    monkeypatch.setattr(single, "helpers", lambda b: depth_test.PairHelper)
    depth_test.PairHelper.require_can_interface = staticmethod(lambda ch: None)

    cam_sock = tmp_path / "cam.sock"
    can_sock = tmp_path / "can.sock"
    monkeypatch.setenv("ORBBEC_CAMERA_DAEMON_SOCK", str(cam_sock))
    monkeypatch.setenv("ORBBEC_CAN_DAEMON_SOCK", str(can_sock))
    monkeypatch.delenv("ORBBEC_DISABLE_DAEMONS", raising=False)

    # 准备 CameraService
    slot = FrameSlot()
    cam_svc = CameraService(slot, bundle.settings["camera_serial"])
    cam_server = daemon_ipc.JsonUnixServer(cam_sock, cam_svc.dispatch)
    cam_server.serve_in_thread()

    # 准备 CanFeedbackService（后台线程以 200Hz 持续喂入停稳样本）
    buf = CanFeedbackBuffer(maxlen=1000)
    can_svc = CanFeedbackService(
        buf,
        channel=bundle.settings["channel"],
        firmware_version=bundle.session["robot"]["firmware_version"],
        sdk_profile="v189",
        source_sha=bundle.session["robot"]["audited_source_sha"],
    )
    can_server = daemon_ipc.JsonUnixServer(can_sock, can_svc.dispatch)
    can_server.serve_in_thread()

    import threading
    stop_feed = threading.Event()
    pose = [0.25, -0.05, 0.22, -2.5, 0.02, -1.7]

    def _feed():
        t_w = time.time() - 0.1
        t_m = time.monotonic() - 0.1
        while not stop_feed.is_set():
            t_w = time.time()
            t_m = time.monotonic()
            buf.append(_make_sample(t_w, t_m, pose))
            # 同步更新相机最新帧
            cam_doc = json.loads((_old_snap / "capture/camera.json").read_text(encoding="utf-8"))
            old_frames = json.loads((_old_snap / "capture/frames.json").read_text(encoding="utf-8"))
            depth_arr = cv2.imread(str(_old_snap / "capture/depth.png"), cv2.IMREAD_UNCHANGED)
            us = str(int(t_w * 1e6))
            frames_doc = {
                "rgb": {"index": "10", "device_timestamp_us": us, "host_receive_timestamp_us": us},
                "depth": {"index": "10", "device_timestamp_us": us, "host_receive_timestamp_us": us},
                "depth_scale_mm_per_unit": old_frames["depth_scale_mm_per_unit"],
            }
            slot.put({"rgb": image, "depth": depth_arr, "camera_doc": cam_doc, "frames_doc": frames_doc})
            time.sleep(0.005)

    t = threading.Thread(target=_feed, daemon=True)
    t.start()
    time.sleep(0.35)
    try:
        fast_snap = tmp_path / "fast_snap"
        single.capture_snapshot(bundle, fast_snap)
        pair = json.loads((fast_snap / "pair.json").read_text(encoding="utf-8"))
        assert pair["capture_backend"] == "fast_daemons"
        assert pair["verification"]["stability_scope"] == "rgb_receive_plus_minus_0.2s"

        # 端到端通过 WireHandeyeBridge 与 execution_source_review
        cfg = Config({"wire": {"grasp_policy": {"offset_mm": 14}}})
        res = analyze_mask(image, wire_mask > 0, inset_px=12)
        boundary = res.candidates[0]["tip_xy"]
        from segmentation.grasp_policy import apply_grasp_policy
        apply_grasp_policy(res, cfg, {res.candidates[0]["id"]: boundary})
        bridge = WireHandeyeBridge(bundle, fast_snap, installation_confirmed=True, tool_file=tool_path)
        bridge.apply(res, cfg)
        data = res.to_dict()
        plan = next(
            (p for p in data["grasp_plans"] if p.get("status") == "base_frame_preview_ready"),
            None,
        )
        assert plan is not None, data["grasp_plans"]
        review = execution_source_review(data, plan, binding_file=binding_path)
        assert review["passed"] is True, review
    finally:
        stop_feed.set()
        t.join(timeout=1.0)
        cam_server.cleanup()
        can_server.cleanup()


def test_verify_snapshot_rejects_fast_window_motion_and_falls_back(tmp_path, monkeypatch):
    bundle, _bp, old_snap, _tp, _img, _wm = depth_test._make_depth_snapshot_bundle(tmp_path)
    monkeypatch.setattr(single, "helpers", lambda b: depth_test.PairHelper)
    # 篡改 robot.json 为 fast_ring_buffer 且存在 >0.5mm 运动
    robot = json.loads((old_snap / "robot.json").read_text(encoding="utf-8"))
    frames_meta = json.loads((old_snap / "capture/frames.json").read_text(encoding="utf-8"))
    rgb_t = float(frames_meta["rgb"]["host_receive_timestamp_us"]) * 1e-6
    nearest = min(range(len(robot["samples"])), key=lambda i: abs(robot["samples"][i]["host_kernel_timestamp_s"] - rgb_t))
    robot["capture_mode"] = "fast_ring_buffer"
    robot["stationary_window_s"] = 0.20
    robot["samples"][nearest]["pose_m_rad"][0] += 0.002
    (old_snap / "robot.json").write_text(json.dumps(robot), encoding="utf-8")
    with pytest.raises(ValueError, match="未稳定"):
        single.verify_snapshot(bundle, old_snap)

    # 当守护 socket 不存在时，daemons_ready_for_bundle 应返回 False（触发回退）
    monkeypatch.setenv("ORBBEC_CAMERA_DAEMON_SOCK", str(tmp_path / "missing_cam.sock"))
    monkeypatch.setenv("ORBBEC_CAN_DAEMON_SOCK", str(tmp_path / "missing_can.sock"))
    assert single.daemons_ready_for_bundle(bundle) is False


def test_gemini305_exposure_control_apply_and_restore(monkeypatch):
    from arm import gemini305_capture as g

    monkeypatch.delenv("ORBBEC_G305_AE_REFERENCE", raising=False)
    monkeypatch.delenv("ORBBEC_G305_IR_BRIGHTNESS", raising=False)
    monkeypatch.delenv("ORBBEC_G305_COLOR_BLC", raising=False)

    assert g.resolve_exposure_settings() == {
        "ae_reference": 0,
        "ir_brightness": 50,
        "color_blc": None,
    }

    monkeypatch.setenv("ORBBEC_G305_IR_BRIGHTNESS", "45")
    monkeypatch.setenv("ORBBEC_G305_COLOR_BLC", "2")
    assert g.resolve_exposure_settings() == {
        "ae_reference": 0,
        "ir_brightness": 45,
        "color_blc": 2,
    }

    class _FakeProp:
        OB_PROP_COLOR_AUTO_EXPOSURE_BOOL = "c_ae"
        OB_PROP_DEPTH_AUTO_EXPOSURE_BOOL = "d_ae"
        OB_PROP_DEVICE_AE_REFERENCE_INT = "ae_ref"
        OB_PROP_IR_BRIGHTNESS_INT = "ir_bright"
        OB_PROP_COLOR_BACKLIGHT_COMPENSATION_INT = "blc"

    class _FakePerm:
        PERMISSION_READ_WRITE = "rw"

    class _FakeDevice:
        def __init__(self):
            self.bools = {"c_ae": True, "d_ae": True}
            self.ints = {"ae_ref": 0, "ir_bright": 90, "blc": 3}

        def is_property_supported(self, pid, perm):
            return pid in self.bools or pid in self.ints

        def get_bool_property(self, pid):
            return self.bools[pid]

        def set_bool_property(self, pid, val):
            self.bools[pid] = bool(val)

        def get_int_property(self, pid):
            return self.ints[pid]

        def set_int_property(self, pid, val):
            self.ints[pid] = int(val)

        def get_int_property_range(self, pid):
            ranges = {"ae_ref": (0, 1), "ir_bright": (0, 255), "blc": (0, 6)}
            lo, hi = ranges[pid]
            return SimpleNamespace(min=lo, max=hi)

    fake_ob = SimpleNamespace(OBPropertyID=_FakeProp, OBPermissionType=_FakePerm)
    dev = _FakeDevice()

    info, restore = g.apply_exposure_settings(fake_ob, dev, ae_reference=0, ir_brightness=50, color_blc=None)
    assert info["applied"]["OB_PROP_DEVICE_AE_REFERENCE_INT"] == 0
    assert info["applied"]["OB_PROP_IR_BRIGHTNESS_INT"] == 50
    assert dev.ints["ir_bright"] == 50
    assert dev.ints["blc"] == 2  # 命中环境变量 ORBBEC_G305_COLOR_BLC=2

    g.restore_device_properties(dev, restore)
    assert dev.ints["ir_bright"] == 90
    assert dev.ints["blc"] == 3
    assert dev.ints["ae_ref"] == 0

    monkeypatch.delenv("ORBBEC_G305_COLOR_BLC", raising=False)
    info2, restore2 = g.apply_exposure_settings(fake_ob, dev, ae_reference=0, ir_brightness=50, color_blc=None)
    assert dev.ints["blc"] == 3  # 未指定且无环境变量时保持设备原值
    g.restore_device_properties(dev, restore2)
    assert dev.ints["ir_bright"] == 90
