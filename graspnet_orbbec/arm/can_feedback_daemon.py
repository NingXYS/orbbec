#!/usr/bin/env python3
"""被动只读 CAN 法兰反馈环形缓冲守护进程。

复用已审计的 check_flange_feedback.py 解码器，不发送任何 CAN 帧、不连接 SDK 会话。
需使用 handeye_root/scripts/robot-python 运行。
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
import importlib.util
import json
import math
from pathlib import Path
import re
import signal
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import daemon_ipc  # noqa: E402


def _pose_to_rotmat(pose_m_rad):
    """extrinsic XYZ (roll, pitch, yaw) -> Rz(yaw) @ Ry(pitch) @ Rx(roll)，不依赖 cv2。"""
    rx, ry, rz = float(pose_m_rad[3]), float(pose_m_rad[4]), float(pose_m_rad[5])
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=float)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=float)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return Rz @ Ry @ Rx


def _rotation_error_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    trace = float(np.trace(r_a @ r_b.T))
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
    return math.degrees(math.acos(cos_theta))


def check_stationary(
    samples,
    window_s: float,
    *,
    max_gap_s: float = 0.020,
    max_trans_m: float = 0.0005,
    max_rot_deg: float = 0.1,
    min_samples: int = 15,
):
    """检查最新 window_s 窗口内的样本是否连续且停稳。"""
    if len(samples) < min_samples:
        return False, {"reason": "insufficient_samples", "sample_count": len(samples)}
    latest_t = float(samples[-1]["host_kernel_timestamp_s"])
    cutoff = latest_t - float(window_s)
    win = [s for s in samples if float(s["host_kernel_timestamp_s"]) >= cutoff]
    if len(win) < min_samples:
        return False, {"reason": "insufficient_window_samples", "sample_count": len(win)}
    stamps = np.array([float(s["host_kernel_timestamp_s"]) for s in win], dtype=float)
    if np.any(np.diff(stamps) <= 0) or float(np.max(np.diff(stamps))) > max_gap_s:
        return False, {"reason": "gap_exceeded", "max_gap_s": float(np.max(np.diff(stamps)))}
    ref_pose = win[0]["pose_m_rad"]
    ref_pos = np.asarray(ref_pose[:3], dtype=float)
    ref_rot = _pose_to_rotmat(ref_pose)
    max_t = 0.0
    max_r = 0.0
    for s in win[1:]:
        p = s["pose_m_rad"]
        dt = float(np.linalg.norm(np.asarray(p[:3], dtype=float) - ref_pos))
        dr = _rotation_error_deg(ref_rot, _pose_to_rotmat(p))
        if dt > max_t:
            max_t = dt
        if dr > max_r:
            max_r = dr
    ok = (max_t <= max_trans_m) and (max_r <= max_rot_deg)
    return ok, {
        "sample_count": len(win),
        "translation_max_change_m": max_t,
        "rotation_max_change_deg": max_r,
    }


class CanFeedbackBuffer:
    """线程安全的 CAN 法兰位姿环形缓冲。"""

    def __init__(self, maxlen: int = 2500):
        self._cond = threading.Condition()
        self._samples: deque[dict] = deque(maxlen=maxlen)
        self.counts_by_id: Counter[str] = Counter()
        self.rejected: Counter[str] = Counter()
        self.error: str | None = None

    def append(self, sample: dict) -> None:
        with self._cond:
            self._samples.append(sample)
            self._cond.notify_all()

    def snapshot(self) -> list[dict]:
        with self._cond:
            return list(self._samples)

    def latest_timestamp(self) -> float | None:
        with self._cond:
            return float(self._samples[-1]["host_kernel_timestamp_s"]) if self._samples else None

    def wait_for_timestamp(self, target_s: float, timeout_s: float) -> bool:
        deadline = time.monotonic() + float(timeout_s)
        with self._cond:
            while True:
                if self._samples and float(self._samples[-1]["host_kernel_timestamp_s"]) >= target_s:
                    return True
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._cond.wait(min(0.05, rem))


class CanFeedbackService:
    def __init__(
        self,
        buf: CanFeedbackBuffer,
        *,
        channel: str,
        firmware_version: str,
        sdk_profile: str,
        source_sha: str,
        max_age_ms: float = 20.0,
        max_spread_ms: float = 20.0,
    ):
        self.buf = buf
        self.channel = channel
        self.firmware_version = firmware_version
        self.sdk_profile = sdk_profile
        self.source_sha = source_sha
        self.max_age_ms = float(max_age_ms)
        self.max_spread_ms = float(max_spread_ms)
        self.stop = threading.Event()

    def dispatch(self, msg: dict) -> dict:
        cmd = msg.get("cmd")
        if cmd == "health":
            samples = self.buf.snapshot()
            latest_age_ms = None
            is_stat = False
            if samples:
                latest_age_ms = max(0.0, (time.time() - float(samples[-1]["host_kernel_timestamp_s"])) * 1000.0)
                is_stat, _ = check_stationary(samples, 0.20)
            ready = bool(samples and latest_age_ms is not None and latest_age_ms < 200.0 and not self.buf.error)
            return {
                "ok": True,
                "ready": ready,
                "channel": self.channel,
                "sample_count": len(samples),
                "latest_age_ms": latest_age_ms,
                "is_stationary": bool(is_stat),
                "error": self.buf.error,
            }

        if cmd == "wait_stationary":
            window_s = float(msg.get("window_s", 0.25))
            timeout_s = float(msg.get("timeout_s", 5.0))
            max_latest_age_s = float(msg.get("max_latest_age_s", 0.050))
            t0 = time.monotonic()
            deadline = t0 + timeout_s
            last_info = {}
            while time.monotonic() < deadline and not self.stop.is_set():
                samples = self.buf.snapshot()
                if samples:
                    age_s = time.time() - float(samples[-1]["host_kernel_timestamp_s"])
                    if age_s <= max_latest_age_s:
                        ok, info = check_stationary(samples, window_s)
                        last_info = info
                        if ok:
                            return {
                                "ok": True,
                                "settled_ms": (time.monotonic() - t0) * 1000.0,
                                **info,
                            }
                    else:
                        last_info = {"reason": "latest_sample_stale", "age_ms": age_s * 1000.0}
                else:
                    last_info = {"reason": "no_samples"}
                time.sleep(0.01)
            return {"ok": False, "error": f"等待机械臂停稳超时: {last_info}"}

        if cmd == "export_window":
            min_img = float(msg["min_image_s"])
            max_img = float(msg["max_image_s"])
            pre_s = float(msg.get("pre_s", 0.25))
            post_s = float(msg.get("post_s", 0.22))
            stationary_window_s = float(msg.get("stationary_window_s", 0.20))
            output_path = Path(msg["output_path"])
            timeout_s = float(msg.get("timeout_s", 3.0))

            if output_path.exists():
                return {"ok": False, "error": f"拒绝覆盖已有反馈报告: {output_path}"}
            if not self.buf.wait_for_timestamp(max_img + post_s, timeout_s):
                return {"ok": False, "error": "等待图像后段 CAN 反馈覆盖超时"}

            lo = min_img - pre_s
            hi = max_img + post_s
            samples = [
                s for s in self.buf.snapshot()
                if lo <= float(s["host_kernel_timestamp_s"]) <= hi
            ]
            if len(samples) < 10:
                return {"ok": False, "error": f"窗口内有效 CAN 样本不足: {len(samples)}"}

            duration = float(samples[-1]["arrival_monotonic_s"]) - float(samples[0]["arrival_monotonic_s"])
            report = {
                "status": "passed",
                "channel": self.channel,
                "firmware_version": self.firmware_version,
                "sdk_profile": self.sdk_profile,
                "getter": "get_flange_pose",
                "contract": "[x,y,z,roll,pitch,yaw]; m/rad; base_flange; Rz@Ry@Rx; no TCP offset",
                "source_sha": self.source_sha,
                "duration_seconds": duration,
                "application_frames_sent_by_tool": 0,
                "sdk_session_connected": False,
                "max_age_ms": self.max_age_ms,
                "max_spread_ms": self.max_spread_ms,
                "counts_by_id": dict(self.buf.counts_by_id),
                "rejected": dict(self.buf.rejected),
                "complete_pose_count": len(samples),
                "capture_mode": "fast_ring_buffer",
                "stationary_window_s": stationary_window_s,
                "samples": samples,
                "interpretation": "常驻被动CAN环形缓冲切片；主机时间不等于机器人采样同步。",
            }
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            span_s = float(samples[-1]["host_kernel_timestamp_s"]) - float(samples[0]["host_kernel_timestamp_s"])
            return {"ok": True, "sample_count": len(samples), "span_s": span_s, "output_path": str(output_path)}

        if cmd == "shutdown":
            self.stop.set()
            return {"ok": True}
        return {"ok": False, "error": f"unknown cmd {cmd}"}


def _load_audited_feedback_module(handeye_root: Path):
    tool_path = Path(handeye_root) / "tools" / "check_flange_feedback.py"
    spec = importlib.util.spec_from_file_location("_audited_check_flange_feedback", tool_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _can_reader_loop(args, buf: CanFeedbackBuffer, decoder, pose_ids, stop: threading.Event):
    import can

    try:
        with can.Bus(
            interface="socketcan",
            channel=args.channel,
            ignore_config=True,
            receive_own_messages=False,
            local_loopback=False,
            can_filters=[{"can_id": i, "can_mask": 0x7FF, "extended": False} for i in pose_ids],
        ) as bus:
            while not stop.is_set():
                frame = bus.recv(timeout=0.05)
                if frame is None:
                    continue
                now_mono, now_wall = time.monotonic(), time.time()
                buf.counts_by_id[f"0x{frame.arbitration_id:03X}"] += 1
                sample = decoder.feed(frame, now_mono, now_wall)
                if sample is not None:
                    buf.append(sample)
                if decoder.rejected:
                    buf.rejected = Counter(decoder.rejected)
    except Exception as exc:
        buf.error = f"{type(exc).__name__}: {exc}"
        print(buf.error, file=sys.stderr, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--channel", required=True)
    p.add_argument("--handeye-root", type=Path, required=True)
    p.add_argument("--firmware-report", type=Path, required=True)
    p.add_argument("--max-age-ms", type=float, default=20.0)
    p.add_argument("--max-spread-ms", type=float, default=20.0)
    p.add_argument("--socket", default=daemon_ipc.sock_path("ORBBEC_CAN_DAEMON_SOCK", daemon_ipc.CAN_SOCK))
    args = p.parse_args(argv)

    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.channel):
        raise ValueError("接口名无效")
    interface = Path("/sys/class/net") / args.channel
    if int((interface / "type").read_text()) != 280 or not (int((interface / "flags").read_text(), 16) & 1):
        raise ValueError("需要已启用 CAN 接口，本守护不配置系统")
    firmware = json.loads(args.firmware_report.read_text(encoding="utf-8"))
    if firmware["status"] != "passed" or firmware["channel"] != args.channel:
        raise ValueError("需要同接口有效固件查询报告")

    mod = _load_audited_feedback_module(args.handeye_root)
    robot, profile = mod.make_decoder(firmware["firmware"]["software_version"], args.channel)
    decoder = mod.FreshPoseDecoder(robot, args.max_age_ms / 1000.0, args.max_spread_ms / 1000.0)

    buf = CanFeedbackBuffer()
    service = CanFeedbackService(
        buf,
        channel=args.channel,
        firmware_version=firmware["firmware"]["software_version"],
        sdk_profile=profile,
        source_sha=firmware["source_sha"],
        max_age_ms=args.max_age_ms,
        max_spread_ms=args.max_spread_ms,
    )
    threading.Thread(
        target=_can_reader_loop,
        args=(args, buf, decoder, mod.POSE_IDS, service.stop),
        daemon=True,
        name="can-ring-reader",
    ).start()

    server = daemon_ipc.JsonUnixServer(args.socket, service.dispatch)
    server.serve_in_thread()
    signal.signal(signal.SIGTERM, lambda *_: service.stop.set())
    print(f"can_feedback_daemon 就绪 socket={args.socket} channel={args.channel}", flush=True)
    try:
        while not service.stop.wait(0.2):
            pass
    except KeyboardInterrupt:
        service.stop.set()
    finally:
        server.cleanup()
        time.sleep(0.1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
