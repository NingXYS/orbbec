#!/usr/bin/env python3
"""常驻预热 YOLO-Seg 自动识别与 3D 手眼定位守护进程。

启动时完成 PyTorch/Ultralytics/skimage 加载与 CUDA 预热，避免每次命令行冷启动耗时。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import sys
import threading
import time
import uuid

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm.handeye_bridge import HandeyeBundle, WireHandeyeBridge  # noqa: E402
from common import daemon_ipc  # noqa: E402
from common.config import load_config  # noqa: E402
from segmentation.automatic import AutomaticWireRecognizer  # noqa: E402
from segmentation.grasp_policy import apply_grasp_policy, confirm_body_boundary  # noqa: E402
from segmentation.wire import save_result  # noqa: E402


class YoloRecognitionService:
    def __init__(self, default_config_path: Path, *, model_factory=None):
        self.default_config_path = Path(default_config_path).resolve()
        self._model_factory = model_factory
        self._lock = threading.Lock()
        self._models: dict[str, object] = {}
        self._pending_infer: dict[str, tuple[str, object, float]] = {}
        self.stop = threading.Event()
        self.ready = False
        self.error: str | None = None
        self.warmup_s = 0.0
        self.default_weights: str | None = None
        self.device: str | None = None
        self.half: bool = False
        self.code_fingerprint = daemon_ipc.yolo_code_fingerprint(ROOT)
        self._warmup()

    def _resolve_weights(self, cfg) -> Path:
        weights = Path(
            cfg.get_path(
                "wire.auto.yolo_seg.weights",
                cfg.get_path("wire.auto.terminal_weights", "../best.pt"),
            )
        )
        if not weights.is_absolute():
            weights = ROOT / weights
        return weights.resolve()

    def _get_or_load_model(self, weights_path: Path, cfg):
        key = str(weights_path)
        if key in self._models:
            return self._models[key]
        if self._model_factory is not None:
            model = self._model_factory(weights_path, cfg)
        else:
            rec = AutomaticWireRecognizer(cfg)
            model = rec._load_yolo_seg_model()
        self._models[key] = model
        return model

    def _warmup(self) -> None:
        t0 = time.perf_counter()
        try:
            cfg = load_config(str(self.default_config_path))
            weights = self._resolve_weights(cfg)
            self.default_weights = str(weights)
            self.half = bool(cfg.get_path("wire.auto.yolo_seg.half", True))
            rec = AutomaticWireRecognizer(cfg)
            rec.yolo_seg_model = self._get_or_load_model(weights, cfg)
            # 对空图做一次预热，触发 CUDA kernel 与 skimage 初始化。
            dummy = np.zeros((800, 1280, 3), dtype=np.uint8)
            rec.recognize(dummy)
            try:
                from skimage.morphology import skeletonize
                m = np.zeros((32, 32), dtype=bool)
                m[14:18, 4:28] = True
                skeletonize(m)
            except Exception:
                pass
            try:
                import torch
                self.device = "0" if torch.cuda.is_available() else "cpu"
                self.half = self.half and self.device != "cpu"
            except Exception:
                self.device = "unknown"
            self.warmup_s = time.perf_counter() - t0
            self.ready = True
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.ready = False

    def dispatch(self, msg: dict) -> dict:
        cmd = msg.get("cmd")
        if cmd == "health":
            return {
                "ok": True,
                "ready": bool(self.ready),
                "weights": self.default_weights,
                "device": self.device,
                "half": self.half,
                "warmup_s": round(self.warmup_s, 3),
                "code_fingerprint": self.code_fingerprint,
                "error": self.error,
            }

        if cmd == "infer_image":
            t0 = time.perf_counter()
            rgb_path = Path(msg["rgb_path"]).resolve(strict=True)
            cfg_path = msg.get("config")
            if cfg_path is None and msg.get("binding"):
                bundle = HandeyeBundle(msg["binding"])
                if isinstance(getattr(bundle, "settings", None), dict):
                    rel_cfg = bundle.settings.get("config_file")
                    if rel_cfg:
                        cfg_path = str(ROOT / rel_cfg)
            cfg = load_config(cfg_path or str(self.default_config_path))
            if msg.get("roi") is not None:
                cfg["wire"]["auto"]["roi_xyxy"] = msg["roi"]
            image = cv2.imread(str(rgb_path))
            if image is None:
                return {"ok": False, "error": f"无法读取RGB图像: {rgb_path}"}
            with self._lock:
                rec = AutomaticWireRecognizer(cfg)
                if cfg.get_path("wire.auto.method", "line_prompts") == "yolo_seg":
                    weights = self._resolve_weights(cfg)
                    rec.yolo_seg_model = self._get_or_load_model(weights, cfg)
                t_rec0 = time.perf_counter()
                result = rec.recognize(image)
                recognize_s = time.perf_counter() - t_rec0
                token = uuid.uuid4().hex[:16]
                if len(self._pending_infer) >= 2:
                    oldest = next(iter(self._pending_infer))
                    self._pending_infer.pop(oldest, None)
                self._pending_infer[token] = (str(rgb_path), result, recognize_s)
            return {
                "ok": True,
                "infer_token": token,
                "recognize_s": recognize_s,
                "total_s": time.perf_counter() - t0,
            }

        if cmd in ("recognize", "finalize_recognize"):
            t0 = time.perf_counter()
            with self._lock:
                bundle = HandeyeBundle(msg["binding"])
                center_height_mm = msg.get("center_height_mm")
                base_z_offset_mm = float(msg.get("base_z_offset_mm") or 0.0)
                t_br_init0 = time.perf_counter()
                bridge = WireHandeyeBridge(
                    bundle,
                    msg["snapshot"],
                    center_height_m=None if center_height_mm is None else float(center_height_mm) / 1000.0,
                    support_relation_confirmed=bool(msg.get("support_relation_confirmed", False)),
                    installation_confirmed=bool(msg.get("same_installation_confirmed", False)),
                    tool_file=msg.get("tool"),
                    base_z_offset_m=base_z_offset_mm / 1000.0,
                    fixed_plane_file=msg.get("fixed_plane"),
                    defer_depth_plane=True,
                )
                bridge_init_s = time.perf_counter() - t_br_init0
                cfg_path = msg.get("config")
                if cfg_path is None and isinstance(getattr(bundle, "settings", None), dict):
                    rel_cfg = bundle.settings.get("config_file")
                    if rel_cfg:
                        cfg_path = str(ROOT / rel_cfg)
                cfg = load_config(cfg_path)
                cfg["camera"]["serial"] = bundle.camera["serial"]
                if msg.get("roi") is not None:
                    cfg["wire"]["auto"]["roi_xyxy"] = msg["roi"]

                cached = None
                token = msg.get("infer_token")
                if cmd == "finalize_recognize" and token:
                    item = self._pending_infer.pop(str(token), None)
                    expected_rgb = str((bridge.snapshot / "capture/rgb.png").resolve())
                    if item is not None and item[0] == expected_rgb:
                        cached = item

                if cached is not None:
                    _, result, recognize_s = cached
                    infer_reused = True
                else:
                    rec = AutomaticWireRecognizer(cfg)
                    if cfg.get_path("wire.auto.method", "line_prompts") == "yolo_seg":
                        weights = self._resolve_weights(cfg)
                        rec.yolo_seg_model = self._get_or_load_model(weights, cfg)
                    t_rec0 = time.perf_counter()
                    result = rec.recognize(bridge.image)
                    recognize_s = time.perf_counter() - t_rec0
                    infer_reused = False

                t_pol0 = time.perf_counter()
                boundaries = dict(result.automation.get("terminal_boundary_suggestions", {}))
                boundaries.update(dict(result.automation.get("yolo_auto_boundaries", {})))
                for name, x, y in msg.get("boundary", []):
                    boundaries[name] = [float(x), float(y)]
                apply_grasp_policy(result, cfg, boundaries)
                for pt in msg.get("boundary_point", []):
                    confirm_body_boundary(result, pt, cfg)
                policy_s = time.perf_counter() - t_pol0

                t_br0 = time.perf_counter()
                bridge.apply(result, cfg)
                bridge_s = time.perf_counter() - t_br0

                out = msg.get("out")
                if not out:
                    from datetime import datetime
                    out = str(ROOT / "output/wire_grasp" / datetime.now().strftime("recognition_%Y%m%d_%H%M%S_%f"))
                result.automation["timing_ms"] = {
                    "bridge_init_ms": round(bridge_init_s * 1000.0, 1),
                    "recognize_ms": round(recognize_s * 1000.0, 1),
                    "policy_ms": round(policy_s * 1000.0, 1),
                    "bridge_apply_ms": round(bridge_s * 1000.0, 1),
                    "infer_reused": infer_reused,
                }
                t_sv0 = time.perf_counter()
                saved = save_result(result, out, source_rgb_path=bridge.snapshot / "capture/rgb.png")
                save_s = time.perf_counter() - t_sv0

                ready_plans = [
                    {
                        "candidate_id": p.get("candidate_id"),
                        "status": p.get("status"),
                        "grasp_base_m": p.get("grasp_base_m"),
                        "readiness_blockers": p.get("readiness_blockers", []),
                    }
                    for p in result.grasp_plans
                ]
                total_s = time.perf_counter() - t0
                reply = {
                    "ok": True,
                    "saved": str(saved),
                    "ready_plans": ready_plans,
                    "infer_reused": infer_reused,
                    "timing_s": {
                        "total_s": total_s,
                        "bridge_init_s": bridge_init_s,
                        "recognize_s": recognize_s,
                        "policy_s": policy_s,
                        "bridge_s": bridge_s,
                        "save_s": save_s,
                    },
                }
                if msg.get("select_candidate"):
                    from arm.moveit_wire_adapter import select_best_auto_candidate, select_grasp_plan
                    rec_dict = result.to_dict()
                    override_id = msg.get("candidate_id") or None
                    if override_id:
                        plan = select_grasp_plan(rec_dict, override_id)
                        blockers = plan.get("readiness_blockers", [])
                        if blockers:
                            return {"ok": False, "error": f"指定候选 {override_id} 存在阻断: {blockers}"}
                        reply["chosen_id"] = override_id
                        reply["selection_meta"] = {
                            "candidate_id": override_id,
                            "stage": "manual_override",
                            "grasp_base_m": plan.get("grasp_base_m"),
                        }
                    else:
                        _, _, meta = select_best_auto_candidate(rec_dict)
                        reply["chosen_id"] = meta["candidate_id"]
                        reply["selection_meta"] = meta
                if not msg.get("quiet", False):
                    reply["result_dict"] = result.to_dict()
                return reply

        if cmd == "shutdown":
            self.stop.set()
            return {"ok": True}
        return {"ok": False, "error": f"unknown cmd {cmd}"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/gemini305_yolo_seg.yaml")
    p.add_argument("--socket", default=daemon_ipc.sock_path("ORBBEC_YOLO_DAEMON_SOCK", daemon_ipc.YOLO_SOCK))
    args = p.parse_args(argv)

    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    service = YoloRecognitionService(args.config)
    server = daemon_ipc.JsonUnixServer(args.socket, service.dispatch)
    server.serve_in_thread()
    signal.signal(signal.SIGTERM, lambda *_: service.stop.set())
    print(
        f"yolo_daemon 就绪 socket={args.socket} ready={service.ready} warmup_s={service.warmup_s:.2f}",
        flush=True,
    )
    try:
        while not service.stop.wait(0.2):
            pass
    except KeyboardInterrupt:
        service.stop.set()
    finally:
        server.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
