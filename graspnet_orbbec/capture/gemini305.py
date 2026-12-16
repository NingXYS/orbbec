"""Orbbec Gemini 305 取流（PyOrbbecSDK v2.10+）。

强制使用 SDK AlignFilter（TargetDistortion=1.0, GapFillCopy=0.0）将原始深度软件对齐到
原始 Brown-Conrady 畸变彩色图像坐标系，并保留 0.1 mm 原始深度刻度（factor_depth=10000）。
"""

from __future__ import annotations

import logging
import time
from typing import Iterator, Optional

import numpy as np

from capture.color_convert import frame_to_bgr
from capture.sdk_v2 import import_sdk_v2
from capture.types import Extrinsics, Intrinsics, RGBDFrame
from capture.usb_detect import GEMINI_305_PID, ORBBEC_VID
from common.config import Config, load_config

LOGGER = logging.getLogger("graspnet_orbbec.capture.gemini305")

_LASER_OFF, _LASER_ON = 0, 1


def _fmt_name(fmt) -> str:
    return str(fmt).split(".")[-1].upper()


def _intrinsic_from_profile(profile) -> Intrinsics:
    intr = profile.get_intrinsic()
    dist_obj = profile.get_distortion()
    dist = np.array(
        [
            float(dist_obj.k1),
            float(dist_obj.k2),
            float(dist_obj.p1),
            float(dist_obj.p2),
            float(dist_obj.k3),
            float(dist_obj.k4),
            float(dist_obj.k5),
            float(dist_obj.k6),
        ],
        dtype=np.float64,
    )
    k = Intrinsics(
        fx=float(intr.fx),
        fy=float(intr.fy),
        cx=float(intr.cx),
        cy=float(intr.cy),
        width=int(intr.width),
        height=int(intr.height),
        distortion=dist,
    )
    if (
        k.width <= 0
        or k.height <= 0
        or k.fx <= 0
        or k.fy <= 0
        or not np.isfinite([k.fx, k.fy, k.cx, k.cy]).all()
        or not np.isfinite(dist).all()
    ):
        raise RuntimeError("Gemini 305 返回无效内参/畸变参数")
    return k


def _extrinsic_from_profiles(depth_profile, color_profile) -> Extrinsics:
    ext = depth_profile.get_extrinsic_to(color_profile)
    rot = np.asarray(ext.rot, dtype=np.float64).reshape(3, 3)
    trans = np.asarray(ext.transform, dtype=np.float64).reshape(3) * 0.001
    if (
        not np.isfinite(rot).all()
        or not np.isfinite(trans).all()
        or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-4)
        or abs(np.linalg.det(rot) - 1.0) > 1e-4
    ):
        raise RuntimeError("Gemini 305 depth→color 外参不是有效刚体变换")
    return Extrinsics(rotation=rot, translation=trans)


def _check_sdk_version(ob) -> str:
    if hasattr(ob, "get_version_major") and hasattr(ob, "get_version_minor"):
        major = int(ob.get_version_major())
        minor = int(ob.get_version_minor())
        patch = int(ob.get_version_patch()) if hasattr(ob, "get_version_patch") else 0
        if (major, minor) < (2, 10):
            raise RuntimeError(
                f"Gemini 305 需要 PyOrbbecSDK >= 2.10（当前 {major}.{minor}.{patch}）；"
                "请检查 /home/ning/Yolo/.venv 或 ORBBEC_SDK_V2_ROOT"
            )
        return f"{major}.{minor}.{patch}"
    return str(getattr(ob, "__version__", "2.x"))


def _check_device_geometry(device, ob) -> dict:
    props = {}
    checks = (
        ("color_mirror", "OB_PROP_COLOR_MIRROR_BOOL"),
        ("color_flip", "OB_PROP_COLOR_FLIP_BOOL"),
        ("depth_mirror", "OB_PROP_DEPTH_MIRROR_BOOL"),
        ("depth_flip", "OB_PROP_DEPTH_FLIP_BOOL"),
    )
    read_perm = ob.OBPermissionType.PERMISSION_READ
    for label, attr in checks:
        prop_id = getattr(ob.OBPropertyID, attr, None)
        if prop_id is None:
            props[label] = "unsupported"
            continue
        try:
            if device.is_property_supported(prop_id, read_perm):
                val = bool(device.get_bool_property(prop_id))
                props[label] = int(val)
                if val:
                    raise RuntimeError(f"Gemini 305 设备开启了 {attr}，拒绝使用非原始坐标系帧")
            else:
                props[label] = "unsupported"
        except RuntimeError:
            raise
        except Exception:
            props[label] = "unsupported"
    return props


class Gemini305Camera:
    """Gemini 305 统一取流接口（SDK AlignFilter 软件对齐到原始畸变彩色帧）。"""

    def __init__(self, cfg: Optional[Config] = None):
        self.cfg = cfg or load_config()
        self._ob = None
        self._ctx = None
        self._device = None
        self._pipeline = None
        self._align_filter = None
        self._opened = False
        self._color_k: Optional[Intrinsics] = None
        self._depth_k: Optional[Intrinsics] = None
        self._extra: Optional[Extrinsics] = None
        self._device_info: dict = {}
        self._profiles: dict = {}
        self._geometry_props: dict = {}
        self._laser_info: dict = {}
        self._laser_previous = None
        self._laser_property = None
        self._laser_is_int = False
        self._exposure_info: dict = {}
        self._exposure_restore: list[tuple[object, str, object]] = []
        self._target_distortion = bool(self.cfg.get_path("camera.target_distortion", True))
        self._last_pair: Optional[tuple[int, int]] = None

    def __enter__(self) -> "Gemini305Camera":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def device_info(self) -> dict:
        return dict(self._device_info)

    def _configure_laser(self, device, ob, enable: bool) -> dict:
        info = {"requested": bool(enable), "applied": None, "property": None}
        rw = ob.OBPermissionType.PERMISSION_READ_WRITE
        int_id = getattr(ob.OBPropertyID, "OB_PROP_LASER_CONTROL_INT", None)
        bool_id = getattr(ob.OBPropertyID, "OB_PROP_LASER_BOOL", None)
        try:
            if int_id is not None and device.is_property_supported(int_id, rw):
                self._laser_previous = int(device.get_int_property(int_id))
                self._laser_property = int_id
                self._laser_is_int = True
                target = _LASER_ON if enable else _LASER_OFF
                device.set_int_property(int_id, target)
                info["property"] = "OB_PROP_LASER_CONTROL_INT"
                info["applied"] = int(device.get_int_property(int_id))
                return info
        except Exception as exc:
            LOGGER.warning("设置 LASER_CONTROL_INT 失败: %s", exc)
        try:
            if bool_id is not None and device.is_property_supported(bool_id, rw):
                self._laser_previous = bool(device.get_bool_property(bool_id))
                self._laser_property = bool_id
                self._laser_is_int = False
                device.set_bool_property(bool_id, bool(enable))
                info["property"] = "OB_PROP_LASER_BOOL"
                info["applied"] = bool(device.get_bool_property(bool_id))
                return info
        except Exception as exc:
            LOGGER.warning("设置 LASER_BOOL 失败: %s", exc)
        return info

    def open(self) -> None:
        if self._opened:
            return
        align_mode = str(self.cfg.get_path("camera.align_mode", "SW")).upper()
        if align_mode != "SW":
            raise ValueError("Gemini 305 后端要求 camera.align_mode=SW（使用 SDK AlignFilter 软件对齐）")

        ob = import_sdk_v2()
        sdk_ver = _check_sdk_version(ob)
        self._ob = ob

        try:
            self._ctx = ob.Context()
            devices = self._ctx.query_devices()
            count = int(devices.get_count())
            if count <= 0:
                raise RuntimeError("未找到 Orbbec 设备。请检查 USB 与 udev 规则。")

            serial = str(self.cfg.get_path("camera.serial", "") or "")
            matches = []
            for i in range(count):
                candidate = devices.get_device_by_index(i)
                info = candidate.get_device_info()
                sn = info.get_serial_number() if hasattr(info, "get_serial_number") else ""
                pid = int(info.get_pid()) if hasattr(info, "get_pid") else 0
                if serial:
                    if sn == serial:
                        matches.append(candidate)
                elif pid == GEMINI_305_PID:
                    matches.append(candidate)

            if not serial and len(matches) > 1:
                raise RuntimeError("检测到多台 Gemini 305，请配置 camera.serial")
            if not matches:
                raise RuntimeError(f"未找到 Gemini 305（serial={serial or '未指定'}）")
            self._device = matches[0]
            info = self._device.get_device_info()
            self._device_info = {
                "name": info.get_name() if hasattr(info, "get_name") else "Orbbec Gemini 305",
                "pid": int(info.get_pid()) if hasattr(info, "get_pid") else GEMINI_305_PID,
                "vid": int(info.get_vid()) if hasattr(info, "get_vid") else ORBBEC_VID,
                "serial": info.get_serial_number() if hasattr(info, "get_serial_number") else "",
                "firmware": info.get_firmware_version() if hasattr(info, "get_firmware_version") else "",
                "sdk": sdk_ver,
            }
            self._geometry_props = _check_device_geometry(self._device, ob)
            self._laser_info = self._configure_laser(
                self._device, ob, bool(self.cfg.get_path("camera.laser", True))
            )

            pipeline = ob.Pipeline(self._device)
            cw = int(self.cfg.get_path("camera.color_width", 1280))
            ch = int(self.cfg.get_path("camera.color_height", 800))
            cfps = int(self.cfg.get_path("camera.color_fps", 30))
            cfmt_name = str(self.cfg.get_path("camera.color_format", "RGB")).upper()
            dw = int(self.cfg.get_path("camera.depth_width", 1280))
            dh = int(self.cfg.get_path("camera.depth_height", 800))
            dfps = int(self.cfg.get_path("camera.depth_fps", 30))
            dfmt_name = str(self.cfg.get_path("camera.depth_format", "Y16")).upper()

            color_profile = pipeline.get_stream_profile_list(
                ob.OBSensorType.COLOR_SENSOR
            ).get_video_stream_profile(cw, ch, getattr(ob.OBFormat, cfmt_name), cfps)
            depth_profile = pipeline.get_stream_profile_list(
                ob.OBSensorType.DEPTH_SENSOR
            ).get_video_stream_profile(dw, dh, getattr(ob.OBFormat, dfmt_name), dfps)

            self._color_k = _intrinsic_from_profile(color_profile)
            self._depth_k = _intrinsic_from_profile(depth_profile)
            self._extra = _extrinsic_from_profiles(depth_profile, color_profile)
            self._profiles = {
                "color": {"width": cw, "height": ch, "fps": cfps, "format": cfmt_name},
                "depth": {"width": dw, "height": dh, "fps": dfps, "format": dfmt_name},
            }

            config = ob.Config()
            config.enable_stream(color_profile)
            config.enable_stream(depth_profile)
            config.set_align_mode(ob.OBAlignMode.DISABLE)
            config.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)

            self._target_distortion = bool(self.cfg.get_path("camera.target_distortion", True))
            align_filter = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
            align_filter.set_match_target_resolution(True)
            align_filter.set_config_value("TargetDistortion", 1.0 if self._target_distortion else 0.0)
            align_filter.set_config_value("GapFillCopy", 0.0)
            self._align_filter = align_filter

            pipeline.start(config)
            self._pipeline = pipeline

            from arm.gemini305_capture import apply_exposure_settings

            ae_ref = self.cfg.get_path("camera.ae_reference", None)
            ir_bright = self.cfg.get_path("camera.ir_brightness", None)
            color_blc = self.cfg.get_path("camera.color_backlight_compensation", None)
            self._exposure_info, self._exposure_restore = apply_exposure_settings(
                ob,
                self._device,
                ae_reference=None if ae_ref is None else int(ae_ref),
                ir_brightness=None if ir_bright is None else int(ir_bright),
                color_blc=None if color_blc is None else int(color_blc),
            )

            startup_ms = int(self.cfg.get_path("camera.startup_timeout_ms", 10000))
            self.read(timeout_ms=startup_ms)
            for _ in range(int(self.cfg.get_path("camera.warmup_frames", 10))):
                self.read(timeout_ms=startup_ms)
            self._opened = True
            LOGGER.info(
                "Gemini 305 已打开 %s；AlignFilter SW TargetDistortion=%s",
                self._device_info,
                self._target_distortion,
            )
        except BaseException:
            self.close()
            raise

    def get_intrinsics(self) -> Intrinsics:
        if self._color_k is None:
            raise RuntimeError("相机未打开")
        return self._color_k

    def read(self, timeout_ms: Optional[int] = None) -> RGBDFrame:
        if self._pipeline is None or self._align_filter is None:
            raise RuntimeError("相机未打开")
        timeout_ms = int(timeout_ms if timeout_ms is not None else self.cfg.get_path("camera.timeout_ms", 2000))
        max_delta = float(self.cfg.get_path("camera.max_receive_delta_ms", 100))
        if timeout_ms <= 0 or not np.isfinite(max_delta) or max_delta <= 0:
            raise ValueError("Gemini 305 timeout_ms 和 max_receive_delta_ms 必须为正数")

        deadline = time.monotonic() + timeout_ms / 1000.0
        reason = "未收到完整 RGB-D 帧"
        while time.monotonic() < deadline:
            wait_ms = max(1, min(400, int((deadline - time.monotonic()) * 1000)))
            frames = self._pipeline.wait_for_frames(wait_ms)
            if frames is None:
                continue
            raw_depth = frames.get_depth_frame()
            raw_color = frames.get_color_frame()
            if raw_depth is None or raw_color is None:
                continue
            c_us = int(raw_color.get_system_timestamp_us())
            d_us = int(raw_depth.get_system_timestamp_us())
            delta_ms = abs(c_us - d_us) / 1000.0
            if c_us <= 0 or d_us <= 0 or delta_ms > max_delta:
                reason = f"RGB-D 主机接收差 {delta_ms:.1f} ms 超限"
                continue
            if self._last_pair is not None and (d_us <= self._last_pair[0] or c_us <= self._last_pair[1]):
                reason = "RGB 或深度帧尚未更新"
                continue

            aligned_obj = self._align_filter.process(frames)
            if aligned_obj is None:
                reason = "AlignFilter 返回空帧集"
                continue
            aligned_set = aligned_obj.as_frame_set() if hasattr(aligned_obj, "as_frame_set") else aligned_obj
            depth_frame = aligned_set.get_depth_frame()
            color_frame = aligned_set.get_color_frame() or raw_color
            if depth_frame is None or color_frame is None:
                reason = "AlignFilter 输出缺少彩色或深度帧"
                continue

            frame = self._decode_pair(depth_frame, color_frame)
            if not np.any(frame.depth_m > 0):
                reason = "有效深度全部为零，请检查遮挡、工作距离和激光发射器"
                continue
            frame.timestamp_ns = d_us * 1000
            frame.extra.update(
                {
                    "color_receive_timestamp_us": c_us,
                    "depth_receive_timestamp_us": d_us,
                    "receive_delta_ms": delta_ms,
                }
            )
            self._last_pair = (d_us, c_us)
            return frame
        raise TimeoutError(f"Gemini 305 取流超时：{reason}")

    def _decode_pair(self, depth, color) -> RGBDFrame:
        color_bgr = frame_to_bgr(color)
        if color_bgr is None:
            raise RuntimeError("Gemini 305 彩色帧解码失败")
        k = self.get_intrinsics()
        shape = (k.height, k.width)
        if color_bgr.shape[:2] != shape or (depth.get_height(), depth.get_width()) != shape:
            raise RuntimeError("Gemini 305 AlignFilter 输出尺寸与彩色内参不符，拒绝缩放深度图")
        if _fmt_name(depth.get_format()) != "Y16":
            raise RuntimeError(f"Gemini 305 需要 Y16 对齐深度，实际为 {depth.get_format()}")
        scale = float(depth.get_depth_scale())
        if not np.isfinite(scale) or scale <= 0:
            raise RuntimeError("Gemini 305 深度缩放系数无效")

        if hasattr(depth, "get_stream_profile"):
            sp = depth.get_stream_profile()
            if hasattr(sp, "as_video_stream_profile"):
                sp = sp.as_video_stream_profile()
            ak = sp.get_intrinsic()
            if (
                int(ak.width) != k.width
                or int(ak.height) != k.height
                or max(
                    abs(float(ak.fx) - k.fx),
                    abs(float(ak.fy) - k.fy),
                    abs(float(ak.cx) - k.cx),
                    abs(float(ak.cy) - k.cy),
                )
                > 1e-4
            ):
                raise RuntimeError("Gemini 305 对齐深度内参与彩色内参不一致")
            if self._target_distortion and k.distortion is not None:
                ad = sp.get_distortion()
                actual_dist = np.array(
                    [ad.k1, ad.k2, ad.p1, ad.p2, ad.k3, ad.k4, ad.k5, ad.k6],
                    dtype=np.float64,
                )
                if np.max(np.abs(actual_dist - k.distortion)) > 1e-4:
                    raise RuntimeError("Gemini 305 对齐深度畸变与 TargetDistortion=1.0 目标不一致")

        raw_data = depth.get_data()
        raw_bytes = raw_data if isinstance(raw_data, (bytes, bytearray, memoryview)) else bytes(raw_data)
        if len(raw_bytes) != k.width * k.height * 2:
            raise RuntimeError("Gemini 305 深度缓冲区长度异常")
        raw_u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(shape)
        depth_m = raw_u16.astype(np.float32) * (scale / 1000.0)
        zmin = float(self.cfg.get_path("camera.min_depth_m", 0.07))
        zmax = float(self.cfg.get_path("camera.max_depth_m", 1.50))
        valid = np.isfinite(depth_m) & (depth_m >= zmin) & (depth_m <= zmax)
        depth_m = np.where(valid, depth_m, 0.0).astype(np.float32)
        depth_u16 = np.where(valid, raw_u16, 0).astype(np.uint16)
        factor_depth = 1000.0 / scale

        return RGBDFrame(
            color_bgr=color_bgr,
            depth_u16=depth_u16,
            depth_m=depth_m,
            color_intrinsics=k,
            depth_intrinsics=self._depth_k,
            aligned=True,
            timestamp_ns=0,
            depth_scale=scale,
            depth_to_color=self._extra,
            backend="gemini305",
            extra={
                "device": self._device_info,
                "align_mode": "SW_ALIGN_FILTER",
                "target_distortion": self._target_distortion,
                "factor_depth": factor_depth,
                "depth_geometry": (
                    "sdk_sw_aligned_to_raw_distorted_rgb"
                    if self._target_distortion
                    else "sdk_sw_aligned_to_undistorted_rgb"
                ),
                "geometry_verified": False,
                "device_geometry_properties": dict(self._geometry_props),
                "profiles": dict(self._profiles),
                "laser": dict(self._laser_info),
                "exposure_control": dict(self._exposure_info),
                "depth_actual_format": "Y16",
            },
        )

    def frames(self) -> Iterator[RGBDFrame]:
        while True:
            yield self.read()

    def close(self) -> None:
        if self._device is not None and self._exposure_restore:
            try:
                from arm.gemini305_capture import restore_device_properties

                restore_device_properties(self._device, self._exposure_restore)
            except Exception as exc:
                LOGGER.warning("Gemini 305 恢复曝光属性失败: %s", exc)
        self._exposure_restore = []
        self._exposure_info = {}
        pipeline, self._pipeline = self._pipeline, None
        if pipeline is not None:
            try:
                pipeline.stop()
            except Exception as exc:
                LOGGER.warning("Gemini 305 停流异常: %s", exc)
        if self._device is not None and self._laser_previous is not None and self._laser_property is not None:
            try:
                if self._laser_is_int:
                    self._device.set_int_property(self._laser_property, int(self._laser_previous))
                else:
                    self._device.set_bool_property(self._laser_property, bool(self._laser_previous))
            except Exception as exc:
                LOGGER.warning("Gemini 305 恢复发射器开关失败: %s", exc)
        self._laser_previous = self._laser_property = None
        self._laser_is_int = False
        self._align_filter = None
        self._device = None
        self._ctx = None
        self._opened = False
        self._color_k = self._depth_k = self._extra = None
        self._last_pair = None
