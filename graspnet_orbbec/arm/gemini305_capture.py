#!/usr/bin/env python3
"""Orbbec Gemini 305 停稳快照采集（SDK v2.10+ AlignFilter 软件对齐到原始畸变 RGB）。"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import time
import json

import cv2
import numpy as np


def _import_ob():
    try:
        import pyorbbecsdk as ob

        if hasattr(ob, "get_version_major") and int(ob.get_version_major()) >= 2:
            return ob
    except ImportError:
        pass
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from capture.sdk_v2 import import_sdk_v2

    return import_sdk_v2()


def _check_sdk_version(ob) -> str:
    major = int(ob.get_version_major()) if hasattr(ob, "get_version_major") else 0
    minor = int(ob.get_version_minor()) if hasattr(ob, "get_version_minor") else 0
    patch = int(ob.get_version_patch()) if hasattr(ob, "get_version_patch") else 0
    if (major, minor) < (2, 10):
        raise RuntimeError(
            f"Gemini 305 需要 Orbbec SDK >= 2.10（当前 {major}.{minor}.{patch}）；请使用 /home/ning/Yolo/.venv"
        )
    return f"{major}.{minor}.{patch}"


def _color_format(ob, name: str):
    mapping = {
        "MJPG": ob.OBFormat.MJPG,
        "RGB": ob.OBFormat.RGB,
        "BGR": ob.OBFormat.BGR,
        "YUYV": ob.OBFormat.YUYV,
        "UYVY": ob.OBFormat.UYVY,
    }
    if name not in mapping:
        raise RuntimeError("Supported color formats: MJPG RGB BGR YUYV UYVY")
    return mapping[name]


def _depth_format(ob, name: str):
    mapping = {
        "Y16": ob.OBFormat.Y16,
        "Y11": ob.OBFormat.Y11,
        "Y12": ob.OBFormat.Y12,
        "Y14": ob.OBFormat.Y14,
    }
    if name not in mapping:
        raise RuntimeError("Supported depth formats: Y16 Y11 Y12 Y14")
    return mapping[name]


def _within_receive_window(color_time: int, depth_time: int, max_delta: int) -> bool:
    if not color_time or not depth_time:
        return False
    return abs(int(color_time) - int(depth_time)) <= int(max_delta)


def _sdk_transform(ob, extrinsic) -> np.ndarray:
    """用 SDK transformation3dto3d 校验单位(mm->m)、方向和刚体性。"""
    origin = ob.OBPoint3f(0.0, 0.0, 1000.0)
    mapped = ob.transformation3dto3d(origin, extrinsic)
    offset = np.array([mapped.x, mapped.y, mapped.z], dtype=float)
    t = np.eye(4, dtype=float)
    for axis in range(3):
        basis = ob.OBPoint3f(
            1000.0 if axis == 0 else 0.0,
            1000.0 if axis == 1 else 0.0,
            2000.0 if axis == 2 else 1000.0,
        )
        m = ob.transformation3dto3d(basis, extrinsic)
        end = np.array([m.x, m.y, m.z], dtype=float)
        t[:3, axis] = (end - offset) / 1000.0
    t[:3, 3] = (offset - 1000.0 * t[:3, 2]) * 0.001
    r = t[:3, :3]
    if (
        not np.isfinite(t).all()
        or np.linalg.norm(r.T @ r - np.eye(3)) > 1e-4
        or abs(np.linalg.det(r) - 1.0) > 1e-4
    ):
        raise RuntimeError("SDK extrinsic is not a rigid transform")
    return t


def _verify_extrinsic(ob, color_profile, depth_profile):
    ext_dc = depth_profile.get_extrinsic_to(color_profile)
    ext_cd = color_profile.get_extrinsic_to(depth_profile)
    t = _sdk_transform(ob, ext_dc)
    reverse = _sdk_transform(ob, ext_cd)
    if np.linalg.norm(t @ reverse - np.eye(4)) > 1e-4:
        raise RuntimeError("Extrinsic inverse verification failed")
    rot_mat = np.asarray(ext_dc.rot, dtype=float).reshape(3, 3)
    trans_mm = np.asarray(ext_dc.transform, dtype=float).reshape(3)
    row_error = float(np.sum(np.abs(rot_mat - t[:3, :3])))
    col_error = float(np.sum(np.abs(rot_mat.T - t[:3, :3])))
    translation_error = float(np.sum(np.abs(trans_mm * 0.001 - t[:3, 3])))
    if min(row_error, col_error) > 1e-4 or translation_error > 1e-5:
        raise RuntimeError("SDK helper/profile extrinsic mismatch")
    return t, rot_mat.ravel().tolist(), trans_mm.tolist(), row_error, col_error, translation_error


def _decode_color(ob, frame, requested_format):
    w, h = int(frame.get_width()), int(frame.get_height())
    raw = np.asanyarray(frame.get_data())
    fmt = frame.get_format()
    if fmt == ob.OBFormat.MJPG or requested_format == ob.OBFormat.MJPG:
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    elif fmt == ob.OBFormat.RGB:
        if raw.size != w * h * 3:
            raise RuntimeError("Unexpected RGB buffer size")
        image = cv2.cvtColor(raw.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
    elif fmt == ob.OBFormat.BGR:
        if raw.size != w * h * 3:
            raise RuntimeError("Unexpected BGR buffer size")
        image = raw.reshape(h, w, 3).copy()
    elif fmt == ob.OBFormat.YUYV:
        if raw.size != w * h * 2:
            raise RuntimeError("Unexpected YUYV buffer size")
        image = cv2.cvtColor(raw.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2)
    elif fmt == ob.OBFormat.UYVY:
        if raw.size != w * h * 2:
            raise RuntimeError("Unexpected UYVY buffer size")
        image = cv2.cvtColor(raw.reshape(h, w, 2), cv2.COLOR_YUV2BGR_UYVY)
    else:
        raise RuntimeError(f"Unsupported actual color format: {fmt}")
    if image is None or image.shape[1] != w or image.shape[0] != h:
        raise RuntimeError("RGB decode failed")
    return image


def _decode_aligned_depth(ob, depth_frame, color_profile):
    w, h = int(depth_frame.get_width()), int(depth_frame.get_height())
    ck = color_profile.get_intrinsic()
    cd = color_profile.get_distortion()
    if w != int(ck.width) or h != int(ck.height):
        raise RuntimeError(f"Aligned depth size {w}x{h} != RGB {ck.width}x{ck.height}")
    if depth_frame.get_format() != ob.OBFormat.Y16:
        raise RuntimeError(f"Aligned depth format must be Y16, got {depth_frame.get_format()}")
    scale = float(depth_frame.get_depth_scale())
    if not math.isfinite(scale) or scale <= 0:
        raise RuntimeError(f"Invalid depth scale: {scale}")

    sp = depth_frame.get_stream_profile().as_video_stream_profile()
    ak = sp.get_intrinsic()
    ad = sp.get_distortion()
    if (
        int(ak.width) != int(ck.width)
        or int(ak.height) != int(ck.height)
        or max(
            abs(float(ak.fx) - float(ck.fx)),
            abs(float(ak.fy) - float(ck.fy)),
            abs(float(ak.cx) - float(ck.cx)),
            abs(float(ak.cy) - float(ck.cy)),
        )
        > 1e-4
    ):
        raise RuntimeError("Aligned depth intrinsics do not match RGB stream intrinsics")
    if (
        max(
            abs(float(ad.k1) - float(cd.k1)),
            abs(float(ad.k2) - float(cd.k2)),
            abs(float(ad.p1) - float(cd.p1)),
            abs(float(ad.p2) - float(cd.p2)),
            abs(float(ad.k3) - float(cd.k3)),
            abs(float(ad.k4) - float(cd.k4)),
            abs(float(ad.k5) - float(cd.k5)),
            abs(float(ad.k6) - float(cd.k6)),
        )
        > 1e-4
    ):
        raise RuntimeError("Aligned depth distortion does not match RGB TargetDistortion=1.0")

    raw_bytes = bytes(depth_frame.get_data())
    if len(raw_bytes) != w * h * 2:
        raise RuntimeError("Aligned depth buffer size mismatch")
    arr = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(h, w).copy()
    return arr, scale, sp


def _stream_dict(profile, *, source="orbbec_sdk_stream_profile", image_mode="raw_distorted"):
    k = profile.get_intrinsic()
    d = profile.get_distortion()
    if int(k.width) != int(profile.get_width()) or int(k.height) != int(profile.get_height()) or k.fx <= 0 or k.fy <= 0:
        raise RuntimeError("Intrinsic/profile mismatch")
    return {
        "source": source,
        "model": "brown_conrady",
        "image_mode": image_mode,
        "width": int(k.width),
        "height": int(k.height),
        "K": [[float(k.fx), 0.0, float(k.cx)], [0.0, float(k.fy), float(k.cy)], [0.0, 0.0, 1.0]],
        "D": [float(d.k1), float(d.k2), float(d.p1), float(d.p2), float(d.k3), float(d.k4), float(d.k5), float(d.k6)],
        "fps": int(profile.get_fps()),
        "format_enum": int(profile.get_format().value),
    }


def _frame_metadata(frame) -> dict:
    return {
        "index": str(frame.get_index()),
        "device_timestamp_us": str(frame.get_timestamp_us()),
        "host_receive_timestamp_us": str(frame.get_system_timestamp_us()),
    }


def _read_device_properties(ob, device) -> dict:
    prop_ids = (
        ob.OBPropertyID.OB_PROP_COLOR_MIRROR_BOOL,
        ob.OBPropertyID.OB_PROP_COLOR_FLIP_BOOL,
        ob.OBPropertyID.OB_PROP_DEPTH_MIRROR_BOOL,
        ob.OBPropertyID.OB_PROP_DEPTH_FLIP_BOOL,
        ob.OBPropertyID.OB_PROP_HARDWARE_DISTORTION_SWITCH_BOOL,
    )
    props = {}
    for prop in prop_ids:
        key = f"property_{int(prop.value)}"
        if device.is_property_supported(prop, ob.OBPermissionType.PERMISSION_READ):
            val = int(bool(device.get_bool_property(prop)))
            props[key] = val
            if prop != ob.OBPropertyID.OB_PROP_HARDWARE_DISTORTION_SWITCH_BOOL and val != 0:
                raise RuntimeError(f"Mirror/flip property {key} is enabled ({val}); refusing non-raw frame")
        else:
            props[key] = "unsupported_unknown"
    return props


def _pipeline_rgb_checks(pipeline, color_profile):
    try:
        params = pipeline.get_camera_param()
        k = color_profile.get_intrinsic()
        rgb = params.rgb_intrinsic
        same_rgb = (
            int(rgb.width) == int(k.width)
            and int(rgb.height) == int(k.height)
            and abs(float(rgb.fx) - float(k.fx)) < 1e-5
            and abs(float(rgb.fy) - float(k.fy)) < 1e-5
            and abs(float(rgb.cx) - float(k.cx)) < 1e-5
            and abs(float(rgb.cy) - float(k.cy)) < 1e-5
        )
        return int(bool(params.is_mirrored)), int(bool(same_rgb))
    except Exception:
        return "unsupported_unknown", "unsupported_unknown"


def _query_device(ob, serial: str):
    if sys.platform.startswith("linux") and not Path("/dev/bus/usb").exists():
        raise RuntimeError("USB device nodes unavailable in this environment")
    ob.Context.set_logger_level(ob.OBLogLevel.ERROR)
    context = ob.Context()
    devices = context.query_devices()
    count = int(devices.get_count())
    if count == 0:
        raise RuntimeError("No Orbbec device found")
    for idx in range(count):
        candidate = devices.get_device_by_index(idx)
        info = candidate.get_device_info()
        if info.get_serial_number() == serial:
            return context, candidate
    raise RuntimeError(f"Configured serial number not found: {serial}")


DEFAULT_G305_AE_REFERENCE = 0
DEFAULT_G305_IR_BRIGHTNESS = 50


def _env_optional_int(name: str):
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return None
    return int(str(raw).strip())


def resolve_exposure_settings(
    ae_reference: int | None = None,
    ir_brightness: int | None = None,
    color_blc: int | None = None,
) -> dict:
    """解析 Gemini 305 共传感器曝光控制参数（显式参数 > 环境变量 > 实测默认值）。

    Gemini 305 彩色与左目深度共用传感器：开启深度后固件默认按 IR 亮度目标
    (OB_PROP_IR_BRIGHTNESS_INT=90) 驱动共用 AE，在 17~20 cm 近距白板/白夹具下极易过曝；
    将其降至 50 可在保持自动曝光与 ~90% 深度有效率的同时消除高光过曝。
    """
    if ae_reference is None:
        env_ref = _env_optional_int("ORBBEC_G305_AE_REFERENCE")
        ae_reference = DEFAULT_G305_AE_REFERENCE if env_ref is None else env_ref
    if ir_brightness is None:
        env_irb = _env_optional_int("ORBBEC_G305_IR_BRIGHTNESS")
        ir_brightness = DEFAULT_G305_IR_BRIGHTNESS if env_irb is None else env_irb
    if color_blc is None:
        color_blc = _env_optional_int("ORBBEC_G305_COLOR_BLC")
    return {
        "ae_reference": int(ae_reference),
        "ir_brightness": int(ir_brightness),
        "color_blc": None if color_blc is None else int(color_blc),
    }


def apply_exposure_settings(
    ob,
    device,
    *,
    ae_reference: int | None = None,
    ir_brightness: int | None = None,
    color_blc: int | None = None,
) -> tuple[dict, list[tuple[object, str, object]]]:
    """在开流后应用 Gemini 305 自动曝光联动参数，并返回 (生效信息, 退出恢复列表)。"""
    target = resolve_exposure_settings(
        ae_reference=ae_reference,
        ir_brightness=ir_brightness,
        color_blc=color_blc,
    )
    rw = ob.OBPermissionType.PERMISSION_READ_WRITE
    applied: dict = {"requested": dict(target), "applied": {}}
    restore: list[tuple[object, str, object]] = []

    def _set_bool(attr: str, value: bool) -> None:
        prop_id = getattr(ob.OBPropertyID, attr, None)
        if prop_id is None:
            return
        try:
            if device.is_property_supported(prop_id, rw):
                prev = bool(device.get_bool_property(prop_id))
                restore.append((prop_id, "bool", prev))
                device.set_bool_property(prop_id, bool(value))
                applied["applied"][attr] = bool(device.get_bool_property(prop_id))
        except Exception as exc:
            applied["applied"][attr] = f"error:{exc}"

    def _set_int(attr: str, value: int) -> None:
        prop_id = getattr(ob.OBPropertyID, attr, None)
        if prop_id is None:
            return
        try:
            if device.is_property_supported(prop_id, rw):
                prev = int(device.get_int_property(prop_id))
                clamped = int(value)
                try:
                    rng = device.get_int_property_range(prop_id)
                    clamped = max(int(rng.min), min(int(rng.max), clamped))
                except Exception:
                    pass
                restore.append((prop_id, "int", prev))
                device.set_int_property(prop_id, clamped)
                applied["applied"][attr] = int(device.get_int_property(prop_id))
        except Exception as exc:
            applied["applied"][attr] = f"error:{exc}"

    _set_bool("OB_PROP_COLOR_AUTO_EXPOSURE_BOOL", True)
    _set_bool("OB_PROP_DEPTH_AUTO_EXPOSURE_BOOL", True)
    _set_int("OB_PROP_DEVICE_AE_REFERENCE_INT", target["ae_reference"])
    if target["ae_reference"] == 0:
        _set_int("OB_PROP_IR_BRIGHTNESS_INT", target["ir_brightness"])
    if target["color_blc"] is not None:
        _set_int("OB_PROP_COLOR_BACKLIGHT_COMPENSATION_INT", target["color_blc"])
    return applied, restore


def restore_device_properties(device, restore_records: list[tuple[object, str, object]]) -> None:
    """按逆序恢复采集前保存的设备属性。"""
    for prop_id, kind, prev in reversed(restore_records):
        try:
            if kind == "int":
                device.set_int_property(prop_id, int(prev))
            elif kind == "bool":
                device.set_bool_property(prop_id, bool(prev))
        except Exception:
            pass


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_capture(mode: str, args: list[str]) -> int:
    ob = _import_ob()
    sdk_ver = _check_sdk_version(ob)
    smoke = mode == "--smoke-capture"
    stationary_unsynced = mode == "--capture-stationary-unsynced"
    output = Path(args[0])
    serial = args[1]
    rgb_w, rgb_h, rgb_fps = int(args[2]), int(args[3]), int(args[4])
    rgb_fmt_name = args[5]
    depth_w, depth_h, depth_fps = int(args[6]), int(args[7]), int(args[8])
    depth_fmt_name = args[9]
    threshold_us = int(args[10])
    policy_arg = args[11]

    if min(rgb_w, rgb_h, rgb_fps, depth_w, depth_h, depth_fps, threshold_us) <= 0:
        raise RuntimeError("Profile values and timestamp threshold must be positive integers")
    expected_policy = "camera_only" if smoke else "stationary"
    if policy_arg != expected_policy:
        raise RuntimeError("Use camera_only for smoke tests or stationary for stationary capture policy")
    if output.exists():
        raise RuntimeError(f"Refusing to overwrite capture directory: {output}")

    color_fmt = _color_format(ob, rgb_fmt_name)
    depth_fmt = _depth_format(ob, depth_fmt_name)
    _ctx, device = _query_device(ob, serial=serial)

    # 采集期间确保投射器开启（若设备支持），退出时恢复原状态
    laser_prop = None
    laser_prev = None
    laser_is_int = False
    rw = ob.OBPermissionType.PERMISSION_READ_WRITE
    int_id = getattr(ob.OBPropertyID, "OB_PROP_LASER_CONTROL_INT", None)
    bool_id = getattr(ob.OBPropertyID, "OB_PROP_LASER_BOOL", None)
    try:
        if int_id is not None and device.is_property_supported(int_id, rw):
            laser_prev = int(device.get_int_property(int_id))
            laser_prop = int_id
            laser_is_int = True
            device.set_int_property(int_id, 1)
        elif bool_id is not None and device.is_property_supported(bool_id, rw):
            laser_prev = bool(device.get_bool_property(bool_id))
            laser_prop = bool_id
            laser_is_int = False
            device.set_bool_property(bool_id, True)
    except Exception:
        laser_prop = None

    pipeline = ob.Pipeline(device)
    color_profile = pipeline.get_stream_profile_list(
        ob.OBSensorType.COLOR_SENSOR
    ).get_video_stream_profile(rgb_w, rgb_h, color_fmt, rgb_fps)
    depth_profile = pipeline.get_stream_profile_list(
        ob.OBSensorType.DEPTH_SENSOR
    ).get_video_stream_profile(depth_w, depth_h, depth_fmt, depth_fps)

    config = ob.Config()
    config.enable_stream(color_profile)
    config.enable_stream(depth_profile)
    config.set_align_mode(ob.OBAlignMode.DISABLE)
    config.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
    if not smoke and not stationary_unsynced:
        pipeline.enable_frame_sync()

    align_filter = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
    align_filter.set_match_target_resolution(True)
    align_filter.set_config_value("TargetDistortion", 1.0)
    align_filter.set_config_value("GapFillCopy", 0.0)

    pipeline.start(config)
    exp_info: dict = {}
    exp_restore: list[tuple[object, str, object]] = []
    try:
        exp_info, exp_restore = apply_exposure_settings(ob, device)
        t_rgb_depth, raw_rot, raw_trans_mm, row_err, col_err, trans_err = _verify_extrinsic(
            ob, color_profile, depth_profile
        )
        start = time.monotonic()
        warmup_s = 0.8 if smoke else 1.3
        cf_raw = df_raw = cf_aligned = df_aligned = None
        delta_us = 0.0
        while time.monotonic() - start < 10.0:
            frames = pipeline.wait_for_frames(500)
            if frames is None or time.monotonic() - start < warmup_s:
                continue
            cf_cand, df_cand = frames.get_color_frame(), frames.get_depth_frame()
            if cf_cand is None or df_cand is None:
                continue
            if stationary_unsynced:
                if not _within_receive_window(
                    cf_cand.get_system_timestamp_us(), df_cand.get_system_timestamp_us(), threshold_us
                ):
                    continue
            elif not smoke:
                if not cf_cand.get_timestamp_us() or not df_cand.get_timestamp_us():
                    continue
                delta_us = abs(float(cf_cand.get_timestamp_us()) - float(df_cand.get_timestamp_us()))
                if delta_us > threshold_us:
                    continue

            aligned_obj = align_filter.process(frames)
            if aligned_obj is None:
                continue
            aligned_set = aligned_obj.as_frame_set() if hasattr(aligned_obj, "as_frame_set") else aligned_obj
            df_al = aligned_set.get_depth_frame()
            cf_al = aligned_set.get_color_frame() or cf_cand
            if df_al is None or cf_al is None:
                continue
            depth_arr, depth_scale, aligned_profile = _decode_aligned_depth(ob, df_al, color_profile)
            if int((depth_arr > 0).sum()) < 1000:
                continue
            cf_raw, df_raw, cf_aligned, df_aligned = cf_cand, df_cand, cf_al, df_al
            break

        if cf_raw is None or df_raw is None or df_aligned is None:
            raise RuntimeError("No complete valid RGB + SDK-aligned Depth pair within 10 seconds")
        if cf_raw.get_timestamp_us() and df_raw.get_timestamp_us():
            delta_us = abs(float(cf_raw.get_timestamp_us()) - float(df_raw.get_timestamp_us()))

        rgb_image = _decode_color(ob, cf_aligned, color_fmt)
        is_mirrored, same_rgb = _pipeline_rgb_checks(pipeline, color_profile)
        dev_props = _read_device_properties(ob, device)
        info = device.get_device_info()
    finally:
        try:
            restore_device_properties(device, exp_restore)
        finally:
            try:
                pipeline.stop()
            finally:
                if laser_prop is not None and laser_prev is not None:
                    try:
                        if laser_is_int:
                            device.set_int_property(laser_prop, int(laser_prev))
                        else:
                            device.set_bool_property(laser_prop, bool(laser_prev))
                    except Exception:
                        pass

    output.mkdir(parents=True, exist_ok=False)
    if not cv2.imwrite(str(output / "rgb.png"), rgb_image) or not cv2.imwrite(str(output / "depth.png"), depth_arr):
        raise RuntimeError("Image save failed")

    camera_doc = {
        "serial": info.get_serial_number(),
        "model": info.get_name(),
        "firmware": info.get_firmware_version(),
        "connection": info.get_connection_type(),
        "sdk_version": sdk_ver,
        "rgb": _stream_dict(color_profile, source="orbbec_sdk_stream_profile", image_mode="raw_distorted"),
        "depth": _stream_dict(
            aligned_profile,
            source="orbbec_sdk_align_filter_sw",
            image_mode="sdk_sw_aligned_to_raw_distorted_rgb",
        ),
        "raw_depth_stream": _stream_dict(
            depth_profile, source="orbbec_sdk_stream_profile", image_mode="raw_distorted"
        ),
        "capture_pixel_processing": {
            "align_mode": "sdk_v2_align_filter_sw_color_target_distortion",
            "align_filter": {
                "align_to": "COLOR_STREAM",
                "TargetDistortion": 1.0,
                "MatchTargetRes": 1.0,
                "GapFillCopy": 0.0,
            },
            "rgb_decode": "MJPG_imdecode_BGR" if color_fmt == ob.OBFormat.MJPG else f"{rgb_fmt_name}_to_BGR",
            "software_crop_resize_mirror_flip_undistort": "none",
        },
        "pipeline_parameter_image_is_mirrored": is_mirrored,
        "pipeline_rgb_intrinsics_match_stream": same_rgb,
        "geometry_verified": False,
        "geometry_evidence": "SDK v2 AlignFilter TargetDistortion=1.0 aligned depth exported without image crop/resize",
        "depth_geometry": "sdk_sw_aligned_to_raw_distorted_rgb",
        "device_geometry_properties": dev_props,
        "T_rgb_depth": t_rgb_depth.tolist(),
        "extrinsic_translation_unit": "m",
        "extrinsic_construction": "SDK transformation3dto3d positive-Z anchor and basis; profile cross-check; inverse cross-check",
        "profile_rotation_row_major_error": row_err,
        "profile_rotation_column_major_error": col_err,
        "profile_translation_error_m": trans_err,
        "raw_profile_extrinsic_rot": raw_rot,
        "raw_profile_extrinsic_trans_mm": raw_trans_mm,
    }
    _write_json(output / "camera.json", camera_doc)

    host_delta = abs(float(cf_raw.get_system_timestamp_us()) - float(df_raw.get_system_timestamp_us()))
    frames_doc = {
        "rgb": _frame_metadata(cf_raw),
        "depth": _frame_metadata(df_raw),
        "aligned_depth": _frame_metadata(df_aligned),
        "rgb_actual_format_enum": int(cf_raw.get_format().value),
        "depth_requested_format_enum": int(depth_fmt.value),
        "depth_actual_format_enum": int(df_aligned.get_format().value),
        "device_timestamp_delta_us": delta_us if (cf_raw.get_timestamp_us() and df_raw.get_timestamp_us()) else "unavailable",
        "device_clock_relationship": "unverified; numerical device timestamp difference does not establish exposure synchronization",
        "host_receive_timestamp_delta_us": host_delta,
        "pair_filter_clock": "none_smoke_only"
        if smoke
        else ("host_receive_not_exposure" if stationary_unsynced else "device_sdk_sync_requested"),
        "pair_filter_threshold_us": threshold_us,
        "depth_scale_mm_per_unit": depth_scale,
        "depth_aligned_to_rgb": True,
        "target_distortion": True,
        "nonzero_aligned_depth_pixels": int((depth_arr > 0).sum()),
        "frame_sync": "not_requested_explicit_unsynchronized_mode; no exposure synchronization guarantee"
        if (smoke or stationary_unsynced)
        else "SDK enable_frame_sync requested; hardware synchronization and clock equivalence unverified",
        "robot_pairing": "unpaired_camera_smoke_test; no robot pose collected"
        if smoke
        else "pending_stationary_feedback_verification_by_collector; no hardware timestamp synchronization",
        "exposure_control": exp_info,
    }
    _write_json(output / "frames.json", frames_doc)
    (output / "COMPLETE").write_text("RGB and SDK SW-aligned Depth saved\n", encoding="utf-8")
    print(f"Saved {output}")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 13 and argv[0] in ("--capture", "--capture-stationary-unsynced", "--smoke-capture"):
        return run_capture(argv[0], argv[1:])
    print(
        "Usage: gemini305_capture.py --capture|--capture-stationary-unsynced|--smoke-capture "
        "NEW_DIR SERIAL RGB_W RGB_H RGB_FPS RGB_FORMAT DEPTH_W DEPTH_H DEPTH_FPS DEPTH_FORMAT MAX_PAIR_DELTA_US stationary|camera_only",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"{exc}", file=sys.stderr)
        raise SystemExit(1)
