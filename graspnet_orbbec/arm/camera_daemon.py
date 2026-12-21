#!/usr/bin/env python3
"""Gemini 305 常驻取流服务：开机预热一次，抓拍时直接取最新 SDK 软件对齐 RGB+深度。

输出的 camera.json / frames.json / COMPLETE 与 gemini305_capture.py 同一合同。
需用 SDK v2.10+ 解释器运行（/home/ning/Yolo/.venv/bin/python）。
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import daemon_ipc  # noqa: E402


class FrameSlot:
    """最新一帧（按需对齐）及单调序号。空闲时仅更新心跳，避免 30fps 软件对齐空转争抢 CPU。"""

    def __init__(self):
        self.cond = threading.Condition()
        self.seq = 0
        self.frame = None
        self.updated = 0.0
        self.error = None
        self._align_waiters = 0

    def needs_aligned(self) -> bool:
        with self.cond:
            return self.frame is None or self._align_waiters > 0

    def heartbeat(self) -> None:
        with self.cond:
            self.updated = time.monotonic()

    def put(self, frame):
        with self.cond:
            self.seq += 1
            self.frame, self.updated = frame, time.monotonic()
            self.cond.notify_all()

    def wait_newer(self, seq, timeout):
        with self.cond:
            self._align_waiters += 1
            try:
                self.cond.wait_for(lambda: self.seq > seq, timeout)
                return (self.seq, self.frame) if self.seq > seq else (None, None)
            finally:
                self._align_waiters = max(0, self._align_waiters - 1)


def write_snapshot(frame, out_dir: Path):
    """frame: dict(rgb, depth, camera_doc, frames_doc)；PNG 低压缩级别无损保存。"""
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise RuntimeError(f'Refusing to overwrite capture directory: {out_dir}')
    out_dir.mkdir(parents=True, exist_ok=False)
    params = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    if not cv2.imwrite(str(out_dir / 'rgb.png'), frame['rgb'], params) \
            or not cv2.imwrite(str(out_dir / 'depth.png'), frame['depth'], params):
        raise RuntimeError('Image save failed')
    from arm.gemini305_capture import _write_json
    _write_json(out_dir / 'camera.json', frame['camera_doc'])
    _write_json(out_dir / 'frames.json', frame['frames_doc'])
    (out_dir / 'COMPLETE').write_text('RGB and SDK SW-aligned Depth saved\n', encoding='utf-8')


class CameraService:
    def __init__(self, slot: FrameSlot, serial: str):
        self.slot, self.serial = slot, serial
        self.stop = threading.Event()

    def dispatch(self, msg):
        cmd = msg.get('cmd')
        if cmd == 'health':
            age = None if not self.slot.updated else (time.monotonic() - self.slot.updated) * 1000
            ready = self.slot.frame is not None and age is not None and age < 1500 and not self.slot.error
            return {'ok': True, 'ready': bool(ready), 'serial': self.serial, 'frame_seq': self.slot.seq,
                    'age_ms': age, 'error': self.slot.error}
        if cmd == 'snapshot':
            t0 = time.perf_counter()
            seq, frame = self.slot.wait_newer(self.slot.seq, float(msg.get('timeout_s', 3.0)))
            if frame is None:
                return {'ok': False, 'error': '等待新鲜相机帧超时'}
            write_snapshot(frame, Path(msg['output_dir']))
            meta = frame['frames_doc']
            return {'ok': True, 'output_dir': msg['output_dir'], 'frame_seq': seq,
                    'rgb_host_receive_s': float(meta['rgb']['host_receive_timestamp_us']) * 1e-6,
                    'depth_host_receive_s': float(meta['depth']['host_receive_timestamp_us']) * 1e-6,
                    'elapsed_ms': (time.perf_counter() - t0) * 1000}
        if cmd == 'shutdown':
            self.stop.set()
            return {'ok': True}
        return {'ok': False, 'error': f'unknown cmd {cmd}'}


def _grab_loop(args, slot: FrameSlot, stop: threading.Event):
    """打开管线并持续更新最新对齐帧；逻辑复用 gemini305_capture 的校验与解码。"""
    from arm import gemini305_capture as g
    ob = g._import_ob()
    sdk_ver = g._check_sdk_version(ob)
    color_fmt, depth_fmt = g._color_format(ob, args.rgb_format), g._depth_format(ob, args.depth_format)
    _ctx, device = g._query_device(ob, serial=args.serial)

    laser_prop = laser_prev = None
    laser_is_int = False
    rw = ob.OBPermissionType.PERMISSION_READ_WRITE
    int_id = getattr(ob.OBPropertyID, 'OB_PROP_LASER_CONTROL_INT', None)
    bool_id = getattr(ob.OBPropertyID, 'OB_PROP_LASER_BOOL', None)
    try:
        if int_id is not None and device.is_property_supported(int_id, rw):
            laser_prev, laser_prop, laser_is_int = int(device.get_int_property(int_id)), int_id, True
            device.set_int_property(int_id, 1)
        elif bool_id is not None and device.is_property_supported(bool_id, rw):
            laser_prev, laser_prop = bool(device.get_bool_property(bool_id)), bool_id
            device.set_bool_property(bool_id, True)
    except Exception:
        laser_prop = None

    pipeline = ob.Pipeline(device)
    color_profile = pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR).get_video_stream_profile(
        args.rgb_w, args.rgb_h, color_fmt, args.rgb_fps)
    depth_profile = pipeline.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR).get_video_stream_profile(
        args.depth_w, args.depth_h, depth_fmt, args.depth_fps)
    config = ob.Config()
    config.enable_stream(color_profile)
    config.enable_stream(depth_profile)
    config.set_align_mode(ob.OBAlignMode.DISABLE)
    config.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
    # 与 --capture-stationary-unsynced 相同：按主机接收时间配对，不声称曝光同步。
    align_filter = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
    align_filter.set_match_target_resolution(True)
    align_filter.set_config_value('TargetDistortion', 1.0)
    align_filter.set_config_value('GapFillCopy', 0.0)
    pipeline.start(config)
    exp_info: dict = {}
    exp_restore: list[tuple[object, str, object]] = []
    try:
        exp_info, exp_restore = g.apply_exposure_settings(
            ob,
            device,
            ae_reference=args.ae_reference,
            ir_brightness=args.ir_brightness,
            color_blc=args.color_blc,
        )
        t_rgb_depth, raw_rot, raw_trans_mm, row_err, col_err, trans_err = g._verify_extrinsic(
            ob, color_profile, depth_profile)
        is_mirrored, same_rgb = g._pipeline_rgb_checks(pipeline, color_profile)
        dev_props = g._read_device_properties(ob, device)
        info = device.get_device_info()
        start = time.monotonic()
        while not stop.is_set():
            frames = pipeline.wait_for_frames(500)
            if frames is None or time.monotonic() - start < args.warmup_s:
                continue
            cf, df = frames.get_color_frame(), frames.get_depth_frame()
            if cf is None or df is None:
                continue
            if not g._within_receive_window(cf.get_system_timestamp_us(), df.get_system_timestamp_us(),
                                            args.max_pair_delta_us):
                continue
            if not slot.needs_aligned():
                slot.heartbeat()
                continue
            aligned = align_filter.process(frames)
            if aligned is None:
                continue
            aset = aligned.as_frame_set() if hasattr(aligned, 'as_frame_set') else aligned
            df_al = aset.get_depth_frame()
            cf_al = aset.get_color_frame() or cf
            if df_al is None or cf_al is None:
                continue
            depth_arr, depth_scale, aligned_profile = g._decode_aligned_depth(ob, df_al, color_profile)
            if int((depth_arr > 0).sum()) < 1000:
                continue
            rgb = g._decode_color(ob, cf_al, color_fmt)
            delta_us = (abs(float(cf.get_timestamp_us()) - float(df.get_timestamp_us()))
                        if cf.get_timestamp_us() and df.get_timestamp_us() else 'unavailable')
            host_delta = abs(float(cf.get_system_timestamp_us()) - float(df.get_system_timestamp_us()))
            camera_doc = {
                'serial': info.get_serial_number(), 'model': info.get_name(),
                'firmware': info.get_firmware_version(), 'connection': info.get_connection_type(),
                'sdk_version': sdk_ver,
                'rgb': g._stream_dict(color_profile, source='orbbec_sdk_stream_profile', image_mode='raw_distorted'),
                'depth': g._stream_dict(aligned_profile, source='orbbec_sdk_align_filter_sw',
                                        image_mode='sdk_sw_aligned_to_raw_distorted_rgb'),
                'raw_depth_stream': g._stream_dict(depth_profile, source='orbbec_sdk_stream_profile',
                                                   image_mode='raw_distorted'),
                'capture_pixel_processing': {
                    'align_mode': 'sdk_v2_align_filter_sw_color_target_distortion',
                    'align_filter': {'align_to': 'COLOR_STREAM', 'TargetDistortion': 1.0,
                                     'MatchTargetRes': 1.0, 'GapFillCopy': 0.0},
                    'rgb_decode': 'MJPG_imdecode_BGR' if color_fmt == ob.OBFormat.MJPG else f'{args.rgb_format}_to_BGR',
                    'software_crop_resize_mirror_flip_undistort': 'none'},
                'pipeline_parameter_image_is_mirrored': is_mirrored,
                'pipeline_rgb_intrinsics_match_stream': same_rgb,
                'geometry_verified': False,
                'geometry_evidence': 'SDK v2 AlignFilter TargetDistortion=1.0 aligned depth exported without image crop/resize',
                'depth_geometry': 'sdk_sw_aligned_to_raw_distorted_rgb',
                'device_geometry_properties': dev_props,
                'T_rgb_depth': t_rgb_depth.tolist(), 'extrinsic_translation_unit': 'm',
                'extrinsic_construction': 'SDK transformation3dto3d positive-Z anchor and basis; profile cross-check; inverse cross-check',
                'profile_rotation_row_major_error': row_err, 'profile_rotation_column_major_error': col_err,
                'profile_translation_error_m': trans_err,
                'raw_profile_extrinsic_rot': raw_rot, 'raw_profile_extrinsic_trans_mm': raw_trans_mm,
            }
            frames_doc = {
                'rgb': g._frame_metadata(cf), 'depth': g._frame_metadata(df),
                'aligned_depth': g._frame_metadata(df_al),
                'rgb_actual_format_enum': int(cf.get_format().value),
                'depth_requested_format_enum': int(depth_fmt.value),
                'depth_actual_format_enum': int(df_al.get_format().value),
                'device_timestamp_delta_us': delta_us,
                'device_clock_relationship': 'unverified; numerical device timestamp difference does not establish exposure synchronization',
                'host_receive_timestamp_delta_us': host_delta,
                'pair_filter_clock': 'host_receive_not_exposure',
                'pair_filter_threshold_us': args.max_pair_delta_us,
                'depth_scale_mm_per_unit': depth_scale, 'depth_aligned_to_rgb': True,
                'target_distortion': True, 'nonzero_aligned_depth_pixels': int((depth_arr > 0).sum()),
                'frame_sync': 'not_requested_explicit_unsynchronized_mode; no exposure synchronization guarantee',
                'robot_pairing': 'pending_stationary_feedback_verification_by_collector; no hardware timestamp synchronization',
                'capture_backend': 'camera_daemon_persistent_stream',
                'exposure_control': exp_info,
            }
            slot.put({'rgb': rgb, 'depth': depth_arr, 'camera_doc': camera_doc, 'frames_doc': frames_doc})
    finally:
        try:
            g.restore_device_properties(device, exp_restore)
        finally:
            try:
                pipeline.stop()
            finally:
                if laser_prop is not None and laser_prev is not None:
                    try:
                        (device.set_int_property if laser_is_int else device.set_bool_property)(
                            laser_prop, int(laser_prev) if laser_is_int else bool(laser_prev))
                    except Exception:
                        pass


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--serial', required=True)
    p.add_argument('--rgb-w', type=int, default=1280)
    p.add_argument('--rgb-h', type=int, default=800)
    p.add_argument('--rgb-fps', type=int, default=30)
    p.add_argument('--rgb-format', default='RGB')
    p.add_argument('--depth-w', type=int, default=1280)
    p.add_argument('--depth-h', type=int, default=800)
    p.add_argument('--depth-fps', type=int, default=30)
    p.add_argument('--depth-format', default='Y16')
    p.add_argument('--max-pair-delta-us', type=int, default=100000)
    p.add_argument('--warmup-s', type=float, default=1.3)
    p.add_argument('--ae-reference', type=int, default=None, help='Gemini 305 共传感器 AE 基准（0=IR/Depth, 1=Color；默认 0）')
    p.add_argument('--ir-brightness', type=int, default=None, help='Gemini 305 IR AE 目标亮度（默认 50，防近距白板过曝）')
    p.add_argument('--color-blc', type=int, default=None, help='可选：彩色背光补偿 0..6')
    p.add_argument('--socket', default=daemon_ipc.sock_path('ORBBEC_CAMERA_DAEMON_SOCK', daemon_ipc.CAMERA_SOCK))
    args = p.parse_args(argv)

    slot = FrameSlot()
    service = CameraService(slot, args.serial)

    def run():
        try:
            _grab_loop(args, slot, service.stop)
        except Exception as exc:
            slot.error = f'{type(exc).__name__}: {exc}'
            print(slot.error, file=sys.stderr, flush=True)

    threading.Thread(target=run, daemon=True, name='camera-grab').start()
    server = daemon_ipc.JsonUnixServer(args.socket, service.dispatch)
    server.serve_in_thread()
    signal.signal(signal.SIGTERM, lambda *_: service.stop.set())
    print(f'camera_daemon 就绪 socket={args.socket}', flush=True)
    try:
        while not service.stop.wait(0.2):
            pass
    except KeyboardInterrupt:
        service.stop.set()
    finally:
        server.cleanup()
        time.sleep(0.3)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
