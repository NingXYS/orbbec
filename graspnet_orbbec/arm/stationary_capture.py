"""复用标定工程的原始RGB/被动CAN采样，独立保存抓取快照。"""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from arm.handeye_bridge import read_json, sha256
from arm.wire_geometry import flange_transform


def resolve_v2_python():
    for candidate in (
        os.environ.get('ORBBEC_V2_PYTHON'),
        '/home/ning/Yolo/.venv/bin/python',
        sys.executable,
    ):
        if candidate and os.access(candidate, os.X_OK):
            return str(candidate)
    raise ValueError('找不到可运行 PyOrbbecSDK v2 的 Python 解释器')


def camera_capture_command(bundle, pending_dir):
    module = helpers(bundle)
    if getattr(bundle, 'localization_mode', 'board_plane') == 'sdk_sw_aligned_depth':
        script = Path(__file__).resolve().parent / 'gemini305_capture.py'
        return [
            resolve_v2_python(),
            str(script),
            *module.capture_command(script, pending_dir, bundle.session['camera'])[1:],
        ]
    return module.capture_command(bundle.root/'build/handeye_capture', pending_dir, bundle.session['camera'])


def helpers(bundle):
    # 复用已验收的20ms覆盖和停稳门槛，不在抓取链路复制一套较松的采样规则。
    calibration_dir = str(bundle.root/'eyeinhand/eyeinhand')
    if calibration_dir not in sys.path:
        sys.path.insert(0, calibration_dir)
    spec = importlib.util.spec_from_file_location('_wire_stationary_helpers',
                                                 bundle.root/'tools/collect_stationary_sample.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_pair_rgb_window(module, robot, frames, convention, *, half_window_s=0.5):
    """完整覆盖不变，仅用RGB接收时刻附近窗口判断图像位姿是否稳定。"""
    half_window_s = float(half_window_s)
    if not np.isfinite(half_window_s) or not 0.15 <= half_window_s <= 5.0:
        raise ValueError(f'静止窗口半宽无效: {half_window_s}')
    samples = robot.get('samples', [])
    if robot.get('status') != 'passed' or len(samples) < 10:
        raise ValueError('缺少有效完整机器人反馈')
    stamps = np.array([s['host_kernel_timestamp_s'] for s in samples], dtype=float)
    if not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0):
        raise ValueError('机器人接收时间必须有限且严格递增')
    streams = {}
    for name in ('rgb', 'depth'):
        stamp = float(frames[name]['host_receive_timestamp_us']) * 1e-6
        before, after = np.flatnonzero(stamps <= stamp), np.flatnonzero(stamps >= stamp)
        if not len(before) or not len(after):
            raise ValueError('图像接收时刻未被完整位姿前后覆盖')
        i, j = int(before[-1]), int(after[0])
        gaps = [(stamp - stamps[i]) * 1000, (stamps[j] - stamp) * 1000]
        if max(gaps) > 20:
            raise ValueError('图像前后位姿接收间隔超过20ms')
        streams[name] = {
            'host_receive_s': stamp, 'before_index': i, 'after_index': j,
            'before_gap_ms': gaps[0], 'after_gap_ms': gaps[1],
            'nearest_index': int(np.argmin(np.abs(stamps - stamp))),
        }
    image_times = [item['host_receive_s'] for item in streams.values()]
    if stamps[0] > min(image_times) - half_window_s or stamps[-1] < max(image_times) + half_window_s:
        raise ValueError(f'未覆盖图像接收前后各{half_window_s:g}秒')
    if np.max(np.diff(stamps)) > 0.020:
        raise ValueError('监听期间完整位姿存在超过20ms的缺口')
    rgb_time = streams['rgb']['host_receive_s']
    local_indices = np.flatnonzero(np.abs(stamps - rgb_time) <= half_window_s)
    transforms = [module.pose_to_base_gripper(samples[i]['pose_m_rad'], convention)
                  for i in local_indices]
    if len(transforms) < 10:
        raise ValueError('RGB接收窗口附近反馈不足')
    reference = transforms[len(transforms) // 2]
    translation = max(float(np.linalg.norm(t[:3, 3] - reference[:3, 3])) for t in transforms)
    rotation = max(module.rotation_error_deg(reference[:3, :3], t[:3, :3]) for t in transforms)
    if translation > 0.0005 or rotation > 0.1:
        raise ValueError(f'RGB接收窗口反馈未稳定：最大变化{translation*1000:.3f}mm / {rotation:.3f}deg')
    all_transforms = [module.pose_to_base_gripper(s['pose_m_rad'], convention) for s in samples]
    whole_translation = max(float(np.linalg.norm(t[:3, 3] - all_transforms[0][:3, 3])) for t in all_transforms)
    whole_rotation = max(module.rotation_error_deg(all_transforms[0][:3, :3], t[:3, :3]) for t in all_transforms)
    chosen = streams['rgb']['nearest_index']
    return {
        'streams': streams, 'robot_pose': list(samples[chosen]['pose_m_rad']),
        'translation_max_change_m': translation, 'rotation_max_change_deg': rotation,
        'stationary_threshold_m': 0.0005, 'stationary_threshold_deg': 0.1,
        'complete_pose_count': len(samples), 'hardware_sync_verified': False,
        'exposure_pose_verified': False,
        'stability_scope': f'rgb_receive_plus_minus_{half_window_s:g}s',
        'whole_window_translation_max_change_m': whole_translation,
        'whole_window_rotation_max_change_deg': whole_rotation,
        'interpretation': '完整反馈覆盖；RGB接收附近稳定；全程抖动只记录，不挪作曝光位姿。',
    }


def verify_snapshot(bundle, output):
    output = Path(output)
    if not (output/'capture/COMPLETE').is_file():
        raise ValueError('相机采集不完整')
    actual = read_json(output/'capture/camera.json')
    bundle.check_camera(actual)
    robot = read_json(output/'robot.json')
    expected = bundle.session['robot']
    if (robot.get('firmware_version') != expected['firmware_version']
            or robot.get('source_sha') != expected['audited_source_sha']
            or robot.get('application_frames_sent_by_tool') != 0
            or robot.get('sdk_session_connected') is not False
            or robot.get('channel') != bundle.settings['channel']):
        raise ValueError('机器人反馈与冻结的固件/SDK/只读合同不一致')
    module = helpers(bundle)
    frames = read_json(output/'capture/frames.json')
    if robot.get('capture_mode') == 'fast_ring_buffer':
        half_window_s = float(robot.get('stationary_window_s', 0.0))
        if not np.isfinite(half_window_s) or half_window_s < 0.15:
            raise ValueError(f'快速采图静止窗口半宽无效: {half_window_s}')
        return verify_pair_rgb_window(module, robot, frames, expected, half_window_s=half_window_s)
    try:
        return module.verify_pair(robot, frames, expected)
    except ValueError as exc:
        if not str(exc).startswith('反馈未稳定：'):
            raise
        return verify_pair_rgb_window(module, robot, frames, expected)


def daemons_ready_for_bundle(bundle):
    """检查常驻相机与 CAN 环形缓冲守护是否均已就绪且匹配当前标定绑定。"""
    from common import daemon_ipc

    if daemon_ipc.daemons_disabled():
        return False
    if getattr(bundle, 'localization_mode', 'board_plane') != 'sdk_sw_aligned_depth':
        return False
    cam_sock = daemon_ipc.sock_path('ORBBEC_CAMERA_DAEMON_SOCK', daemon_ipc.CAMERA_SOCK)
    can_sock = daemon_ipc.sock_path('ORBBEC_CAN_DAEMON_SOCK', daemon_ipc.CAN_SOCK)
    return (
        daemon_ipc.healthy(cam_sock, serial=bundle.settings['camera_serial'])
        and daemon_ipc.healthy(can_sock, channel=bundle.settings['channel'])
    )


def _capture_via_daemons(bundle, output: Path):
    from common import daemon_ipc

    cam_sock = daemon_ipc.sock_path('ORBBEC_CAMERA_DAEMON_SOCK', daemon_ipc.CAMERA_SOCK)
    can_sock = daemon_ipc.sock_path('ORBBEC_CAN_DAEMON_SOCK', daemon_ipc.CAN_SOCK)

    wait_res = daemon_ipc.request(
        can_sock,
        {'cmd': 'wait_stationary', 'window_s': 0.25, 'timeout_s': 5.0},
        timeout=8.0,
    )
    if not wait_res.get('ok'):
        raise ValueError(wait_res.get('error') or 'CAN 守护等待停稳失败')

    snap_res = daemon_ipc.request(
        cam_sock,
        {'cmd': 'snapshot', 'output_dir': str(output / 'capture')},
        timeout=8.0,
    )
    if not snap_res.get('ok'):
        raise ValueError(snap_res.get('error') or '相机守护抓拍失败')

    t_rgb = float(snap_res['rgb_host_receive_s'])
    t_depth = float(snap_res['depth_host_receive_s'])
    exp_res = daemon_ipc.request(
        can_sock,
        {
            'cmd': 'export_window',
            'min_image_s': min(t_rgb, t_depth),
            'max_image_s': max(t_rgb, t_depth),
            'pre_s': 0.25,
            'post_s': 0.22,
            'stationary_window_s': 0.20,
            'output_path': str(output / 'robot.json'),
        },
        timeout=6.0,
    )
    if not exp_res.get('ok'):
        raise ValueError(exp_res.get('error') or 'CAN 守护导出窗口反馈失败')


def capture_snapshot(bundle, output, *, use_daemons=True):
    module = helpers(bundle)
    channel = bundle.settings['channel']
    module.require_can_interface(channel)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    receiver = None
    backend = 'cold_subprocess'
    try:
        if use_daemons and daemons_ready_for_bundle(bundle):
            _capture_via_daemons(bundle, output)
            backend = 'fast_daemons'
        else:
            with (output/'robot.log').open('w') as robot_log, (output/'camera.log').open('w') as camera_log:
                receiver = subprocess.Popen([
                    str(bundle.root/'scripts/robot-python'), str(bundle.root/'tools/check_flange_feedback.py'),
                    '--channel', channel, '--firmware-report', str(bundle.root/bundle.settings['firmware_report']),
                    '--seconds', '4', '--output', str(output/'robot.json')],
                    stdout=robot_log, stderr=subprocess.STDOUT, cwd=output)
                subprocess.run(camera_capture_command(bundle, output/'capture'),
                               stdout=camera_log, stderr=subprocess.STDOUT, check=True, timeout=25, cwd=output)
                if receiver.wait(timeout=12) != 0:
                    raise ValueError('被动反馈检查失败，查看robot.log')
        verified = verify_snapshot(bundle, output)
        pair = {'status': 'paired_stationary', 'data_origin': 'physical_camera',
                'capture_schema_version': 2, 'capture_kind': 'single_stationary_snapshot',
                'capture_backend': backend,
                'calibration_sha256': bundle.settings['sha256'],
                'image_sha256': sha256(output/'capture/rgb.png'),
                'T_base_flange': flange_transform(verified['robot_pose']).tolist(),
                'verification': verified, 'robot_motion_commands_sent': 0,
                'hardware_sync_verified': False, 'exposure_pose_verified': False}
        (output/'pair.json').write_text(json.dumps(pair, ensure_ascii=False, indent=2)+'\n')
        return output
    except BaseException as error:
        (output/'FAILED.json').write_text(json.dumps({'error': str(error),
                                                     'robot_motion_commands_sent': 0}, ensure_ascii=False))
        raise
    finally:
        if receiver is not None and receiver.poll() is None:
            receiver.terminate()
            try:
                receiver.wait(timeout=3)
            except subprocess.TimeoutExpired:
                receiver.kill()
                receiver.wait()
