#!/usr/bin/env python3
"""ChArUco 多帧采图、按 ID 段严格过滤检测、中位数聚合与 PnP 位姿估计 CLI（运行于 .conda/bin/python）。

设计目的：
- 严格遵守仓库双 Python 环境隔离：ROS 2 / MoveIt 层的 /usr/bin/python3 通过子进程调用本脚本，
  不在系统 Python 中导入 OpenCV 4.10.0。
- 支持三种输入源：
  1. 在线快速采图（默认优先使用已启动的 camera_daemon，未启动时自动回退至单会话 PyOrbbecSDK v2 突发采图）；
  2. 离线图像文件列表（--images img1.png img2.png ...），用于纯离线单测与回放诊断。
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm.charuco_homing import (
    FIXTURE_CHARUCO_PRESETS,
    aggregate_reference_corners,
    detect_charuco_corners,
    estimate_board_pose,
    validate_charuco_spec,
)
from arm.handeye_bridge import HandeyeBundle, read_json
from arm.stationary_capture import resolve_v2_python


_V2_BURST_HELPER_CODE = r"""
import json, sys, time
from pathlib import Path
import cv2

root = Path(sys.argv[1])
serial = sys.argv[2]
count = int(sys.argv[3])
out_dir = Path(sys.argv[4])
sys.path.insert(0, str(root))

from arm import gemini305_capture as g

ob = g._import_ob()
sdk_ver = g._check_sdk_version(ob)
color_fmt = g._color_format(ob, 'RGB')
_ctx, device = g._query_device(ob, serial=serial)
pipeline = ob.Pipeline(device)
color_profile = pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR).get_video_stream_profile(
    1280, 800, color_fmt, 30
)
config = ob.Config()
config.enable_stream(color_profile)
config.set_align_mode(ob.OBAlignMode.DISABLE)
pipeline.start(config)
saved = []
try:
    is_mirrored, same_rgb = g._pipeline_rgb_checks(pipeline, color_profile)
    info = device.get_device_info()
    camera_doc = {
        'serial': info.get_serial_number(),
        'model': info.get_name(),
        'firmware': info.get_firmware_version(),
        'connection': info.get_connection_type(),
        'sdk_version': sdk_ver,
        'rgb': g._stream_dict(color_profile, source='orbbec_sdk_stream_profile', image_mode='raw_distorted'),
        'capture_pixel_processing': {
            'software_crop_resize_mirror_flip_undistort': 'none',
            'rgb_decode': 'RGB_to_BGR',
        },
        'pipeline_parameter_image_is_mirrored': is_mirrored,
        'pipeline_rgb_intrinsics_match_stream': same_rgb,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    g._write_json(out_dir / 'camera.json', camera_doc)
    start = time.monotonic()
    deadline = start + 10.0
    while len(saved) < count and time.monotonic() < deadline:
        frames = pipeline.wait_for_frames(500)
        if frames is None or time.monotonic() - start < 1.0:
            continue
        cf = frames.get_color_frame()
        if cf is None:
            continue
        rgb = g._decode_color(ob, cf, color_fmt)
        path = out_dir / f'frame_{len(saved)+1:02d}.png'
        if not cv2.imwrite(str(path), rgb, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise RuntimeError(f'保存图像失败: {path}')
        saved.append(str(path))
finally:
    pipeline.stop()

if len(saved) < count:
    raise RuntimeError(f'突发采图超时，仅采集到 {len(saved)}/{count} 帧')
print(json.dumps({'ok': True, 'camera_json': str(out_dir / 'camera.json'), 'images': saved}))
"""


def _check_rgb_camera_contract(bundle: HandeyeBundle, actual: Dict[str, Any]) -> None:
    """校验 RGB 序列号、分辨率、原始畸变内参与零裁剪/镜像合同（不要求深度流）。"""
    if actual.get('serial') != bundle.camera['serial']:
        raise ValueError(
            f'相机序列号不一致：实际={actual.get("serial")}, 标定={bundle.camera["serial"]}'
        )
    rgb = actual.get('rgb') or {}
    if (rgb.get('width'), rgb.get('height')) != bundle.size or rgb.get('image_mode') != 'raw_distorted':
        raise ValueError('实际 RGB 分辨率或 raw_distorted 模式与标定不一致')
    if (
        np.max(np.abs(np.asarray(rgb['K'], dtype=float) - bundle.k)) > 1e-6
        or np.max(np.abs(np.asarray(rgb['D'], dtype=float) - bundle.d)) > 1e-6
    ):
        raise ValueError('实际 RGB 内参/畸变与冻结手眼标定不一致')
    processing = actual.get('capture_pixel_processing') or {}
    if (
        actual.get('pipeline_parameter_image_is_mirrored') != 0
        or actual.get('pipeline_rgb_intrinsics_match_stream') != 1
        or processing.get('software_crop_resize_mirror_flip_undistort') != 'none'
    ):
        raise ValueError('RGB 裁剪/镜像/去畸变合同未经核实')


def capture_rgb_burst(
    bundle: HandeyeBundle,
    *,
    count: int,
    out_dir: Path,
    use_daemon: bool = True,
) -> Tuple[List[Path], Dict[str, Any], str]:
    """连续采集 count 帧原始畸变 RGB 图像；优先走 camera_daemon，否则回退单会话 v2 突发采图。"""
    from common import daemon_ipc

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    serial = bundle.camera['serial']

    if use_daemon and not daemon_ipc.daemons_disabled():
        cam_sock = daemon_ipc.sock_path('ORBBEC_CAMERA_DAEMON_SOCK', daemon_ipc.CAMERA_SOCK)
        if daemon_ipc.healthy(cam_sock, serial=serial):
            images: List[Path] = []
            camera_doc: Optional[Dict[str, Any]] = None
            for idx in range(count):
                snap_dir = out_dir / f'snap_{idx+1:02d}'
                res = daemon_ipc.request(
                    cam_sock,
                    {'cmd': 'snapshot', 'output_dir': str(snap_dir), 'timeout_s': 3.0},
                    timeout=6.0,
                )
                if not res.get('ok'):
                    raise RuntimeError(res.get('error') or 'camera_daemon 抓拍失败')
                cam_file = snap_dir / 'camera.json'
                cur_doc = read_json(cam_file)
                _check_rgb_camera_contract(bundle, cur_doc)
                if camera_doc is None:
                    camera_doc = cur_doc
                images.append(snap_dir / 'rgb.png')
            assert camera_doc is not None
            return images, camera_doc, 'camera_daemon'

    # 回退至单会话 PyOrbbecSDK v2 突发采图（仅预热 1 次，避免每帧重开管线）
    v2_py = resolve_v2_python()
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ('PYTHONPATH', 'PYTHONHOME', 'CONDA_PREFIX', 'CONDA_DEFAULT_ENV', 'VIRTUAL_ENV')
    }
    clean_env['PYTHONDONTWRITEBYTECODE'] = '1'
    proc = subprocess.run(
        [v2_py, '-c', _V2_BURST_HELPER_CODE, str(ROOT), serial, str(count), str(out_dir / 'burst')],
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f'PyOrbbecSDK v2 突发采图失败（exit={proc.returncode}）：'
            f'{(proc.stderr or proc.stdout).strip()}'
        )
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    payload = json.loads(lines[-1])
    camera_doc = read_json(payload['camera_json'])
    _check_rgb_camera_contract(bundle, camera_doc)
    return [Path(p) for p in payload['images']], camera_doc, 'pyorbbecsdk_v2_burst'


def analyze_charuco_images(
    image_paths: Sequence[Path],
    charuco_spec: Dict[str, Any],
    *,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    expected_size_wh: Tuple[int, int],
    min_corners: int = 6,
    max_jitter_px: float = 1.5,
    max_reproj_rms_px: float = 2.0,
    save_annotated_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """对一组静止图像做 ID 隔离 ChArUco 检测、中位数聚合与 PnP 位姿估计。"""
    norm_spec = validate_charuco_spec(charuco_spec)
    if not image_paths:
        raise ValueError('缺少输入图像')

    detections: List[Dict[str, Any]] = []
    valid_detections: List[Dict[str, Any]] = []
    all_foreign_ids = set()
    last_bgr = None

    for path in image_paths:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f'无法读取图像：{path}')
        h, w = img.shape[:2]
        if (w, h) != tuple(expected_size_wh):
            raise ValueError(f'图像分辨率 {(w, h)} 与标定分辨率 {expected_size_wh} 不一致')
        last_bgr = img
        det = detect_charuco_corners(
            img,
            norm_spec,
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
            min_corners=min_corners,
        )
        detections.append({
            'image': str(path),
            'ok': det['ok'],
            'reason': det['reason'],
            'corner_count': det['corner_count'],
            'marker_ids': det['marker_ids'],
            'rejected_foreign_marker_ids': det['rejected_foreign_marker_ids'],
        })
        all_foreign_ids.update(det['rejected_foreign_marker_ids'])
        if det['ok']:
            valid_detections.append(det)

    min_valid_frames = max(1, (len(image_paths) + 1) // 2)
    if len(valid_detections) < min_valid_frames:
        last_reason = detections[-1]['reason'] or '角点检测不足'
        return {
            'ok': False,
            'jitter_exceeded': False,
            'reason': (
                f'有效检出帧数不足：{len(valid_detections)}/{len(image_paths)} '
                f'（需至少 {min_valid_frames} 帧；最近原因：{last_reason}）'
            ),
            'frame_count': len(image_paths),
            'valid_frame_count': len(valid_detections),
            'rejected_foreign_marker_ids': sorted(all_foreign_ids),
            'per_frame': detections,
            'corners_px': {},
            'corner_count': 0,
            'T_cam_board': None,
        }

    if len(valid_detections) == 1:
        corners_px = valid_detections[0]['corners_px']
        max_jitter = 0.0
    else:
        agg = aggregate_reference_corners(
            valid_detections,
            board_spec=norm_spec,
            min_frames=min_valid_frames,
            min_corners=min_corners,
            max_jitter_px=None,
        )
        corners_px = agg['reference_corners_px']
        max_jitter = float(agg['max_jitter_px'])

    if save_annotated_path is not None and last_bgr is not None:
        vis = last_bgr.copy()
        for cid, (u, v) in corners_px.items():
            center = (int(round(u)), int(round(v)))
            cv2.circle(vis, center, 5, (0, 255, 0), 2)
            cv2.putText(
                vis, cid, (center[0] + 6, center[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA,
            )
        save_annotated_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_annotated_path), vis)

    if max_jitter_px is not None and max_jitter > float(max_jitter_px):
        return {
            'ok': False,
            'jitter_exceeded': True,
            'reason': f'多帧静止角点最大抖动 {max_jitter:.3f} px 超过阈值 {float(max_jitter_px):.2f} px',
            'frame_count': len(image_paths),
            'valid_frame_count': len(valid_detections),
            'corners_px': corners_px,
            'corner_count': len(corners_px),
            'max_jitter_px': max_jitter,
            'rejected_foreign_marker_ids': sorted(all_foreign_ids),
            'T_cam_board': None,
            'per_frame': detections,
            'annotated_image': str(save_annotated_path) if save_annotated_path is not None else None,
        }

    pnp = estimate_board_pose(
        corners_px,
        norm_spec,
        camera_matrix,
        dist_coeffs,
        min_corners=min_corners,
        max_reproj_rms_px=max_reproj_rms_px,
    )

    return {
        'ok': True,
        'jitter_exceeded': False,
        'reason': None,
        'frame_count': len(image_paths),
        'valid_frame_count': len(valid_detections),
        'corners_px': corners_px,
        'corner_count': len(corners_px),
        'max_jitter_px': max_jitter,
        'rejected_foreign_marker_ids': sorted(all_foreign_ids),
        'T_cam_board': pnp['T_cam_board'].tolist(),
        'reproj_rms_px': pnp['reproj_rms_px'],
        'reproj_max_px': pnp['reproj_max_px'],
        'per_frame': detections,
        'annotated_image': str(save_annotated_path) if save_annotated_path is not None else None,
    }


def _resolve_charuco_spec(args) -> Dict[str, Any]:
    if args.fixture_json is not None:
        doc = read_json(args.fixture_json)
        return validate_charuco_spec(doc['charuco'])
    if args.fixture_id in FIXTURE_CHARUCO_PRESETS:
        return validate_charuco_spec(FIXTURE_CHARUCO_PRESETS[args.fixture_id])
    raise ValueError(f'请提供 --fixture-json 或有效的 --fixture-id（可选：{list(FIXTURE_CHARUCO_PRESETS)}）')


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binding', type=Path, default=ROOT / 'configs/wire_handeye_00R6.json')
    parser.add_argument('--fixture-json', type=Path, help='Schema v2 工位配置文件路径（读取 charuco 规格）')
    parser.add_argument('--fixture-id', default='fixture_left', help='工位预设 ID（未提供 --fixture-json 时使用）')
    parser.add_argument('--frames', type=int, default=5, help='连续采集静止帧数（中位数聚合，默认 5）')
    parser.add_argument('--images', nargs='+', type=Path, help='离线图像路径列表（跳过实时采图）')
    parser.add_argument('--min-corners', type=int, default=6)
    parser.add_argument('--max-jitter-px', type=float, default=1.5)
    parser.add_argument('--max-reproj-rms-px', type=float, default=2.0)
    parser.add_argument('--no-daemon', action='store_true', help='禁用 camera_daemon，强制走单会话 v2 采图')
    parser.add_argument('--out-dir', type=Path, help='保存采图与检测诊断的输出目录')
    args = parser.parse_args(argv)

    try:
        bundle = HandeyeBundle(args.binding)
        charuco_spec = _resolve_charuco_spec(args)

        if args.images:
            img_paths = [Path(p).resolve(strict=True) for p in args.images]
            capture_backend = 'offline_images'
            camera_serial = bundle.camera['serial']
        else:
            work_dir = args.out_dir or (
                ROOT / 'output/wire_grasp' / f"charuco_probe_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
            )
            img_paths, camera_doc, capture_backend = capture_rgb_burst(
                bundle,
                count=max(1, int(args.frames)),
                out_dir=work_dir / 'frames',
                use_daemon=not args.no_daemon,
            )
            camera_serial = str(camera_doc['serial'])

        annotated = (args.out_dir / 'charuco_overlay.png') if args.out_dir is not None else None
        result = analyze_charuco_images(
            img_paths,
            charuco_spec,
            camera_matrix=bundle.k,
            dist_coeffs=bundle.d,
            expected_size_wh=bundle.size,
            min_corners=args.min_corners,
            max_jitter_px=args.max_jitter_px,
            max_reproj_rms_px=args.max_reproj_rms_px,
            save_annotated_path=annotated,
        )
        result['camera_serial'] = camera_serial
        result['image_size_wh'] = list(bundle.size)
        result['capture_backend'] = capture_backend
        result['T_flange_cam'] = bundle.t_flange_rgb.tolist()
        result['charuco'] = charuco_spec
        if args.fixture_json is not None:
            fx_doc = read_json(args.fixture_json)
            ref_corners = (fx_doc.get('homing_reference') or {}).get('reference_corners_px')
            if ref_corners:
                ref_pnp = estimate_board_pose(
                    ref_corners,
                    charuco_spec,
                    bundle.k,
                    bundle.d,
                    min_corners=args.min_corners,
                    max_reproj_rms_px=args.max_reproj_rms_px,
                )
                result['T_cam_board_ref'] = ref_pnp['T_cam_board'].tolist()
                result['ref_reproj_rms_px'] = ref_pnp['reproj_rms_px']

        if args.out_dir is not None:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / 'charuco_result.json').write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + '\n',
                encoding='utf-8',
            )
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result['ok'] else 1
    except Exception as exc:
        err_payload = {'ok': False, 'reason': str(exc)}
        print(json.dumps(err_payload, ensure_ascii=False))
        print(f'charuco_detect_cli 失败：{exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
