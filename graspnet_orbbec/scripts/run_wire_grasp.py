#!/usr/bin/env python3
"""037K线材手眼联调：审计、只读配对采图、自动识别与基座坐标预览。"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import daemon_ipc

HandeyeBundle = None


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binding', type=Path, default=ROOT/'configs/wire_handeye_00R6.json')
    p.add_argument('--config', help='现有视觉YAML配置')
    commands = p.add_subparsers(dest='command', required=True)
    commands.add_parser('audit', help='检查冻结标定指纹与系统CAN状态，不访问硬件')
    check = commands.add_parser('check-plane', help='只验证相机原图的棋盘平面，不生成抓取或机器人位姿')
    check.add_argument('--capture', type=Path, required=True)
    check.add_argument('--out', type=Path, required=True)
    fixed = commands.add_parser('save-fixed-plane', help='从仅含完整棋盘的停稳快照保存固定桌面平面')
    fixed.add_argument('--snapshot', type=Path, required=True)
    fixed.add_argument('--out', type=Path, required=True)
    fixed.add_argument('--base-z-offset-mm', type=float, default=0.0)
    capture = commands.add_parser('capture', help='停稳后采RGB/被动法兰反馈，不发送机器人命令')
    capture.add_argument('--out', type=Path)
    capture.add_argument('--frames', type=int, choices=range(1, 11), default=1,
                         help='1保留原单帧；2至10独立采集多帧，推荐5至10')
    capture.add_argument('--scene-stationary-confirmed', action='store_true',
                         help='多帧采集前确认机器人、相机、桌面和线材保持静止')
    capture.add_argument('--scene-roi', nargs=4, type=int, metavar=('X1', 'Y1', 'X2', 'Y2'),
                         help='可见静止检查区域，需覆盖目标线材和固定背景，默认整幅RGB')
    capture.add_argument('--no-daemon', action='store_true', help='禁用常驻视觉守护，强制冷启采图')
    sequence = commands.add_parser('verify-sequence', help='只读复核已有多帧manifest，不打开设备')
    sequence.add_argument('--snapshot', type=Path, required=True)
    sequence.add_argument('--allow-simulated', action='store_true', help='仅用于明确标记的离线测试序列')
    for command in ('preview', 'recognize'):
        sub = commands.add_parser(command, help='配对快照自动识别；preview打开交界确认窗口')
        sub.add_argument('--snapshot', type=Path, required=True)
        sub.add_argument('--center-height-mm', type=float,
                         help='实测线材夹持中心相对棋盘印刷面的有符号高度，朝相机为正')
        sub.add_argument('--support-relation-confirmed', action='store_true',
                         help='确认线材局部平面平行于棋盘，且已测量高度关系')
        sub.add_argument('--same-installation-confirmed', action='store_true',
                         help='确认同一标定机械臂/相机安装未变')
        sub.add_argument('--tool', type=Path, help='实测夹持中心与工具坐标轴文件')
        sub.add_argument('--fixed-plane', type=Path, help='已保存的base_link固定桌面平面')
        sub.add_argument('--base-z-offset-mm', type=float, default=0.0,
                         help='机器人base_link相对桌面的Z修正；桌面低于base_link时填负值')
        sub.add_argument('--boundary', nargs=3, action='append', default=[], metavar=('ID', 'X', 'Y'),
                         help='本快照人工确认的金属/绝缘交界，可重复')
        sub.add_argument('--roi', nargs=4, type=int, metavar=('X1', 'Y1', 'X2', 'Y2'),
                         help='本地自动识别工作区；输出仍为原图坐标，裁剪截断端不当作线头')
        sub.add_argument('--boundary-point', nargs=2, type=float, action='append', default=[],
                         help='人工确认线身/金属交界，无需把线身掩码断口当作物理端点')
        sub.add_argument('--out', type=Path)
        sub.add_argument('--quiet', action='store_true', help='仅输出保存路径与就绪候选摘要，不打印完整JSON')
        sub.add_argument('--seconds', type=float, default=0, help='预览定时退出，0为手动退出')
        sub.add_argument('--canvas', type=Path, help='保存识别窗口画布')
        sub.add_argument('--no-daemon', action='store_true', help='禁用常驻 YOLO 守护，强制本地冷启推理')
    pivot = commands.add_parser('fit-tcp', help='从多份真实停稳反馈报告拟合同一刚性测点的位置')
    pivot.add_argument('--feedback', nargs='+', type=Path, required=True)
    pivot.add_argument('--out', type=Path, required=True)
    return p


def _try_recognize_via_daemon(args):
    if getattr(args, 'no_daemon', False) or daemon_ipc.daemons_disabled():
        return None
    yolo_sock = daemon_ipc.sock_path('ORBBEC_YOLO_DAEMON_SOCK', daemon_ipc.YOLO_SOCK)
    cwd = Path.cwd()

    def _abs(p):
        if p is None:
            return None
        path = Path(p)
        return str(path if path.is_absolute() else (cwd / path).resolve())

    payload = {
        'cmd': 'recognize',
        'binding': _abs(args.binding),
        'config': _abs(args.config) if args.config else None,
        'snapshot': _abs(args.snapshot),
        'center_height_mm': args.center_height_mm,
        'support_relation_confirmed': bool(args.support_relation_confirmed),
        'same_installation_confirmed': bool(args.same_installation_confirmed),
        'tool': _abs(args.tool),
        'fixed_plane': _abs(args.fixed_plane),
        'base_z_offset_mm': float(args.base_z_offset_mm),
        'boundary': [[n, float(x), float(y)] for n, x, y in args.boundary],
        'boundary_point': [[float(x), float(y)] for x, y in args.boundary_point],
        'roi': list(args.roi) if args.roi is not None else None,
        'out': _abs(args.out),
        'quiet': bool(args.quiet),
    }
    try:
        health = daemon_ipc.request(yolo_sock, {'cmd': 'health'}, connect_timeout=0.2, timeout=1.0)
        if health.get('ok') and health.get('code_fingerprint') != daemon_ipc.yolo_code_fingerprint(ROOT):
            print(
                '提示：常驻 yolo_daemon 版本已过期，本次回退本地识别；请重启上位机或运行 scripts/vision_daemons.sh restart',
                file=sys.stderr,
                flush=True,
            )
            return None
        return daemon_ipc.request(yolo_sock, payload, connect_timeout=0.3, timeout=30.0)
    except OSError:
        return None


def main():
    args = parser().parse_args()
    if args.command == 'recognize':
        import time as _time
        t_cli0 = _time.perf_counter()
        reply = _try_recognize_via_daemon(args)
        if reply is not None:
            if not reply.get('ok'):
                raise ValueError(reply.get('error') or '常驻 YOLO 守护识别失败')
            print(f'已保存：{reply["saved"]}')
            ts = reply.get('timing_s') or {}
            if ts:
                cli_ms = (_time.perf_counter() - t_cli0) * 1000.0
                print(
                    f'[耗时] 识别总计 {cli_ms:.0f}ms '
                    f'(守护内 {ts.get("total_s", 0)*1000:.0f}ms: '
                    f'桥接初始化 {ts.get("bridge_init_s", 0)*1000:.0f}ms + '
                    f'视觉推理 {ts.get("recognize_s", 0)*1000:.0f}ms + '
                    f'3D定位 {ts.get("bridge_s", 0)*1000:.0f}ms + '
                    f'同步落盘 {ts.get("save_s", 0)*1000:.0f}ms)',
                    file=sys.stderr,
                    flush=True,
                )
            if args.quiet:
                print(json.dumps({'ready_plans': reply['ready_plans']}, ensure_ascii=False, indent=2))
            else:
                print(json.dumps(reply['result_dict'], ensure_ascii=False, indent=2))
            return 0

    import cv2
    import numpy as np
    from arm.handeye_bridge import (HandeyeBundle as _HandeyeBundle, WireHandeyeBridge, read_json,
                                    save_fixed_base_plane)
    from arm.wire_geometry import board_plane, fit_pivot, flange_transform
    from common.config import load_config

    bundle_cls = HandeyeBundle or _HandeyeBundle
    bundle = bundle_cls(args.binding)
    if args.command == 'audit':
        interface = Path('/sys/class/net')/bundle.settings['channel']
        info = bundle.info()
        try:
            info['can_up'] = bool(int((interface/'flags').read_text(), 16) & 1)
        except OSError:
            info['can_up'] = None
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    if args.command == 'check-plane':
        bundle.check_camera(read_json(args.capture/'camera.json'))
        image = cv2.imread(str(args.capture/'rgb.png'))
        if image is None or image.shape[1::-1] != bundle.size:
            raise ValueError('缺少匹配分辨率的原图')
        plane = board_plane(image, bundle.k, bundle.d, bundle.session['board'])
        report = {'camera': bundle.info(), 'plane': plane, 'robot_pose_available': False,
                  'wire_recognition_performed': False, 'grasp_test_performed': False}
        with args.out.open('x') as out:
            json.dump(report, out, ensure_ascii=False, indent=2)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if args.command == 'save-fixed-plane':
        target = save_fixed_base_plane(
            bundle, args.snapshot, args.out,
            base_z_offset_m=args.base_z_offset_mm/1000,
        )
        print(json.dumps(read_json(target), ensure_ascii=False, indent=2))
        print(f'固定平面已保存：{target}')
        return 0
    if args.command == 'capture':
        from arm.stationary_capture import capture_snapshot, daemons_ready_for_bundle
        out = args.out or ROOT/'output/wire_grasp'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        if args.frames > 1:
            from arm.stationary_sequence import capture_stationary_sequence
            print('多帧独立采图及连续只读反馈检查：全程保持机器人、相机和线材静止，不发送运动。', flush=True)
            saved = capture_stationary_sequence(bundle, out, frames=args.frames,
                                                scene_stationary_confirmed=args.scene_stationary_confirmed,
                                                scene_roi=args.scene_roi)
            print(f'多帧序列已保存：{saved}')
            return 0
        if args.scene_roi is not None or args.scene_stationary_confirmed:
            raise ValueError('多帧静止参数仅用于--frames大于1；单帧保持原采集合同')
        use_daemons = not getattr(args, 'no_daemon', False)
        if use_daemons and daemons_ready_for_bundle(bundle):
            print('正在通过常驻视觉服务快速停稳采图（仅被动读取CAN，不使能或运动）...', flush=True)
        else:
            print('请保持机械臂、相机和线材静止，约4秒。仅被动读取CAN，不使能或运动。', flush=True)
        saved = capture_snapshot(bundle, out) if use_daemons else capture_snapshot(bundle, out, use_daemons=False)
        print(f'配对快照已保存：{saved}')
        return 0
    if args.command == 'verify-sequence':
        from arm.stationary_sequence import verify_stationary_sequence
        report = verify_stationary_sequence(bundle, args.snapshot, allow_simulated=args.allow_simulated)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if args.command == 'fit-tcp':
        transforms = []
        for path in args.feedback:
            report = read_json(path)
            if (report.get('status') != 'passed' or report.get('application_frames_sent_by_tool') != 0
                    or report.get('source_sha') != bundle.session['robot']['audited_source_sha']
                    or report.get('firmware_version') != bundle.session['robot']['firmware_version']):
                raise ValueError(f'需要真实只读反馈报告：{path}')
            ts = [flange_transform(s['pose_m_rad']) for s in report['samples']]
            if (len(ts) < 10 or max(np.linalg.norm(t[:3, 3]-ts[0][:3, 3]) for t in ts) > .0005
                    or max(np.linalg.norm(cv2.Rodrigues(t[:3, :3] @ ts[0][:3, :3].T)[0]) for t in ts) > np.deg2rad(.1)):
                raise ValueError(f'反馈不足或接触时未停稳：{path}')
            transforms.append(ts[len(ts)//2])
        result = fit_pivot(transforms)
        result['feedback_sources'] = [str(p.resolve()) for p in args.feedback]
        with args.out.open('x') as out:
            json.dump(result, out, ensure_ascii=False, indent=2)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    bridge = WireHandeyeBridge(bundle, args.snapshot,
                              center_height_m=None if args.center_height_mm is None else args.center_height_mm/1000,
                              support_relation_confirmed=args.support_relation_confirmed,
                              installation_confirmed=args.same_installation_confirmed, tool_file=args.tool,
                              base_z_offset_m=args.base_z_offset_mm/1000,
                              fixed_plane_file=args.fixed_plane,
                              defer_depth_plane=(args.command == 'recognize'))
    cfg_path = args.config
    if cfg_path is None and isinstance(getattr(bundle, 'settings', None), dict):
        rel_cfg = bundle.settings.get('config_file')
        if rel_cfg:
            cfg_path = str(ROOT / rel_cfg)
    cfg = load_config(cfg_path)
    cfg['camera']['serial'] = bundle.camera['serial']
    if args.roi is not None:
        cfg['wire']['auto']['roi_xyxy'] = args.roi
    if args.command == 'recognize':
        from segmentation.automatic import AutomaticWireRecognizer
        from segmentation.grasp_policy import apply_grasp_policy, confirm_body_boundary
        from segmentation.wire import save_result
        result = AutomaticWireRecognizer(cfg).recognize(bridge.image)
        boundaries = dict(result.automation.get('terminal_boundary_suggestions', {}))
        boundaries.update(dict(result.automation.get('yolo_auto_boundaries', {})))
        boundaries.update({name: [float(x), float(y)] for name, x, y in args.boundary})
        apply_grasp_policy(result, cfg, boundaries)
        for point in args.boundary_point:
            confirm_body_boundary(result, point, cfg)
        bridge.apply(result, cfg)
        out = args.out or ROOT/'output/wire_grasp'/datetime.now().strftime('recognition_%Y%m%d_%H%M%S_%f')
        saved = save_result(result, out, source_rgb_path=bridge.snapshot/'capture/rgb.png')
        print(f'已保存：{saved}')
        if args.quiet:
            ready = [
                {
                    'candidate_id': p.get('candidate_id'),
                    'status': p.get('status'),
                    'grasp_base_m': p.get('grasp_base_m'),
                    'readiness_blockers': p.get('readiness_blockers', []),
                }
                for p in result.grasp_plans
            ]
            print(json.dumps({'ready_plans': ready}, ensure_ascii=False, indent=2))
        else:
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0
    if args.boundary or args.boundary_point or args.out:
        raise ValueError('preview使用Shift+左键确认、S保存；--boundary/--out用于recognize')
    from segmentation.wire_gui import run
    class NoInput:
        stop_flag = False
    gui_args = SimpleNamespace(from_dir=str(bridge.snapshot/'capture'), wire_auto=True,
                               wire_box=None, wire_point=[], wire_seconds=args.seconds,
                               wire_preview=str(args.canvas) if args.canvas else None, no_target=True)
    return run(cfg, gui_args, NoInput(), handeye_bridge=bridge)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as exc:
        print(f'抓取联调未通过：{exc}', file=sys.stderr)
        sys.exit(2)
