#!/usr/bin/env python3
"""一键完成：采图 -> YOLO-Seg 自动识别与对齐深度3D定位 -> 自动选最优候选 -> MoveIt 规划/可选执行。

当常驻视觉守护（camera/can/yolo）与常驻 MoveIt 守护均就绪时，在单进程内采用并行流水线：
- camera_daemon 抓帧落盘后，立即并行运行 CAN 0.22s 后窗静止验证 与 yolo_daemon 推理；
- 校验完成后直接复用推理结果完成 3D 定位、全量无损落盘与候选挑选；
- 直接通过 Unix Socket 调用常驻 moveit_daemon，消除子进程与 ROS 2 冷启动开销。
任一守护未就绪或显式传入 --no-daemon 时，自动回退原有子进程冷启动路径。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import daemon_ipc  # noqa: E402
from scripts import moveit_daemon_client  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog='bash scripts/run_auto_wire_grasp.sh',
        description=(
            '一键完成：采图 -> YOLO-Seg 自动识别与对齐深度3D定位 -> 自动选最优候选 -> MoveIt 规划/可选执行\n'
            '默认只做 MoveIt 规划验收（plan_only）；加 --execute 才允许真机动作。'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument('--execute', action='store_true', help='允许真机执行（默认仅规划）')
    p.add_argument('--auto-enable', action='store_true', help='仅与 --execute 同用：执行前自动调用 /piper_x/enable_agx_arm')
    p.add_argument('--snapshot', default='', help='跳过采图，直接复用已有静止配对快照目录')
    p.add_argument('--candidate-id', default='', help='显式指定候选ID，覆盖自动挑选')
    p.add_argument('--config', default='configs/gemini305_yolo_seg.yaml', help='视觉配置（默认 configs/gemini305_yolo_seg.yaml）')
    p.add_argument('--binding', default='configs/wire_handeye_00R6.json', help='手眼标定绑定（默认 configs/wire_handeye_00R6.json）')
    p.add_argument('--tool', default='configs/wire_tool_piper_x_135mm_00R6.json', help='夹爪工具文件（默认 configs/wire_tool_piper_x_135mm_00R6.json）')
    p.add_argument('--assembly-target', default=None, help='固定装配目标（Schema v1，默认 configs/wire_assembly_fixed_20261106.json）')
    p.add_argument('--assembly-fixture', default='', help='视觉归零工位配置（Schema v2，与 --assembly-target / --no-assembly 互斥）')
    p.add_argument('--slot', default=None, help='工位孔位 ID（默认 row0_col0，仅与 --assembly-fixture 同用）')
    p.add_argument('--no-assembly', action='store_true', help='不转移到装配点（仅抓取并抬升）')
    p.add_argument('--release-after-assembly', action='store_true', help='装配到达验收后松开夹爪（不可与 --no-assembly 同用）')
    p.add_argument('--return-to-start', action='store_true', help='装配后沿直线退刀（v1: base_link Y / v2: link6 -Z）并回到开始位置')
    p.add_argument('--start-pose', default='', help='开始位置配置文件（默认 configs/wire_start_pose.json）')
    p.add_argument('--no-daemon', action='store_true', help='禁用常驻守护，强制使用子进程冷启链路')
    return p


def _abs(path_str: str) -> str:
    p = Path(path_str)
    return str(p if p.is_absolute() else (ROOT / p).resolve())


def _yolo_daemon_ready(yolo_sock: str) -> bool:
    try:
        h = daemon_ipc.request(yolo_sock, {'cmd': 'health'}, connect_timeout=0.15, timeout=0.8)
    except (OSError, ValueError):
        return False
    if not (h.get('ok') and h.get('ready')):
        return False
    return h.get('code_fingerprint') == daemon_ipc.yolo_code_fingerprint(ROOT)


def _vision_daemons_ready(binding_path: Path) -> tuple[bool, bool]:
    """返回 (can_cam_ready, yolo_ready)。"""
    if daemon_ipc.daemons_disabled():
        return False, False
    yolo_sock = daemon_ipc.sock_path('ORBBEC_YOLO_DAEMON_SOCK', daemon_ipc.YOLO_SOCK)
    yolo_ok = _yolo_daemon_ready(yolo_sock)
    try:
        bdoc = json.loads(binding_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False, yolo_ok
    if bdoc.get('localization_mode', 'board_plane') != 'sdk_sw_aligned_depth':
        return False, yolo_ok
    cam_sock = daemon_ipc.sock_path('ORBBEC_CAMERA_DAEMON_SOCK', daemon_ipc.CAMERA_SOCK)
    can_sock = daemon_ipc.sock_path('ORBBEC_CAN_DAEMON_SOCK', daemon_ipc.CAN_SOCK)
    cap_ok = (
        daemon_ipc.healthy(cam_sock, serial=bdoc.get('camera_serial'))
        and daemon_ipc.healthy(can_sock, channel=bdoc.get('channel'))
    )
    return cap_ok, yolo_ok


def _finalize_can_and_pair(
    *,
    binding_abs: str,
    snap_dir: Path,
    t_rgb: float,
    t_depth: float,
    can_sock: str,
) -> Path:
    """在后台线程中等待 CAN 后窗、导出 robot.json、执行 verify_snapshot 并落盘 pair.json。"""
    exp_res = daemon_ipc.request(
        can_sock,
        {
            'cmd': 'export_window',
            'min_image_s': min(t_rgb, t_depth),
            'max_image_s': max(t_rgb, t_depth),
            'pre_s': 0.25,
            'post_s': 0.22,
            'stationary_window_s': 0.20,
            'output_path': str(snap_dir / 'robot.json'),
        },
        timeout=6.0,
    )
    if not exp_res.get('ok'):
        raise ValueError(exp_res.get('error') or 'CAN 守护导出窗口反馈失败')

    from arm.handeye_bridge import HandeyeBundle, sha256
    from arm.stationary_capture import verify_snapshot
    from arm.wire_geometry import flange_transform

    bundle = HandeyeBundle(binding_abs)
    verified = verify_snapshot(bundle, snap_dir)
    pair = {
        'status': 'paired_stationary',
        'data_origin': 'physical_camera',
        'capture_schema_version': 2,
        'capture_kind': 'single_stationary_snapshot',
        'capture_backend': 'fast_daemons',
        'calibration_sha256': bundle.settings['sha256'],
        'image_sha256': sha256(snap_dir / 'capture/rgb.png'),
        'T_base_flange': flange_transform(verified['robot_pose']).tolist(),
        'verification': verified,
        'robot_motion_commands_sent': 0,
        'hardware_sync_verified': False,
        'exposure_pose_verified': False,
    }
    (snap_dir / 'pair.json').write_text(json.dumps(pair, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return snap_dir


def run_parallel_capture_and_recognize(
    *,
    binding_abs: str,
    config_abs: str,
    tool_abs: str,
    snap_dir: Path,
    rec_dir: Path,
    candidate_id: str,
) -> dict:
    """单进程并行流水线：抓帧 -> (CAN 0.22s 后窗校验 || YOLO 视觉推理) -> 3D 定位+同步落盘+选候选。"""
    cam_sock = daemon_ipc.sock_path('ORBBEC_CAMERA_DAEMON_SOCK', daemon_ipc.CAMERA_SOCK)
    can_sock = daemon_ipc.sock_path('ORBBEC_CAN_DAEMON_SOCK', daemon_ipc.CAN_SOCK)
    yolo_sock = daemon_ipc.sock_path('ORBBEC_YOLO_DAEMON_SOCK', daemon_ipc.YOLO_SOCK)

    t0 = time.perf_counter()
    snap_dir = snap_dir.resolve()
    snap_dir.mkdir(parents=True, exist_ok=False)
    try:
        wait_res = daemon_ipc.request(
            can_sock,
            {'cmd': 'wait_stationary', 'window_s': 0.25, 'timeout_s': 5.0},
            timeout=8.0,
        )
        if not wait_res.get('ok'):
            raise ValueError(wait_res.get('error') or 'CAN 守护等待停稳失败')

        snap_res = daemon_ipc.request(
            cam_sock,
            {'cmd': 'snapshot', 'output_dir': str(snap_dir / 'capture')},
            timeout=8.0,
        )
        if not snap_res.get('ok'):
            raise ValueError(snap_res.get('error') or '相机守护抓拍失败')
        t_cam_done = time.perf_counter()

        t_rgb = float(snap_res['rgb_host_receive_s'])
        t_depth = float(snap_res['depth_host_receive_s'])
        rgb_path = str(snap_dir / 'capture/rgb.png')

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_can = pool.submit(
                _finalize_can_and_pair,
                binding_abs=binding_abs,
                snap_dir=snap_dir,
                t_rgb=t_rgb,
                t_depth=t_depth,
                can_sock=can_sock,
            )
            fut_infer = pool.submit(
                daemon_ipc.request,
                yolo_sock,
                {
                    'cmd': 'infer_image',
                    'rgb_path': rgb_path,
                    'config': config_abs,
                    'binding': binding_abs,
                },
                connect_timeout=0.3,
                timeout=30.0,
            )
            fut_can.result()
            infer_res = fut_infer.result()
        t_par_done = time.perf_counter()

        if not infer_res.get('ok'):
            raise ValueError(infer_res.get('error') or '常驻 YOLO 守护推理失败')
        print(f'配对快照已保存：{snap_dir}', flush=True)

        fin_res = daemon_ipc.request(
            yolo_sock,
            {
                'cmd': 'finalize_recognize',
                'infer_token': infer_res['infer_token'],
                'binding': binding_abs,
                'config': config_abs,
                'snapshot': str(snap_dir),
                'center_height_mm': None,
                'support_relation_confirmed': False,
                'same_installation_confirmed': True,
                'tool': tool_abs,
                'fixed_plane': None,
                'base_z_offset_mm': 0.0,
                'boundary': [],
                'boundary_point': [],
                'roi': None,
                'out': str(rec_dir.resolve()),
                'quiet': True,
                'select_candidate': True,
                'candidate_id': candidate_id or None,
            },
            connect_timeout=0.3,
            timeout=30.0,
        )
        t_fin_done = time.perf_counter()
        if not fin_res.get('ok'):
            raise ValueError(fin_res.get('error') or '常驻 YOLO 守护 3D 定位失败')
        fin_res['pipeline_timing_ms'] = {
            'camera_snapshot_ms': round((t_cam_done - t0) * 1000.0, 1),
            'parallel_can_and_infer_ms': round((t_par_done - t_cam_done) * 1000.0, 1),
            'finalize_3d_and_save_ms': round((t_fin_done - t_par_done) * 1000.0, 1),
            'vision_total_ms': round((t_fin_done - t0) * 1000.0, 1),
        }
        return fin_res
    except BaseException as error:
        failed_p = snap_dir / 'FAILED.json'
        if not (snap_dir / 'pair.json').exists() and not failed_p.exists():
            try:
                failed_p.write_text(
                    json.dumps({'error': str(error), 'robot_motion_commands_sent': 0}, ensure_ascii=False),
                    encoding='utf-8',
                )
            except OSError:
                pass
        raise


def _run_subprocess_checked(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main(argv=None) -> int:
    t_start = time.perf_counter()
    args = build_parser().parse_args(argv)

    assembly_target_explicit = args.assembly_target is not None
    assembly_target = args.assembly_target if assembly_target_explicit else 'configs/wire_assembly_fixed_20261106.json'
    assembly_slot_explicit = args.slot is not None
    assembly_slot = args.slot if assembly_slot_explicit else 'row0_col0'

    if args.auto_enable and not args.execute:
        print('错误：--auto-enable 仅可与 --execute 同时使用', file=sys.stderr)
        return 2
    if args.assembly_fixture and assembly_target_explicit:
        print('错误：--assembly-fixture 与 --assembly-target 互斥，不可同时指定', file=sys.stderr)
        return 2
    if args.assembly_fixture and args.no_assembly:
        print('错误：--assembly-fixture 不可与 --no-assembly 同时使用', file=sys.stderr)
        return 2
    if assembly_slot_explicit and not args.assembly_fixture:
        print('错误：--slot 仅可与 --assembly-fixture 同时使用', file=sys.stderr)
        return 2
    if args.no_assembly and (args.release_after_assembly or args.return_to_start):
        print('错误：--release-after-assembly 与 --return-to-start 不可与 --no-assembly 同时使用', file=sys.stderr)
        return 2

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    binding_abs = _abs(args.binding)
    config_abs = _abs(args.config)
    tool_abs = _abs(args.tool)

    snapshot_rel = args.snapshot or f'output/wire_grasp/real_{stamp}'
    rec_rel = f'output/wire_grasp/recognition_{stamp}'
    snap_dir = Path(_abs(snapshot_rel))
    rec_dir = Path(_abs(rec_rel))

    use_daemons = (not args.no_daemon) and (not daemon_ipc.daemons_disabled())
    cap_ready, yolo_ready = _vision_daemons_ready(Path(binding_abs)) if use_daemons else (False, False)

    chosen_id = ''
    selection_meta: dict = {}

    if not args.snapshot and cap_ready and yolo_ready:
        print(f'[1/4] 并行快速采图+识别到 {snapshot_rel} -> {rec_rel} ...', flush=True)
        print(f'[2/4] YOLO-Seg 自动识别 + 对齐深度 3D 定位 -> {rec_rel} ...', flush=True)
        fin_res = run_parallel_capture_and_recognize(
            binding_abs=binding_abs,
            config_abs=config_abs,
            tool_abs=tool_abs,
            snap_dir=snap_dir,
            rec_dir=rec_dir,
            candidate_id=args.candidate_id,
        )
        chosen_id = str(fin_res['chosen_id'])
        selection_meta = dict(fin_res.get('selection_meta') or {})
        pt = fin_res['pipeline_timing_ms']
        ts = fin_res.get('timing_s') or {}
        print(f'已保存：{fin_res["saved"]}', flush=True)
        print('[3/4] 自动选择最优可执行候选 ...', flush=True)
        if args.candidate_id:
            print(f"选中候选: {chosen_id} (手动指定) grasp_base_m={selection_meta.get('grasp_base_m')}", file=sys.stderr, flush=True)
        else:
            print(
                f"选中候选: {selection_meta['candidate_id']} (stage={selection_meta['stage']}, "
                f"conf={selection_meta['terminal_confidence']:.2f}, ready={selection_meta['ready_count']}) "
                f"grasp_base_m={selection_meta['grasp_base_m']}",
                file=sys.stderr,
                flush=True,
            )
        print(f'  可视化叠加图: {rec_rel}/overlay.png', flush=True)
        print(
            f"[耗时] 视觉前置总计 {pt['vision_total_ms']:.0f}ms "
            f"(并行流水线: 相机抓帧 {pt['camera_snapshot_ms']:.0f}ms + "
            f"并行[CAN后窗||YOLO推理] {pt['parallel_can_and_infer_ms']:.0f}ms + "
            f"3D与落盘 {pt['finalize_3d_and_save_ms']:.0f}ms "
            f"[桥接 {ts.get('bridge_init_s', 0)*1000:.0f}ms + 3D {ts.get('bridge_s', 0)*1000:.0f}ms + 落盘 {ts.get('save_s', 0)*1000:.0f}ms])",
            flush=True,
        )
    else:
        t_cap0 = time.perf_counter()
        if not args.snapshot:
            print(f'[1/4] 采图到 {snapshot_rel} ...', flush=True)
            cap_cmd = ['bash', str(ROOT / 'scripts/run_wire_grasp.sh'), '--binding', args.binding, 'capture', '--out', snapshot_rel]
            if args.no_daemon:
                cap_cmd.append('--no-daemon')
            _run_subprocess_checked(cap_cmd)
        else:
            print(f'[1/4] 复用已有快照: {snapshot_rel}', flush=True)
        t_cap_ms = (time.perf_counter() - t_cap0) * 1000.0

        t_rec0 = time.perf_counter()
        print(f'[2/4] YOLO-Seg 自动识别 + 对齐深度 3D 定位 -> {rec_rel} ...', flush=True)
        if yolo_ready and use_daemons:
            yolo_sock = daemon_ipc.sock_path('ORBBEC_YOLO_DAEMON_SOCK', daemon_ipc.YOLO_SOCK)
            rec_res = daemon_ipc.request(
                yolo_sock,
                {
                    'cmd': 'recognize',
                    'binding': binding_abs,
                    'config': config_abs,
                    'snapshot': str(snap_dir),
                    'center_height_mm': None,
                    'support_relation_confirmed': False,
                    'same_installation_confirmed': True,
                    'tool': tool_abs,
                    'fixed_plane': None,
                    'base_z_offset_mm': 0.0,
                    'boundary': [],
                    'boundary_point': [],
                    'roi': None,
                    'out': str(rec_dir),
                    'quiet': True,
                    'select_candidate': True,
                    'candidate_id': args.candidate_id or None,
                },
                connect_timeout=0.3,
                timeout=30.0,
            )
            if not rec_res.get('ok'):
                raise ValueError(rec_res.get('error') or '常驻 YOLO 守护识别失败')
            chosen_id = str(rec_res['chosen_id'])
            selection_meta = dict(rec_res.get('selection_meta') or {})
            print(f'已保存：{rec_res["saved"]}', flush=True)
            t_rec_ms = (time.perf_counter() - t_rec0) * 1000.0
            print('[3/4] 自动选择最优可执行候选 ...', flush=True)
            if args.candidate_id:
                print(f"选中候选: {chosen_id} (手动指定) grasp_base_m={selection_meta.get('grasp_base_m')}", file=sys.stderr, flush=True)
            else:
                print(
                    f"选中候选: {selection_meta['candidate_id']} (stage={selection_meta['stage']}, "
                    f"conf={selection_meta['terminal_confidence']:.2f}, ready={selection_meta['ready_count']}) "
                    f"grasp_base_m={selection_meta['grasp_base_m']}",
                    file=sys.stderr,
                    flush=True,
                )
        else:
            rec_cmd = [
                'bash', str(ROOT / 'scripts/run_wire_grasp.sh'),
                '--binding', args.binding,
                '--config', args.config,
                'recognize',
                '--snapshot', snapshot_rel,
                '--same-installation-confirmed',
                '--tool', args.tool,
                '--out', rec_rel,
                '--quiet',
            ]
            if args.no_daemon:
                rec_cmd.append('--no-daemon')
            _run_subprocess_checked(rec_cmd)
            t_rec_ms = (time.perf_counter() - t_rec0) * 1000.0
            print('[3/4] 自动选择最优可执行候选 ...', flush=True)
            from arm.moveit_wire_adapter import load_recognition, select_best_auto_candidate, select_grasp_plan
            _, rec_doc = load_recognition(rec_dir / 'recognition.json')
            if args.candidate_id:
                plan = select_grasp_plan(rec_doc, args.candidate_id)
                blockers = plan.get('readiness_blockers', [])
                if blockers:
                    raise SystemExit(f'指定候选 {args.candidate_id} 存在阻断: {blockers}')
                chosen_id = args.candidate_id
                print(f"选中候选: {chosen_id} (手动指定) grasp_base_m={plan.get('grasp_base_m')}", file=sys.stderr, flush=True)
            else:
                _, _, meta = select_best_auto_candidate(rec_doc)
                chosen_id = meta['candidate_id']
                print(
                    f"选中候选: {meta['candidate_id']} (stage={meta['stage']}, "
                    f"conf={meta['terminal_confidence']:.2f}, ready={meta['ready_count']}) "
                    f"grasp_base_m={meta['grasp_base_m']}",
                    file=sys.stderr,
                    flush=True,
                )
        t_pre_ms = (time.perf_counter() - t_start) * 1000.0
        print(f'  可视化叠加图: {rec_rel}/overlay.png', flush=True)
        print(f'[耗时] 视觉前置总计 {t_pre_ms:.0f}ms (采图 {t_cap_ms:.0f}ms + 识别3D落盘与选候选 {t_rec_ms:.0f}ms)', flush=True)

    if args.execute and args.auto_enable:
        print('[4/4] 自动使能机械臂并执行 MoveIt 抓取 ...', flush=True)
        enable_cmd = (
            'set +u; '
            'source /opt/ros/humble/setup.bash; '
            f'source "{ROOT.parent / "agilex_official_ws/install_humble/setup.bash"}"; '
            'set -u; '
            'export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-93}"; '
            'export ROS_LOCALHOST_ONLY=1; '
            'export RMW_IMPLEMENTATION=rmw_fastrtps_cpp; '
            'ros2 service call /piper_x/enable_agx_arm std_srvs/srv/SetBool "{data: true}"'
        )
        _run_subprocess_checked(['bash', '-c', enable_cmd])
    else:
        print(f"[4/4] MoveIt {'真机执行' if args.execute else '只规划验收'} ...", flush=True)

    plan_report = f'output/wire_grasp/plan_{stamp}/report.json'
    moveit_args = [
        '--recognition', f'{rec_rel}/recognition.json',
        '--binding', args.binding,
        '--candidate-id', chosen_id,
        '--report', plan_report,
    ]
    if not args.no_assembly:
        if args.assembly_fixture:
            moveit_args.extend(['--assembly-fixture', args.assembly_fixture, '--slot', assembly_slot])
        else:
            moveit_args.extend(['--assembly-target', assembly_target])
    if args.release_after_assembly:
        moveit_args.append('--release-after-assembly')
    if args.return_to_start:
        moveit_args.append('--return-to-start')
    if args.start_pose:
        moveit_args.extend(['--start-pose', args.start_pose])
    if args.execute:
        moveit_args.append('--execute')
    if args.no_daemon:
        moveit_args.append('--no-daemon')

    rc = moveit_daemon_client.FALLBACK_EXIT_CODE
    if use_daemons:
        rc = moveit_daemon_client.run_via_moveit_daemon(moveit_args, cwd=ROOT)
    if rc == moveit_daemon_client.FALLBACK_EXIT_CODE:
        proc = subprocess.run(
            ['bash', str(ROOT / 'scripts/run_moveit_wire_grasp.sh'), *moveit_args],
            cwd=str(ROOT),
            check=False,
        )
        rc = proc.returncode

    if rc != 0:
        return rc

    print(f'完成。规划/执行报告: {plan_report}', flush=True)
    print(f'识别叠加图: {rec_rel}/overlay.png', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
