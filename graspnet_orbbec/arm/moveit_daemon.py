#!/usr/bin/env python3
"""常驻预热 ROS 2 Humble MoveIt 执行守护进程。

启动时完成 rclpy 初始化、话题订阅（joint_states/tcp_pose/diagnostics）、TF2 监听与
MoveIt 服务客户端预热，消除每次抓取执行 ~2.4s 的 ROS 2 环境加载与 DDS 发现开销。

安全原则：
- 仍坚持每次起动前实时 fail-fast 校验，绝不跨任务缓存装配轨迹；
- 支持并发 cancel 指令，急停或取消任务时立即中断 MoveGroup/ExecuteTrajectory 并关闭门控；
- 必须以系统 /usr/bin/python3 + ROS 2 Humble 干净环境运行（通过 scripts/run_moveit_daemon.sh 启动）。
"""

from __future__ import annotations

import argparse
from datetime import datetime
import io
import json
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time
from typing import Any, Callable, Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import daemon_ipc  # noqa: E402


_PATH_FLAGS = (
    '--recognition',
    '--binding',
    '--assembly-target',
    '--assembly-fixture',
    '--start-pose',
    '--report',
)


def resolve_argv_paths(argv: list[str], cwd: Path) -> list[str]:
    """将 argv 中的相对路径参数按调用方 cwd 解析为绝对路径。"""
    out = list(argv)
    i = 0
    while i < len(out):
        arg = out[i]
        matched_eq = False
        for flag in _PATH_FLAGS:
            prefix = flag + '='
            if arg.startswith(prefix):
                val = arg[len(prefix):]
                p = Path(val)
                if not p.is_absolute():
                    out[i] = prefix + str((cwd / p).resolve())
                matched_eq = True
                break
        if matched_eq:
            i += 1
            continue
        if arg in _PATH_FLAGS and i + 1 < len(out):
            p = Path(out[i + 1])
            if not p.is_absolute():
                out[i + 1] = str((cwd / p).resolve())
            i += 2
            continue
        i += 1
    return out


class _LineStreamProxy(io.TextIOBase):
    """将 print 输出逐行实时转发到流式队列，同时保留原始标准流日志。"""

    def __init__(self, stream_name: str, out_q: queue.Queue, passthrough):
        self._stream_name = stream_name
        self._q = out_q
        self._passthrough = passthrough
        self._buf = ''

    def write(self, s: str) -> int:
        if not s:
            return 0
        if self._passthrough is not None:
            try:
                self._passthrough.write(s)
                self._passthrough.flush()
            except Exception:
                pass
        self._buf += s
        while '\n' in self._buf:
            line, self._buf = self._buf.split('\n', 1)
            self._q.put({'event': 'log', 'stream': self._stream_name, 'line': line})
        return len(s)

    def flush(self) -> None:
        if self._buf:
            self._q.put({'event': 'log', 'stream': self._stream_name, 'line': self._buf})
            self._buf = ''
        if self._passthrough is not None:
            try:
                self._passthrough.flush()
            except Exception:
                pass


def execute_wire_grasp_on_node(runner, node, args, *, cancel_event: threading.Event | None = None) -> tuple[int, dict]:
    """在已预热的 WireMoveGroup 节点上执行完整抓取/规划流程（与 run_moveit_wire_grasp.main 等价）。"""
    t_main0 = time.perf_counter()
    release_after_assembly = bool(getattr(args, 'release_after_assembly', False))
    return_to_start = bool(getattr(args, 'return_to_start', False))
    start_pose_path = getattr(args, 'start_pose', None)
    assembly_fixture_path = getattr(args, 'assembly_fixture', None)
    assembly_slot = getattr(args, 'slot', 'row0_col0')

    try:
        if args.report is not None and args.report.exists():
            raise ValueError(f'报告路径已存在，拒绝覆盖：{args.report}')
        if args.assembly_target is not None and assembly_fixture_path is not None:
            raise ValueError('--assembly-target 与 --assembly-fixture 互斥，不可同时指定')
        has_assembly = (args.assembly_target is not None) or (assembly_fixture_path is not None)
        if release_after_assembly and not has_assembly:
            raise ValueError('开启 --release-after-assembly 必须同时提供 --assembly-target 或 --assembly-fixture')
        if return_to_start and not has_assembly:
            raise ValueError('开启 --return-to-start 必须同时提供有效的 --assembly-target 或 --assembly-fixture')
        source, recognition = runner.load_recognition(args.recognition)
        source_hash = runner.sha256(source)
        spec = runner.build_motion_spec(
            recognition,
            args.candidate_id,
            frame_id=args.base_frame,
            tip_link=args.tip_link,
            expected_parent_frame=args.expected_parent_frame,
            allow_nominal_urdf_tool=args.allow_nominal_urdf_tool,
            binding_file=args.binding,
        )
        assembly = None
        start_pose = None
        post_assembly_gripper_width = None
        if args.assembly_target is not None:
            assembly = runner.load_assembly_target(
                args.assembly_target, root=runner.ROOT,
                frame_id=args.base_frame, joints=args.joints,
            )
            assembly['planning_gripper_width_m'] = spec['gripper']['close_width_m']
            next(s for s in spec['stages'] if s['name'] == 'lift')['planning_gripper_width_m'] = spec['gripper']['close_width_m']
            spec['stages'].append(assembly)
            spec['warnings'] = list(dict.fromkeys(spec.get('warnings', []) + assembly['warnings']))
        elif assembly_fixture_path is not None:
            expected_serial = spec.get('camera_serial') or recognition.get('camera_serial')
            assembly = runner.load_fixture_slot_stage(
                assembly_fixture_path,
                assembly_slot,
                root=runner.ROOT,
                frame_id=args.base_frame,
                joints=args.joints,
                expected_camera_serial=expected_serial,
                require_converged=True,
            )
            assembly['planning_gripper_width_m'] = spec['gripper']['close_width_m']
            next(s for s in spec['stages'] if s['name'] == 'lift')['planning_gripper_width_m'] = spec['gripper']['close_width_m']
            spec['stages'].append(assembly)
            spec['warnings'] = list(dict.fromkeys(spec.get('warnings', []) + assembly['warnings']))
        if return_to_start:
            if assembly is None or not assembly.get('final_approach'):
                raise ValueError('开启 --return-to-start 需要装配目标包含有效的 final_approach 直线定义')
            if start_pose_path is None:
                raise ValueError('开启 --return-to-start 必须提供有效的 --start-pose')
            start_pose = runner.load_start_pose(
                start_pose_path, root=runner.ROOT,
                frame_id=args.base_frame, joints=args.joints,
            )
            post_assembly_gripper_width = (
                spec['gripper']['open_width_m']
                if release_after_assembly
                else spec['gripper']['close_width_m']
            )
            start_pose['planning_gripper_width_m'] = post_assembly_gripper_width
            spec['stages'].append(start_pose)
            extra_warnings = list(start_pose['warnings'])
            if not release_after_assembly:
                extra_warnings.append('returning_to_start_with_gripper_closed')
            spec['warnings'] = list(dict.fromkeys(spec.get('warnings', []) + extra_warnings))
        if args.execute and not spec['execution_allowed']:
            raise ValueError('真机执行阻断：' + ', '.join(spec['execution_blockers']))
    except (OSError, ValueError) as exc:
        print(f'视觉抓取适配失败：{exc}', file=sys.stderr, flush=True)
        return 2, {'error': str(exc)}

    load_and_spec_ms = round((time.perf_counter() - t_main0) * 1000.0, 1)

    provenance_hashes: list[tuple[Path, str, str]] = []
    if spec.get('execution_allowed') and isinstance(recognition, dict):
        pol = recognition.get('grasp_policy') or {}
        prov = pol.get('source_provenance') if isinstance(pol, dict) else None
        if isinstance(prov, dict) and prov.get('schema_version') == 1 and isinstance(prov.get('files'), dict):
            try:
                snap_root = Path(prov['snapshot']).resolve(strict=True)
                for rel_name, expected_sha in prov['files'].items():
                    provenance_hashes.append((snap_root / rel_name, str(expected_sha), rel_name))
                for key_label in ('tool', 'fixed_plane'):
                    fc = prov.get(key_label)
                    if isinstance(fc, dict) and fc.get('path') and fc.get('sha256'):
                        provenance_hashes.append((Path(fc['path']).resolve(strict=True), str(fc['sha256']), key_label))
                binding_p = Path(args.binding or (runner.ROOT / 'configs/wire_handeye_00R6.json')).resolve(strict=True)
                provenance_hashes.append((binding_p, runner.sha256(binding_p), 'binding'))
                bdoc = json.loads(binding_p.read_text(encoding='utf-8'))
                he_root = Path(bdoc['handeye_root'])
                if not he_root.is_absolute():
                    he_root = (runner.ROOT / he_root).resolve(strict=True)
                rep_dir = he_root / bdoc['calibration_report']
                bsha = bdoc.get('sha256') or {}
                for k_name, fname in (('result', 'result.json'), ('camera', 'camera_used.json'), ('session', 'config_used.json')):
                    if k_name in bsha:
                        provenance_hashes.append((rep_dir / fname, str(bsha[k_name]), f'calibration/{fname}'))
                if bdoc.get('rgbd_parameter_file') and 'rgbd_parameters' in bsha:
                    provenance_hashes.append(
                        ((he_root / bdoc['rgbd_parameter_file']).resolve(strict=True), str(bsha['rgbd_parameters']), 'rgbd_parameters')
                    )
            except (OSError, KeyError, TypeError, ValueError):
                provenance_hashes = []

    t_ros0 = time.perf_counter()
    node.reset_for_job(args, spec, cancel_event=cancel_event)

    def recheck_source():
        if assembly is not None:
            if assembly.get('schema_version') == 2:
                current = runner.load_fixture_slot_stage(
                    assembly['source'],
                    assembly['slot_id'],
                    root=runner.ROOT,
                    frame_id=args.base_frame,
                    joints=args.joints,
                    expected_camera_serial=assembly.get('camera_serial'),
                    require_converged=True,
                )
            else:
                current = runner.load_assembly_target(
                    assembly['source'], root=runner.ROOT,
                    frame_id=args.base_frame, joints=args.joints,
                )
            if current['source_sha256'] != assembly['source_sha256']:
                raise ValueError('装配目标文件在会话期间改变')
        if start_pose is not None:
            current_start = runner.load_start_pose(
                start_pose['source'], root=runner.ROOT,
                frame_id=args.base_frame, joints=args.joints,
            )
            if current_start['source_sha256'] != start_pose['source_sha256']:
                raise ValueError('开始位置文件在会话期间改变')
        if runner.sha256(source) != source_hash:
            raise ValueError('识别文件在会话期间改变')
        if provenance_hashes:
            for dep_path, expected_sha, label in provenance_hashes:
                if runner.sha256(dep_path) != expected_sha:
                    raise ValueError(f'执行前来源文件在会话期间改变：{label}')
            return
        checked = runner.build_motion_spec(
            recognition, args.candidate_id, frame_id=args.base_frame,
            tip_link=args.tip_link, expected_parent_frame=args.expected_parent_frame,
            allow_nominal_urdf_tool=args.allow_nominal_urdf_tool, binding_file=args.binding,
        )
        if not checked['execution_allowed']:
            raise ValueError('执行前来源或视觉门控复验失败：' + ', '.join(checked['execution_blockers']))

    report: dict[str, Any] = {
        'schema_version': 2,
        'status': 'started',
        'execute_requested': bool(args.execute),
        'release_after_assembly': release_after_assembly,
        'return_to_start': return_to_start,
        'source_recognition': str(source),
        'motion_spec': spec,
        'warnings': list(spec.get('warnings', [])),
        'feedback_checks': {},
        'motion_results': [],
        'gripper_results': [],
        'physical_motion_performed': False,
        'execution_backend': 'moveit_daemon',
        'timing_ms': {'load_and_spec_ms': load_and_spec_ms},
        '_t_main_start': t_main0,
    }
    if assembly is not None and assembly.get('schema_version') == 2:
        report['source_assembly_fixture'] = assembly['source']
        report['assembly_slot_id'] = assembly['slot_id']
    if start_pose is not None:
        report['source_start_pose'] = start_pose['source']

    exit_code = 2
    written_path: Path | None = None
    try:
        node.wait_ready(args.execute)
        report['feedback_checks']['parent_tip'] = node._require_parent_tip_identity()
        report['feedback_checks']['initial_joint_positions'] = {
            joint: node._joint_positions[joint] for joint in args.joints
        }
        report['timing_ms']['ros_init_and_wait_ready_ms'] = round((time.perf_counter() - t_ros0) * 1000.0, 1)
        t_asm0 = time.perf_counter()
        if assembly is not None:
            report['feedback_checks']['assembly_runtime_initial'] = node.validate_assembly_goal(assembly)
            if assembly.get('final_approach'):
                prepared = node.prepare_assembly_approach(assembly)
                pre_stages = prepared if isinstance(prepared, list) else [prepared]
                assembly_idx = spec['stages'].index(assembly)
                for offset, pre_stage in enumerate(pre_stages):
                    spec['stages'].insert(assembly_idx + offset, pre_stage)
            if assembly.get('schema_version') == 2:
                app = assembly.get('final_approach') or {}
                axis_tag = f"{'+' if int(app.get('direction', -1)) > 0 else '-'}{str(app.get('axis', 'y')).upper()}"
                print(
                    f"已启用视觉归零工位装配 [{assembly.get('target_id')}]："
                    f"锚定IK后沿 {app.get('frame_id', 'link6')} {axis_tag} "
                    f"直线插入 {float(app.get('distance_m', 0.03))*1000:.1f}mm（现场路径由操作者监护）。",
                    flush=True,
                )
            else:
                print('已启用固定装配转移：抬升后到示教六轴目标；现场路径由操作者测试。', flush=True)
        if start_pose is not None:
            report['feedback_checks']['return_start_runtime_initial'] = node.validate_start_pose_goal(start_pose)
            retract = node.prepare_assembly_retract(assembly, post_assembly_gripper_width)
            assembly_idx = spec['stages'].index(assembly)
            spec['stages'].insert(assembly_idx + 1, retract)
            rspec = retract['retract_spec']
            retract_frame = rspec.get('frame_id', 'base_link')
            retract_axis_tag = f"{'+' if rspec['direction'] > 0 else '-'}{str(rspec.get('axis', 'y')).upper()}"
            print(
                f"已启用安全退回开始位置：装配后沿 {retract_frame} {retract_axis_tag} "
                f"直线退刀 {rspec['distance_m']*1000:.1f}mm 后回到 {start_pose.get('target_id')}",
                flush=True,
            )
        report['timing_ms']['assembly_prepare_ms'] = round((time.perf_counter() - t_asm0) * 1000.0, 1)
        runner.run_motion_sequence(node, args, spec, report, recheck_source)
    except KeyboardInterrupt:
        report['status'] = 'interrupted'
        report['error'] = '操作者中断'
        exit_code = 130
    except Exception as exc:
        report['status'] = 'failed'
        report['error'] = str(exc)
        print(f'视觉抓取适配失败：{exc}', file=sys.stderr, flush=True)
        exit_code = 2
    else:
        exit_code = 0
        print(
            f"{'执行完成' if args.execute else '规划完成'}："
            f"candidate={spec['candidate_id']} stages={len(report['motion_results'])}",
            flush=True,
        )
    finally:
        report.pop('_t_main_start', None)
        report.setdefault('timing_ms', {})['total_ms'] = round((time.perf_counter() - t_main0) * 1000.0, 1)
        report['warnings'] = list(spec.get('warnings', []))
        report.update(node._motion_audit.report())
        report['completed_at'] = datetime.now().astimezone().isoformat()
        report_path = args.report or (
            runner.ROOT / 'output/wire_grasp' /
            f"moveit_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{spec['candidate_id']}" /
            'report.json'
        )
        written_path = runner.write_json_exclusive(report_path, report)
        print(f'报告：{written_path}', flush=True)
        node._cancel_event = None

    return exit_code, {
        'status': report.get('status'),
        'error': report.get('error'),
        'report_path': str(written_path) if written_path is not None else None,
        'timing_ms': dict(report.get('timing_ms') or {}),
    }


class MoveItDaemonService:
    """常驻 MoveIt 守护核心服务（支持测试注入 stub runner/node）。"""

    def __init__(
        self,
        *,
        namespace: str = '/piper_x',
        runner_module=None,
        node_factory: Callable | None = None,
        spin_once_fn: Callable | None = None,
        start_bg_thread: bool = True,
    ):
        self.namespace = namespace
        self.stop = threading.Event()
        self._job_lock = threading.Lock()
        self._spin_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._busy = False
        self.code_fingerprint = daemon_ipc.moveit_code_fingerprint(ROOT)
        self.error: str | None = None
        self.ready = False
        self.warmup_s = 0.0
        self._services_warmed = False

        t0 = time.perf_counter()
        if runner_module is None:
            from scripts import run_moveit_wire_grasp as _runner
            runner_module = _runner
        self._runner = runner_module
        self._spin_once = spin_once_fn or (lambda n, timeout_sec=0.05: self._runner.rclpy.spin_once(n, timeout_sec=timeout_sec))

        default_args = self._runner.parser().parse_args(['--recognition', '/dev/null', '--namespace', namespace])
        self._default_args = default_args
        if node_factory is not None:
            self.node = node_factory(default_args)
        else:
            self.node = self._runner.WireMoveGroup(default_args, {})

        self.warmup_s = time.perf_counter() - t0
        self.ready = True
        self._bg_thread: threading.Thread | None = None
        if start_bg_thread:
            self._bg_thread = threading.Thread(target=self._bg_spin_loop, daemon=True, name='moveit-daemon-spin')
            self._bg_thread.start()

    def _try_warm_services_once(self) -> None:
        """在 move_group 上线后预建持久服务客户端并预拉 URDF，使首次任务 0ms DDS 发现。"""
        move_client = getattr(self.node, '_move', None)
        if move_client is None or not hasattr(move_client, 'server_is_ready'):
            return
        if not move_client.server_is_ready():
            if self._services_warmed:
                self._services_warmed = False
                if hasattr(self.node, '_cached_urdf'):
                    self.node._cached_urdf = None
            return
        if self._services_warmed:
            return
        try:
            r = self._runner
            for kind, svc in (
                (r.GetParameters, 'move_group/get_parameters'),
                (r.GetPositionFK, 'compute_fk'),
                (r.GetPositionIK, 'compute_ik'),
                (r.GetCartesianPath, 'compute_cartesian_path'),
                (r.GetStateValidity, 'check_state_validity'),
            ):
                key = (kind, svc)
                if key not in self.node._service_clients:
                    c = self.node.create_client(kind, r.namespaced(self.node.args.namespace, svc))
                    self.node._service_clients[key] = c
            all_ready = all(c.service_is_ready() for c in self.node._service_clients.values())
            if all_ready:
                if getattr(self.node, '_cached_urdf', None) is None:
                    req = r.GetParameters.Request()
                    req.names = ['robot_description']
                    c = self.node._service_clients[(r.GetParameters, 'move_group/get_parameters')]
                    fut = c.call_async(req)
                    if self.node._spin_for(2.0, fut.done, check_cancel=False) and fut.result() is not None:
                        vals = fut.result().values
                        if vals:
                            self.node._cached_urdf = vals[0].string_value
                self._services_warmed = True
        except Exception:
            pass

    def _bg_spin_loop(self) -> None:
        last_warm_check = 0.0
        while not self.stop.is_set():
            acquired = self._spin_lock.acquire(timeout=0.05)
            if not acquired:
                continue
            try:
                if not self._busy:
                    self._spin_once(self.node, timeout_sec=0.05)
                    now = time.monotonic()
                    if now - last_warm_check >= 0.5:
                        last_warm_check = now
                        self._try_warm_services_once()
            except Exception:
                time.sleep(0.1)
            finally:
                self._spin_lock.release()
            if self._busy:
                time.sleep(0.02)

    def _matches_daemon_config(self, args) -> bool:
        d = self._default_args
        return (
            args.namespace == d.namespace
            and args.joint_state_topic == d.joint_state_topic
            and args.tcp_pose_topic == d.tcp_pose_topic
            and args.gate_service == d.gate_service
            and args.arm_status_topic == d.arm_status_topic
            and args.motor_status_topic == d.motor_status_topic
            and args.gripper_status_topic == d.gripper_status_topic
        )

    def _health_payload(self) -> dict:
        move_client = getattr(self.node, '_move', None)
        move_ready = bool(move_client is not None and hasattr(move_client, 'server_is_ready') and move_client.server_is_ready())
        joints = getattr(self.node, '_joint_positions', {})
        seen = getattr(self.node, '_joint_seen_at', {})
        now = time.monotonic()
        joints_ready = all(j in joints and now - seen.get(j, -1e9) <= 2.5 for j in self._default_args.joints)
        return {
            'ok': True,
            'ready': bool(self.ready),
            'busy': bool(self._busy),
            'namespace': self.namespace,
            'move_server_ready': move_ready,
            'joints_ready': joints_ready,
            'services_warmed': bool(self._services_warmed),
            'warmup_s': round(self.warmup_s, 3),
            'code_fingerprint': self.code_fingerprint,
            'error': self.error,
        }

    def dispatch(self, msg: dict) -> dict | Iterator[dict]:
        cmd = msg.get('cmd')
        if cmd == 'health':
            return self._health_payload()
        if cmd == 'cancel':
            self._cancel_event.set()
            return {'ok': True, 'cancel_requested': True, 'busy': bool(self._busy)}
        if cmd == 'shutdown':
            self._cancel_event.set()
            self.stop.set()
            return {'ok': True}
        if cmd == 'run_wire_grasp':
            return self._handle_run_wire_grasp(msg)
        return {'ok': False, 'error': f'unknown cmd {cmd}'}

    def _handle_run_wire_grasp(self, msg: dict) -> Iterator[dict]:
        raw_argv = list(msg.get('argv') or [])
        cwd = Path(msg.get('cwd') or ROOT)
        argv = resolve_argv_paths(raw_argv, cwd)
        try:
            args = self._runner.parser().parse_args(argv)
        except SystemExit as exc:
            yield {'event': 'done', 'ok': False, 'exit_code': int(exc.code or 2), 'error': '参数解析失败'}
            return
        if not self._matches_daemon_config(args):
            yield {
                'event': 'done',
                'ok': False,
                'fallback_cold': True,
                'exit_code': 75,
                'error': '参数使用了非默认 ROS 命名空间或话题，回退冷启模式',
            }
            return

        if not self._job_lock.acquire(blocking=False):
            yield {'event': 'done', 'ok': False, 'exit_code': 2, 'error': 'MoveIt 守护正忙，已有运动任务在执行'}
            return

        out_q: queue.Queue = queue.Queue()
        self._cancel_event.clear()
        self._busy = True

        def _worker():
            orig_out, orig_err = sys.stdout, sys.stderr
            proxy_out = _LineStreamProxy('stdout', out_q, orig_out)
            proxy_err = _LineStreamProxy('stderr', out_q, orig_err)
            try:
                with self._spin_lock:
                    sys.stdout, sys.stderr = proxy_out, proxy_err
                    try:
                        code, meta = execute_wire_grasp_on_node(
                            self._runner, self.node, args, cancel_event=self._cancel_event
                        )
                    finally:
                        proxy_out.flush()
                        proxy_err.flush()
                        sys.stdout, sys.stderr = orig_out, orig_err
                out_q.put({
                    'event': 'done',
                    'ok': code == 0,
                    'exit_code': int(code),
                    **meta,
                })
            except Exception as exc:
                proxy_out.flush()
                proxy_err.flush()
                out_q.put({
                    'event': 'done',
                    'ok': False,
                    'exit_code': 2,
                    'error': f'{type(exc).__name__}: {exc}',
                })
            finally:
                self._busy = False
                self._job_lock.release()

        t = threading.Thread(target=_worker, daemon=True, name='moveit-daemon-job')
        t.start()
        while True:
            item = out_q.get()
            yield item
            if item.get('event') == 'done':
                break

    def cleanup(self) -> None:
        self._cancel_event.set()
        self.stop.set()
        if self._bg_thread is not None:
            self._bg_thread.join(timeout=1.5)
        with self._spin_lock:
            try:
                self.node.destroy_node()
            except Exception:
                pass


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--namespace', default='/piper_x')
    p.add_argument('--socket', default=daemon_ipc.sock_path('ORBBEC_MOVEIT_DAEMON_SOCK', daemon_ipc.MOVEIT_SOCK))
    args = p.parse_args(argv)

    from scripts import run_moveit_wire_grasp as _runner

    _runner.rclpy.init(signal_handler_options=_runner.SignalHandlerOptions.SIGTERM)
    service = MoveItDaemonService(namespace=args.namespace, runner_module=_runner)
    server = daemon_ipc.JsonUnixServer(args.socket, service.dispatch)
    server.serve_in_thread()
    signal.signal(signal.SIGTERM, lambda *_: (service._cancel_event.set(), service.stop.set()))
    print(
        f'moveit_daemon 就绪 socket={args.socket} ready={service.ready} '
        f'namespace={args.namespace} warmup_s={service.warmup_s:.2f}',
        flush=True,
    )
    try:
        while not service.stop.wait(0.2):
            pass
    except KeyboardInterrupt:
        service._cancel_event.set()
        service.stop.set()
    finally:
        try:
            server.cleanup()
        finally:
            service.cleanup()
            _runner.rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
