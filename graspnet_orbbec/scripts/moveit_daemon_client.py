#!/usr/bin/env python3
"""零 ROS 导包的轻量 MoveIt 守护客户端（纯标准库，~15ms 启动）。

成功连上常驻 moveit_daemon 且源码指纹匹配时，流式转发 stdout/stderr 并按守护退出码返回；
若守护未启动、指纹过期或显式传入 --no-daemon，返回 75 由外层脚本自动回退冷启 ROS 2。
"""

from __future__ import annotations

from pathlib import Path
import signal
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import daemon_ipc  # noqa: E402

FALLBACK_EXIT_CODE = 75


def send_cancel(sock: str | None = None) -> bool:
    path = sock or daemon_ipc.sock_path('ORBBEC_MOVEIT_DAEMON_SOCK', daemon_ipc.MOVEIT_SOCK)
    try:
        res = daemon_ipc.request(path, {'cmd': 'cancel'}, connect_timeout=0.2, timeout=1.0)
        return bool(res.get('ok'))
    except (OSError, ValueError):
        return False


def run_via_moveit_daemon(argv: list[str], *, cwd: Path | None = None, sock: str | None = None) -> int:
    """尝试通过常驻 moveit_daemon 执行；不可用时返回 FALLBACK_EXIT_CODE (75)。"""
    if '--no-daemon' in argv or daemon_ipc.daemons_disabled():
        return FALLBACK_EXIT_CODE

    sock_path = sock or daemon_ipc.sock_path('ORBBEC_MOVEIT_DAEMON_SOCK', daemon_ipc.MOVEIT_SOCK)
    try:
        health = daemon_ipc.request(sock_path, {'cmd': 'health'}, connect_timeout=0.15, timeout=0.8)
    except (OSError, ValueError):
        return FALLBACK_EXIT_CODE

    if not (health.get('ok') and health.get('ready')):
        return FALLBACK_EXIT_CODE
    if health.get('code_fingerprint') != daemon_ipc.moveit_code_fingerprint(ROOT):
        print(
            '提示：常驻 moveit_daemon 版本已过期，本次回退冷启执行；请重启上位机或运行 scripts/vision_daemons.sh restart',
            file=sys.stderr,
            flush=True,
        )
        return FALLBACK_EXIT_CODE

    cancelled = False

    def _on_signal(signum, _frame):
        nonlocal cancelled
        cancelled = True
        send_cancel(sock_path)

    in_main_thread = threading.current_thread() is threading.main_thread()
    prev_int = prev_term = None
    if in_main_thread:
        prev_int = signal.getsignal(signal.SIGINT)
        prev_term = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)

    def _on_event(ev: dict):
        if ev.get('event') == 'log':
            target = sys.stderr if ev.get('stream') == 'stderr' else sys.stdout
            print(ev.get('line', ''), file=target, flush=True)

    try:
        payload = {
            'cmd': 'run_wire_grasp',
            'argv': list(argv),
            'cwd': str((cwd or Path.cwd()).resolve()),
        }
        done = daemon_ipc.request_stream(sock_path, payload, on_event=_on_event, connect_timeout=0.2, timeout=300.0)
    except (OSError, ValueError):
        if cancelled:
            return 130
        return FALLBACK_EXIT_CODE
    finally:
        if in_main_thread:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)

    if done.get('fallback_cold'):
        return FALLBACK_EXIT_CODE
    if not done.get('ok') and done.get('error') and done.get('exit_code') not in (0, 130):
        # 仅在守护未曾通过流式日志输出错误时兜底打印。
        if not done.get('report_path'):
            print(f"视觉抓取适配失败：{done['error']}", file=sys.stderr, flush=True)
    return int(done.get('exit_code', 0 if done.get('ok') else 2))


def main(argv=None) -> int:
    return run_via_moveit_daemon(list(sys.argv[1:] if argv is None else argv))


if __name__ == '__main__':
    raise SystemExit(main())
