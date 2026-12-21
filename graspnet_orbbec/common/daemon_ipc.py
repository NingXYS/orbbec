"""常驻视觉服务共用的 Unix socket JSON 行协议（仅标准库，客户端可毫秒级导入）。"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import socket
import socketserver
import threading

CAMERA_SOCK = '/tmp/orbbec_gemini305_daemon.sock'
CAN_SOCK = '/tmp/orbbec_can_feedback_daemon.sock'
YOLO_SOCK = '/tmp/orbbec_yolo_daemon.sock'
MOVEIT_SOCK = '/tmp/orbbec_moveit_daemon.sock'

YOLO_FINGERPRINT_FILES = (
    'configs/gemini305_yolo_seg.yaml',
    'segmentation/yolo_daemon.py',
    'segmentation/yolo_wire.py',
    'segmentation/automatic.py',
    'segmentation/wire.py',
    'segmentation/grasp_policy.py',
    'segmentation/phase17_geometry/policy.py',
    'segmentation/path_validation.py',
    'arm/wire_geometry.py',
    'arm/handeye_bridge.py',
    'arm/source_validation.py',
)

MOVEIT_FINGERPRINT_FILES = (
    'scripts/run_moveit_wire_grasp.py',
    'arm/moveit_daemon.py',
    'arm/moveit_wire_adapter.py',
    'arm/assembly_target.py',
    'arm/assembly_fixture.py',
    'arm/start_pose.py',
    'arm/source_validation.py',
    'arm/feedback_safety.py',
    'arm/grasp_angle.py',
    'arm/handeye_bridge.py',
    'arm/wire_geometry.py',
)


def _files_fingerprint(project_root: Path, rel_files: tuple[str, ...]) -> str:
    root = Path(project_root)
    h = hashlib.sha256()
    for rel in rel_files:
        p = root / rel
        h.update(rel.encode('utf-8'))
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def yolo_code_fingerprint(project_root: Path) -> str:
    """对识别与深度重算链路的关键源码计算短 SHA-256 指纹，用于检测过期常驻服务。"""
    return _files_fingerprint(project_root, YOLO_FINGERPRINT_FILES)


def moveit_code_fingerprint(project_root: Path) -> str:
    """对 MoveIt 执行链路关键源码计算短 SHA-256 指纹，用于检测过期常驻 MoveIt 守护。"""
    return _files_fingerprint(project_root, MOVEIT_FINGERPRINT_FILES)


def sock_path(env_name, default):
    return os.environ.get(env_name) or default


def daemons_disabled():
    return os.environ.get('ORBBEC_DISABLE_DAEMONS') == '1'


def request(path, payload, *, connect_timeout=0.3, timeout=30.0):
    """发送一次请求；任何连接失败抛 OSError，由调用方决定是否回退。"""
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        client.settimeout(connect_timeout)
        client.connect(str(path))
        client.settimeout(timeout)
        client.sendall((json.dumps(payload, ensure_ascii=False) + '\n').encode())
        data = b''
        while not data.endswith(b'\n'):
            chunk = client.recv(1 << 16)
            if not chunk:
                break
            data += chunk
    finally:
        client.close()
    if not data:
        raise OSError('常驻服务无响应')
    return json.loads(data.decode())


def request_stream(path, payload, *, on_event=None, connect_timeout=0.3, timeout=300.0):
    """发送流式请求：接收多行 NDJSON 事件，遇到 event=='done' 或连接结束返回最终结果。"""
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    final_msg = None
    try:
        client.settimeout(connect_timeout)
        client.connect(str(path))
        client.settimeout(timeout)
        client.sendall((json.dumps(payload, ensure_ascii=False) + '\n').encode())
        rfile = client.makefile('rb')
        try:
            for raw in rfile:
                if not raw.strip():
                    continue
                msg = json.loads(raw.decode())
                if on_event is not None:
                    on_event(msg)
                if msg.get('event') == 'done' or 'event' not in msg:
                    final_msg = msg
                    break
        finally:
            rfile.close()
    finally:
        client.close()
    if final_msg is None:
        raise OSError('常驻流式服务未返回结束响应')
    return final_msg


def healthy(path, **expect):
    """health 返回 ok 且 ready，并满足 expect 中的字段相等。"""
    try:
        reply = request(path, {'cmd': 'health'}, connect_timeout=0.2, timeout=2.0)
    except (OSError, ValueError):
        return False
    return bool(reply.get('ok') and reply.get('ready')
                and all(reply.get(k) == v for k, v in expect.items()))


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        line = self.rfile.readline()
        if not line:
            return
        try:
            message = json.loads(line.decode())
            reply = self.server.dispatch(message)
        except Exception as exc:  # 服务端不得因单次请求失败退出
            reply = {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
        if isinstance(reply, dict):
            self.wfile.write((json.dumps(reply, ensure_ascii=False) + '\n').encode())
            self.wfile.flush()
            return
        try:
            for item in reply:
                self.wfile.write((json.dumps(item, ensure_ascii=False) + '\n').encode())
                self.wfile.flush()
        except BrokenPipeError:
            pass
        except Exception as exc:
            try:
                err = {'event': 'done', 'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
                self.wfile.write((json.dumps(err, ensure_ascii=False) + '\n').encode())
                self.wfile.flush()
            except OSError:
                pass


class JsonUnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, path, dispatch):
        self.path = str(path)
        if os.path.exists(self.path):
            # 只清理无人监听的陈旧 socket，绝不抢占存活服务。
            try:
                request(self.path, {'cmd': 'health'}, connect_timeout=0.2, timeout=1.0)
            except (OSError, ValueError):
                os.unlink(self.path)
            else:
                raise RuntimeError(f'已有常驻服务占用 {self.path}')
        self.dispatch = dispatch
        super().__init__(self.path, _Handler)
        os.chmod(self.path, 0o600)

    def serve_in_thread(self):
        thread = threading.Thread(target=self.serve_forever, daemon=True, name='daemon-ipc')
        thread.start()
        return thread

    def cleanup(self):
        try:
            self.shutdown()
        finally:
            self.server_close()
            Path(self.path).unlink(missing_ok=True)
