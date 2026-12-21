"""CAN0 只读检查、官方驱动进程组管理、ROS 2 桥接子进程托管、互斥任务队列与 SSE 事件总线。"""

from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
import uuid
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

from web_ui.ros_bridge import build_offline_telemetry

LOCK_FILE_PATH = Path("/tmp/piper_x_official_can0.lock")
DRIVER_PGREP_PATTERN = r"^/usr/bin/python3 .*/agx_arm_ctrl/agx_arm_ctrl_single .*__ns:=/piper_x( |$)"
CAN0_SETUP_HINT = (
    "sudo ip link set can0 down 2>/dev/null; "
    "sudo ip link set can0 type can bitrate 1000000 && sudo ip link set can0 up"
)
PHYSICAL_ESTOP_NOTE = "软件急停仅调用 /piper_x/emergency_stop 并中断任务；实体急停按钮具有最高优先级！"

STANDARD_STAGES: Tuple[Tuple[str, str], ...] = (
    ("capture", "采图"),
    ("recognize", "识别"),
    ("pregrasp", "预抓取"),
    ("grasp", "抓取"),
    ("gripper_close", "闭合"),
    ("lift", "抬升"),
    ("assembly_entry", "装配入口"),
    ("assembly", "装配末段"),
    ("gripper_release", "松爪"),
    ("assembly_retract", "直线退刀"),
    ("return_start", "回起始位"),
)

STAGE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("capture", re.compile(r"(?:\[1/4\]|采图|capture_snapshot|配对快照已保存)")),
    ("recognize", re.compile(r"(?:\[2/4\]|YOLO-Seg|AutomaticWireRecognizer|识别叠加图|recognition_)")),
    ("pregrasp", re.compile(r"\bpregrasp\b|预抓取")),
    ("grasp", re.compile(r"(?<!pre)\bgrasp\b(?!_)|到达抓取|规划抓取")),
    ("gripper_close", re.compile(r"gripper_close|闭合夹爪|command_gripper.*expect_open=False")),
    ("lift", re.compile(r"\blift\b|抬升")),
    ("assembly_entry", re.compile(r"\bassembly_entry\b|装配入口")),
    ("assembly", re.compile(r"(?<!_)\bassembly\b(?!_entry|_retract)|装配末段|装配工具系直线")),
    ("gripper_release", re.compile(r"gripper_release|松爪|expect_open=True|release_after_assembly")),
    ("assembly_retract", re.compile(r"\bassembly_retract\b|\+Y\s*退刀|-Z\s*退刀|直线退刀|工具系退刀")),
    ("return_start", re.compile(r"\breturn_start\b|回起始位|回开始位|move_to_start_pose")),
)


ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
ROS_STAMP_RE = re.compile(r"\[\d{9,12}\.\d+\]")
CV2_QT_ENV_KEYS = (
    "QT_QPA_PLATFORM_PLUGIN_PATH",
    "QT_QPA_FONTDIR",
    "QT_PLUGIN_PATH",
    "QML2_IMPORT_PATH",
    "QT_QPA_PLATFORM",
)
CONDA_ENV_KEYS = (
    "PYTHONPATH",
    "PYTHONHOME",
    "AMENT_PREFIX_PATH",
    "COLCON_PREFIX_PATH",
    "CMAKE_PREFIX_PATH",
    "LD_LIBRARY_PATH",
    "CONDA_PREFIX",
    "CONDA_DEFAULT_ENV",
    "CONDA_SHLVL",
    "VIRTUAL_ENV",
)


def strip_ansi(text: str) -> str:
    return ANSI_ESCAPE_RE.sub("", text)


def normalize_log_signature(line: str) -> str:
    return ROS_STAMP_RE.sub("[TS]", line).strip()


def build_clean_subprocess_env(
    *,
    strip_conda: bool = False,
    base_env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Strip cv2-injected Qt plugin paths (which crash system rviz2) and optionally Conda vars."""
    env = dict(os.environ if base_env is None else base_env)
    for key in CV2_QT_ENV_KEYS:
        val = env.get(key)
        if val is None:
            continue
        if strip_conda or ".conda" in val or "/cv2/" in val:
            env.pop(key, None)
    if strip_conda:
        for key in CONDA_ENV_KEYS:
            env.pop(key, None)
    return env


class TaskBusyError(RuntimeError):
    """Raised when attempting to start a task while another task is active."""


class EventBus:
    """Thread-safe fan-out bus pushing typed SSE events to asyncio queues."""

    def __init__(self, max_queue_size: int = 256) -> None:
        self._lock = threading.Lock()
        self._subscribers: List[Tuple[asyncio.AbstractEventLoop, asyncio.Queue[Dict[str, Any]]]] = []
        self._max_queue_size = max_queue_size

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[Dict[str, Any]]:
        q: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=self._max_queue_size)
        with self._lock:
            self._subscribers.append((loop, q))
        return q

    def unsubscribe(self, q: asyncio.Queue[Dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers = [(lp, sub) for (lp, sub) in self._subscribers if sub is not q]

    def publish(self, event: str, data: Dict[str, Any]) -> None:
        msg = {"event": event, "data": data}
        with self._lock:
            subs = list(self._subscribers)
        for loop, q in subs:
            if loop.is_closed():
                continue

            def _put(queue_ref: asyncio.Queue[Dict[str, Any]] = q, item: Dict[str, Any] = msg) -> None:
                if queue_ref.full():
                    try:
                        queue_ref.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    queue_ref.put_nowait(item)
                except asyncio.QueueFull:
                    pass

            try:
                loop.call_soon_threadsafe(_put)
            except RuntimeError:
                pass


def inspect_can0(interface: str = "can0") -> Dict[str, Any]:
    """Read-only inspection of can0 via /sys/class/net and `ip` (NEVER calls sudo)."""
    flags_path = Path(f"/sys/class/net/{interface}/flags")
    checked_at = datetime.now().astimezone().isoformat(timespec="seconds")
    if not flags_path.exists():
        return {
            "interface": interface,
            "exists": False,
            "up": False,
            "flags_hex": None,
            "state": "NOT_FOUND",
            "bitrate": None,
            "details": f"未找到网络接口 {interface}，请检查 USB-CAN 硬件连接。",
            "setup_hint": CAN0_SETUP_HINT,
            "checked_at": checked_at,
        }

    flags_hex: Optional[str] = None
    is_up = False
    try:
        flags_hex = flags_path.read_text(encoding="utf-8").strip()
        is_up = bool(int(flags_hex, 16) & 1)
    except Exception:
        pass

    details = ""
    state = "UP" if is_up else "DOWN"
    bitrate: Optional[int] = None
    try:
        proc = subprocess.run(
            ["ip", "-details", "-statistics", "link", "show", interface],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        details = (proc.stdout or proc.stderr or "").strip()
        m_state = re.search(r"can state ([A-Z0-9_-]+)", details)
        if m_state:
            state = m_state.group(1)
        elif not is_up:
            state = "DOWN"
        m_br = re.search(r"bitrate\s+(\d+)", details)
        if m_br:
            bitrate = int(m_br.group(1))
    except Exception as exc:
        details = f"只读查询 ip link 失败: {exc}"

    return {
        "interface": interface,
        "exists": True,
        "up": is_up,
        "flags_hex": flags_hex,
        "state": state,
        "bitrate": bitrate,
        "details": details,
        "setup_hint": CAN0_SETUP_HINT,
        "checked_at": checked_at,
    }


def probe_driver_lock(lock_path: Path = LOCK_FILE_PATH) -> bool:
    """Non-blocking probe to check whether /tmp/piper_x_official_can0.lock is held."""
    if not lock_path.exists():
        return False
    try:
        fd = os.open(str(lock_path), os.O_RDONLY)
    except OSError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
    finally:
        os.close(fd)


def detect_external_driver_pids() -> List[int]:
    """Read-only pgrep for any agx_arm_ctrl_single driver running under /piper_x."""
    try:
        proc = subprocess.run(
            ["pgrep", "-f", DRIVER_PGREP_PATTERN],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode != 0:
            return []
        return [int(line.strip()) for line in proc.stdout.splitlines() if line.strip().isdigit()]
    except Exception:
        return []


def check_rviz_launch_arg_supported(repo_root: Path) -> bool:
    """Check whether agx_arm_moveit demo.launch.py (included by start_real_control.sh) declares use_rviz."""
    candidates = (
        repo_root
        / "agilex_official_ws"
        / "src"
        / "agx_arm_ros"
        / "src"
        / "agx_arm_moveit"
        / "launch"
        / "demo.launch.py",
        repo_root
        / "agilex_official_ws"
        / "src"
        / "agx_arm_ros"
        / "src"
        / "agx_arm_ctrl"
        / "launch"
        / "start_single_agx_arm_moveit.launch.py",
    )
    pattern = re.compile(r"""Declare(?:Boolean)?LaunchArg(?:ument)?\(\s*['"]use_rviz['"]""")
    for launch_file in candidates:
        try:
            if pattern.search(launch_file.read_text(encoding="utf-8")):
                return True
        except OSError:
            continue
    return False


def build_stage_list(active_stage_ids: Sequence[str]) -> List[Dict[str, str]]:
    allowed = set(active_stage_ids)
    return [
        {
            "id": sid,
            "label": label,
            "state": "pending" if sid in allowed else "skipped",
        }
        for sid, label in STANDARD_STAGES
    ]


def parse_stage_from_line(line: str, allowed_stages: Sequence[str]) -> Optional[str]:
    allowed = set(allowed_stages)
    for sid, pattern in STAGE_PATTERNS:
        if sid in allowed and pattern.search(line):
            return sid
    return None


def _collect_descendant_pids(root_pid: int) -> List[int]:
    """Read /proc to find all descendant PIDs of root_pid (including processes in separate PGIDs)."""
    children_map: Dict[int, List[int]] = {}
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat_text = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
            rparen = stat_text.rfind(")")
            if rparen < 0:
                continue
            fields = stat_text[rparen + 2 :].split()
            if len(fields) >= 2:
                ppid = int(fields[1])
                children_map.setdefault(ppid, []).append(pid)
        except OSError:
            continue

    descendants: List[int] = []
    stack = list(children_map.get(root_pid, []))
    seen = {root_pid}
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        descendants.append(cur)
        stack.extend(children_map.get(cur, []))
    return descendants


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
        rparen = stat_text.rfind(")")
        if rparen >= 0 and stat_text[rparen + 2 : rparen + 3] in ("Z", "X"):
            return False
    except OSError:
        return False
    return True


def _cleanup_stray_descendants(pids: Sequence[int], *, wait_s: float = 2.0) -> None:
    """Wait briefly for tracked managed descendants to exit, then escalate SIGTERM -> SIGKILL."""
    alive = [p for p in pids if _pid_alive(p)]
    if not alive:
        return
    deadline = time.time() + wait_s
    while time.time() < deadline:
        alive = [p for p in alive if _pid_alive(p)]
        if not alive:
            return
        time.sleep(0.1)
    for sig, timeout in ((signal.SIGTERM, 3.0), (signal.SIGKILL, 1.5)):
        alive = [p for p in alive if _pid_alive(p)]
        if not alive:
            return
        for p in alive:
            try:
                os.kill(p, sig)
            except OSError:
                pass
        deadline = time.time() + timeout
        while time.time() < deadline:
            alive = [p for p in alive if _pid_alive(p)]
            if not alive:
                return
            time.sleep(0.1)


def _terminate_process_group(
    proc: subprocess.Popen[Any],
    *,
    sigint_timeout: float = 6.0,
    sigterm_timeout: float = 3.0,
    cleanup_descendants: bool = False,
) -> Optional[int]:
    """Gracefully terminate a process group: SIGINT -> SIGTERM -> SIGKILL."""
    tracked_descendants = _collect_descendant_pids(proc.pid) if cleanup_descendants else []
    if proc.poll() is not None:
        if tracked_descendants:
            _cleanup_stray_descendants(tracked_descendants, wait_s=1.0)
        return proc.returncode
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        return proc.poll()

    for sig, timeout in (
        (signal.SIGINT, sigint_timeout),
        (signal.SIGTERM, sigterm_timeout),
        (signal.SIGKILL, 2.0),
    ):
        if proc.poll() is not None:
            break
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            break
        except PermissionError:
            try:
                proc.send_signal(sig)
            except Exception:
                pass
        deadline = time.time() + timeout
        while time.time() < deadline:
            if proc.poll() is not None:
                break
            time.sleep(0.1)
    if tracked_descendants:
        _cleanup_stray_descendants(tracked_descendants, wait_s=1.5)
    return proc.poll()


class ProcessManager:
    """管理 CAN0 监测、官方驱动进程组、ROS 桥接子进程、互斥任务与实时日志流。"""

    def __init__(
        self,
        project_root: Path,
        *,
        enable_ros_bridge: bool = True,
        enable_vision_daemons: bool = True,
        on_artifacts_changed: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.repo_root = self.project_root.parent
        self.driver_script = self.repo_root / "bringup" / "piper_x" / "start_real_control.sh"
        self.ros_bridge_script = self.project_root / "web_ui" / "ros_bridge.py"
        self.official_ws = self.repo_root / "agilex_official_ws"
        self.use_rviz_supported = check_rviz_launch_arg_supported(self.repo_root)
        self._enable_ros_bridge = enable_ros_bridge
        self._enable_vision_daemons = enable_vision_daemons
        self._vision_daemon_procs: Dict[str, subprocess.Popen[Any]] = {}
        self._on_artifacts_changed = on_artifacts_changed

        self.bus = EventBus()
        self._log_lock = threading.Lock()
        self._log_seq = 0
        self._logs: Deque[Dict[str, Any]] = deque(maxlen=500)
        # Per-source consecutive duplicate suppression to prevent 200 Hz driver spam from freezing UI
        self._log_dedup: Dict[str, Dict[str, Any]] = {}
        self._log_dedup_window_s = 2.5

        self._can_lock = threading.Lock()
        self._can0: Dict[str, Any] = inspect_can0()

        self._driver_lock = threading.Lock()
        self._driver_proc: Optional[subprocess.Popen[str]] = None
        self._driver_use_rviz: bool = True
        self._driver_started_at: Optional[str] = None
        self._driver_last_exit: Optional[int] = None
        self._driver_cmd: Optional[List[str]] = None

        self._bridge_lock = threading.Lock()
        self._bridge_proc: Optional[subprocess.Popen[str]] = None
        self._bridge_pending: Dict[str, Tuple[threading.Event, Dict[str, Any]]] = {}
        self._telemetry: Dict[str, Any] = build_offline_telemetry(bridge_running=False)

        self._task_lock = threading.Lock()
        self._task_proc: Optional[subprocess.Popen[str]] = None
        self._task_cancel_requested = False
        self._task_state: Dict[str, Any] = self._idle_task_state()

        self._stop_event = threading.Event()
        self._bg_threads: List[threading.Thread] = []

    def _idle_task_state(self) -> Dict[str, Any]:
        return {
            "running": False,
            "task_id": None,
            "kind": None,
            "label": None,
            "status": "idle",
            "stage": None,
            "stage_index": -1,
            "stages": build_stage_list([]),
            "started_at": None,
            "finished_at": None,
            "exit_code": None,
            "command": [],
            "params": {},
            "artifacts": {
                "snapshot_id": None,
                "recognition_id": None,
                "report_id": None,
                "report_path": None,
            },
            "error": None,
        }

    # ── Lifecycle ────────────────────────────────────────────────────────

    def start(self) -> None:
        self._stop_event.clear()
        poller = threading.Thread(target=self._can_and_health_loop, daemon=True, name="can-poller")
        poller.start()
        self._bg_threads.append(poller)

        if self._enable_ros_bridge:
            bridge_mgr = threading.Thread(target=self._ros_bridge_loop, daemon=True, name="ros-bridge-mgr")
            bridge_mgr.start()
            self._bg_threads.append(bridge_mgr)

        if self._enable_vision_daemons:
            self._start_vision_daemons()

    def shutdown(self) -> None:
        self._stop_event.set()
        self.cancel_task()
        self._stop_vision_daemons()
        self._stop_ros_bridge()
        # Do NOT leave orphan managed driver when web server stops only if requested;
        # safely stop managed driver so no background process leaks.
        with self._driver_lock:
            proc = self._driver_proc
        if proc is not None and proc.poll() is None:
            _terminate_process_group(proc, sigint_timeout=10.0, sigterm_timeout=3.0, cleanup_descendants=True)

    def _start_vision_daemons(self) -> None:
        self._ensure_vision_daemons_started()

    def _ensure_vision_daemons_started(self) -> None:
        from common import daemon_ipc

        if daemon_ipc.daemons_disabled():
            return
        log_dir = self.project_root / "output" / "daemon_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        conda_py = self.project_root / ".conda" / "bin" / "python"

        def _spawn(name: str, sock: str, cmd: List[str], env: Dict[str, str]) -> None:
            existing = self._vision_daemon_procs.get(name)
            if existing is not None and existing.poll() is None:
                return
            if daemon_ipc.healthy(sock):
                return
            try:
                log_f = (log_dir / f"{name}.log").open("a", encoding="utf-8")
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.project_root),
                    env=env,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                log_f.close()
                self._vision_daemon_procs[name] = proc
                self.append_log("system", f"已启动常驻视觉服务 [{name}] (PID={proc.pid})")
            except Exception as exc:
                self.append_log("system", f"启动常驻视觉服务 [{name}] 失败: {exc}")

        yolo_env = build_clean_subprocess_env(strip_conda=False)
        yolo_env["PYTHONNOUSERSITE"] = "1"
        yolo_env["PYTHONPATH"] = str(self.project_root)
        yolo_env["OPENBLAS_NUM_THREADS"] = "1"
        yolo_env["OMP_NUM_THREADS"] = "1"
        yolo_env["MKL_NUM_THREADS"] = "1"
        torch_lib = str(self.project_root / ".conda" / "lib" / "python3.10" / "site-packages" / "torch" / "lib")
        prev_ld = yolo_env.get("LD_LIBRARY_PATH", "")
        yolo_env["LD_LIBRARY_PATH"] = f"{torch_lib}:{prev_ld}" if prev_ld else torch_lib

        yolo_sock = daemon_ipc.sock_path("ORBBEC_YOLO_DAEMON_SOCK", daemon_ipc.YOLO_SOCK)
        expected_fp = daemon_ipc.yolo_code_fingerprint(self.project_root)
        try:
            h = daemon_ipc.request(yolo_sock, {"cmd": "health"}, connect_timeout=0.2, timeout=1.0)
            if h.get("ok") and h.get("code_fingerprint") != expected_fp:
                self.append_log("system", "检测到旧版 yolo_daemon 代码指纹过期，正在自动重启...")
                try:
                    daemon_ipc.request(yolo_sock, {"cmd": "shutdown"}, connect_timeout=0.2, timeout=1.0)
                except OSError:
                    pass
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    if not daemon_ipc.healthy(yolo_sock):
                        break
                    time.sleep(0.1)
                self._vision_daemon_procs.pop("yolo_daemon", None)
        except (OSError, ValueError):
            pass

        if conda_py.is_file():
            _spawn(
                "yolo_daemon",
                yolo_sock,
                [
                    str(conda_py),
                    str(self.project_root / "segmentation" / "yolo_daemon.py"),
                    "--config",
                    str(self.project_root / "configs" / "gemini305_yolo_seg.yaml"),
                    "--socket",
                    yolo_sock,
                ],
                yolo_env,
            )

        clean_env = build_clean_subprocess_env(strip_conda=True)
        clean_env.pop("PYTHONNOUSERSITE", None)

        binding_path = self.project_root / "configs" / "wire_handeye_00R6.json"
        if binding_path.is_file():
            try:
                b = json.loads(binding_path.read_text(encoding="utf-8"))
                serial = str(b.get("camera_serial", ""))
                channel = str(b.get("channel", "can0"))
                he_root = Path(b["handeye_root"])
                if not he_root.is_absolute():
                    he_root = (binding_path.parent.parent / he_root).resolve()
                fw_report = he_root / b["firmware_report"]
                v2_py = Path(os.environ.get("ORBBEC_V2_PYTHON") or "/home/ning/Yolo/.venv/bin/python")
                cam_sock = daemon_ipc.sock_path("ORBBEC_CAMERA_DAEMON_SOCK", daemon_ipc.CAMERA_SOCK)
                if serial and v2_py.is_file() and Path("/dev/bus/usb").exists():
                    _spawn(
                        "camera_daemon",
                        cam_sock,
                        [
                            str(v2_py),
                            str(self.project_root / "arm" / "camera_daemon.py"),
                            "--serial",
                            serial,
                            "--socket",
                            cam_sock,
                        ],
                        clean_env,
                    )
                robot_py = he_root / "scripts" / "robot-python"
                can0 = self.get_can0_status()
                can_sock = daemon_ipc.sock_path("ORBBEC_CAN_DAEMON_SOCK", daemon_ipc.CAN_SOCK)
                if can0.get("up") and robot_py.is_file() and fw_report.is_file():
                    _spawn(
                        "can_feedback_daemon",
                        can_sock,
                        [
                            str(robot_py),
                            str(self.project_root / "arm" / "can_feedback_daemon.py"),
                            "--channel",
                            channel,
                            "--handeye-root",
                            str(he_root),
                            "--firmware-report",
                            str(fw_report),
                            "--socket",
                            can_sock,
                        ],
                        clean_env,
                    )
            except Exception as exc:
                self.append_log("system", f"解析标定绑定启动视觉守护失败: {exc}")

        if self._enable_ros_bridge:
            moveit_sock = daemon_ipc.sock_path("ORBBEC_MOVEIT_DAEMON_SOCK", daemon_ipc.MOVEIT_SOCK)
            expected_moveit_fp = daemon_ipc.moveit_code_fingerprint(self.project_root)
            try:
                hm = daemon_ipc.request(moveit_sock, {"cmd": "health"}, connect_timeout=0.2, timeout=1.0)
                if hm.get("ok") and not hm.get("busy") and hm.get("code_fingerprint") != expected_moveit_fp:
                    self.append_log("system", "检测到旧版 moveit_daemon 代码指纹过期，正在自动重启...")
                    try:
                        daemon_ipc.request(moveit_sock, {"cmd": "shutdown"}, connect_timeout=0.2, timeout=1.0)
                    except OSError:
                        pass
                    deadline = time.monotonic() + 2.0
                    while time.monotonic() < deadline:
                        if not daemon_ipc.healthy(moveit_sock):
                            break
                        time.sleep(0.1)
                    self._vision_daemon_procs.pop("moveit_daemon", None)
            except (OSError, ValueError):
                pass
            moveit_launcher = self.project_root / "scripts" / "run_moveit_daemon.sh"
            if moveit_launcher.is_file() and Path("/opt/ros/humble/setup.bash").is_file():
                _spawn(
                    "moveit_daemon",
                    moveit_sock,
                    ["bash", str(moveit_launcher), "--socket", moveit_sock],
                    clean_env,
                )

    def _stop_vision_daemons(self) -> None:
        from common import daemon_ipc

        sock_map = {
            "yolo_daemon": daemon_ipc.sock_path("ORBBEC_YOLO_DAEMON_SOCK", daemon_ipc.YOLO_SOCK),
            "camera_daemon": daemon_ipc.sock_path("ORBBEC_CAMERA_DAEMON_SOCK", daemon_ipc.CAMERA_SOCK),
            "can_feedback_daemon": daemon_ipc.sock_path("ORBBEC_CAN_DAEMON_SOCK", daemon_ipc.CAN_SOCK),
            "moveit_daemon": daemon_ipc.sock_path("ORBBEC_MOVEIT_DAEMON_SOCK", daemon_ipc.MOVEIT_SOCK),
        }
        for name, proc in list(self._vision_daemon_procs.items()):
            sock = sock_map.get(name)
            if sock:
                try:
                    daemon_ipc.request(sock, {"cmd": "shutdown"}, connect_timeout=0.2, timeout=0.5)
                except (OSError, ValueError):
                    pass
            if proc.poll() is None:
                _terminate_process_group(proc, sigint_timeout=2.0, sigterm_timeout=1.5)
            self._vision_daemon_procs.pop(name, None)

    def get_vision_daemons_status(self) -> Dict[str, Any]:
        from common import daemon_ipc

        return {
            "yolo_daemon": daemon_ipc.healthy(daemon_ipc.sock_path("ORBBEC_YOLO_DAEMON_SOCK", daemon_ipc.YOLO_SOCK)),
            "camera_daemon": daemon_ipc.healthy(daemon_ipc.sock_path("ORBBEC_CAMERA_DAEMON_SOCK", daemon_ipc.CAMERA_SOCK)),
            "can_feedback_daemon": daemon_ipc.healthy(daemon_ipc.sock_path("ORBBEC_CAN_DAEMON_SOCK", daemon_ipc.CAN_SOCK)),
            "moveit_daemon": daemon_ipc.healthy(daemon_ipc.sock_path("ORBBEC_MOVEIT_DAEMON_SOCK", daemon_ipc.MOVEIT_SOCK)),
        }

    # ── Logging ──────────────────────────────────────────────────────────

    def _emit_log_unlocked(self, source: str, clean: str, stream: str) -> Dict[str, Any]:
        self._log_seq += 1
        entry = {
            "seq": self._log_seq,
            "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
            "source": source,
            "stream": stream,
            "line": clean,
        }
        self._logs.append(entry)
        return entry

    def append_log(self, source: str, line: str, stream: str = "stdout") -> Optional[Dict[str, Any]]:
        clean = strip_ansi(line.rstrip("\r\n"))
        if not clean.strip():
            return None
        sig = normalize_log_signature(clean)
        now = time.monotonic()
        to_publish: List[Dict[str, Any]] = []

        with self._log_lock:
            prev = self._log_dedup.get(source)
            if prev is not None and prev["sig"] == sig and prev["stream"] == stream:
                prev["suppressed"] += 1
                prev["last_line"] = clean
                if now - prev["last_emit_at"] >= self._log_dedup_window_s:
                    count = prev["suppressed"]
                    prev["suppressed"] = 0
                    prev["last_emit_at"] = now
                    to_publish.append(
                        self._emit_log_unlocked(source, f"(已折叠重复 {count} 次) {clean}", stream)
                    )
            else:
                if prev is not None and prev["suppressed"] > 0:
                    to_publish.append(
                        self._emit_log_unlocked(
                            source,
                            f"(已折叠重复 {prev['suppressed']} 次) {prev['last_line']}",
                            prev["stream"],
                        )
                    )
                self._log_dedup[source] = {
                    "sig": sig,
                    "stream": stream,
                    "last_line": clean,
                    "suppressed": 0,
                    "last_emit_at": now,
                }
                to_publish.append(self._emit_log_unlocked(source, clean, stream))

        for entry in to_publish:
            self.bus.publish("log", entry)
        return to_publish[-1] if to_publish else None

    def flush_log_dedup(self, source: Optional[str] = None) -> None:
        to_publish: List[Dict[str, Any]] = []
        with self._log_lock:
            keys = [source] if source is not None else list(self._log_dedup.keys())
            for key in keys:
                prev = self._log_dedup.pop(key, None)
                if prev is not None and prev["suppressed"] > 0:
                    to_publish.append(
                        self._emit_log_unlocked(
                            key,
                            f"(已折叠重复 {prev['suppressed']} 次) {prev['last_line']}",
                            prev["stream"],
                        )
                    )
        for entry in to_publish:
            self.bus.publish("log", entry)

    def get_logs(self, limit: int = 300) -> List[Dict[str, Any]]:
        with self._log_lock:
            return list(self._logs)[-limit:]

    def clear_logs(self) -> None:
        with self._log_lock:
            self._logs.clear()
            self._log_dedup.clear()
        self.bus.publish("log_history", {"lines": []})

    # ── CAN0 & Driver Status ─────────────────────────────────────────────

    def get_can0_status(self, refresh: bool = False) -> Dict[str, Any]:
        if refresh:
            info = inspect_can0()
            with self._can_lock:
                self._can0 = info
            return dict(info)
        with self._can_lock:
            return dict(self._can0)

    def get_driver_status(self) -> Dict[str, Any]:
        with self._driver_lock:
            proc = self._driver_proc
            managed_running = proc is not None and proc.poll() is None
            pid = proc.pid if managed_running and proc is not None else None
            pgid = None
            if pid is not None:
                try:
                    pgid = os.getpgid(pid)
                except OSError:
                    pgid = None
            use_rviz = self._driver_use_rviz
            started_at = self._driver_started_at
            last_exit = self._driver_last_exit
            cmd = list(self._driver_cmd) if self._driver_cmd else None

        lock_held = probe_driver_lock()
        ext_pids = detect_external_driver_pids()
        external_running = bool(ext_pids) and not managed_running
        running = managed_running or external_running or lock_held
        return {
            "running": running,
            "managed": managed_running,
            "pid": pid,
            "pgid": pgid,
            "use_rviz": use_rviz,
            "use_rviz_supported": self.use_rviz_supported,
            "started_at": started_at,
            "lock_held": lock_held,
            "external_driver_running": external_running,
            "external_pids": ext_pids,
            "last_exit_code": last_exit,
            "command": cmd,
        }

    def start_driver(self, *, use_rviz: bool = True) -> Tuple[bool, str, Dict[str, Any]]:
        can0 = self.get_can0_status(refresh=True)
        if not can0["exists"]:
            return False, "未找到 can0，请检查 USB-CAN 连接。", self.get_driver_status()
        if not can0["up"]:
            return (
                False,
                f"can0 尚未启用，禁止启动驱动。请手动在终端执行：{CAN0_SETUP_HINT}",
                self.get_driver_status(),
            )
        if not self.driver_script.is_file():
            return False, f"未找到驱动启动脚本: {self.driver_script}", self.get_driver_status()

        status = self.get_driver_status()
        if status["managed"]:
            return False, "官方驱动已由本上位机启动，无需重复启动。", status
        if status["lock_held"] or status["external_driver_running"]:
            return (
                False,
                "检测到外部终端已运行官方 Piper X 驱动或单实例锁 (/tmp/piper_x_official_can0.lock) 被占用，严禁重复启动。",
                status,
            )

        cmd = ["bash", str(self.driver_script)]
        effective_rviz = True
        if not use_rviz:
            if self.use_rviz_supported:
                cmd.append("use_rviz:=false")
                effective_rviz = False
            else:
                self.append_log(
                    "system",
                    "提示：当前官方 start_single_agx_arm_moveit.launch.py 未声明 use_rviz 参数，仍按默认配置启动。",
                )

        with self._driver_lock:
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.repo_root),
                env=build_clean_subprocess_env(strip_conda=True),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            self._driver_proc = proc
            self._driver_use_rviz = effective_rviz
            self._driver_started_at = datetime.now().astimezone().isoformat(timespec="seconds")
            self._driver_last_exit = None
            self._driver_cmd = cmd

        self.append_log("system", f"已启动官方驱动进程组 (PID={proc.pid}): {' '.join(cmd)}")
        t = threading.Thread(target=self._watch_driver_output, args=(proc,), daemon=True, name="driver-watch")
        t.start()
        new_status = self.get_driver_status()
        self.bus.publish(
            "telemetry",
            {"telemetry": self.get_telemetry(), "can0": self.get_can0_status(), "driver": new_status},
        )
        return True, "官方 Piper X + MoveIt 驱动已启动", new_status

    def _watch_driver_output(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is not None:
            for line in proc.stdout:
                self.append_log("driver", line)
        self.flush_log_dedup("driver")
        rc = proc.wait()
        with self._driver_lock:
            if self._driver_proc is proc:
                self._driver_last_exit = rc
                self._driver_proc = None
        self.append_log("system", f"官方驱动进程组已退出 (exit_code={rc})")
        self.bus.publish(
            "telemetry",
            {
                "telemetry": self.get_telemetry(),
                "can0": self.get_can0_status(),
                "driver": self.get_driver_status(),
            },
        )

    def stop_driver(self) -> Tuple[bool, str, Dict[str, Any]]:
        with self._driver_lock:
            proc = self._driver_proc
        if proc is None or proc.poll() is not None:
            status = self.get_driver_status()
            if status["external_driver_running"] or status["lock_held"]:
                return (
                    False,
                    "当前运行的是外部终端启动的驱动，上位机不强杀外部会话；请回到原终端按 Ctrl+C 退出。",
                    status,
                )
            return True, "驱动当前未运行", status

        self.append_log("system", f"正在向驱动进程组 (PID={proc.pid}) 发送 SIGINT 安全停止（等待 ros2 launch 优雅关闭各节点）...")
        # ros2 launch 自身对未响应 SIGINT 的子节点采用 5s SIGINT + 5s SIGTERM -> SIGKILL 策略，
        # 因此给足 14s 让 ros2 launch 完整收回所有子进程（如 agx_arm_ctrl_single），并对托管子孙进程做兜底清理。
        rc = _terminate_process_group(
            proc,
            sigint_timeout=14.0,
            sigterm_timeout=4.0,
            cleanup_descendants=True,
        )
        with self._driver_lock:
            if self._driver_proc is proc:
                self._driver_last_exit = rc
                self._driver_proc = None
        status = self.get_driver_status()
        self.bus.publish(
            "telemetry",
            {"telemetry": self.get_telemetry(), "can0": self.get_can0_status(), "driver": status},
        )
        if status["external_driver_running"] or status["lock_held"]:
            return (
                False,
                f"驱动进程组已停止 (rc={rc})，但检测到遗留进程或锁仍存在: {status['external_pids']}",
                status,
            )
        return True, f"驱动进程组已安全停止 (exit_code={rc})", status

    # ── ROS 2 Bridge Subprocess (System Python 3 + Humble) ───────────────

    def get_telemetry(self) -> Dict[str, Any]:
        with self._bridge_lock:
            return dict(self._telemetry)

    def build_wake_gripper_command(self, *, width_m: float = 0.05) -> List[str]:
        shell_cmd = (
            "unset PYTHONPATH PYTHONHOME AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH "
            "LD_LIBRARY_PATH CONDA_PREFIX CONDA_DEFAULT_ENV VIRTUAL_ENV ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION "
            "QT_QPA_PLATFORM_PLUGIN_PATH QT_QPA_FONTDIR QT_PLUGIN_PATH; "
            "export PATH=/usr/bin:/bin PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1; "
            "export ROS_DOMAIN_ID=93 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp LC_NUMERIC=C; "
            "set +u; "
            "source /opt/ros/humble/setup.bash && "
            f"source '{self.official_ws}/install_humble/setup.bash'; "
            "set -u; "
            f"exec /usr/bin/python3 '{self.ros_bridge_script}' "
            f"--namespace /piper_x --wake-gripper --wake-width-m {float(width_m):.4f}"
        )
        return ["bash", "-c", shell_cmd]

    def _build_ros_bridge_command(self) -> List[str]:
        tool_cfg = self.project_root / "configs" / "wire_tool_piper_x_135mm_00R6.json"
        shell_cmd = (
            "unset PYTHONPATH PYTHONHOME AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH "
            "LD_LIBRARY_PATH CONDA_PREFIX CONDA_DEFAULT_ENV VIRTUAL_ENV ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION; "
            "export PATH=/usr/bin:/bin PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1; "
            "export ROS_DOMAIN_ID=93 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp LC_NUMERIC=C; "
            "set +u; "
            "source /opt/ros/humble/setup.bash && "
            f"source '{self.official_ws}/install_humble/setup.bash'; "
            "set -u; "
            f"exec /usr/bin/python3 '{self.ros_bridge_script}' "
            f"--namespace /piper_x --rate 5.0 --tool-config '{tool_cfg}'"
        )
        return ["bash", "-c", shell_cmd]

    def _ros_bridge_loop(self) -> None:
        ros_setup = Path("/opt/ros/humble/setup.bash")
        if not ros_setup.is_file() or not (self.official_ws / "install_humble" / "setup.bash").is_file():
            err = "未检测到系统 /opt/ros/humble 或 agilex_official_ws/install_humble，ROS 遥测处于离线模式"
            with self._bridge_lock:
                self._telemetry = build_offline_telemetry(bridge_running=False, bridge_error=err)
            self.append_log("system", err)
            return

        while not self._stop_event.is_set():
            cmd = self._build_ros_bridge_command()
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.project_root),
                    env=build_clean_subprocess_env(strip_conda=True),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
            except Exception as exc:
                err = f"启动 ros_bridge 失败: {exc}"
                with self._bridge_lock:
                    self._telemetry = build_offline_telemetry(bridge_running=False, bridge_error=err)
                self.append_log("system", err)
                self._stop_event.wait(5.0)
                continue

            with self._bridge_lock:
                self._bridge_proc = proc

            err_lines: Deque[str] = deque(maxlen=20)

            def _drain_stderr() -> None:
                if proc.stderr is None:
                    return
                for line in proc.stderr:
                    s = line.strip()
                    if s:
                        err_lines.append(s)

            stderr_t = threading.Thread(target=_drain_stderr, daemon=True)
            stderr_t.start()

            if proc.stdout is not None:
                for raw in proc.stdout:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        msg = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    msg_type = msg.get("type")
                    if msg_type == "telemetry" and isinstance(msg.get("data"), dict):
                        with self._bridge_lock:
                            self._telemetry = msg["data"]
                        self.bus.publish(
                            "telemetry",
                            {
                                "telemetry": msg["data"],
                                "can0": self.get_can0_status(),
                                "driver": self.get_driver_status(),
                            },
                        )
                    elif msg_type == "cmd_result":
                        req_id = msg.get("req_id")
                        with self._bridge_lock:
                            pending = self._bridge_pending.pop(str(req_id), None)
                        if pending is not None:
                            ev, holder = pending
                            holder.update(msg)
                            ev.set()

            rc = proc.wait()
            stderr_t.join(timeout=1.0)
            with self._bridge_lock:
                if self._bridge_proc is proc:
                    self._bridge_proc = None
                for req_id, (ev, holder) in list(self._bridge_pending.items()):
                    holder.update({"ok": False, "message": "ROS 桥接子进程已退出"})
                    ev.set()
                self._bridge_pending.clear()
                err_msg = f"ros_bridge 已退出 (rc={rc})" + (f": {err_lines[-1]}" if err_lines else "")
                self._telemetry = build_offline_telemetry(bridge_running=False, bridge_error=err_msg)

            if not self._stop_event.is_set():
                self._stop_event.wait(3.0)

    def _stop_ros_bridge(self) -> None:
        with self._bridge_lock:
            proc = self._bridge_proc
            self._bridge_proc = None
        if proc is not None and proc.poll() is None:
            _terminate_process_group(proc, sigint_timeout=2.0, sigterm_timeout=1.5)

    def _send_bridge_command(self, payload: Dict[str, Any], timeout_s: float = 10.0) -> Dict[str, Any]:
        req_id = uuid.uuid4().hex[:12]
        ev = threading.Event()
        holder: Dict[str, Any] = {}
        with self._bridge_lock:
            proc = self._bridge_proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                return {
                    "ok": False,
                    "message": "ROS 2 状态桥接未运行（驱动或 ROS 环境离线）",
                }
            self._bridge_pending[req_id] = (ev, holder)
            try:
                proc.stdin.write(json.dumps({**payload, "req_id": req_id}, ensure_ascii=False) + "\n")
                proc.stdin.flush()
            except Exception as exc:
                self._bridge_pending.pop(req_id, None)
                return {"ok": False, "message": f"发送指令到 ROS 桥接失败: {exc}"}

        if not ev.wait(timeout_s):
            with self._bridge_lock:
                self._bridge_pending.pop(req_id, None)
            return {"ok": False, "message": "等待 ROS 服务响应超时"}
        return holder

    def call_enable(self, enable: bool) -> Dict[str, Any]:
        action = "使能" if enable else "失能"
        self.append_log("system", f"请求机械臂{action} (/piper_x/enable_agx_arm data={str(enable).lower()})")
        res = self._send_bridge_command({"cmd": "enable", "enable": bool(enable)}, timeout_s=12.0)
        self.append_log("system", f"机械臂{action}结果: ok={res.get('ok')} {res.get('message', '')}")
        return {
            "ok": bool(res.get("ok")),
            "enabled": res.get("enabled"),
            "message": str(res.get("message", "")),
        }

    def _cancel_moveit_daemon_if_running(self) -> None:
        from common import daemon_ipc

        sock = daemon_ipc.sock_path("ORBBEC_MOVEIT_DAEMON_SOCK", daemon_ipc.MOVEIT_SOCK)
        try:
            daemon_ipc.request(sock, {"cmd": "cancel"}, connect_timeout=0.15, timeout=0.5)
        except (OSError, ValueError):
            pass

    def emergency_stop(self) -> Dict[str, Any]:
        self.append_log("system", "触发软件急停：中断任务并调用 /piper_x/emergency_stop（实体急停优先）")
        self._cancel_moveit_daemon_if_running()
        task_cancelled = self.cancel_task()
        ros_res = self._send_bridge_command({"cmd": "estop"}, timeout_s=5.0)
        ok = bool(ros_res.get("ok")) or task_cancelled
        msg = ros_res.get("message") or ("已中断当前任务" if task_cancelled else "未连接驱动")
        return {
            "ok": ok,
            "ros_estop": {"ok": bool(ros_res.get("ok")), "message": str(ros_res.get("message", ""))},
            "task_cancelled": task_cancelled,
            "message": str(msg),
            "physical_estop_note": PHYSICAL_ESTOP_NOTE,
        }

    # ── Background CAN0 / Telemetry Heartbeat Loop ───────────────────────

    def _can_and_health_loop(self) -> None:
        while not self._stop_event.is_set():
            can0 = inspect_can0()
            with self._can_lock:
                self._can0 = can0
            if self._enable_vision_daemons:
                self._ensure_vision_daemons_started()
            self.bus.publish(
                "telemetry",
                {
                    "telemetry": self.get_telemetry(),
                    "can0": can0,
                    "driver": self.get_driver_status(),
                    "vision_daemons": self.get_vision_daemons_status(),
                },
            )
            self._stop_event.wait(2.0)

    # ── Mutually Exclusive Task Runner ───────────────────────────────────

    def get_task_state(self) -> Dict[str, Any]:
        with self._task_lock:
            return json.loads(json.dumps(self._task_state))

    def start_task(
        self,
        *,
        kind: str,
        label: str,
        cmd: Sequence[str],
        active_stages: Sequence[str],
        params: Optional[Dict[str, Any]] = None,
        initial_artifacts: Optional[Dict[str, Optional[str]]] = None,
        cwd: Optional[Path] = None,
        poses_changed_on_success: bool = False,
    ) -> Dict[str, Any]:
        with self._task_lock:
            if self._task_proc is not None and self._task_proc.poll() is None:
                raise TaskBusyError(
                    f"已有任务正在运行: {self._task_state.get('label')} ({self._task_state.get('task_id')})"
                )

            task_id = f"{kind}_{datetime.now().strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}"
            stages = build_stage_list(active_stages)
            first_stage = active_stages[0] if active_stages else None
            first_idx = -1
            for idx, st in enumerate(stages):
                if st["id"] == first_stage:
                    st["state"] = "active"
                    first_idx = idx
                    break

            artifacts = {
                "snapshot_id": None,
                "recognition_id": None,
                "report_id": None,
                "report_path": None,
            }
            if initial_artifacts:
                artifacts.update(initial_artifacts)

            proc = subprocess.Popen(
                list(cmd),
                cwd=str(cwd or self.project_root),
                env=build_clean_subprocess_env(strip_conda=False),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            self._task_proc = proc
            self._task_cancel_requested = False
            self._task_state = {
                "running": True,
                "task_id": task_id,
                "kind": kind,
                "label": label,
                "status": "running",
                "stage": first_stage,
                "stage_index": first_idx,
                "stages": stages,
                "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "finished_at": None,
                "exit_code": None,
                "command": list(cmd),
                "params": dict(params or {}),
                "artifacts": artifacts,
                "error": None,
            }
            snapshot = json.loads(json.dumps(self._task_state))

        self.append_log("system", f"开始任务 [{label}] (id={task_id}): {' '.join(cmd)}")
        self.bus.publish("task", {"task": snapshot})

        watcher = threading.Thread(
            target=self._watch_task,
            args=(proc, task_id, list(active_stages), poses_changed_on_success),
            daemon=True,
            name=f"task-{task_id}",
        )
        watcher.start()
        return snapshot

    def _advance_stage(self, new_stage_id: str) -> bool:
        with self._task_lock:
            stages = self._task_state["stages"]
            target_idx = next((i for i, s in enumerate(stages) if s["id"] == new_stage_id), -1)
            if target_idx < 0 or target_idx <= self._task_state["stage_index"]:
                return False
            for i, st in enumerate(stages):
                if st["state"] == "skipped":
                    continue
                if i < target_idx:
                    st["state"] = "done"
                elif i == target_idx:
                    st["state"] = "active"
            self._task_state["stage"] = new_stage_id
            self._task_state["stage_index"] = target_idx
            return True

    def _extract_artifacts_from_line(self, line: str) -> None:
        m_snap = re.search(r"output/wire_grasp/(real_[A-Za-z0-9_]+)", line)
        m_rec = re.search(r"output/wire_grasp/(recognition_[A-Za-z0-9_]+)", line)
        m_wire = re.search(r"output/wire/([A-Za-z0-9_-]+)", line)
        m_rep = re.search(r"(output/wire_grasp/([A-Za-z0-9_]+)/report\.json)", line)
        if not (m_snap or m_rec or m_wire or m_rep):
            return
        with self._task_lock:
            art = self._task_state["artifacts"]
            if m_snap:
                art["snapshot_id"] = m_snap.group(1)
            if m_rec:
                art["recognition_id"] = m_rec.group(1)
            elif m_wire:
                art["recognition_id"] = f"wire__{m_wire.group(1)}"
            if m_rep:
                art["report_path"] = m_rep.group(1)
                art["report_id"] = m_rep.group(2)

    def _watch_task(
        self,
        proc: subprocess.Popen[str],
        task_id: str,
        active_stages: List[str],
        poses_changed_on_success: bool,
    ) -> None:
        last_error_line: Optional[str] = None
        if proc.stdout is not None:
            for raw in proc.stdout:
                line = raw.rstrip("\r\n")
                self.append_log("task", line)
                if line.strip():
                    last_error_line = line.strip()
                self._extract_artifacts_from_line(line)
                detected = parse_stage_from_line(line, active_stages)
                if detected and self._advance_stage(detected):
                    self.bus.publish("task", {"task": self.get_task_state()})

        rc = proc.wait()
        with self._task_lock:
            cancelled = self._task_cancel_requested
            if self._task_proc is proc:
                self._task_proc = None
            if self._task_state.get("task_id") == task_id:
                self._task_state["running"] = False
                self._task_state["exit_code"] = rc
                self._task_state["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
                if cancelled:
                    self._task_state["status"] = "cancelled"
                    self._task_state["error"] = "任务已被操作者中断"
                    for st in self._task_state["stages"]:
                        if st["state"] == "active":
                            st["state"] = "failed"
                elif rc == 0:
                    self._task_state["status"] = "succeeded"
                    for st in self._task_state["stages"]:
                        if st["state"] in ("active", "pending"):
                            st["state"] = "done"
                else:
                    self._task_state["status"] = "failed"
                    self._task_state["error"] = last_error_line or f"进程退出码 {rc}"
                    for st in self._task_state["stages"]:
                        if st["state"] == "active":
                            st["state"] = "failed"
            final_state = json.loads(json.dumps(self._task_state))

        self.append_log(
            "system",
            f"任务结束 [{final_state['label']}] status={final_state['status']} exit_code={rc}",
        )
        self.bus.publish("task", {"task": final_state})

        art = dict(final_state["artifacts"])
        art["poses_changed"] = bool(poses_changed_on_success and final_state["status"] == "succeeded")
        self.bus.publish("artifacts", art)
        if self._on_artifacts_changed is not None:
            try:
                self._on_artifacts_changed(art)
            except Exception:
                pass

    def cancel_task(self) -> bool:
        with self._task_lock:
            proc = self._task_proc
            if proc is None or proc.poll() is not None:
                return False
            self._task_cancel_requested = True
        self._cancel_moveit_daemon_if_running()
        self.append_log("system", f"正在安全中断当前任务进程组 (PID={proc.pid})...")
        _terminate_process_group(proc, sigint_timeout=4.0, sigterm_timeout=2.0)
        return True
