#!/usr/bin/env python3
"""独立运行于系统 /usr/bin/python3 + ROS 2 Humble 的 Piper X 状态与控制桥接器。

通信协议（纯标准输入输出 JSON Lines，供 Conda 侧 Web 后端子进程托管）：
- stdout:
  - {"type": "telemetry", "data": {...}}  (5-10 Hz 持续输出，驱动离线时不崩溃)
  - {"type": "cmd_result", "req_id": "...", "cmd": "...", "ok": bool, "message": "..."}
- stdin:
  - {"req_id": "...", "cmd": "enable", "enable": true|false}
  - {"req_id": "...", "cmd": "estop"}
  - {"req_id": "...", "cmd": "ping"}

所有纯解析与姿态计算函数均不依赖 rclpy，可在 Conda 离线单测中直接导入验证。
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_NAMESPACE = "/piper_x"
DEFAULT_JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
REQUIRED_CONTROLLERS = (
    "joint_state_broadcaster",
    "arm_controller",
    "gripper_controller",
)
DEFAULT_TOOL_Z_OFFSET_M = 0.135

CTRL_MODE_LABELS = {
    0: "待机 (STANDBY)",
    1: "CAN 控制 (CAN_CTRL)",
    2: "示教模式 (TEACHING)",
    3: "以太网控制",
    4: "Wi-Fi 控制",
    7: "离线轨迹模式",
}

TEACH_STATUS_LABELS = {
    0: "关闭",
    1: "拖动示教中",
    2: "已结束拖动",
    3: "执行示教轨迹",
    4: "暂停示教执行",
    5: "继续示教执行",
    6: "已终止执行",
    7: "移动至轨迹起点",
}

DIAG_LEVEL_LABELS = {
    0: "OK",
    1: "WARN",
    2: "ERROR",
    3: "STALE",
}

MOTOR_FAULT_FIELDS = (
    "undervoltage",
    "motor_overtemp",
    "driver_overcurrent",
    "driver_overtemp",
    "collision_tripped",
    "driver_error",
    "stall_tripped",
)

GRIPPER_FAULT_FIELDS = (
    "voltage_too_low",
    "motor_overheating",
    "driver_overcurrent",
    "driver_overheating",
    "sensor_status",
    "driver_error_status",
)


def _diag_level_to_int(level: Any) -> int:
    if isinstance(level, (bytes, bytearray)):
        return int(level[0]) if level else 3
    try:
        return int(level)
    except (TypeError, ValueError):
        return 3


def _parse_scalar(raw: str) -> Any:
    text = raw.strip()
    if text == "":
        return ""
    low = text.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("unknown", "none", "null"):
        return None
    try:
        return json.loads(text)
    except Exception:
        return text


def _kv_list_to_dict(values: Sequence[Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for item in values or ():
        if isinstance(item, dict):
            key = item.get("key")
            val = item.get("value", "")
        else:
            key = getattr(item, "key", None)
            val = getattr(item, "value", "")
        if key is not None:
            out[str(key)] = _parse_scalar(str(val))
    return out


def quat_xyzw_to_rotmat(q: Sequence[float]) -> List[List[float]]:
    """Convert quaternion [x, y, z, w] to 3x3 rotation matrix."""
    x, y, z, w = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or norm < 1e-12:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]


def rotmat_to_rpy_xyz(rot: Sequence[Sequence[float]]) -> Tuple[float, float, float]:
    """Extract extrinsic XYZ (roll, pitch, yaw) such that R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r20 = max(-1.0, min(1.0, float(rot[2][0])))
    pitch = math.asin(-r20)
    cos_p = math.cos(pitch)
    if abs(cos_p) > 1e-6:
        roll = math.atan2(float(rot[2][1]), float(rot[2][2]))
        yaw = math.atan2(float(rot[1][0]), float(rot[0][0]))
    else:
        roll = math.atan2(-float(rot[1][2]), float(rot[1][1]))
        yaw = 0.0
    return (roll, pitch, yaw)


def load_tool_flange_matrix(tool_path: Optional[Path]) -> Tuple[List[List[float]], float]:
    """Read 4x4 T_flange_grasp from tool JSON, falling back to nominal +0.135m Z."""
    default_mat = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, DEFAULT_TOOL_Z_OFFSET_M],
        [0.0, 0.0, 0.0, 1.0],
    ]
    if tool_path is None:
        return default_mat, DEFAULT_TOOL_Z_OFFSET_M
    try:
        data = json.loads(Path(tool_path).read_text(encoding="utf-8"))
        mat = data.get("T_flange_grasp")
        if isinstance(mat, list) and len(mat) == 4 and all(isinstance(r, list) and len(r) == 4 for r in mat):
            parsed = [[float(v) for v in row] for row in mat]
            return parsed, float(parsed[2][3])
    except Exception:
        pass
    return default_mat, DEFAULT_TOOL_Z_OFFSET_M


def _matmul3(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def compute_tcp_pose_from_flange(
    flange_pose: Dict[str, Any],
    t_flange_grasp: Optional[List[List[float]]] = None,
) -> Dict[str, Any]:
    """Compute grasp TCP pose from flange pose dict and 4x4 T_flange_grasp."""
    if t_flange_grasp is None:
        t_flange_grasp = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, DEFAULT_TOOL_Z_OFFSET_M],
            [0.0, 0.0, 0.0, 1.0],
        ]
    pos = flange_pose["position_m"]
    quat = flange_pose["quaternion_xyzw"]
    rot_f = quat_xyzw_to_rotmat(quat)
    rot_tool = [[t_flange_grasp[r][c] for c in range(3)] for r in range(3)]
    t_tool = [t_flange_grasp[0][3], t_flange_grasp[1][3], t_flange_grasp[2][3]]
    tcp_pos = [
        float(pos[i]) + sum(rot_f[i][k] * t_tool[k] for k in range(3))
        for i in range(3)
    ]
    rot_tcp = _matmul3(rot_f, rot_tool)
    rpy = rotmat_to_rpy_xyz(rot_tcp)
    return {
        "position_m": [round(v, 6) for v in tcp_pos],
        "position_mm": [round(v * 1000.0, 2) for v in tcp_pos],
        "rpy_rad": [round(v, 6) for v in rpy],
        "rpy_deg": [round(math.degrees(v), 2) for v in rpy],
        "quaternion_xyzw": [round(float(v), 6) for v in quat],
        "tool_offset_z_m": round(float(t_flange_grasp[2][3]), 6),
    }


def parse_joint_state_msg(msg: Any) -> Dict[str, Any]:
    """Parse sensor_msgs/JointState (or mock object) into structured arm/gripper readings."""
    names = list(getattr(msg, "name", []) or [])
    positions = list(getattr(msg, "position", []) or [])
    velocities = list(getattr(msg, "velocity", []) or [])
    efforts = list(getattr(msg, "effort", []) or [])

    by_name: Dict[str, Tuple[float, Optional[float], Optional[float]]] = {}
    for idx, name in enumerate(names):
        if idx >= len(positions):
            continue
        pos = float(positions[idx])
        vel = float(velocities[idx]) if idx < len(velocities) else None
        eff = float(efforts[idx]) if idx < len(efforts) else None
        by_name[str(name)] = (pos, vel, eff)

    joints_rad: Optional[List[float]] = None
    joints_deg: Optional[List[float]] = None
    if all(jn in by_name for jn in DEFAULT_JOINT_NAMES):
        joints_rad = [round(by_name[jn][0], 6) for jn in DEFAULT_JOINT_NAMES]
        joints_deg = [round(math.degrees(by_name[jn][0]), 2) for jn in DEFAULT_JOINT_NAMES]

    gripper_width_m: Optional[float] = None
    gripper_force_n: Optional[float] = None
    if "gripper" in by_name:
        gripper_width_m = round(by_name["gripper"][0], 6)
        if by_name["gripper"][2] is not None:
            gripper_force_n = round(by_name["gripper"][2], 3)

    return {
        "joint_names": list(DEFAULT_JOINT_NAMES),
        "joints_rad": joints_rad,
        "joints_deg": joints_deg,
        "gripper_width_m": gripper_width_m,
        "gripper_width_mm": round(gripper_width_m * 1000.0, 2) if gripper_width_m is not None else None,
        "gripper_force_n": gripper_force_n,
    }


def parse_pose_stamped_msg(msg: Any) -> Dict[str, Any]:
    """Parse geometry_msgs/PoseStamped (or Pose-like) into mm/deg dict."""
    pose = getattr(msg, "pose", msg)
    pos = getattr(pose, "position")
    ori = getattr(pose, "orientation")
    pos_m = [float(pos.x), float(pos.y), float(pos.z)]
    quat = [float(ori.x), float(ori.y), float(ori.z), float(ori.w)]
    rot = quat_xyzw_to_rotmat(quat)
    rpy = rotmat_to_rpy_xyz(rot)
    return {
        "position_m": [round(v, 6) for v in pos_m],
        "position_mm": [round(v * 1000.0, 2) for v in pos_m],
        "rpy_rad": [round(v, 6) for v in rpy],
        "rpy_deg": [round(math.degrees(v), 2) for v in rpy],
        "quaternion_xyzw": [round(v, 6) for v in quat],
    }


def parse_arm_status_msg(msg: Any) -> Dict[str, Any]:
    """Parse /piper_x/feedback/arm_status DiagnosticArray."""
    statuses = list(getattr(msg, "status", []) or [])
    if not statuses:
        return {}
    st = statuses[0]
    level = _diag_level_to_int(getattr(st, "level", 3))
    kv = _kv_list_to_dict(getattr(st, "values", []))
    ctrl_mode = kv.get("ctrl_mode")
    teach_status = kv.get("teach_status")
    # 与 run_moveit_wire_grasp.py 保持一致：
    # teach_status in (0, 2, 6) 表示非活动示教/回放（2=已结束拖动）；
    # ctrl_mode == 2 表示控制器仍停留在示教模式，需切回 CAN 控制模式 (ctrl_mode=0/1)。
    in_teach_mode = bool(
        (isinstance(ctrl_mode, int) and ctrl_mode == 2)
        or (isinstance(teach_status, int) and teach_status not in (0, 2, 6))
    )
    return {
        "level": DIAG_LEVEL_LABELS.get(level, "UNKNOWN"),
        "level_code": level,
        "message": str(getattr(st, "message", "")),
        "ctrl_mode": ctrl_mode,
        "ctrl_mode_label": CTRL_MODE_LABELS.get(ctrl_mode, f"未知({ctrl_mode})") if ctrl_mode is not None else "未知",
        "teach_status": teach_status,
        "teach_status_label": TEACH_STATUS_LABELS.get(teach_status, f"未知({teach_status})") if teach_status is not None else "未知",
        "in_teach_mode": in_teach_mode,
        "arm_status": kv.get("arm_status"),
        "mode_feedback": kv.get("mode_feedback"),
        "motion_status": kv.get("motion_status"),
        "trajectory_num": kv.get("trajectory_num"),
        "err_status": kv.get("err_status"),
        "joint_angle_limit": kv.get("joint_angle_limit") if isinstance(kv.get("joint_angle_limit"), list) else [],
        "communication_status_joint": (
            kv.get("communication_status_joint")
            if isinstance(kv.get("communication_status_joint"), list)
            else []
        ),
    }


def parse_motor_status_msg(msg: Any) -> Tuple[List[Dict[str, Any]], Optional[bool]]:
    """Parse /piper_x/feedback/motor_status DiagnosticArray."""
    motors: List[Dict[str, Any]] = []
    enabled_flags: List[Optional[bool]] = []
    for st in list(getattr(msg, "status", []) or []):
        level = _diag_level_to_int(getattr(st, "level", 3))
        kv = _kv_list_to_dict(getattr(st, "values", []))
        enabled = kv.get("enabled") if isinstance(kv.get("enabled"), bool) else None
        enabled_flags.append(enabled)
        faults = [f for f in MOTOR_FAULT_FIELDS if kv.get(f) is True]
        motors.append(
            {
                "name": str(getattr(st, "name", "")),
                "hardware_id": str(getattr(st, "hardware_id", "")),
                "enabled": enabled,
                "level": DIAG_LEVEL_LABELS.get(level, "UNKNOWN"),
                "level_code": level,
                "message": str(getattr(st, "message", "")),
                "faults": faults,
                "bus_voltage_v": kv.get("bus_voltage_v"),
                "driver_temp_deg": kv.get("driver_temp_deg"),
                "motor_temp_deg": kv.get("motor_temp_deg"),
                "bus_current": kv.get("bus_current"),
            }
        )
    all_enabled: Optional[bool] = None
    if motors and all(flag is not None for flag in enabled_flags):
        all_enabled = all(bool(flag) for flag in enabled_flags)
    return motors, all_enabled


def parse_gripper_status_msg(msg: Any) -> Dict[str, Any]:
    """Parse /piper_x/feedback/gripper_status DiagnosticArray."""
    statuses = list(getattr(msg, "status", []) or [])
    if not statuses:
        return {}
    st = statuses[0]
    level = _diag_level_to_int(getattr(st, "level", 3))
    kv = _kv_list_to_dict(getattr(st, "values", []))
    faults = [f for f in GRIPPER_FAULT_FIELDS if kv.get(f) is True]
    enabled = kv.get("driver_enable_status")
    return {
        "enabled": bool(enabled) if isinstance(enabled, bool) else None,
        "homing_status": kv.get("homing_status"),
        "level": DIAG_LEVEL_LABELS.get(level, "UNKNOWN"),
        "level_code": level,
        "message": str(getattr(st, "message", "")),
        "faults": faults,
    }


def parse_controllers_response(resp: Any) -> Dict[str, Any]:
    """Parse controller_manager_msgs/ListControllers response."""
    raw: List[Dict[str, str]] = []
    by_name: Dict[str, str] = {}
    for ctrl in list(getattr(resp, "controller", []) or []):
        name = str(getattr(ctrl, "name", ""))
        state = str(getattr(ctrl, "state", "unknown"))
        raw.append({"name": name, "state": state})
        by_name[name] = state
    result: Dict[str, Any] = {
        "available": True,
        "raw": raw,
    }
    for req in REQUIRED_CONTROLLERS:
        result[req] = by_name.get(req, "missing")
    result["all_active"] = all(result[req] == "active" for req in REQUIRED_CONTROLLERS)
    return result


def build_offline_telemetry(
    *,
    bridge_running: bool = False,
    bridge_error: Optional[str] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    ts = time.time() if now is None else float(now)
    return {
        "online": False,
        "bridge_running": bridge_running,
        "bridge_error": bridge_error,
        "timestamp": round(ts, 3),
        "age_s": None,
        "joint_names": list(DEFAULT_JOINT_NAMES),
        "joints_rad": None,
        "joints_deg": None,
        "gripper": {
            "width_m": None,
            "width_mm": None,
            "force_n": None,
            "enabled": None,
            "homing_status": None,
            "level": "STALE",
            "message": "离线",
            "faults": [],
        },
        "flange_pose": None,
        "tcp_pose": None,
        "arm_status": {
            "level": "STALE",
            "level_code": 3,
            "message": "机械臂遥测离线",
            "ctrl_mode": None,
            "ctrl_mode_label": "离线",
            "teach_status": None,
            "teach_status_label": "未知",
            "in_teach_mode": False,
            "arm_status": None,
            "mode_feedback": None,
            "motion_status": None,
            "trajectory_num": None,
            "err_status": None,
            "joint_angle_limit": [],
            "communication_status_joint": [],
        },
        "enabled": None,
        "motors": [],
        "controllers": {
            "available": False,
            "joint_state_broadcaster": "offline",
            "arm_controller": "offline",
            "gripper_controller": "offline",
            "all_active": False,
            "raw": [],
        },
        "warnings": ["机械臂 ROS 2 反馈离线（请确认 can0 已启用且官方驱动已启动）"],
    }


def _namespaced(namespace: str, suffix: str) -> str:
    ns = namespace.strip("/")
    tail = suffix.strip("/")
    return f"/{ns}/{tail}" if ns else f"/{tail}"


def _emit_json(payload: Dict[str, Any]) -> None:
    try:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        sys.stdout.flush()
    except BrokenPipeError:
        pass


def run_ros_bridge(
    *,
    namespace: str = DEFAULT_NAMESPACE,
    rate_hz: float = 5.0,
    stale_timeout_s: float = 2.5,
    tool_config: Optional[Path] = None,
) -> int:
    import rclpy
    from controller_manager_msgs.srv import ListControllers
    from diagnostic_msgs.msg import DiagnosticArray
    from geometry_msgs.msg import PoseStamped
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_srvs.srv import Empty, SetBool

    t_flange_grasp, _ = load_tool_flange_matrix(tool_config)
    stop_event = threading.Event()
    cmd_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue()

    def _handle_sig(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    def _stdin_reader() -> None:
        try:
            for raw in sys.stdin:
                line = raw.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    if isinstance(item, dict):
                        cmd_queue.put(item)
                except json.JSONDecodeError as exc:
                    _emit_json(
                        {
                            "type": "cmd_result",
                            "req_id": None,
                            "cmd": "invalid",
                            "ok": False,
                            "message": f"JSON 解析失败: {exc}",
                        }
                    )
        finally:
            stop_event.set()

    reader_thread = threading.Thread(target=_stdin_reader, daemon=True)
    reader_thread.start()

    rclpy.init(args=None)

    class PiperTelemetryBridge(Node):
        def __init__(self) -> None:
            super().__init__("host_ui_ros_bridge")
            self._lock = threading.Lock()
            self._last_joint_ts: float = 0.0
            self._last_pose_ts: float = 0.0
            self._last_arm_ts: float = 0.0
            self._last_motor_ts: float = 0.0
            self._last_gripper_ts: float = 0.0

            self._joint_data: Dict[str, Any] = {}
            self._flange_pose: Optional[Dict[str, Any]] = None
            self._tcp_pose: Optional[Dict[str, Any]] = None
            self._arm_status: Optional[Dict[str, Any]] = None
            self._motors: List[Dict[str, Any]] = []
            self._enabled: Optional[bool] = None
            self._gripper_diag: Dict[str, Any] = {}
            self._controllers: Dict[str, Any] = {
                "available": False,
                "joint_state_broadcaster": "offline",
                "arm_controller": "offline",
                "gripper_controller": "offline",
                "all_active": False,
                "raw": [],
            }
            self._pending_ctrl_future: Any = None
            self._last_ctrl_poll: float = 0.0

            from rclpy.qos import QoSProfile

            latest_qos = QoSProfile(depth=1)
            self.create_subscription(
                JointState, _namespaced(namespace, "feedback/joint_states"), self._on_joint_states, latest_qos
            )
            self.create_subscription(
                PoseStamped, _namespaced(namespace, "feedback/tcp_pose"), self._on_tcp_pose, latest_qos
            )
            self.create_subscription(
                DiagnosticArray, _namespaced(namespace, "feedback/arm_status"), self._on_arm_status, 10
            )
            self.create_subscription(
                DiagnosticArray, _namespaced(namespace, "feedback/motor_status"), self._on_motor_status, 10
            )
            self.create_subscription(
                DiagnosticArray, _namespaced(namespace, "feedback/gripper_status"), self._on_gripper_status, 10
            )

            self._enable_cli = self.create_client(SetBool, _namespaced(namespace, "enable_agx_arm"))
            self._estop_cli = self.create_client(Empty, _namespaced(namespace, "emergency_stop"))
            self._list_ctrl_cli = self.create_client(
                ListControllers, _namespaced(namespace, "controller_manager/list_controllers")
            )
            self._pending_cmds: List[Dict[str, Any]] = []

        def _on_joint_states(self, msg: Any) -> None:
            parsed = parse_joint_state_msg(msg)
            with self._lock:
                self._joint_data = parsed
                self._last_joint_ts = time.time()

        def _on_tcp_pose(self, msg: Any) -> None:
            flange = parse_pose_stamped_msg(msg)
            tcp = compute_tcp_pose_from_flange(flange, t_flange_grasp)
            with self._lock:
                self._flange_pose = flange
                self._tcp_pose = tcp
                self._last_pose_ts = time.time()

        def _on_arm_status(self, msg: Any) -> None:
            parsed = parse_arm_status_msg(msg)
            with self._lock:
                self._arm_status = parsed
                self._last_arm_ts = time.time()

        def _on_motor_status(self, msg: Any) -> None:
            motors, all_enabled = parse_motor_status_msg(msg)
            with self._lock:
                self._motors = motors
                self._enabled = all_enabled
                self._last_motor_ts = time.time()

        def _on_gripper_status(self, msg: Any) -> None:
            parsed = parse_gripper_status_msg(msg)
            with self._lock:
                self._gripper_diag = parsed
                self._last_gripper_ts = time.time()

        def poll_controllers(self, now: float) -> None:
            if self._pending_ctrl_future is not None:
                if self._pending_ctrl_future.done():
                    try:
                        resp = self._pending_ctrl_future.result()
                        parsed = parse_controllers_response(resp)
                    except Exception:
                        parsed = {
                            "available": False,
                            "joint_state_broadcaster": "offline",
                            "arm_controller": "offline",
                            "gripper_controller": "offline",
                            "all_active": False,
                            "raw": [],
                        }
                    with self._lock:
                        self._controllers = parsed
                    self._pending_ctrl_future = None
                elif now - self._last_ctrl_poll > 2.5:
                    self._pending_ctrl_future = None
                return

            if now - self._last_ctrl_poll < 2.0:
                return
            self._last_ctrl_poll = now
            if not self._list_ctrl_cli.service_is_ready():
                with self._lock:
                    self._controllers = {
                        "available": False,
                        "joint_state_broadcaster": "offline",
                        "arm_controller": "offline",
                        "gripper_controller": "offline",
                        "all_active": False,
                        "raw": [],
                    }
                return
            try:
                self._pending_ctrl_future = self._list_ctrl_cli.call_async(ListControllers.Request())
            except Exception:
                self._pending_ctrl_future = None

        def dispatch_command(self, item: Dict[str, Any]) -> None:
            req_id = item.get("req_id")
            cmd = str(item.get("cmd", "")).strip()
            if cmd == "ping":
                _emit_json({"type": "cmd_result", "req_id": req_id, "cmd": cmd, "ok": True, "message": "pong"})
                return
            if cmd == "enable":
                enable_val = bool(item.get("enable", False))
                if not self._enable_cli.service_is_ready():
                    _emit_json(
                        {
                            "type": "cmd_result",
                            "req_id": req_id,
                            "cmd": cmd,
                            "ok": False,
                            "enabled": None,
                            "message": f"服务 {_namespaced(namespace, 'enable_agx_arm')} 不可用（驱动未启动或离线）",
                        }
                    )
                    return
                req = SetBool.Request()
                req.data = enable_val
                fut = self._enable_cli.call_async(req)
                self._pending_cmds.append(
                    {
                        "req_id": req_id,
                        "cmd": cmd,
                        "enable": enable_val,
                        "future": fut,
                        "deadline": time.time() + 10.0,
                    }
                )
                return
            if cmd == "estop":
                if not self._estop_cli.service_is_ready():
                    _emit_json(
                        {
                            "type": "cmd_result",
                            "req_id": req_id,
                            "cmd": cmd,
                            "ok": False,
                            "message": f"急停服务 {_namespaced(namespace, 'emergency_stop')} 不可用（驱动未启动或离线）",
                        }
                    )
                    return
                fut = self._estop_cli.call_async(Empty.Request())
                self._pending_cmds.append(
                    {
                        "req_id": req_id,
                        "cmd": cmd,
                        "future": fut,
                        "deadline": time.time() + 5.0,
                    }
                )
                return
            _emit_json(
                {
                    "type": "cmd_result",
                    "req_id": req_id,
                    "cmd": cmd,
                    "ok": False,
                    "message": f"不支持的桥接指令: {cmd}",
                }
            )

        def check_pending_commands(self, now: float) -> None:
            still_pending: List[Dict[str, Any]] = []
            for entry in self._pending_cmds:
                fut = entry["future"]
                if fut.done():
                    try:
                        resp = fut.result()
                        if entry["cmd"] == "enable":
                            _emit_json(
                                {
                                    "type": "cmd_result",
                                    "req_id": entry["req_id"],
                                    "cmd": "enable",
                                    "ok": bool(resp.success),
                                    "enabled": entry["enable"] if resp.success else None,
                                    "message": str(resp.message),
                                }
                            )
                        else:
                            _emit_json(
                                {
                                    "type": "cmd_result",
                                    "req_id": entry["req_id"],
                                    "cmd": "estop",
                                    "ok": True,
                                    "message": "已调用 /piper_x/emergency_stop（注意：硬件急停按钮具有最高优先级）",
                                }
                            )
                    except Exception as exc:
                        _emit_json(
                            {
                                "type": "cmd_result",
                                "req_id": entry["req_id"],
                                "cmd": entry["cmd"],
                                "ok": False,
                                "message": f"ROS 服务调用异常: {exc}",
                            }
                        )
                elif now > entry["deadline"]:
                    _emit_json(
                        {
                            "type": "cmd_result",
                            "req_id": entry["req_id"],
                            "cmd": entry["cmd"],
                            "ok": False,
                            "message": "ROS 服务调用超时",
                        }
                    )
                else:
                    still_pending.append(entry)
            self._pending_cmds = still_pending

        def snapshot(self, now: float) -> Dict[str, Any]:
            with self._lock:
                latest_ts = max(
                    self._last_joint_ts,
                    self._last_pose_ts,
                    self._last_arm_ts,
                    self._last_motor_ts,
                )
                age_s = (now - latest_ts) if latest_ts > 0.0 else None
                online = age_s is not None and age_s <= stale_timeout_s

                if not online:
                    snap = build_offline_telemetry(bridge_running=True, now=now)
                    snap["controllers"] = dict(self._controllers)
                    if age_s is not None:
                        snap["age_s"] = round(age_s, 3)
                    return snap

                arm_status = (
                    dict(self._arm_status)
                    if self._arm_status and (now - self._last_arm_ts <= stale_timeout_s * 2.0)
                    else build_offline_telemetry(bridge_running=True, now=now)["arm_status"]
                )
                gripper = {
                    "width_m": self._joint_data.get("gripper_width_m"),
                    "width_mm": self._joint_data.get("gripper_width_mm"),
                    "force_n": self._joint_data.get("gripper_force_n"),
                    "enabled": self._gripper_diag.get("enabled"),
                    "homing_status": self._gripper_diag.get("homing_status"),
                    "level": self._gripper_diag.get("level", "STALE"),
                    "message": self._gripper_diag.get("message", "未收到夹爪状态"),
                    "faults": list(self._gripper_diag.get("faults", [])),
                }
                warnings: List[str] = []
                if arm_status.get("in_teach_mode"):
                    if arm_status.get("ctrl_mode") == 2 and arm_status.get("teach_status") == 2:
                        warnings.append(
                            "实体拖动已结束 (teach_status=2)，但控制模式仍为示教模式 (ctrl_mode=2)，需切回 CAN 控制模式 (ctrl_mode=1) 后再执行运动"
                        )
                    else:
                        warnings.append("机械臂当前处于示教模式（ctrl_mode=2/teach_status），执行运动前请先退出示教模式")
                if arm_status.get("err_status"):
                    warnings.append(f"机械臂存在错误码 err_status={arm_status.get('err_status')}")
                for m in self._motors:
                    if m.get("faults"):
                        warnings.append(f"电机 {m['name']} 报警: {', '.join(m['faults'])}")
                if gripper["faults"]:
                    warnings.append(f"夹爪报警: {', '.join(gripper['faults'])}")
                if not self._controllers.get("all_active"):
                    warnings.append("MoveIt/ros2_control 控制器未全部处于 active 状态")

                return {
                    "online": True,
                    "bridge_running": True,
                    "bridge_error": None,
                    "timestamp": round(now, 3),
                    "age_s": round(age_s, 3) if age_s is not None else None,
                    "joint_names": list(DEFAULT_JOINT_NAMES),
                    "joints_rad": self._joint_data.get("joints_rad"),
                    "joints_deg": self._joint_data.get("joints_deg"),
                    "gripper": gripper,
                    "flange_pose": self._flange_pose,
                    "tcp_pose": self._tcp_pose,
                    "arm_status": arm_status,
                    "enabled": self._enabled,
                    "motors": list(self._motors),
                    "controllers": dict(self._controllers),
                    "warnings": warnings,
                }

    node = PiperTelemetryBridge()
    period = 1.0 / max(1.0, min(20.0, float(rate_hz)))
    next_emit = 0.0
    try:
        while not stop_event.is_set() and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            for _ in range(15):
                rclpy.spin_once(node, timeout_sec=0.0)
            now = time.time()
            while True:
                try:
                    item = cmd_queue.get_nowait()
                except queue.Empty:
                    break
                node.dispatch_command(item)
            node.check_pending_commands(now)
            node.poll_controllers(now)
            if now >= next_emit:
                _emit_json({"type": "telemetry", "data": node.snapshot(now)})
                next_emit = now + period
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass
    return 0


def run_wake_gripper(
    *,
    namespace: str = DEFAULT_NAMESPACE,
    width_m: float = 0.05,
    effort_n: float = 1.0,
    wait_s: float = 1.0,
) -> int:
    """按官方故障手册安全唤醒夹爪：短时开 control_enable -> 发 50mm/1N 开口指令 -> 等 1s -> 必关 control_enable。"""
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState
    from std_srvs.srv import SetBool

    rclpy.init(args=None)
    node = Node("host_ui_wake_gripper")
    gate_service = _namespaced(namespace, "control_enable")
    ctrl_topic = _namespaced(namespace, "control/joint_states")
    gate_cli = node.create_client(SetBool, gate_service)
    pub = node.create_publisher(JointState, ctrl_topic, 10)
    gate_opened = False

    def _call_gate(enable: bool) -> Tuple[bool, str]:
        if not gate_cli.wait_for_service(timeout_sec=5.0):
            return False, f"控制门控服务 {gate_service} 不可用"
        req = SetBool.Request()
        req.data = bool(enable)
        fut = gate_cli.call_async(req)
        deadline = time.time() + 5.0
        while time.time() < deadline and not fut.done():
            rclpy.spin_once(node, timeout_sec=0.05)
        if not fut.done():
            return False, f"控制门控服务 {gate_service} 响应超时"
        resp = fut.result()
        return bool(resp.success), str(resp.message)

    try:
        print(f"正在打开官方控制门控 {gate_service} (data=true)...", flush=True)
        ok, msg = _call_gate(True)
        if not ok:
            print(f"打开控制门控失败: {msg}", file=sys.stderr, flush=True)
            return 2
        gate_opened = True

        # 短暂等待 DDS 发现后发送 50mm 开口唤醒指令
        for _ in range(4):
            rclpy.spin_once(node, timeout_sec=0.05)
            time.sleep(0.05)

        js = JointState()
        js.name = ["gripper"]
        js.position = [float(width_m)]
        js.velocity = []
        js.effort = [float(effort_n)]
        pub.publish(js)
        rclpy.spin_once(node, timeout_sec=0.05)
        time.sleep(0.1)
        pub.publish(js)
        print(
            f"已发送夹爪唤醒指令: topic={ctrl_topic} position={width_m*1000:.0f}mm effort={effort_n:.1f}N，等待 {wait_s:.1f}s...",
            flush=True,
        )
        end_at = time.time() + max(0.2, float(wait_s))
        while time.time() < end_at:
            rclpy.spin_once(node, timeout_sec=0.05)
            time.sleep(0.05)
        print("夹爪唤醒指令已完成，准备关闭控制门控。", flush=True)
        return 0
    except KeyboardInterrupt:
        print("夹爪唤醒被中断，正在关闭控制门控...", file=sys.stderr, flush=True)
        return 130
    finally:
        if gate_opened:
            ok_close, msg_close = _call_gate(False)
            if ok_close:
                print(f"已安全关闭官方控制门控 {gate_service} (data=false)。", flush=True)
            else:
                print(f"警告：关闭控制门控失败: {msg_close}", file=sys.stderr, flush=True)
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Piper X ROS 2 状态与服务桥接子进程")
    p.add_argument("--namespace", default=DEFAULT_NAMESPACE, help="ROS 命名空间，默认 /piper_x")
    p.add_argument("--rate", type=float, default=5.0, help="stdout JSON 遥测频率 (Hz)，默认 5.0")
    p.add_argument("--stale-timeout", type=float, default=2.5, help="遥测超时判定阈值 (s)")
    p.add_argument("--tool-config", type=Path, default=None, help="工具配置 JSON（用于计算抓取 TCP）")
    p.add_argument("--check-imports", action="store_true", help="仅检查 ROS 2 依赖可导入性后退出")
    p.add_argument("--wake-gripper", action="store_true", help="按官方流程唤醒夹爪（短时开控门控发 50mm 开口并必关门控）")
    p.add_argument("--wake-width-m", type=float, default=0.05, help="夹爪唤醒目标开口（米，默认 0.05）")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.check_imports:
        import rclpy  # noqa: F401
        from controller_manager_msgs.srv import ListControllers  # noqa: F401
        from diagnostic_msgs.msg import DiagnosticArray  # noqa: F401
        from geometry_msgs.msg import PoseStamped  # noqa: F401
        from sensor_msgs.msg import JointState  # noqa: F401
        from std_srvs.srv import Empty, SetBool  # noqa: F401

        _emit_json({"type": "check", "ok": True, "python": sys.executable})
        return 0
    if args.wake_gripper:
        return run_wake_gripper(namespace=args.namespace, width_m=args.wake_width_m)
    return run_ros_bridge(
        namespace=args.namespace,
        rate_hz=args.rate,
        stale_timeout_s=args.stale_timeout,
        tool_config=args.tool_config,
    )


if __name__ == "__main__":
    raise SystemExit(main())
