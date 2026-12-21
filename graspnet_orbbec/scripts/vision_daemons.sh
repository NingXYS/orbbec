#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PID_DIR="/tmp/orbbec_daemons"
LOG_DIR="${ROOT}/output/daemon_logs"
mkdir -p "${PID_DIR}" "${LOG_DIR}"

CONDA_PY="${ROOT}/.conda/bin/python"
V2_PY="${ORBBEC_V2_PYTHON:-/home/ning/Yolo/.venv/bin/python}"
BINDING="${ROOT}/configs/wire_handeye_00R6.json"

YOLO_SOCK="${ORBBEC_YOLO_DAEMON_SOCK:-/tmp/orbbec_yolo_daemon.sock}"
CAM_SOCK="${ORBBEC_CAMERA_DAEMON_SOCK:-/tmp/orbbec_gemini305_daemon.sock}"
CAN_SOCK="${ORBBEC_CAN_DAEMON_SOCK:-/tmp/orbbec_can_feedback_daemon.sock}"
MOVEIT_SOCK="${ORBBEC_MOVEIT_DAEMON_SOCK:-/tmp/orbbec_moveit_daemon.sock}"

read_binding_meta() {
  "${CONDA_PY}" - "${BINDING}" <<'PY'
import json, sys
from pathlib import Path
b = Path(sys.argv[1])
d = json.loads(b.read_text(encoding='utf-8'))
root = Path(d['handeye_root'])
if not root.is_absolute():
    root = (b.parent.parent / root).resolve()
print(d['camera_serial'])
print(d['channel'])
print(str(root))
print(str(root / d['firmware_report']))
PY
}

sock_healthy() {
  local sock="$1"
  "${CONDA_PY}" - "${sock}" <<'PY'
import json, socket, sys
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(0.3)
try:
    s.connect(sys.argv[1])
    s.sendall(b'{"cmd":"health"}\n')
    data = s.recv(4096)
    res = json.loads(data.decode())
    sys.exit(0 if res.get("ok") and res.get("ready") else 1)
except Exception:
    sys.exit(1)
finally:
    s.close()
PY
}

start_one() {
  local name="$1"
  local sock="$2"
  shift 2
  if sock_healthy "${sock}"; then
    echo "[${name}] 已在运行 (${sock})"
    return 0
  fi
  local log="${LOG_DIR}/${name}.log"
  local pidf="${PID_DIR}/${name}.pid"
  nohup "$@" >"${log}" 2>&1 &
  echo $! > "${pidf}"
  echo "[${name}] 已启动 (PID=$!, log=${log})"
}

stop_one() {
  local name="$1"
  local sock="$2"
  local pidf="${PID_DIR}/${name}.pid"
  "${CONDA_PY}" - "${sock}" <<'PY' >/dev/null 2>&1 || true
import socket, sys
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(0.5)
s.connect(sys.argv[1])
s.sendall(b'{"cmd":"shutdown"}\n')
s.close()
PY
  if [[ -f "${pidf}" ]]; then
    local pid
    pid="$(cat "${pidf}" 2>/dev/null || true)"
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      for _ in $(seq 1 20); do
        kill -0 "${pid}" 2>/dev/null || break
        sleep 0.1
      done
      kill -9 "${pid}" 2>/dev/null || true
    fi
    rm -f "${pidf}"
  fi
  echo "[${name}] 已停止"
}

cmd="${1:-status}"
mapfile -t META < <(read_binding_meta)
SERIAL="${META[0]}"
CHANNEL="${META[1]}"
HANDEYE_ROOT="${META[2]}"
FW_REPORT="${META[3]}"
ROBOT_PY="${HANDEYE_ROOT}/scripts/robot-python"

case "${cmd}" in
  start)
    start_one "yolo_daemon" "${YOLO_SOCK}" \
      env PYTHONPATH="${ROOT}" PYTHONNOUSERSITE=1 \
      OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      LD_LIBRARY_PATH="${ROOT}/.conda/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}" \
      "${CONDA_PY}" "${ROOT}/segmentation/yolo_daemon.py" \
      --config "${ROOT}/configs/gemini305_yolo_seg.yaml" --socket "${YOLO_SOCK}"

    if [[ -x "${V2_PY}" && -d /dev/bus/usb ]]; then
      start_one "camera_daemon" "${CAM_SOCK}" \
        env -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u VIRTUAL_ENV -u LD_LIBRARY_PATH -u PYTHONNOUSERSITE \
        "${V2_PY}" "${ROOT}/arm/camera_daemon.py" \
        --serial "${SERIAL}" --socket "${CAM_SOCK}"
    else
      echo "[camera_daemon] 跳过（未检测到 ${V2_PY} 或 /dev/bus/usb）"
    fi

    if [[ -x "${ROBOT_PY}" && -f "/sys/class/net/${CHANNEL}/flags" ]] && (( $(cat "/sys/class/net/${CHANNEL}/flags") & 1 )); then
      start_one "can_feedback_daemon" "${CAN_SOCK}" \
        env -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u VIRTUAL_ENV -u LD_LIBRARY_PATH -u PYTHONNOUSERSITE \
        "${ROBOT_PY}" "${ROOT}/arm/can_feedback_daemon.py" \
        --channel "${CHANNEL}" --handeye-root "${HANDEYE_ROOT}" \
        --firmware-report "${FW_REPORT}" --socket "${CAN_SOCK}"
    else
      echo "[can_feedback_daemon] 跳过（${CHANNEL} 未启用或缺少 ${ROBOT_PY}）"
    fi

    if [[ -f /opt/ros/humble/setup.bash && -f "${ROOT}/scripts/run_moveit_daemon.sh" ]]; then
      start_one "moveit_daemon" "${MOVEIT_SOCK}" \
        bash "${ROOT}/scripts/run_moveit_daemon.sh" --socket "${MOVEIT_SOCK}"
    else
      echo "[moveit_daemon] 跳过（未检测到 /opt/ros/humble/setup.bash）"
    fi

    echo "等待守护进程就绪..."
    for _ in $(seq 1 60); do
      if sock_healthy "${YOLO_SOCK}"; then
        break
      fi
      sleep 0.25
    done
    "${0}" status
    ;;
  stop)
    stop_one "yolo_daemon" "${YOLO_SOCK}"
    stop_one "camera_daemon" "${CAM_SOCK}"
    stop_one "can_feedback_daemon" "${CAN_SOCK}"
    stop_one "moveit_daemon" "${MOVEIT_SOCK}"
    ;;
  restart)
    "${0}" stop
    "${0}" start
    ;;
  status)
    for pair in "yolo_daemon:${YOLO_SOCK}" "camera_daemon:${CAM_SOCK}" "can_feedback_daemon:${CAN_SOCK}" "moveit_daemon:${MOVEIT_SOCK}"; do
      name="${pair%%:*}"
      sock="${pair#*:}"
      if sock_healthy "${sock}"; then
        echo "[${name}] READY (${sock})"
      else
        echo "[${name}] OFFLINE (${sock})"
      fi
    done
    ;;
  *)
    echo "用法: $0 {start|stop|status|restart}" >&2
    exit 2
    ;;
esac
