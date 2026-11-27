#!/usr/bin/env bash
set -euo pipefail
start_pose_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$start_pose_root:$start_pose_root/../agilex_official_ws/python"
exec "$start_pose_root/.conda/bin/python" "$start_pose_root/scripts/record_start_pose.py" "$@"
