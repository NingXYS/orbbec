#!/usr/bin/env bash
set -euo pipefail

wire_grasp_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$wire_grasp_root"

export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
conda_site="${wire_grasp_root}/.conda/lib/python3.10/site-packages"
user_site="${HOME}/.local/lib/python3.10/site-packages"
export PYTHONPATH="${wire_grasp_root}:${conda_site}${user_site:+:${user_site}}"

echo "================================================================"
echo " Piper X 机械臂视觉抓取本地上位机 (默认仅监听 127.0.0.1:8765)"
echo " 浏览器访问: http://127.0.0.1:8765/"
echo " 安全提示: 软件急停仅作辅助，实体急停按钮具有最高优先级！"
echo "================================================================"

exec "${wire_grasp_root}/.conda/bin/python" -m web_ui.server "$@"
