#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

usage() {
  cat <<'EOF'
用法: bash scripts/run_auto_wire_grasp.sh [选项]

一键完成：采图 -> YOLO-Seg 自动识别与对齐深度3D定位 -> 自动选最优候选 -> MoveIt 规划/可选执行
默认只做 MoveIt 规划验收（plan_only）；加 --execute 才允许真机动作。

选项:
  --execute                 允许真机执行（默认仅规划）
  --auto-enable             仅与 --execute 同用：执行前自动调用 /piper_x/enable_agx_arm
  --snapshot <dir>          跳过采图，直接复用已有静止配对快照目录
  --candidate-id <ID>       显式指定候选ID，覆盖自动挑选
  --config <yaml>           视觉配置（默认 configs/gemini305_yolo_seg.yaml）
  --binding <json>          手眼标定绑定（默认 configs/wire_handeye_00R6.json）
  --tool <json>             夹爪工具文件（默认 configs/wire_tool_piper_x_135mm_00R6.json）
  --assembly-target <json>  固定装配目标（Schema v1，默认 configs/wire_assembly_fixed_20261106.json）
  --assembly-fixture <json> 视觉归零工位配置（Schema v2，与 --assembly-target / --no-assembly 互斥）
  --slot <slot_id>          工位孔位 ID（默认 row0_col0，仅与 --assembly-fixture 同用）
  --no-assembly             不转移到装配点（仅抓取并抬升）
  --release-after-assembly  装配到达验收后松开夹爪（不可与 --no-assembly 同用）
  --return-to-start         装配后沿直线退刀（v1: base_link Y / v2: link6 -Z）并回到开始位置
  --start-pose <json>       开始位置配置文件（默认 configs/wire_start_pose.json）
  -h, --help                显示本帮助并退出
EOF
}

execute=false
auto_enable=false
snapshot_dir=""
candidate_id=""
config="configs/gemini305_yolo_seg.yaml"
binding="configs/wire_handeye_00R6.json"
tool_file="configs/wire_tool_piper_x_135mm_00R6.json"
assembly_target="configs/wire_assembly_fixed_20261106.json"
assembly_target_explicit=false
assembly_fixture=""
assembly_slot="row0_col0"
assembly_slot_explicit=false
no_assembly=false
release_after_assembly=false
return_to_start=false
start_pose=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute) execute=true; shift ;;
    --auto-enable) auto_enable=true; shift ;;
    --snapshot) snapshot_dir="$2"; shift 2 ;;
    --candidate-id) candidate_id="$2"; shift 2 ;;
    --config) config="$2"; shift 2 ;;
    --binding) binding="$2"; shift 2 ;;
    --tool) tool_file="$2"; shift 2 ;;
    --assembly-target) assembly_target="$2"; assembly_target_explicit=true; shift 2 ;;
    --assembly-fixture) assembly_fixture="$2"; shift 2 ;;
    --slot) assembly_slot="$2"; assembly_slot_explicit=true; shift 2 ;;
    --no-assembly) no_assembly=true; shift ;;
    --release-after-assembly) release_after_assembly=true; shift ;;
    --return-to-start) return_to_start=true; shift ;;
    --start-pose) start_pose="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "未知参数: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if $auto_enable && ! $execute; then
  echo "错误：--auto-enable 仅可与 --execute 同时使用" >&2
  exit 2
fi
if [[ -n "$assembly_fixture" ]] && $assembly_target_explicit; then
  echo "错误：--assembly-fixture 与 --assembly-target 互斥，不可同时指定" >&2
  exit 2
fi
if [[ -n "$assembly_fixture" ]] && $no_assembly; then
  echo "错误：--assembly-fixture 不可与 --no-assembly 同时使用" >&2
  exit 2
fi
if $assembly_slot_explicit && [[ -z "$assembly_fixture" ]]; then
  echo "错误：--slot 仅可与 --assembly-fixture 同时使用" >&2
  exit 2
fi
if $no_assembly && ($release_after_assembly || $return_to_start); then
  echo "错误：--release-after-assembly 与 --return-to-start 不可与 --no-assembly 同时使用" >&2
  exit 2
fi

stamp="$(date +%Y%m%d_%H%M%S_%N)"

if [[ -z "$snapshot_dir" ]]; then
  snapshot_dir="output/wire_grasp/real_${stamp}"
  echo "[1/4] 采图到 ${snapshot_dir} ..."
  bash scripts/run_wire_grasp.sh --binding "$binding" capture --out "$snapshot_dir"
else
  echo "[1/4] 复用已有快照: ${snapshot_dir}"
fi

rec_dir="output/wire_grasp/recognition_${stamp}"
echo "[2/4] YOLO-Seg 自动识别 + 对齐深度 3D 定位 -> ${rec_dir} ..."
bash scripts/run_wire_grasp.sh \
  --binding "$binding" \
  --config "$config" \
  recognize \
  --snapshot "$snapshot_dir" \
  --same-installation-confirmed \
  --tool "$tool_file" \
  --out "$rec_dir" \
  --quiet

recognition="${rec_dir}/recognition.json"

echo "[3/4] 自动选择最优可执行候选 ..."
chosen_id="$("${root}/.conda/bin/python" - "$recognition" "$candidate_id" <<'PY'
import sys
from arm.moveit_wire_adapter import load_recognition, select_best_auto_candidate, select_grasp_plan

rec_path = sys.argv[1]
override_id = sys.argv[2] or None
_, rec = load_recognition(rec_path)
if override_id:
    plan = select_grasp_plan(rec, override_id)
    blockers = plan.get('readiness_blockers', [])
    if blockers:
        raise SystemExit(f'指定候选 {override_id} 存在阻断: {blockers}')
    print(f"选中候选: {override_id} (手动指定) grasp_base_m={plan.get('grasp_base_m')}", file=sys.stderr)
    print(override_id)
else:
    plan, _, meta = select_best_auto_candidate(rec)
    print(
        f"选中候选: {meta['candidate_id']} (stage={meta['stage']}, "
        f"conf={meta['terminal_confidence']:.2f}, ready={meta['ready_count']}) "
        f"grasp_base_m={meta['grasp_base_m']}",
        file=sys.stderr,
    )
    print(meta['candidate_id'])
PY
)"
echo "  可视化叠加图: ${rec_dir}/overlay.png"

if $execute && $auto_enable; then
  echo "[4/4] 自动使能机械臂并执行 MoveIt 抓取 ..."
  set +u
  source /opt/ros/humble/setup.bash
  source "${root}/../agilex_official_ws/install_humble/setup.bash"
  set -u
  export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-93}"
  export ROS_LOCALHOST_ONLY=1
  export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
  ros2 service call /piper_x/enable_agx_arm std_srvs/srv/SetBool "{data: true}"
else
  echo "[4/4] MoveIt $( $execute && echo '真机执行' || echo '只规划验收' ) ..."
fi

plan_report="output/wire_grasp/plan_${stamp}/report.json"
moveit_args=(
  --recognition "$recognition"
  --binding "$binding"
  --candidate-id "$chosen_id"
  --report "$plan_report"
)
if ! $no_assembly; then
  if [[ -n "$assembly_fixture" ]]; then
    moveit_args+=(--assembly-fixture "$assembly_fixture" --slot "$assembly_slot")
  else
    moveit_args+=(--assembly-target "$assembly_target")
  fi
fi
if $release_after_assembly; then
  moveit_args+=(--release-after-assembly)
fi
if $return_to_start; then
  moveit_args+=(--return-to-start)
fi
if [[ -n "$start_pose" ]]; then
  moveit_args+=(--start-pose "$start_pose")
fi
if $execute; then
  moveit_args+=(--execute)
fi

bash scripts/run_moveit_wire_grasp.sh "${moveit_args[@]}"
echo "完成。规划/执行报告: ${plan_report}"
echo "识别叠加图: ${rec_dir}/overlay.png"
