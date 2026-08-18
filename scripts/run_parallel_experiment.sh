#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
output_dir="runs/parallel-$(date +%Y%m%d-%H%M%S)"
ppo_decisions=10240
acceptance_decisions=25000
evaluation_episodes=100
while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-dir) output_dir=$2; shift 2 ;;
    --ppo-decisions) ppo_decisions=$2; shift 2 ;;
    --acceptance-decisions) acceptance_decisions=$2; shift 2 ;;
    --evaluation-episodes) evaluation_episodes=$2; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
output_dir=$(realpath -m "$output_dir")
mkdir -p "$output_dir"
active_cluster=""
cleanup() {
  if [[ -n "$active_cluster" ]]; then
    "$repo_root/scripts/stop_cluster.sh" "$active_cluster"
  fi
}
trap cleanup EXIT INT TERM

"$repo_root/scripts/build_mod.sh"
"$repo_root/scripts/install_mod.sh"
if command -v hyprctl >/dev/null 2>&1; then
  "$repo_root/scripts/install_hyprland_rules.sh"
fi

# Populate Everest's shared mod cache before processes can race over it.
active_cluster="$output_dir/clusters/prewarm"
"$repo_root/scripts/launch_cluster.sh" --instances 1 --runtime-dir "$active_cluster" --skip-build
uv run --project "$repo_root" celeste-rl smoke
"$repo_root/scripts/stop_cluster.sh" "$active_cluster"
active_cluster=""

for instances in 1 2 4 8; do
  active_cluster="$output_dir/clusters/cpu-$instances"
  "$repo_root/scripts/launch_cluster.sh" --instances "$instances" --runtime-dir "$active_cluster" --skip-build
  uv run --project "$repo_root" celeste-rl --instances "$instances" benchmark \
    --output-dir "$output_dir/cpu/instances-$instances" \
    --device cpu \
    --warmup-decisions 512 \
    --measured-decisions 4096 \
    --ppo-decisions "$ppo_decisions" \
    --pid-file "$active_cluster/pids"
  "$repo_root/scripts/stop_cluster.sh" "$active_cluster"
  active_cluster=""
done
mkdir -p "$output_dir/cpu/instances-16"
jq -n '{instances: 16, status: "skipped", reason: "exceeded the reference machine memory limit"}' \
  > "$output_dir/cpu/instances-16/skipped.json"
uv run --project "$repo_root" celeste-rl summarize-sweep "$output_dir/cpu" \
  --output "$output_dir/cpu-summary.json"
winner=$(jq -r '.winner_instances' "$output_dir/cpu-summary.json")
device=cpu

if [[ "${CELESTE_RL_TRY_ROCM:-0}" == "1" ]] && uv run --project "$repo_root" python - <<'PY'
import torch
raise SystemExit(not (torch.version.hip and torch.cuda.is_available()))
PY
then
  active_cluster="$output_dir/clusters/rocm-$winner"
  "$repo_root/scripts/launch_cluster.sh" --instances "$winner" --runtime-dir "$active_cluster" --skip-build
  uv run --project "$repo_root" celeste-rl --instances "$winner" benchmark \
    --output-dir "$output_dir/rocm/instances-$winner" \
    --device cuda \
    --warmup-decisions 512 \
    --measured-decisions 4096 \
    --ppo-decisions "$ppo_decisions" \
    --pid-file "$active_cluster/pids"
  "$repo_root/scripts/stop_cluster.sh" "$active_cluster"
  active_cluster=""
  cpu_rate=$(jq -r '.ppo.decisions_per_second' "$output_dir/cpu/instances-$winner/benchmark.json")
  rocm_rate=$(jq -r '.ppo.decisions_per_second' "$output_dir/rocm/instances-$winner/benchmark.json")
  if awk -v rocm="$rocm_rate" -v cpu="$cpu_rate" 'BEGIN { exit !(rocm > cpu * 1.05) }'; then
    device=cuda
  fi
fi

jq -n --argjson instances "$winner" --arg device "$device" \
  '{instances: $instances, device: $device}' > "$output_dir/selection.json"
active_cluster="$output_dir/clusters/acceptance"
"$repo_root/scripts/launch_cluster.sh" --instances "$winner" --runtime-dir "$active_cluster" --skip-build
uv run --project "$repo_root" celeste-rl --instances "$winner" train \
  --timesteps "$acceptance_decisions" \
  --seeds 0 1 2 \
  --output-dir "$output_dir/acceptance" \
  --device "$device" \
  --evaluate-episodes "$evaluation_episodes" \
  --pid-file "$active_cluster/pids"
"$repo_root/scripts/stop_cluster.sh" "$active_cluster"
active_cluster=""
echo "parallel experiment complete: $output_dir"
