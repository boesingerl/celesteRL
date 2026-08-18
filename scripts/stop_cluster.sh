#!/usr/bin/env bash
set -euo pipefail

runtime_dir=${1:-runs/parallel/cluster}
pid_file="$runtime_dir/pids"
monitor_pid_file="$runtime_dir/monitor.pid"
if [[ -f "$monitor_pid_file" ]]; then
  monitor_pid=$(<"$monitor_pid_file")
  [[ "$monitor_pid" =~ ^[0-9]+$ ]] && kill -- "-$monitor_pid" 2>/dev/null || true
  rm -f "$monitor_pid_file"
fi
if [[ ! -f "$pid_file" ]]; then
  exit 0
fi
mapfile -t pids < "$pid_file"
for pid in "${pids[@]}"; do
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -- "-$pid" 2>/dev/null || true
done
deadline=$((SECONDS + 10))
for pid in "${pids[@]}"; do
  while [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null && (( SECONDS < deadline )); do
    sleep 0.1
  done
  # The launcher can exit before its runtime child. The child stays in the
  # same session/process group, so always issue the final group-wide KILL even
  # when the recorded leader no longer exists.
  if [[ "$pid" =~ ^[0-9]+$ ]]; then
    kill -KILL -- "-$pid" 2>/dev/null || true
  fi
done
rm -f "$pid_file"
