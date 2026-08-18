#!/usr/bin/env bash
set -euo pipefail

runtime_dir=$1
pid_file="$runtime_dir/pids"
minimum_available_kib=$((${CELESTE_RL_MIN_AVAILABLE_GIB:-6} * 1024 * 1024))
maximum_swap_kib=$((${CELESTE_RL_MAX_SWAP_GIB:-2} * 1024 * 1024))

stop_for_safety() {
  reason=$1
  printf '%s\n' "$reason" > "$runtime_dir/safety-stop.txt"
  while read -r pid; do
    [[ "$pid" =~ ^[0-9]+$ ]] && kill -- "-$pid" 2>/dev/null || true
  done < "$pid_file"
  sleep 1
  while read -r pid; do
    [[ "$pid" =~ ^[0-9]+$ ]] && kill -KILL -- "-$pid" 2>/dev/null || true
  done < "$pid_file"
  exit 1
}

while [[ -f "$pid_file" ]]; do
  while read -r pid; do
    if [[ ! "$pid" =~ ^[0-9]+$ ]] || ! kill -0 "$pid" 2>/dev/null; then
      stop_for_safety "Celeste process $pid exited unexpectedly"
    fi
  done < "$pid_file"

  if rg -q 'ENCOUNTERED A CRITICAL ERROR' "$runtime_dir"/instance-*/stdout.log 2>/dev/null; then
    stop_for_safety "Everest critical error detected; cluster terminated before crash-screen input could repeat"
  fi

  available_kib=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  swap_total_kib=$(awk '/^SwapTotal:/ {print $2}' /proc/meminfo)
  swap_free_kib=$(awk '/^SwapFree:/ {print $2}' /proc/meminfo)
  swap_used_kib=$((swap_total_kib - swap_free_kib))
  if (( available_kib < minimum_available_kib )); then
    stop_for_safety "available memory fell below ${CELESTE_RL_MIN_AVAILABLE_GIB:-6} GiB"
  fi
  if (( swap_used_kib > maximum_swap_kib )); then
    stop_for_safety "swap use exceeded ${CELESTE_RL_MAX_SWAP_GIB:-2} GiB"
  fi
  sleep 1
done
