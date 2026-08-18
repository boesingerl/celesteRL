#!/usr/bin/env bash
set -euo pipefail

instances=8
base_port=7777
runtime_dir=runs/parallel/cluster
monitor="${CELESTE_RL_MONITOR:-eDP-1}"
skip_build=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --instances) instances=$2; shift 2 ;;
    --base-port) base_port=$2; shift 2 ;;
    --runtime-dir) runtime_dir=$2; shift 2 ;;
    --monitor) monitor=$2; shift 2 ;;
    --skip-build) skip_build=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ -z "${CELESTE_PATH:-}" ]]; then
  echo "CELESTE_PATH must point to an Everest-enabled Celeste directory" >&2
  exit 2
fi
if (( instances < 1 || instances > 8 || 512 % instances != 0 )); then
  echo "--instances must be one of 1, 2, 4, or 8 (16 exceeded the reference machine's memory limit)" >&2
  exit 2
fi
if (( base_port < 1 || base_port + instances - 1 > 65535 )); then
  echo "bridge port range is invalid" >&2
  exit 2
fi
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
runtime_dir=$(realpath -m "$runtime_dir")
pid_file="$runtime_dir/pids"
if [[ -f "$pid_file" ]]; then
  while read -r pid; do
    if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
      echo "a cluster recorded in $pid_file is still running" >&2
      exit 1
    fi
  done < "$pid_file"
fi
if (( skip_build == 0 )); then
  "$repo_root/scripts/build_mod.sh"
  "$repo_root/scripts/install_mod.sh"
fi
if [[ -x "$CELESTE_PATH/Celeste" ]]; then
  executable="$CELESTE_PATH/Celeste"
elif [[ -x "$CELESTE_PATH/Celeste.exe" ]]; then
  executable="$CELESTE_PATH/Celeste.exe"
else
  echo "could not find a Celeste executable in $CELESTE_PATH" >&2
  exit 2
fi
settings_source="${CELESTE_SETTINGS_SOURCE:-${XDG_DATA_HOME:-$HOME/.local/share}/Celeste/Saves/settings.celeste}"
if [[ ! -f "$settings_source" ]]; then
  echo "missing settings template: $settings_source" >&2
  exit 2
fi
mkdir -p "$runtime_dir"
: > "$pid_file"
cleanup_failed_launch() {
  "$repo_root/scripts/stop_cluster.sh" "$runtime_dir"
}
trap cleanup_failed_launch ERR INT TERM
for (( index=0; index<instances; index++ )); do
  instance_dir="$runtime_dir/instance-$index"
  save_root="$instance_dir/save"
  save_dir="$save_root/Saves"
  tmp_dir="$instance_dir/tmp"
  mkdir -p "$save_dir" "$tmp_dir"
  cp -- "$settings_source" "$save_dir/settings.celeste"
  sed -i -E \
    -e 's#<Fullscreen>[^<]*</Fullscreen>#<Fullscreen>false</Fullscreen>#' \
    -e 's#<WindowScale>[^<]*</WindowScale>#<WindowScale>1</WindowScale>#' \
    -e 's#<VSync>[^<]*</VSync>#<VSync>false</VSync>#' \
    -e 's#<MusicVolume>[^<]*</MusicVolume>#<MusicVolume>0</MusicVolume>#' \
    -e 's#<SFXVolume>[^<]*</SFXVolume>#<SFXVolume>0</SFXVolume>#' \
    -e 's#<GrabMode>[^<]*</GrabMode>#<GrabMode>Hold</GrabMode>#' \
    "$save_dir/settings.celeste"
  port=$((base_port + index))
  (
    cd "$CELESTE_PATH"
    exec setsid env \
        CELESTE_RL_PORT="$port" \
        CELESTE_RL_INSTANCE="$index" \
        EVEREST_SAVEPATH="$save_root" \
        EVEREST_TMPDIR="$tmp_dir" \
        EVEREST_LOG_FILENAME="log-celesteRL-$index.txt" \
        EVEREST_SKIP_REQUEST_FOCUS_AFTER_SPLASH=1 \
        SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS=0 \
        vblank_mode=0 \
        "$executable"
  ) >"$instance_dir/stdout.log" 2>&1 &
  pid=$!
  echo "$pid" >> "$pid_file"
  # Everest writes a shared assembly cache during startup. Waiting for each
  # process to finish loading before starting the next prevents cache and GPU
  # initialization races while leaving all instances concurrent in gameplay.
  ready=0
  for _ in $(seq 1 240); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "Celeste instance $index exited; see $runtime_dir/instance-$index/stdout.log" >&2
      exit 1
    fi
    if rg -q '^DONE LOADING' "$instance_dir/stdout.log" && python3 - "$port" <<'PY' 2>/dev/null
import socket, sys
with socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=0.1):
    pass
PY
    then
      ready=1
      break
    fi
    sleep 0.25
  done
  if (( ready == 0 )); then
    echo "timed out waiting for Celeste instance $index on port $port" >&2
    exit 1
  fi
done
if ! command -v hyprctl >/dev/null 2>&1; then
  echo "hyprctl is required to place the Celeste cluster" >&2
  exit 2
fi
uv run --project "$repo_root" celeste-rl --instances "$instances" layout --monitor "$monitor"
setsid "$repo_root/scripts/monitor_cluster.sh" "$runtime_dir" \
  >"$runtime_dir/monitor.log" 2>&1 &
echo $! > "$runtime_dir/monitor.pid"
trap - ERR INT TERM
echo "started $instances instances on ports $base_port-$((base_port + instances - 1)); PIDs: $pid_file"
