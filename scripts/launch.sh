#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${CELESTE_PATH:-}" ]]; then
  echo "CELESTE_PATH must point to an Everest-enabled Celeste directory" >&2
  exit 2
fi
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
"$repo_root/scripts/build_mod.sh"
"$repo_root/scripts/install_mod.sh"

# Mesa may throttle swaps from an unfocused window even when the game loop is
# active. The bridge renders once per decision, so that would directly cap data
# collection. Users can still override this before launching if desired.
export vblank_mode="${vblank_mode:-0}"

if [[ -x "$CELESTE_PATH/Celeste" ]]; then
  "$CELESTE_PATH/Celeste" &
elif [[ -x "$CELESTE_PATH/Celeste.exe" ]]; then
  "$CELESTE_PATH/Celeste.exe" &
else
  echo "could not find a Celeste executable in $CELESTE_PATH" >&2
  exit 2
fi
celeste_pid=$!

for _ in $(seq 1 120); do
  if ! kill -0 "$celeste_pid" 2>/dev/null; then
    echo "Celeste exited before the bridge became available" >&2
    wait "$celeste_pid"
    exit $?
  fi
  if python3 -c 'import socket; s=socket.socket(); s.settimeout(.1); s.connect(("127.0.0.1",7777)); s.close()' 2>/dev/null; then
    echo "celesteRL bridge is listening on tcp://127.0.0.1:7777"
    wait "$celeste_pid"
    exit $?
  fi
  sleep 0.5
done
echo "timed out waiting for celesteRL bridge" >&2
exit 1
