#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${CELESTE_PATH:-}" ]]; then
  echo "CELESTE_PATH must point to an Everest-enabled Celeste directory" >&2
  exit 2
fi
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
target="$CELESTE_PATH/Mods/celesteRL"
mkdir -p "$CELESTE_PATH/Mods"
if [[ -e "$target" && ! -L "$target" ]]; then
  echo "$target already exists and is not a symlink; refusing to replace it" >&2
  exit 2
fi
ln -sfn "$repo_root" "$target"
echo "installed unpacked mod at $target"
