#!/usr/bin/env bash
set -euo pipefail

if ! command -v hyprctl >/dev/null 2>&1; then
  echo "hyprctl is required to install the Celeste window rules" >&2
  exit 2
fi
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
hypr_dir="${XDG_CONFIG_HOME:-$HOME/.config}/hypr"
userprefs="$hypr_dir/userprefs.conf"
installed="$hypr_dir/celesteRL.conf"
source_line='source = ~/.config/hypr/celesteRL.conf'
mkdir -p "$hypr_dir"
if hyprctl systeminfo | rg -q '^configProvider: lua$'; then
  changed=0
  lua_config="$hypr_dir/hyprland.lua"
  installed="$hypr_dir/celesteRL.lua"
  source_line='dofile(os.getenv("HOME") .. "/.config/hypr/celesteRL.lua")'
  if [[ ! -f "$lua_config" ]]; then
    echo "Hyprland reports the Lua provider but $lua_config does not exist" >&2
    exit 2
  fi
  if [[ ! -f "$lua_config.celesteRL-backup" ]]; then
    cp -- "$lua_config" "$lua_config.celesteRL-backup"
  fi
  if [[ ! -f "$installed" ]] || ! cmp -s "$repo_root/config/hyprland-celesteRL.lua" "$installed"; then
    cp -- "$repo_root/config/hyprland-celesteRL.lua" "$installed"
    changed=1
  fi
  if ! rg -F -x "$source_line" "$lua_config" >/dev/null 2>&1; then
    printf '\n-- celesteRL managed window rules\n%s\n' "$source_line" >> "$lua_config"
    changed=1
  fi
  if (( changed == 1 )); then
    hyprctl reload config-only >/dev/null
  fi
  errors=$(hyprctl configerrors)
  if [[ -n "$errors" ]]; then
    echo "$errors" >&2
    exit 1
  fi
  echo "installed Celeste Lua window rules in $installed"
  exit 0
fi
changed=0
if [[ -f "$userprefs" ]] && [[ ! -f "$userprefs.celesteRL-backup" ]]; then
  cp -- "$userprefs" "$userprefs.celesteRL-backup"
fi
if [[ ! -f "$installed" ]] || ! cmp -s "$repo_root/config/hyprland-celesteRL.conf" "$installed"; then
  cp -- "$repo_root/config/hyprland-celesteRL.conf" "$installed"
  changed=1
fi
touch "$userprefs"
if ! rg -F -x "$source_line" "$userprefs" >/dev/null 2>&1; then
  printf '\n# celesteRL managed window rules\n%s\n' "$source_line" >> "$userprefs"
  changed=1
fi
if (( changed == 1 )); then
  hyprctl reload config-only >/dev/null
fi
errors=$(hyprctl configerrors)
if [[ -n "$errors" ]]; then
  echo "$errors" >&2
  exit 1
fi
echo "installed Celeste window rules in $installed"
