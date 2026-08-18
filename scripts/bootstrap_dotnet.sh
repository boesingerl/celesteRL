#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
install_dir="$repo_root/.tools/dotnet"
if [[ -x "$install_dir/dotnet" ]] && "$install_dir/dotnet" --list-sdks | awk '{print $1}' | rg -q '^7\.'; then
  echo ".NET 7 SDK already installed in $install_dir"
  exit 0
fi
installer_dir=$(mktemp -d)
cleanup() { rm -rf -- "$installer_dir"; }
trap cleanup EXIT
curl --fail --location --silent --show-error \
  https://dot.net/v1/dotnet-install.sh -o "$installer_dir/dotnet-install.sh"
bash "$installer_dir/dotnet-install.sh" --version 7.0.410 --install-dir "$install_dir"
"$install_dir/dotnet" --info
