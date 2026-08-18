#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${CELESTE_PATH:-}" ]]; then
  echo "CELESTE_PATH must point to an Everest-enabled Celeste directory" >&2
  exit 2
fi
for assembly in Celeste.dll MMHOOK_Celeste.dll YamlDotNet.dll FNA.dll; do
  if [[ ! -f "$CELESTE_PATH/$assembly" ]]; then
    echo "missing required game assembly: $CELESTE_PATH/$assembly" >&2
    exit 2
  fi
done
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if command -v dotnet >/dev/null 2>&1; then
  dotnet_bin=$(command -v dotnet)
elif [[ -x "$repo_root/.tools/dotnet/dotnet" ]]; then
  dotnet_bin="$repo_root/.tools/dotnet/dotnet"
else
  echo ".NET SDK 7 is required; run ./scripts/bootstrap_dotnet.sh" >&2
  exit 2
fi
if ! "$dotnet_bin" --list-sdks | awk '{print $1}' | rg -q '^7\.'; then
  echo ".NET SDK 7 is required (installed SDKs: $("$dotnet_bin" --list-sdks | paste -sd ';' -))" >&2
  exit 2
fi

"$dotnet_bin" build "$repo_root/ModCode/RL.csproj" -c Release -p:CELESTEGAMEPATH="$CELESTE_PATH"
