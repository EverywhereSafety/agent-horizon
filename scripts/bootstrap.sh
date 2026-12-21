#!/bin/bash -l
set -euo pipefail
project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
backend=${1:-fsdp}
case "$backend" in
 fsdp) environment="$project_root/.venv" ;;
 megatron) environment="${LONG_HORIZON_MEGATRON_ENV:-$project_root/.venv-megatron}" ;;
 qwen4) environment="$project_root/.venv-qwen4" ;;
 *) echo 'Usage: scripts/bootstrap.sh [fsdp|megatron|qwen4]' >&2; exit 2 ;;
esac
if [[ "$backend" == megatron ]]; then
 # The Megatron wrapper has historically resolved relative overrides from veRL.
 environment=$(python3 - "$project_root" "$environment" <<'PY'
from pathlib import Path
import sys

root, environment = map(Path, sys.argv[1:])
target = (root / "vendor/verl" / environment).resolve()
reserved = {
    (root / name).resolve()
    for name in (".venv", ".venv-qwen4", ".sandbox-env")
}
if target in reserved:
    sys.exit("Megatron requires a separate environment")
print(target)
PY
 )
fi
upstream_commit=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["verl_commit"])' "$project_root/configs/runtime.json")
mkdir -p "$project_root/vendor"
if ! test -d "$project_root/vendor/verl/.git"; then
 git init -q "$project_root/vendor/verl"
 git -C "$project_root/vendor/verl" remote add origin https://github.com/verl-project/verl.git
fi
installed_commit=$(git -C "$project_root/vendor/verl" rev-parse --verify HEAD 2>/dev/null || true)
if [[ -z "$installed_commit" ]]; then
 git -C "$project_root/vendor/verl" fetch --depth 1 origin "$upstream_commit"
 git -C "$project_root/vendor/verl" checkout --detach "$upstream_commit"
elif [[ "$installed_commit" != "$upstream_commit" ]]; then
 echo 'Unexpected upstream revision in vendor/verl. Bootstrap this branch in a fresh checkout.' >&2; exit 1
fi
export UV_CACHE_DIR="${UV_CACHE_DIR:-$project_root/../uv_cache}"
export UV_PROJECT_ENVIRONMENT="$environment"
install_options=()
if [[ "$backend" == fsdp && "${LONG_HORIZON_FSDP_SKIP_TE:-0}" == 1 ]]; then
 install_options+=(--no-install-package transformer-engine)
fi
if [[ "$backend" == qwen4 ]]; then
 uv sync --frozen --project "$project_root/configs/qwen4-runtime" --python 3.12
else
 cd "$project_root/vendor/verl"
 uv sync --frozen --extra vllm --extra "$backend" --python 3.12 \
  ${install_options[@]+"${install_options[@]}"}
fi
cd "$project_root"
uv pip install --python "$environment/bin/python" --no-deps -e .

if [[ "$backend" != megatron ]]; then
 uv venv "$project_root/.sandbox-env" --python "$environment/bin/python" --allow-existing
 uv pip sync --python "$project_root/.sandbox-env/bin/python" "$project_root/requirements/sandbox.txt"
fi
