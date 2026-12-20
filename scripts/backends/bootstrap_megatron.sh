#!/bin/bash -l
set -euo pipefail
project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
exec bash "$project_root/scripts/bootstrap.sh" megatron
