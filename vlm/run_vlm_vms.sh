#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RKLLM_LIB_DIR="/home/orangepi/nfs/rkllm/rknn-llm/rkllm-runtime/Linux/librkllm_api/aarch64"
export LD_LIBRARY_PATH="${RKLLM_LIB_DIR}:/usr/local/lib:${LD_LIBRARY_PATH:-}"

PORT="${PORT:-8080}"
exec python3 "${BASE_DIR}/opi5_vlm_vms.py" --port "${PORT}" "$@"
