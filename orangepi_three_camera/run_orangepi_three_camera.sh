#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
mkdir -p "$SCRIPT_DIR/log"
LOG_FILE="$SCRIPT_DIR/log/dashboard_$(date +%Y%m%d_%H%M%S)_$$.log"
echo "Dashboard log: $LOG_FILE"
exec > >(tee -a "$LOG_FILE") 2>&1
exec /usr/bin/python3 "$SCRIPT_DIR/three_camera_dashboard.py" "$@"
