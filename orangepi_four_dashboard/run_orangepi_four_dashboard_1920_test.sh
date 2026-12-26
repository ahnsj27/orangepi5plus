#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export STEREO_CAPTURE_WIDTH=1920
export STEREO_CAPTURE_HEIGHT=1080
printf '[TEST] Stereo MJPG 1920x1080@30; processing 640x360 per eye\n'
exec /bin/bash "$APP_DIR/run_orangepi_four_dashboard.sh" "$@"
