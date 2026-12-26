#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"
exec "${DASHBOARD_PYTHON:-/usr/bin/python3}" -u "$APP_DIR/orangepi_four_dashboard.py" "$@"
