#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"
mkdir -p "$APP_DIR/log"
if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
    echo 'GUI 표시 환경이 없습니다. 보드 데스크톱에서 실행하거나 SSH X11 forwarding을 사용하세요.' >&2
    exit 1
fi
exec python3 "$APP_DIR/three_sensor_monitor.py" "$@" >>"$APP_DIR/log/gui_error.log" 2>&1
