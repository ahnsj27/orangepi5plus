#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${ORANGEPI_DASH_LIB:?}:${ORANGEPI_ORIGINAL_DIR:?}${PYTHONPATH:+:${PYTHONPATH}}"
APP_DIR="${ORANGEPI_ORIGINAL_DIR:?Original application directory is required}"
cd "$APP_DIR"
mkdir -p "$APP_DIR/log"
if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
    echo 'GUI 표시 환경이 없습니다. 보드 데스크톱에서 실행하거나 SSH X11 forwarding을 사용하세요.' >&2
    exit 1
fi
exec python3 "${ORANGEPI_DASH_APP:?}" "$@"
