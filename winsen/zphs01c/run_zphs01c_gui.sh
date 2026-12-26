#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
APP="$APP_DIR/zphs01c_reader.py"

if [[ ! -f "$APP" ]]; then
    printf 'ZPHS01C Python file not found: %s\n' "$APP" >&2
    exit 1
fi

cd -- "$APP_DIR"
exec python3 "$APP" --gui --port "${ZPHS01C_PORT:-/dev/ttyACM1}" "$@"
