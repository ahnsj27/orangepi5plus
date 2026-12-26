#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
RUNNER="$APP_DIR/run_zphs01c_gui.sh"
APP="$APP_DIR/zphs01c_reader.py"

for file in "$RUNNER" "$APP"; do
    if [[ ! -f "$file" ]]; then
        printf 'Required file not found: %s\n' "$file" >&2
        exit 1
    fi
done

if [[ -n "${XDG_DESKTOP_DIR:-}" ]]; then
    DESKTOP_DIR="$XDG_DESKTOP_DIR"
elif command -v xdg-user-dir >/dev/null 2>&1; then
    DESKTOP_DIR="$(xdg-user-dir DESKTOP)"
else
    DESKTOP_DIR="$HOME/Desktop"
fi
[[ -n "$DESKTOP_DIR" ]] || DESKTOP_DIR="$HOME/Desktop"
mkdir -p -- "$DESKTOP_DIR"
chmod +x -- "$RUNNER"

LAUNCHER="$DESKTOP_DIR/ZPHS01C Sensor.desktop"
cat > "$LAUNCHER" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=ZPHS01C Sensor
Name[ko]=ZPHS01C 공기질 센서
Comment=Show live ZPHS01C measurements and status explanations
Comment[ko]=ZPHS01C 센서 측정값과 상태 설명 표시
Exec=$RUNNER
Path=$APP_DIR
Icon=utilities-system-monitor
Terminal=false
StartupNotify=true
Categories=Utility;Science;
EOF

chmod +x -- "$LAUNCHER"
if command -v gio >/dev/null 2>&1; then
    gio set "$LAUNCHER" metadata::trusted true >/dev/null 2>&1 || true
fi
printf 'Installed desktop launcher: %s\n' "$LAUNCHER"
