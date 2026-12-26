#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$APP_DIR" == *$'\n'* ]]; then
    echo '설치 경로에 줄바꿈이 있으면 안 됩니다.' >&2
    exit 1
fi
chmod +x "$APP_DIR/run_three_sensor_monitor.sh"
DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
if [[ -z "$DESKTOP_DIR" || "$DESKTOP_DIR" == "$HOME" ]]; then
    DESKTOP_DIR="$HOME/Desktop"
fi
mkdir -p "$DESKTOP_DIR" "$HOME/.local/share/applications"
python3 - "$APP_DIR" "$DESKTOP_DIR" "$HOME/.local/share/applications" <<'PY'
from pathlib import Path
import sys
app, desktop, menu = map(Path, sys.argv[1:])
def escape_exec(value):
    return value.replace('\\', '\\\\').replace('"', '\\"').replace('`', '\\`').replace('$', '\\$').replace('%', '%%')
content = '[Desktop Entry]\nType=Application\nName=3종 센서 모니터\nComment=ZEH100 / ZPHS01C / ZCE04B\nExec="' + escape_exec(str(app / 'run_three_sensor_monitor.sh')) + '"\nIcon=utilities-system-monitor\nTerminal=false\nCategories=Utility;\nStartupNotify=true\n'
for folder in (desktop, menu):
    target = folder / 'three-sensor-monitor.desktop'
    target.write_text(content, encoding='utf-8')
    target.chmod(0o755)
PY
if command -v gio >/dev/null 2>&1; then
    gio set "$DESKTOP_DIR/three-sensor-monitor.desktop" metadata::trusted true 2>/dev/null || true
fi
printf 'Launcher 생성 완료: %s/three-sensor-monitor.desktop\n' "$DESKTOP_DIR"
printf '데스크톱에서 실행 허용을 요구하면 허용하세요.\n'
