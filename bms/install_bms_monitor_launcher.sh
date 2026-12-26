#!/usr/bin/env bash
# run_bms_monitor.sh, bms_monitor.py와 같은 폴더에서 sudo 없이 실행하세요.
set -euo pipefail

if [[ $EUID -eq 0 ]]; then
    printf 'sudo 없이 일반 사용자로 실행하세요:\n  bash install_bms_monitor_launcher.sh\n' >&2
    exit 1
fi

BMS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BMS_RUN="$BMS_DIR/run_bms_monitor.sh"
BMS_APP="$BMS_DIR/bms_monitor.py"

for bms_file in "$BMS_RUN" "$BMS_APP"; do
    if [[ ! -f "$bms_file" ]]; then
        printf '필수 파일이 없습니다: %s\n세 파일을 같은 폴더에 저장하세요.\n' "$bms_file" >&2
        exit 1
    fi
done

if [[ ! -x /usr/bin/python3 ]]; then
    printf '/usr/bin/python3를 찾을 수 없습니다.\n' >&2
    exit 1
fi

BMS_DESKTOP_DIR=""
if command -v xdg-user-dir >/dev/null 2>&1; then
    BMS_DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
fi
if [[ -z "$BMS_DESKTOP_DIR" || "$BMS_DESKTOP_DIR" == "$HOME" ]]; then
    if [[ -d "$HOME/바탕화면" ]]; then
        BMS_DESKTOP_DIR="$HOME/바탕화면"
    else
        BMS_DESKTOP_DIR="$HOME/Desktop"
    fi
fi
BMS_MENU_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p -- "$BMS_DESKTOP_DIR" "$BMS_MENU_DIR"
chmod +x -- "$BMS_RUN"

/usr/bin/python3 - "$BMS_DIR" "$BMS_DESKTOP_DIR" "$BMS_MENU_DIR" <<'PY'
from pathlib import Path
import sys

base, desktop, menu = map(Path, sys.argv[1:])
run = base / 'run_bms_monitor.sh'

def desktop_value(value):
    return str(value).replace('\\', '\\\\').replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')

def exec_argument(value):
    # Apply Exec quoting first, then general desktop-entry string escaping.
    value = str(value).replace('%', '%%')
    for char in ('\\', '"', '`', '$'):
        value = value.replace(char, '\\' + char)
    return desktop_value('"' + value + '"')

content = '\n'.join([
    '[Desktop Entry]',
    'Version=1.0',
    'Type=Application',
    'Name=BMS Monitor',
    'Name[ko]=BMS 모니터',
    'Comment=JBD BMS voltage, current, SOC and cell monitor',
    'Comment[ko]=BMS 전압·전류·잔량·셀 정보 모니터',
    'Exec=/bin/bash ' + exec_argument(run),
    'Path=' + desktop_value(base),
    'Icon=battery',
    'Terminal=false',
    'StartupNotify=false',
    'Categories=Utility;',
    '',
])
for directory in (desktop, menu):
    target = directory / 'bms-monitor.desktop'
    target.write_text(content, encoding='utf-8')
    target.chmod(0o755)
    print('Launcher 생성: ' + str(target))
PY

if command -v gio >/dev/null 2>&1; then
    gio set "$BMS_DESKTOP_DIR/bms-monitor.desktop" metadata::trusted true 2>/dev/null || true
fi
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$BMS_MENU_DIR" >/dev/null 2>&1 || true
fi

printf '\n설치 완료. 바탕화면 또는 앱 메뉴에서 BMS Monitor를 실행하세요.\n'
printf '바탕화면에서 실행이 차단되면 아이콘을 우클릭한 뒤 “실행 허용”을 선택하세요.\n'
