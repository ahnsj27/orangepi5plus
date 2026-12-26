#!/usr/bin/env bash
# OrangePi 5 Plus: install the four-program dashboard launcher.
# Place this installer beside the run script, or pass the application directory.
set -euo pipefail

fail() { printf '[ERROR] %s\n' "$*" >&2; exit 1; }
INSTALLER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
[[ $# -le 1 ]] || fail "Usage: $0 [application-directory]"
if [[ $# -eq 1 ]]; then
    TARGET_DIR="$1"
elif [[ -f "$INSTALLER_DIR/run_orangepi_four_dashboard.sh" ]]; then
    TARGET_DIR="$INSTALLER_DIR"
else
    TARGET_DIR="$HOME/nfs/orangepi_four_dashboard"
fi
APP_DIR="$(cd -- "$TARGET_DIR" && pwd)" || fail 'Application directory not found.' 
RUN_SCRIPT="$APP_DIR/run_orangepi_four_dashboard.sh"
PYTHON_APP="$APP_DIR/orangepi_four_dashboard.py"
[[ -f "$RUN_SCRIPT" ]] || fail "Run script not found: $RUN_SCRIPT"
[[ -f "$PYTHON_APP" ]] || fail "Python application not found: $PYTHON_APP"
command -v python3 >/dev/null 2>&1 || fail 'python3 is required.'
bash -n "$RUN_SCRIPT" || fail 'The run script has a shell syntax error.'
chmod u+x "$RUN_SCRIPT"

APPLICATIONS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
DESKTOP_DIR=''
if command -v xdg-user-dir >/dev/null 2>&1; then
    DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
fi
if [[ -z "$DESKTOP_DIR" ]]; then
    if [[ -d "$HOME/바탕화면" ]]; then
        DESKTOP_DIR="$HOME/바탕화면"
    else
        DESKTOP_DIR="$HOME/Desktop"
    fi
fi

LAUNCHER_NAME='orangepi-four-dashboard.desktop'
mkdir -p -- "$APPLICATIONS_DIR"
# XDG may return HOME when the desktop directory is disabled.
if [[ "$DESKTOP_DIR" != "$HOME" ]]; then
    mkdir -p -- "$DESKTOP_DIR"
else
    DESKTOP_DIR=''
fi

python3 - "$RUN_SCRIPT" "$APP_DIR" "$APPLICATIONS_DIR/$LAUNCHER_NAME" "${DESKTOP_DIR:+$DESKTOP_DIR/$LAUNCHER_NAME}" <<'PY'
import os
import sys
from pathlib import Path

run_script, app_dir, menu_path, desktop_path = sys.argv[1:]

def value(text):
    return (text.replace('\\', '\\\\').replace('\n', '\\n')
            .replace('\r', '\\r').replace('\t', '\\t').replace(' ', '\\s'))

def exec_argument(text):
    # Exec has its own quoting rules, followed by Desktop Entry escaping.
    text = text.replace('%', '%%')
    for char in ('\\', '"', '`', '$'):
        text = text.replace(char, '\\' + char)
    return value('"' + text + '"')

entry = '\n'.join([
    '[Desktop Entry]',
    'Version=1.0',
    'Type=Application',
    'Name=OrangePi 5 Plus Four Dashboard',
    'Name[ko]=OrangePi 5 Plus 통합 대시보드',
    'Comment=Stereo, RGB-IR face recognition, BMS and sensors',
    'Exec=/bin/bash ' + exec_argument(run_script),
    'Path=' + value(app_dir),
    'Icon=video-display',
    'Terminal=false',
    'Categories=AudioVideo;Video;',
    'StartupNotify=false',
    '',
])
for target in (menu_path, desktop_path):
    if target:
        Path(target).write_text(entry, encoding='utf-8')
        os.chmod(target, 0o755)
        print('[OK] Launcher: ' + target)
PY

if [[ -n "$DESKTOP_DIR" ]] && command -v gio >/dev/null 2>&1; then
    gio set "$DESKTOP_DIR/$LAUNCHER_NAME" metadata::trusted true 2>/dev/null || true
fi
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$APPLICATIONS_DIR" >/dev/null 2>&1 || true
fi
printf '[OK] Installation complete. Start "OrangePi 5 Plus Four Dashboard".\n'
printf '[INFO] If the desktop asks, select "Allow Launching" / "실행 허용".\n'
