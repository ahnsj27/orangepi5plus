#!/usr/bin/env bash
# Register the installed three-camera dashboard in the application menu and Desktop.
set -euo pipefail

if [[ ${EUID} -eq 0 ]]; then
    echo '[ERROR] sudo 없이 orangepi 사용자로 실행하세요.' >&2
    exit 1
fi
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -gt 1 ]]; then
    echo "사용법: bash $0 [orangepi_three_camera 설치 폴더]" >&2
    exit 1
fi
if [[ $# -eq 1 ]]; then
    APP_DIR="$1"
elif [[ -f "$SCRIPT_DIR/run_orangepi_three_camera.sh" ]]; then
    APP_DIR="$SCRIPT_DIR"
else
    APP_DIR="$HOME/nfs/orangepi_three_camera"
fi
if [[ ! -d "$APP_DIR" ]]; then
    echo "[ERROR] 설치 폴더가 없습니다: $APP_DIR" >&2
    exit 1
fi
APP_DIR="$(cd -- "$APP_DIR" && pwd)"
RUN_SCRIPT="$APP_DIR/run_orangepi_three_camera.sh"
if [[ ! -f "$RUN_SCRIPT" || ! -f "$APP_DIR/three_camera_dashboard.py" ]]; then
    echo "[ERROR] 통합 실행 파일을 찾을 수 없습니다: $APP_DIR" >&2
    exit 1
fi
for tool in python3 wmctrl xdotool xprop; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo '[ERROR] 필요한 패키지를 먼저 설치하세요:' >&2
        echo 'sudo apt install python3-tk wmctrl xdotool x11-utils' >&2
        exit 1
    fi
done
if ! /usr/bin/python3 -c 'import tkinter' >/dev/null 2>&1; then
    echo '[ERROR] sudo apt install python3-tk 를 실행하세요.' >&2
    exit 1
fi
chmod u+x "$RUN_SCRIPT"

# Python handles Desktop Entry escaping and localized Desktop paths safely.
/usr/bin/python3 - "$APP_DIR" <<'PY'
import os
from pathlib import Path
import shutil
import subprocess
import sys

app = Path(sys.argv[1])
run_script = app / 'run_orangepi_three_camera.sh'

def value(text):
    return str(text).replace('\\', '\\\\').replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')

def exec_arg(text):
    # Exec has its own quoting layer inside the desktop-entry string layer.
    text = str(text).replace('%', '%%')
    for ch in ('\\', '"', '`', '$'):
        text = text.replace(ch, '\\' + ch)
    return value('"' + text + '"')

apps = Path(os.environ.get('XDG_DATA_HOME', str(Path.home() / '.local/share'))) / 'applications'
apps.mkdir(parents=True, exist_ok=True)
entry = apps / 'orangepi-three-camera.desktop'
entry.write_text(
    '[Desktop Entry]\n'
    'Version=1.0\n'
    'Type=Application\n'
    'Name=OrangePi Three Camera\n'
    'Name[ko]=OrangePi 3종 카메라 대시보드\n'
    'Comment=Single UVC + RGB IR + Stereo dashboard\n'
    f'Exec=/bin/bash {exec_arg(run_script)}\n'
    f'Path={value(app)}\n'
    'Icon=camera-video\n'
    'Terminal=false\n'
    'Categories=AudioVideo;Video;\n'
    'StartupNotify=false\n', encoding='utf-8')
entry.chmod(0o755)

# Use xdg-user-dir for English/Korean Desktop folders. Respect a disabled Desktop.
desktop = None
if shutil.which('xdg-user-dir'):
    result = subprocess.run(['xdg-user-dir', 'DESKTOP'], capture_output=True, text=True)
    if result.returncode == 0 and result.stdout.strip():
        candidate = Path(result.stdout.strip())
        if candidate.is_absolute() and candidate != Path.home():
            desktop = candidate
else:
    for name in ('Desktop', '바탕화면'):
        candidate = Path.home() / name
        if candidate.is_dir():
            desktop = candidate
            break
    if desktop is None:
        desktop = Path.home() / 'Desktop'

print(f'앱 메뉴 등록 완료: {entry}')
if desktop is not None:
    desktop.mkdir(parents=True, exist_ok=True)
    shortcut = desktop / entry.name
    shutil.copy2(entry, shortcut)
    shortcut.chmod(0o755)
    if shutil.which('gio'):
        subprocess.run(['gio', 'set', str(shortcut), 'metadata::trusted', 'true'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f'바탕화면 등록 완료: {shortcut}')
else:
    print('바탕화면 폴더가 비활성화되어 앱 메뉴에만 등록했습니다.')
if shutil.which('update-desktop-database'):
    subprocess.run(['update-desktop-database', str(apps)],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print('OrangePi Three Camera 아이콘으로 실행하세요.')
print('실행 허용 확인이 표시되면 우클릭 → 실행 허용(Allow Launching)을 선택하세요.')
PY
