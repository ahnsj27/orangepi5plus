#!/bin/bash
set -e

if [ "$(id -u)" -eq 0 ]; then
    echo "[ERROR] sudo로 실행하지 마세요."
    echo "        ./install_face_recognition_launcher.sh"
    exit 1
fi

APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN_SCRIPT="$APP_DIR/run_gui_face_recognition.sh"

if command -v xdg-user-dir >/dev/null 2>&1; then
    DESKTOP_DIR="$(xdg-user-dir DESKTOP)"
else
    DESKTOP_DIR="$HOME/Desktop"
fi

if [ -z "$DESKTOP_DIR" ]; then
    DESKTOP_DIR="$HOME/Desktop"
fi
mkdir -p "$DESKTOP_DIR"

DESKTOP_FILE="$DESKTOP_DIR/Face-Recognition-RGB-IR.desktop"

for required_file in \
    "$RUN_SCRIPT" \
    "$APP_DIR/face_gui_rknn_demo.py" \
    "$APP_DIR/xcg1200_camera.py" \
    "$APP_DIR/models/retinaface_mobilenet0.25_480x640.rknn" \
    "$APP_DIR/models/auraface.rknn"
do
    if [ ! -f "$required_file" ]; then
        echo "[ERROR] 필요한 파일을 찾을 수 없습니다:"
        echo "        $required_file"
        exit 1
    fi
done

VENV_DIR="${XCG1200_VENV:-$HOME/venv-rknn-gui}"
if [ ! -x "$VENV_DIR/bin/python3" ]; then
    echo "[ERROR] Python 가상환경을 찾을 수 없습니다:"
    echo "        $VENV_DIR"
    exit 1
fi

if [[ "$APP_DIR" == *'"'* || "$APP_DIR" == *'`'* || "$APP_DIR" == *'$'* || "$APP_DIR" == *'\'* || "$APP_DIR" == *'%'* || "$APP_DIR" == *$'\n'* ]]; then
    echo "[ERROR] 설치 경로에서 특수문자를 제거해주세요: $APP_DIR"
    exit 1
fi
chmod +x "$RUN_SCRIPT"

cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=RGB IR Face Recognition
Comment=Orange Pi 5 Plus RGB/IR Face Recognition with RKNN
Exec="$RUN_SCRIPT"
Path=$APP_DIR
Icon=camera-photo
Terminal=true
Categories=Utility;Development;
StartupNotify=true
EOF

chmod +x "$DESKTOP_FILE"

if command -v gio >/dev/null 2>&1; then
    gio set "$DESKTOP_FILE" metadata::trusted true 2>/dev/null || true
fi

echo "=============================================="
echo "[OK] Face Recognition Launcher 설치 완료"
echo "App      : $APP_DIR"
echo "Launcher : $DESKTOP_FILE"
echo "=============================================="
echo "아이콘 실행이 차단되면 우클릭 후 'Allow Launching'을 선택하세요."
