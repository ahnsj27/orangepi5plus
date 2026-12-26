#!/bin/bash
set -e

APP_NAME="RK3588 Face Recognition"
APP_DIR="$HOME/face_recognition"
VENV_DIR="$HOME/venv-rknn-gui"
RUN_SCRIPT="$APP_DIR/run_gui.sh"

# Desktop 경로 자동 감지
if command -v xdg-user-dir >/dev/null 2>&1; then
    DESKTOP_DIR="$(xdg-user-dir DESKTOP)"
else
    DESKTOP_DIR="$HOME/Desktop"
fi

# xdg-user-dir 결과가 비어 있거나 존재하지 않으면 fallback
if [ -z "$DESKTOP_DIR" ] || [ ! -d "$DESKTOP_DIR" ]; then
    DESKTOP_DIR="$HOME/Desktop"
    mkdir -p "$DESKTOP_DIR"
fi

DESKTOP_FILE="$DESKTOP_DIR/RK3588-Face-Recognition.desktop"

echo "=========================================="
echo "Installing launcher for $APP_NAME"
echo "APP_DIR      = $APP_DIR"
echo "VENV_DIR     = $VENV_DIR"
echo "DESKTOP_DIR  = $DESKTOP_DIR"
echo "=========================================="

if [ "$(id -u)" -eq 0 ]; then
    echo "[ERROR] sudo로 실행하지 마세요."
    echo "예: ./install_launcher.sh"
    exit 1
fi

if [ ! -d "$APP_DIR" ]; then
    echo "[ERROR] App directory not found: $APP_DIR"
    exit 1
fi

if [ ! -d "$VENV_DIR" ]; then
    echo "[ERROR] Python venv not found: $VENV_DIR"
    exit 1
fi

if [ ! -f "$APP_DIR/face_gui_rknn_demo.py" ]; then
    echo "[ERROR] Python app not found: $APP_DIR/face_gui_rknn_demo.py"
    exit 1
fi

if [ ! -f "$APP_DIR/models/retinaface_mobilenet0.25_480x640.rknn" ]; then
    echo "[ERROR] Detector model not found:"
    echo "        $APP_DIR/models/retinaface_mobilenet0.25_480x640.rknn"
    exit 1
fi

if [ ! -f "$APP_DIR/models/auraface.rknn" ]; then
    echo "[ERROR] Recognizer model not found:"
    echo "        $APP_DIR/models/auraface.rknn"
    exit 1
fi

# 실행 스크립트 생성
cat > "$RUN_SCRIPT" <<EOF
#!/bin/bash
set -e

cd "$APP_DIR"
source "$VENV_DIR/bin/activate"

export PYTHONNOUSERSITE=1
export LIBGL_ALWAYS_SOFTWARE=1
export QT_XCB_GL_INTEGRATION=none

python3 "$APP_DIR/face_gui_rknn_demo.py" \\
  --camera 0 \\
  --det-model "$APP_DIR/models/retinaface_mobilenet0.25_480x640.rknn" \\
  --rec-model "$APP_DIR/models/auraface.rknn" \\
  --rec-data-format nchw \\
  --rec-color bgr \\
  --rec-preprocess none \\
  --threshold 0.45
EOF

chmod +x "$RUN_SCRIPT"

# Desktop launcher 생성
cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=RK3588 Face Recognition
Comment=RK3588 NPU Face Recognition GUI Demo
Exec=$RUN_SCRIPT
Path=$APP_DIR
Icon=camera-photo
Terminal=true
Categories=Development;Utility;
StartupNotify=true
EOF

chmod +x "$DESKTOP_FILE"

# GNOME/Ubuntu 계열에서 "신뢰된 launcher" 처리 시도
if command -v gio >/dev/null 2>&1; then
    gio set "$DESKTOP_FILE" metadata::trusted true 2>/dev/null || true
fi

echo ""
echo "[OK] Launcher installed:"
echo "     $DESKTOP_FILE"
echo ""
echo "바탕화면에서 'RK3588 Face Recognition' 아이콘을 더블클릭해서 실행하세요."
echo "만약 실행 차단 메시지가 나오면 아이콘 우클릭 후 'Allow Launching' 또는 '실행 허용'을 선택하세요."
