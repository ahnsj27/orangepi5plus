#!/bin/bash
set -e

APP_NAME="XVF3800 ASR"
APP_DIR="$HOME/xvf3800"
MODEL_DIR="$HOME/SenseVoiceSmall-RKNN2"

# Desktop 경로 확인
if command -v xdg-user-dir >/dev/null 2>&1; then
    DESKTOP_DIR="$(xdg-user-dir DESKTOP)"
else
    DESKTOP_DIR="$HOME/Desktop"
fi

LAUNCH_SCRIPT="$APP_DIR/run_asr_window.sh"
DESKTOP_FILE="$DESKTOP_DIR/xvf3800-asr.desktop"
LOG_DIR="$APP_DIR/logs"

echo "[INFO] APP_DIR     = $APP_DIR"
echo "[INFO] MODEL_DIR   = $MODEL_DIR"
echo "[INFO] DESKTOP_DIR = $DESKTOP_DIR"

mkdir -p "$APP_DIR" "$LOG_DIR" "$DESKTOP_DIR"

if [ ! -f "$APP_DIR/xvf3800_asr_window.py" ]; then
    echo "[ERROR] Missing: $APP_DIR/xvf3800_asr_window.py"
    echo "        먼저 xvf3800_asr_window.py 파일을 생성하세요."
    exit 1
fi

if [ ! -f "$APP_DIR/xvf3800_asr.py" ]; then
    echo "[ERROR] Missing: $APP_DIR/xvf3800_asr.py"
    echo "        먼저 xvf3800_asr.py 파일을 생성하세요."
    exit 1
fi

# GUI 실행 스크립트 생성
cat > "$LAUNCH_SCRIPT" <<EOF
#!/bin/bash

APP_DIR="\$HOME/xvf3800"
MODEL_DIR="\$HOME/SenseVoiceSmall-RKNN2"
LOG_DIR="\$APP_DIR/logs"

mkdir -p "\$LOG_DIR" "\$APP_DIR/recordings"

cd "\$APP_DIR" || exit 1

# PulseAudio가 XVF3800 장치를 잡고 있으면 필요 시 아래 주석 해제
# pulseaudio -k 2>/dev/null || true

if [ -f "\$MODEL_DIR/.venv/bin/activate" ]; then
    source "\$MODEL_DIR/.venv/bin/activate"
fi

exec python3 "\$APP_DIR/xvf3800_asr_window.py" >> "\$LOG_DIR/asr_window.log" 2>&1
EOF

chmod +x "$LAUNCH_SCRIPT"

# Desktop Launcher 생성
cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=XVF3800 ASR
Comment=XVF3800 SenseVoice RKNN Korean/English ASR
Exec=$LAUNCH_SCRIPT
Icon=audio-input-microphone
Terminal=false
StartupNotify=true
Categories=AudioVideo;Audio;Utility;
Path=$APP_DIR
EOF

chmod +x "$DESKTOP_FILE"

# GNOME/Nautilus 계열에서 신뢰된 런처로 표시
if command -v gio >/dev/null 2>&1; then
    gio set "$DESKTOP_FILE" metadata::trusted true 2>/dev/null || true
fi

echo ""
echo "[OK] Desktop launcher created:"
echo "     $DESKTOP_FILE"
echo ""
echo "[INFO] 실행 로그:"
echo "     $LOG_DIR/asr_window.log"
echo ""
echo "[INFO] 바탕화면에서 'XVF3800 ASR' 아이콘을 더블클릭하세요."
echo "       만약 실행 허용 메시지가 나오면 'Trust and Launch' 또는 '실행 허용'을 선택하세요."
