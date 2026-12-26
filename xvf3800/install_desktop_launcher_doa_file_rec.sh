#!/bin/bash
set -e

APP_DIR="$HOME/xvf3800"

if command -v xdg-user-dir >/dev/null 2>&1; then
    DESKTOP_DIR="$(xdg-user-dir DESKTOP)"
else
    DESKTOP_DIR="$HOME/Desktop"
fi

DESKTOP_FILE="$DESKTOP_DIR/xvf3800-asr-doa-file-rec.desktop"
LAUNCH_SCRIPT="$APP_DIR/run_asr_window_doa_file_rec.sh"

mkdir -p "$DESKTOP_DIR" "$APP_DIR/logs"

if [ ! -x "$LAUNCH_SCRIPT" ]; then
    echo "[ERROR] Missing or not executable: $LAUNCH_SCRIPT"
    exit 1
fi

cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=XVF3800 ASR DOA WAV REC
Comment=XVF3800 SenseVoice RKNN ASR with DOA, WAV Playback, File STT and Recording
Exec=$LAUNCH_SCRIPT
Icon=audio-input-microphone
Terminal=false
StartupNotify=true
Categories=AudioVideo;Audio;Utility;
Path=$APP_DIR
EOF

chmod +x "$DESKTOP_FILE"

if command -v gio >/dev/null 2>&1; then
    gio set "$DESKTOP_FILE" metadata::trusted true 2>/dev/null || true
fi

echo "[OK] Created desktop launcher:"
echo "     $DESKTOP_FILE"
