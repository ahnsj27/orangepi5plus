#!/usr/bin/env bash
set -e

APP_NAME="SenseVoice RKNN WAV STT GUI"
APP_ID="sensevoice-rknn-wav-gui"
APP_DIR="$HOME/SenseVoiceSmall-RKNN2"
APP_SCRIPT="$APP_DIR/stt_wav_rknn_gui_v0_5_3.py"
RUN_SCRIPT="$APP_DIR/run_sensevoice_gui.sh"

DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
if [ -z "$DESKTOP_DIR" ] || [ ! -d "$DESKTOP_DIR" ]; then
    DESKTOP_DIR="$HOME/Desktop"
fi

LOCAL_APP_DIR="$HOME/.local/share/applications"
DESKTOP_FILE="$DESKTOP_DIR/${APP_ID}.desktop"
LOCAL_DESKTOP_FILE="$LOCAL_APP_DIR/${APP_ID}.desktop"

echo "[INFO] APP_DIR=$APP_DIR"
echo "[INFO] APP_SCRIPT=$APP_SCRIPT"
echo "[INFO] DESKTOP_DIR=$DESKTOP_DIR"

if [ ! -d "$APP_DIR" ]; then
    echo "[ERROR] App directory not found: $APP_DIR"
    exit 1
fi

if [ ! -f "$APP_SCRIPT" ]; then
    echo "[ERROR] GUI script not found: $APP_SCRIPT"
    echo "        Expected: stt_wav_rknn_gui_v0_5_3.py"
    exit 1
fi

mkdir -p "$DESKTOP_DIR"
mkdir -p "$LOCAL_APP_DIR"

chmod +x "$APP_SCRIPT"

cat > "$RUN_SCRIPT" <<EOF
#!/usr/bin/env bash
cd "$APP_DIR"

# Prefer ES8388 PulseAudio sink for OrangePi 5 Plus speaker/headset output.
if command -v pactl >/dev/null 2>&1; then
    pactl set-default-sink alsa_output.platform-es8388-sound.stereo-fallback >/dev/null 2>&1 || true
fi

exec python3 "$APP_SCRIPT"
EOF

chmod +x "$RUN_SCRIPT"

cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Version=1.0
Name=$APP_NAME
Comment=SenseVoice RKNN WAV STT GUI for OrangePi 5 Plus
Exec=$RUN_SCRIPT
Path=$APP_DIR
Terminal=false
StartupNotify=true
Categories=AudioVideo;Audio;Utility;
Icon=audio-input-microphone
EOF

chmod +x "$DESKTOP_FILE"

cp "$DESKTOP_FILE" "$LOCAL_DESKTOP_FILE"
chmod +x "$LOCAL_DESKTOP_FILE"

# Mark launcher as trusted on GNOME/Nautilus based desktops when supported.
if command -v gio >/dev/null 2>&1; then
    gio set "$DESKTOP_FILE" metadata::trusted true >/dev/null 2>&1 || true
fi

# Refresh desktop application database if available.
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$LOCAL_APP_DIR" >/dev/null 2>&1 || true
fi

echo ""
echo "[OK] Launcher installed."
echo "[OK] Desktop launcher: $DESKTOP_FILE"
echo "[OK] Application menu launcher: $LOCAL_DESKTOP_FILE"
echo ""
echo "If the desktop asks, right-click the launcher and choose:"
echo "  Allow Launching"
echo ""
echo "Run manually:"
echo "  $RUN_SCRIPT"
