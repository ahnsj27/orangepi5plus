#!/bin/bash

APP_DIR="$HOME/xvf3800"
MODEL_DIR="$HOME/SenseVoiceSmall-RKNN2"
LOG_DIR="$APP_DIR/logs"

mkdir -p "$LOG_DIR" "$APP_DIR/recordings"

cd "$APP_DIR" || exit 1

# PulseAudio가 XVF3800 장치를 잡고 있으면 필요 시 아래 주석 해제
# pulseaudio -k 2>/dev/null || true

if [ -f "$MODEL_DIR/.venv/bin/activate" ]; then
    source "$MODEL_DIR/.venv/bin/activate"
fi

exec python3 "$APP_DIR/xvf3800_asr_window.py" >> "$LOG_DIR/asr_window.log" 2>&1
