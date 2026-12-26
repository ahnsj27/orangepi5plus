#!/bin/bash

APP_DIR="$HOME/xvf3800"
MODEL_DIR="$HOME/SenseVoiceSmall-RKNN2"
LOG_DIR="$APP_DIR/logs"

mkdir -p "$LOG_DIR"

cd "$APP_DIR" || exit 1

if [ -f "$MODEL_DIR/.venv/bin/activate" ]; then
    source "$MODEL_DIR/.venv/bin/activate"
fi

exec python3 "$APP_DIR/xvf3800_asr_window_doa_file_rec.py" >> "$LOG_DIR/asr_window_doa_file_rec.log" 2>&1
