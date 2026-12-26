#!/usr/bin/env bash
set -euo pipefail

DEMO_DIR="$HOME/realsense_demo"
DEMO_PY="$DEMO_DIR/dx_m1_realsense_person_distance_depth_axis_button.py"
LOG_FILE="$DEMO_DIR/person_distance_demo.log"

DXAPP_PYTHONPATH="${DXAPP_PYTHONPATH:-$HOME/nfs/deepx/dx-all-suite/dx-runtime/dx_app/src/python_example}"
MODEL_DIR="${MODEL_DIR:-$HOME/nfs/deepx/dx-all-suite/workspace/res/models/models-2_3_0}"

cd "$DEMO_DIR"

{
    echo "============================================================"
    echo "[START] $(date)"
    echo "[INFO] USER=$USER"
    echo "[INFO] DISPLAY=${DISPLAY:-}"
    echo "[INFO] WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-}"
    echo "[INFO] DXAPP_PYTHONPATH=$DXAPP_PYTHONPATH"
    echo "[INFO] MODEL_DIR=$MODEL_DIR"
} >> "$LOG_FILE" 2>&1

if [ ! -f "$DEMO_PY" ]; then
    echo "[ERROR] Demo python file not found: $DEMO_PY" >> "$LOG_FILE" 2>&1
    exit 1
fi

if [ ! -d "$DXAPP_PYTHONPATH" ]; then
    echo "[ERROR] DXAPP_PYTHONPATH not found: $DXAPP_PYTHONPATH" >> "$LOG_FILE" 2>&1
    exit 1
fi

export DXAPP_PYTHONPATH

if [ -n "${DEMO_MODEL:-}" ]; then
    MODEL="$DEMO_MODEL"
else
    MODEL="$(find "$MODEL_DIR" -type f -iname '*yolo*.dxnn' 2>/dev/null | sort | head -n 1 || true)"
fi

if [ -z "${MODEL:-}" ] || [ ! -f "$MODEL" ]; then
    echo "[ERROR] DXNN model not found." >> "$LOG_FILE" 2>&1
    echo "[ERROR] Set DEMO_MODEL or check MODEL_DIR." >> "$LOG_FILE" 2>&1
    echo "[ERROR] MODEL_DIR=$MODEL_DIR" >> "$LOG_FILE" 2>&1
    exit 1
fi

echo "[INFO] MODEL=$MODEL" >> "$LOG_FILE" 2>&1

python3 "$DEMO_PY" \
    --model "$MODEL" \
    --dxapp "$DXAPP_PYTHONPATH" \
    --post yolo8 \
    --score 0.30 \
    >> "$LOG_FILE" 2>&1

echo "[END] $(date)" >> "$LOG_FILE" 2>&1
