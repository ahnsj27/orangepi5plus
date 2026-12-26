#!/usr/bin/env bash
set -euo pipefail

APP_NAME="RealSense DX-M1 Person Distance Demo"
APP_ID="realsense-dx-m1-person-distance"
DEMO_DIR="$HOME/realsense_demo"
DEMO_PY="$DEMO_DIR/dx_m1_realsense_person_distance_depth_axis_button.py"
RUN_SCRIPT="$DEMO_DIR/run_person_distance_demo.sh"
LOG_FILE="$DEMO_DIR/person_distance_demo.log"

DXAPP_PYTHONPATH_DEFAULT="$HOME/nfs/deepx/dx-all-suite/dx-runtime/dx_app/src/python_example"
MODEL_DIR_DEFAULT="$HOME/nfs/deepx/dx-all-suite/workspace/res/models/models-2_3_0"

if command -v xdg-user-dir >/dev/null 2>&1; then
    DESKTOP_DIR="$(xdg-user-dir DESKTOP)"
else
    DESKTOP_DIR="$HOME/Desktop"
fi

if [ ! -d "$DESKTOP_DIR" ]; then
    if [ -d "$HOME/바탕화면" ]; then
        DESKTOP_DIR="$HOME/바탕화면"
    else
        mkdir -p "$HOME/Desktop"
        DESKTOP_DIR="$HOME/Desktop"
    fi
fi

DESKTOP_FILE="$DESKTOP_DIR/${APP_ID}.desktop"

echo "[INFO] Demo dir     : $DEMO_DIR"
echo "[INFO] Desktop dir  : $DESKTOP_DIR"
echo "[INFO] Demo python  : $DEMO_PY"

if [ ! -f "$DEMO_PY" ]; then
    echo "[ERROR] Demo python file not found:"
    echo "        $DEMO_PY"
    echo
    echo "먼저 dx_m1_realsense_person_distance_depth_axis_button.py 파일을 생성했는지 확인하세요."
    exit 1
fi

chmod +x "$DEMO_PY"

cat > "$RUN_SCRIPT" <<'RUNSH'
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
RUNSH

chmod +x "$RUN_SCRIPT"

cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Version=1.0
Name=$APP_NAME
Comment=Run RealSense D435 + DX-M1 person distance demo
Exec=$RUN_SCRIPT
Path=$DEMO_DIR
Terminal=false
StartupNotify=false
Categories=Development;Utility;
Icon=camera-video
EOF

chmod +x "$DESKTOP_FILE"

if command -v gio >/dev/null 2>&1; then
    gio set "$DESKTOP_FILE" metadata::trusted true >/dev/null 2>&1 || true
fi

echo
echo "[OK] Launcher created:"
echo "     $DESKTOP_FILE"
echo
echo "[OK] Run script created:"
echo "     $RUN_SCRIPT"
echo
echo "[INFO] Log file:"
echo "     $LOG_FILE"
echo
echo "바탕화면에서 '$APP_NAME' 아이콘을 더블클릭해서 실행하세요."
echo "처음 실행 시 Ubuntu가 'Launch Anyway' 또는 'Allow Launching'을 요구하면 허용하세요."
