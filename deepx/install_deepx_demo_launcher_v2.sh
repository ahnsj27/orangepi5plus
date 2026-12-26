#!/bin/bash
set -e

DX_STREAM_DIR="$HOME/nfs/deepx/dx-all-suite/dx-runtime/dx_stream"
DESKTOP_DIR="$HOME/Desktop"

if [ ! -d "$DX_STREAM_DIR" ]; then
    echo "[ERROR] DX_STREAM_DIR not found: $DX_STREAM_DIR"
    exit 1
fi

mkdir -p "$DESKTOP_DIR"

cp "$(dirname "$0")/run_demo_gui_v2.py" "$DX_STREAM_DIR/run_demo_gui.py"
chmod +x "$DX_STREAM_DIR/run_demo_gui.py"

cp "$(dirname "$0")/DEEPX-DX-Stream-Demo-v2.desktop" "$DESKTOP_DIR/DEEPX-DX-Stream-Demo.desktop"
chmod +x "$DESKTOP_DIR/DEEPX-DX-Stream-Demo.desktop"

gio set "$DESKTOP_DIR/DEEPX-DX-Stream-Demo.desktop" metadata::trusted true 2>/dev/null || true

echo "[OK] Installed:"
echo "  $DX_STREAM_DIR/run_demo_gui.py"
echo "  $DESKTOP_DIR/DEEPX-DX-Stream-Demo.desktop"
echo
echo "If the desktop icon still does not launch, right-click it and choose 'Allow Launching'."
