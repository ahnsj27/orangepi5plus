#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DX_ROOT="${1:-$HOME/nfs/deepx/dx-all-suite/dx-runtime/dx_stream}"
SOURCE_GUI="${SCRIPT_DIR}/run_demo_gui.py"
TARGET_GUI="${DX_ROOT}/run_demo_gui.py"
WRAPPER="${DX_ROOT}/run_demo_gui_desktop.sh"

if [[ ! -d "$DX_ROOT" ]]; then
    echo "[ERROR] DX-Stream root not found: $DX_ROOT" >&2
    echo "Usage: $0 [DX_STREAM_ROOT]" >&2
    exit 1
fi

if [[ ! -f "$SOURCE_GUI" ]]; then
    echo "[ERROR] Updated GUI file not found: $SOURCE_GUI" >&2
    exit 1
fi

if [[ -f "$TARGET_GUI" ]]; then
    backup="${TARGET_GUI}.bak.$(date +%Y%m%d_%H%M%S)"
    cp -a "$TARGET_GUI" "$backup"
    echo "[INFO] Backup created: $backup"
fi

cp "$SOURCE_GUI" "$TARGET_GUI"
chmod +x "$TARGET_GUI"

cat > "$WRAPPER" <<EOF
#!/bin/bash
set -e
cd "$DX_ROOT"
exec /usr/bin/python3 "$TARGET_GUI"
EOF
chmod +x "$WRAPPER"

DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
[[ -n "$DESKTOP_DIR" ]] || DESKTOP_DIR="$HOME/Desktop"
mkdir -p "$DESKTOP_DIR" "$HOME/.local/share/applications"

DESKTOP_FILE="$DESKTOP_DIR/deepx-demo-launcher.desktop"
APP_FILE="$HOME/.local/share/applications/deepx-demo-launcher.desktop"

cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Version=1.0
Name=DEEPX DX-Stream Demo Launcher
Comment=Run DEEPX demos including FW1193 4CH 2x2 detection
Exec=$WRAPPER
Icon=video-display
Terminal=false
Categories=AudioVideo;Development;
StartupNotify=true
EOF

cp "$DESKTOP_FILE" "$APP_FILE"
chmod +x "$DESKTOP_FILE" "$APP_FILE"
command -v gio >/dev/null 2>&1 && gio set "$DESKTOP_FILE" metadata::trusted true >/dev/null 2>&1 || true

python3 -m py_compile "$TARGET_GUI"

echo "[OK] Updated GUI installed: $TARGET_GUI"
echo "[OK] Desktop launcher: $DESKTOP_FILE"
echo "[INFO] FW1193 4CH GUI command includes:"
echo "       --sink ximagesink --low-latency --show-labels --show-resolution"
