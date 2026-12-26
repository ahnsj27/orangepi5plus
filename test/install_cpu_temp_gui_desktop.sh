#!/bin/bash

set -e

APP_SRC="cpu_temp_gui_dxrt_monitor-01.py"
APP_NAME="cpu-temp-monitor"
APP_TITLE="Orange Pi Temperature Monitor"

INSTALL_DIR="$HOME/.local/share/$APP_NAME"
BIN_DIR="$HOME/.local/bin"
APP_DST="$INSTALL_DIR/$APP_SRC"
RUNNER="$BIN_DIR/$APP_NAME"

if [ ! -f "$APP_SRC" ]; then
    echo "Error: $APP_SRC file not found."
    echo "Run this installer in the directory containing $APP_SRC."
    exit 1
fi

echo "[1/5] Creating install directories..."
mkdir -p "$INSTALL_DIR"
mkdir -p "$BIN_DIR"
mkdir -p "$HOME/.local/share/applications"

echo "[2/5] Installing Python GUI script..."
cp "$APP_SRC" "$APP_DST"
chmod +x "$APP_DST"

echo "[3/5] Creating launcher command..."
cat > "$RUNNER" <<EOF
#!/bin/bash
exec python3 "$APP_DST"
EOF
chmod +x "$RUNNER"

echo "[4/5] Finding Desktop directory..."
if command -v xdg-user-dir >/dev/null 2>&1; then
    DESKTOP_DIR="$(xdg-user-dir DESKTOP)"
else
    DESKTOP_DIR="$HOME/Desktop"
fi

if [ ! -d "$DESKTOP_DIR" ]; then
    if [ -d "$HOME/바탕화면" ]; then
        DESKTOP_DIR="$HOME/바탕화면"
    else
        DESKTOP_DIR="$HOME/Desktop"
        mkdir -p "$DESKTOP_DIR"
    fi
fi

DESKTOP_FILE="$DESKTOP_DIR/$APP_TITLE.desktop"
MENU_FILE="$HOME/.local/share/applications/$APP_NAME.desktop"

echo "[5/5] Creating desktop launcher..."
cat > "$MENU_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=$APP_TITLE
Comment=Orange Pi CPU/NPU Temperature Monitor
Exec=$RUNNER
Icon=utilities-system-monitor
Terminal=false
Categories=Utility;System;Monitor;
StartupNotify=true
EOF

cp "$MENU_FILE" "$DESKTOP_FILE"
chmod +x "$MENU_FILE"
chmod +x "$DESKTOP_FILE"

if command -v gio >/dev/null 2>&1; then
    gio set "$DESKTOP_FILE" metadata::trusted true >/dev/null 2>&1 || true
fi

echo
echo "Install complete."
echo "Desktop launcher created:"
echo "  $DESKTOP_FILE"
echo
echo "You can now double-click:"
echo "  $APP_TITLE"
echo
echo "If double-click does not run immediately, right-click the icon and choose:"
echo "  Allow Launching"
