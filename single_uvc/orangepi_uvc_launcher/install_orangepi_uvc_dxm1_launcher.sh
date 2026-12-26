#!/usr/bin/env bash
# Install for the current desktop user. Run without sudo.
set -euo pipefail
if [[ "${EUID}" -eq 0 ]]; then
  printf 'Run as your desktop user without sudo.\n' >&2
  exit 1
fi
SOURCE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${1:-$HOME/nfs/single_uvc/orangepi_uvc_dxm1}"
[[ -d "$APP_DIR" ]] || { printf 'App folder missing: %s\n' "$APP_DIR" >&2; exit 1; }
APP_DIR="$(cd -- "$APP_DIR" && pwd)"
[[ -f "$APP_DIR/uvc_dxm1_gui.py" && -f "$APP_DIR/run.sh" ]] || {
  printf 'uvc_dxm1_gui.py or run.sh missing in %s\n' "$APP_DIR" >&2; exit 1;
}
SOURCE="$SOURCE_DIR/run_orangepi_uvc_dxm1.sh"
TARGET="$APP_DIR/run_orangepi_uvc_dxm1.sh"
[[ -f "$SOURCE" ]] || { printf 'Missing runner: %s\n' "$SOURCE" >&2; exit 1; }
if [[ "$SOURCE" != "$TARGET" ]]; then install -m 755 "$SOURCE" "$TARGET"; fi
chmod +x "$TARGET"
APPLICATIONS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
DESKTOP_DIR=""
if command -v xdg-user-dir >/dev/null 2>&1; then
  DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
fi
if [[ -z "$DESKTOP_DIR" || "$DESKTOP_DIR" == "$HOME" ]]; then DESKTOP_DIR="$HOME/Desktop"; fi
mkdir -p "$APPLICATIONS_DIR" "$DESKTOP_DIR"
MENU_FILE="$APPLICATIONS_DIR/orangepi-uvc-dxm1.desktop"
# Escape paths for a double-quoted Desktop Entry Exec argument.
ESCAPED_TARGET="${TARGET//\\/\\\\\\\\}"
ESCAPED_TARGET="${ESCAPED_TARGET//\"/\\\\\"}"
ESCAPED_TARGET="${ESCAPED_TARGET//\$/\\\\\$}"
ESCAPED_TARGET="${ESCAPED_TARGET//\`/\\\\\`}"
ESCAPED_TARGET="${ESCAPED_TARGET//%/%%}"
cat > "$MENU_FILE" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=OrangePi UVC + DX-M1
Comment=UVC camera and DX-M1 object detection
Exec=/bin/bash "$ESCAPED_TARGET"
Icon=camera-web
Terminal=false
Categories=AudioVideo;Video;
StartupNotify=false
EOF
chmod 755 "$MENU_FILE"
DESKTOP_FILE="$DESKTOP_DIR/orangepi-uvc-dxm1.desktop"
if [[ "$MENU_FILE" != "$DESKTOP_FILE" ]]; then install -m 755 "$MENU_FILE" "$DESKTOP_FILE"; fi
if command -v gio >/dev/null 2>&1; then
  gio set "$DESKTOP_FILE" metadata::trusted true 2>/dev/null || true
fi
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APPLICATIONS_DIR" 2>/dev/null || true
fi
printf 'Installed runner: %s\nDesktop launcher: %s\nMenu launcher: %s\n' "$TARGET" "$DESKTOP_FILE" "$MENU_FILE"
printf 'If your desktop asks, select Allow Launching / Trust and Launch.\n'
