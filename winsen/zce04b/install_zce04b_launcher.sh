#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="$SCRIPT_DIR/run_zce04b.sh"
READER="$SCRIPT_DIR/zce04b_reader.py"
for file in "$RUNNER" "$READER"; do
    if [[ ! -f "$file" ]]; then
        echo "Required file missing: $file" >&2
        exit 1
    fi
done
chmod +x "$RUNNER"

DESKTOP_DIR="${XDG_DESKTOP_DIR:-}"
if [[ -z "$DESKTOP_DIR" ]] && command -v xdg-user-dir >/dev/null 2>&1; then
    DESKTOP_DIR="$(xdg-user-dir DESKTOP)"
fi
DESKTOP_DIR="${DESKTOP_DIR:-$HOME/Desktop}"
mkdir -p -- "$DESKTOP_DIR"
LAUNCHER="$DESKTOP_DIR/ZCE04B Gas Monitor.desktop"

# Double quotes in a Desktop Entry Exec value protect paths containing spaces.
escaped_runner="${RUNNER//\\/\\\\}"
escaped_runner="${escaped_runner//\"/\\\"}"
cat > "$LAUNCHER" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=ZCE04B Gas Monitor
Comment=Display CO, H2S, O2 and CH4 readings and status
Exec="${escaped_runner}"
Path=${SCRIPT_DIR}
Icon=utilities-terminal
Terminal=false
StartupNotify=false
Categories=Utility;
EOF
chmod +x "$LAUNCHER"
if command -v gio >/dev/null 2>&1; then
    gio set "$LAUNCHER" metadata::trusted true >/dev/null 2>&1 || true
fi
printf 'Launcher installed: %s\n' "$LAUNCHER"
