#!/usr/bin/env bash
# Confirmed OrangePi 5 Plus UVC + DX-M1 environment.
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"
export DEEPX_ROOT="$HOME/nfs/dx-all-suite"
export DX_PYTHON="$DEEPX_ROOT/dx-runtime/venv-dx-runtime/bin/python3"
export PYTHONPATH="$APP_DIR/.compat_numpy"
MODEL="$DEEPX_ROOT/workspace/res/models/models-2_4_0/yolov5-s_640x640.dxnn"

fail() {
  printf 'ERROR: %s\n' "$1" >&2
  if command -v zenity >/dev/null 2>&1 && [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
    zenity --error --title='UVC + DX-M1' --text="$1" 2>/dev/null || true
  elif command -v notify-send >/dev/null 2>&1; then
    notify-send 'UVC + DX-M1: Error' "$1" 2>/dev/null || true
  fi
  exit 1
}
[[ -f "$APP_DIR/run.sh" ]] || fail "run.sh missing: $APP_DIR"
[[ -x "$DX_PYTHON" ]] || fail "DX Python missing: $DX_PYTHON"
[[ -f "$MODEL" ]] || fail "Model missing: $MODEL"
[[ -d "$APP_DIR/.compat_numpy/numpy" ]] || fail "NumPy compatibility install missing: $APP_DIR/.compat_numpy"
mkdir -p "$APP_DIR/log"
LOG_FILE="$APP_DIR/log/uvc_dxm1_$(date +%Y%m%d_%H%M%S)_$$.log"
# Keep only the latest process's output in each log file; existing logs are retained.
set +e
bash "$APP_DIR/run.sh" --suite "$DEEPX_ROOT" --model "$MODEL" "$@" 2>&1 | tee "$LOG_FILE"
RESULT=${PIPESTATUS[0]}
set -e
if [[ "$RESULT" -ne 0 ]]; then
  fail "Program exited with status $RESULT. See log: $LOG_FILE"
fi
