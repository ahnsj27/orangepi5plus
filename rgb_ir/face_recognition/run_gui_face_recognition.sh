#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
# Override only after visually verifying each sensor's role / LED polarity.
CAMERA_ARGS=(
  --rgb-name "${XCG1200_RGB_NAME:-IR USB Camera}"
  --ir-name "${XCG1200_IR_NAME:-USB IRCamera}"
  --led-off-value "${XCG1200_LED_OFF_VALUE:-0}"
  --led-on-value "${XCG1200_LED_ON_VALUE:-1}"
)
# Diagnostic routes do not require Qt, OpenCV, RKNN or the virtualenv.
if [[ "${1:-}" == "--list-cameras" ]]; then
  shift
  exec /usr/bin/python3 "$SCRIPT_DIR/xcg1200_camera.py" "${CAMERA_ARGS[@]}" "$@"
fi
if [[ "${1:-}" == "--check-led-off" ]]; then
  shift
  exec /usr/bin/python3 "$SCRIPT_DIR/xcg1200_camera.py" "${CAMERA_ARGS[@]}" --led-off "$@"
fi
VENV_DIR="${XCG1200_VENV:-$HOME/venv-rknn-gui}"
if [[ ! -x "$VENV_DIR/bin/python3" ]]; then
  echo "[ERROR] Python virtualenv missing: $VENV_DIR/bin/python3" >&2
  exit 1
fi
if ! command -v v4l2-ctl >/dev/null 2>&1; then
  echo '[ERROR] v4l2-ctl missing. Install: sudo apt install v4l-utils' >&2
  exit 1
fi
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export LIBGL_ALWAYS_SOFTWARE=1
export QT_XCB_GL_INTEGRATION=none
exec "$VENV_DIR/bin/python3" "$SCRIPT_DIR/face_gui_rknn_demo.py" \
  "${CAMERA_ARGS[@]}" \
  --det-model "$SCRIPT_DIR/models/retinaface_mobilenet0.25_480x640.rknn" \
  --rec-model "$SCRIPT_DIR/models/auraface.rknn" \
  --rec-data-format nchw \
  --rec-color bgr \
  --rec-preprocess none \
  --threshold 0.45 \
  "$@"
