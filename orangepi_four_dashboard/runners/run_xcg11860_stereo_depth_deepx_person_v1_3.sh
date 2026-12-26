#!/usr/bin/env bash
set -euo pipefail

# /home/orangepi/nfs/dx-all-suite may be a symlink (for example, to deepx/dx-all-suite).
SDK_LINK="${DX_SDK_ROOT:-${DX_ROOT:-$HOME/nfs/dx-all-suite}}"
if [[ ! -e "$SDK_LINK" && -z "${DX_SDK_ROOT:-}${DX_ROOT:-}" ]]; then
    SDK_LINK="$HOME/nfs/deepx/dx-all-suite"
fi
APP_DIR="${ORANGEPI_ORIGINAL_DIR:-$HOME/nfs/stereo}"
APP="${ORANGEPI_DASH_APP:-${APP_DIR}/xcg11860_stereo_depth_deepx_person_v1_2.py}"
CALIB="${STEREO_CALIBRATION:-${APP_DIR}/stereo_calibration.yml}"
CHECK_ONLY=0
if [[ "${1:-}" == '--check' ]]; then CHECK_ONLY=1; shift; fi

if [ ! -e "${SDK_LINK}" ]; then
    echo "[ERROR] DX SDK path not found: ${SDK_LINK}" >&2
    exit 1
fi

SDK_ROOT="$(readlink -f "${SDK_LINK}")"
VENV="${SDK_ROOT}/dx-runtime/venv-dx-runtime"
PYTHON="${DX_PYTHON:-${VENV}/bin/python}"
DX_PYTHON_EXAMPLES="${SDK_ROOT}/dx-runtime/dx_app/src/python_example"
DX_CONFIG="${DX_CONFIG:-${DX_PYTHON_EXAMPLES}/object_detection/yolov5s/config.json}"
DX_MODEL="${DX_MODEL:-${SDK_ROOT}/workspace/res/models/models-2_3_0/YoloV5S.dxnn}"

for path in \
    "${PYTHON}" \
    "${APP}" \
    "${CALIB}" \
    "${DX_PYTHON_EXAMPLES}/common" \
    "${DX_CONFIG}" \
    "${DX_MODEL}"; do
    if [ ! -e "${path}" ]; then
        echo "[ERROR] Required path not found: ${path}" >&2
        exit 1
    fi
done

# The application imports DEEPX example helpers as `common.*`.
# Keep Ubuntu's system packages available for cv2/GStreamer dependencies.
export DX_ROOT="${SDK_ROOT}"
export PYTHONPATH="${ORANGEPI_DASH_LIB:-$(dirname -- "$0")/..}:${APP_DIR}:${DX_PYTHON_EXAMPLES}:/usr/lib/python3/dist-packages${PYTHONPATH:+:${PYTHONPATH}}"

echo "[INFO] SDK root      : ${SDK_ROOT}"
echo "[INFO] Python        : ${PYTHON}"
echo "[INFO] Python example: ${DX_PYTHON_EXAMPLES}"

# Fail early with a direct explanation if the runtime environment is incomplete.
"${PYTHON}" -c \
    "from dx_engine import Configuration, InferenceEngine; from common.processors import YOLOv5Postprocessor; print('[INFO] DEEPX Python imports: OK')"

echo "[INFO] Model         : ${DX_MODEL}"
echo "[INFO] Calibration   : ${CALIB}"
echo "[INFO] App           : ${APP}"
if [[ "$CHECK_ONLY" == 1 ]]; then
    echo '[INFO] Resources and DEEPX imports OK; camera/NPU were not opened.'
    exit 0
fi
cd "${APP_DIR}"

exec "${PYTHON}" "${APP}" \
    --device -1 \
    --calibration "${CALIB}" \
    --process-scale 0.5 \
    --num-disparities 96 \
    --block-size 5 \
    --skip 1 \
    --detect-skip 1 \
    --person-score 0.30 \
    --dx-config "${DX_CONFIG}" \
    --dx-model "${DX_MODEL}" "$@"
