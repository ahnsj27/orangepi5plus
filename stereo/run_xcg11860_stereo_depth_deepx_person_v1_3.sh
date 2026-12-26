#!/usr/bin/env bash
set -euo pipefail

# /home/orangepi/nfs/dx-all-suite may be a symlink (for example, to deepx/dx-all-suite).
SDK_LINK="/home/orangepi/nfs/dx-all-suite"
APP_DIR="/home/orangepi/nfs/stereo"
APP="${APP_DIR}/xcg11860_stereo_depth_deepx_person_v1_2.py"
CALIB="${APP_DIR}/stereo_calibration.yml"

if [ ! -e "${SDK_LINK}" ]; then
    echo "[ERROR] DX SDK path not found: ${SDK_LINK}" >&2
    exit 1
fi

SDK_ROOT="$(readlink -f "${SDK_LINK}")"
VENV="${SDK_ROOT}/dx-runtime/venv-dx-runtime"
PYTHON="${VENV}/bin/python"
DX_PYTHON_EXAMPLES="${SDK_ROOT}/dx-runtime/dx_app/src/python_example"
DX_CONFIG="${DX_PYTHON_EXAMPLES}/object_detection/yolov5s/config.json"
DX_MODEL="${SDK_ROOT}/workspace/res/models/models-2_4_0/yolov5-s_640x640.dxnn"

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
export PYTHONPATH="${DX_PYTHON_EXAMPLES}:/usr/lib/python3/dist-packages${PYTHONPATH:+:${PYTHONPATH}}"

echo "[INFO] SDK root      : ${SDK_ROOT}"
echo "[INFO] Python        : ${PYTHON}"
echo "[INFO] Python example: ${DX_PYTHON_EXAMPLES}"

# Fail early with a direct explanation if the runtime environment is incomplete.
"${PYTHON}" -c \
    "from dx_engine import Configuration, InferenceEngine; from common.processors import YOLOv5Postprocessor; print('[INFO] DEEPX Python imports: OK')"

cd "${APP_DIR}"

exec "${PYTHON}" "${APP}" \
    --device -1 --capture-fps 30 \
    --calibration "${CALIB}" \
    --process-scale 0.5 \
    --num-disparities 96 \
    --block-size 5 \
    --skip 1 \
    --detect-skip 1 \
    --person-score 0.30 \
    --dx-config "${DX_CONFIG}" \
    --dx-model "${DX_MODEL}"
