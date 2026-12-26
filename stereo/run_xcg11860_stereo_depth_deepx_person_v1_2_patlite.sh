#!/bin/bash
set -euo pipefail

SDK_ROOT="/home/radxa/nfs/dx-all-suite"
VENV="${SDK_ROOT}/dx-runtime/venv-dx-runtime"
APP_DIR="/home/radxa/nfs/stereo"
APP="${APP_DIR}/xcg11860_stereo_depth_deepx_person_v1_2_patlite.py"
CALIB="${APP_DIR}/stereo_calibration.yml"
DX_CONFIG="${SDK_ROOT}/dx-runtime/dx_app/src/python_example/object_detection/yolov5s/config.json"
DX_MODEL="${SDK_ROOT}/workspace/res/models/models-2_3_0/YoloV5S.dxnn"

for f in "${VENV}/bin/activate" "${APP}" "${CALIB}" "${DX_CONFIG}" "${DX_MODEL}"; do
    if [ ! -e "$f" ]; then
        echo "[ERROR] Required path not found: $f"
        exit 1
    fi
done

source "${VENV}/bin/activate"
export PYTHONPATH="/usr/lib/python3/dist-packages${PYTHONPATH:+:${PYTHONPATH}}"

if ! python3 -c "import usb.core" >/dev/null 2>&1; then
    echo "[ERROR] PyUSB module not found in the DX Runtime environment."
    echo "        Install it with: ${VENV}/bin/python3 -m pip install pyusb"
    exit 1
fi

cd "${APP_DIR}"

exec python3 "${APP}" \
    --device -1 \
    --calibration "${CALIB}" \
    --process-scale 0.5 \
    --num-disparities 96 \
    --block-size 5 \
    --skip 1 \
    --detect-skip 1 \
    --person-score 0.30 \
    --dx-config "${DX_CONFIG}" \
    --dx-model "${DX_MODEL}" \
    --patlite \
    --patlite-required \
    --patlite-red-m 1.0 \
    --patlite-yellow-m 2.0 \
    --patlite-hysteresis-m 0.10 \
    --patlite-no-person-timeout 1.0
