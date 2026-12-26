#!/bin/bash
set -euo pipefail

SDK_ROOT="/home/orangepi/nfs/dx-all-suite"
VENV="${SDK_ROOT}/dx-runtime/venv-dx-runtime"
APP_DIR="/home/orangepi/nfs/stereo"
APP="${APP_DIR}/xcg11860_stereo_depth_deepx_person_v1_2.py"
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
    --dx-model "${DX_MODEL}"
