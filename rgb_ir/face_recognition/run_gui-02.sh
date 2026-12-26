#!/bin/bash
set -e

cd "/home/orangepi/face_recognition"
source "/home/orangepi/venv-rknn-gui/bin/activate"

export PYTHONNOUSERSITE=1
export LIBGL_ALWAYS_SOFTWARE=1
export QT_XCB_GL_INTEGRATION=none

python3 "/home/orangepi/face_recognition/face_gui_rknn_demo.py" \
  --camera 2 \
  --rgb-camera 2 \
  --ir-camera 0 \
  --det-model "/home/orangepi/face_recognition/models/retinaface_mobilenet0.25_480x640.rknn" \
  --rec-model "/home/orangepi/face_recognition/models/auraface.rknn" \
  --rec-data-format nchw \
  --rec-color bgr \
  --rec-preprocess none \
  --threshold 0.45
