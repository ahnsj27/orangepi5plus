#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR=${MODEL_DIR:-/home/orangepi/nfs/deepx/models}
IMAGE=${1:-sample.jpg}
PERSON_CROP=${PERSON_CROP:-$IMAGE}
LOOPS=${LOOPS:-10}

python3 test_dxnn_smoke.py -m "$MODEL_DIR/yolov8s.dxnn" --dtype uint8 --loops 1
python3 test_yolov8s_image.py -m "$MODEL_DIR/yolov8s.dxnn" -i "$IMAGE" -o result_yolov8s.jpg --loops "$LOOPS"

python3 test_dxnn_smoke.py -m "$MODEL_DIR/yolov8s-pose.dxnn" --dtype uint8 --loops 1
python3 test_yolov8s_pose_image.py -m "$MODEL_DIR/yolov8s-pose.dxnn" -i "$IMAGE" -o result_yolov8s_pose.jpg --loops "$LOOPS"

python3 test_dxnn_smoke.py -m "$MODEL_DIR/clip-resnet-50x4-visual-float32.dxnn" --dtype float32 --loops 1
python3 test_clip_visual_image.py -m "$MODEL_DIR/clip-resnet-50x4-visual-float32.dxnn" -i "$IMAGE" --loops "$LOOPS" --save-prefix clip_visual

python3 test_dxnn_smoke.py -m "$MODEL_DIR/repvgg_a0_person_reid_2048.dxnn" --dtype float32 --loops 1
python3 test_reid_image.py -m "$MODEL_DIR/repvgg_a0_person_reid_2048.dxnn" -i "$PERSON_CROP" --loops "$LOOPS" --output reid_embedding.npy
