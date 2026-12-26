#!/usr/bin/env bash
set -euo pipefail

mkdir -p clip_samples

wget -O clip_samples/astronaut.png https://raw.githubusercontent.com/scikit-image/scikit-image/v0.20.0/skimage/data/astronaut.png
wget -O clip_samples/cat.png       https://raw.githubusercontent.com/scikit-image/scikit-image/v0.20.0/skimage/data/chelsea.png
wget -O clip_samples/coffee.png    https://raw.githubusercontent.com/scikit-image/scikit-image/v0.20.0/skimage/data/coffee.png
wget -O clip_samples/rocket.jpg    https://raw.githubusercontent.com/scikit-image/scikit-image/v0.20.0/skimage/data/rocket.jpg

python3 test_clip_similarity_dxnn.py \
  --model /home/orangepi/nfs/deepx/models/clip-resnet-50x4-visual.dxnn \
  --image-dir ./clip_samples \
  --out-dir ./clip_test_out_samples
