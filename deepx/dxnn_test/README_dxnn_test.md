# OrangePi 5 Plus DXNN Test Scripts

이 패키지는 OrangePi 5 Plus 보드에서 ONNX -> DXNN 변환 결과를 검증하기 위한 테스트 스크립트 묶음입니다.

## 포함 파일

- `test_yolov8s_image.py`: 기존 YOLOv8s detection 테스트 스크립트
- `test_yolov8s_pose_image.py`: YOLOv8s pose 테스트 및 keypoint 시각화
- `test_clip_visual_image.py`: CLIP RN50x4 visual embedding 추출 테스트
- `test_reid_image.py`: RepVGG A0 person ReID embedding 추출 테스트
- `test_dxnn_smoke.py`: 모델 로딩, tensor name/size 출력, synthetic input 실행용 smoke test
- `run_dxnn_tests.sh`: 전체 테스트 예시 실행 스크립트

## 보드 준비

```bash
sudo apt update
sudo apt install -y python3-opencv python3-numpy
# dx_engine / DXRT가 이미 설치되어 있고 PYTHONPATH에서 import 가능해야 합니다.
python3 - <<'PY'
from dx_engine import InferenceEngine
print('dx_engine OK')
PY
```

## 파일 배치 예시

```bash
mkdir -p /home/orangepi/nfs/deepx/models /home/orangepi/nfs/deepx/tests
cp *.dxnn /home/orangepi/nfs/deepx/models/
cp test_*.py run_dxnn_tests.sh /home/orangepi/nfs/deepx/tests/
cd /home/orangepi/nfs/deepx/tests
```

## 개별 실행

### 1. YOLOv8s detection

```bash
python3 test_yolov8s_image.py \
  -m /home/orangepi/nfs/deepx/models/yolov8s.dxnn \
  -i sample.jpg \
  -o result_yolov8s.jpg \
  --conf 0.25 --iou 0.45 --loops 10
```

### 2. YOLOv8s pose

```bash
python3 test_yolov8s_pose_image.py \
  -m /home/orangepi/nfs/deepx/models/yolov8s-pose.dxnn \
  -i sample.jpg \
  -o result_yolov8s_pose.jpg \
  --conf 0.25 --iou 0.45 --kpt-conf 0.25 --loops 10
```

### 3. CLIP RN50x4 visual

```bash
python3 test_clip_visual_image.py \
  -m /home/orangepi/nfs/deepx/models/clip-resnet-50x4-visual-float32.dxnn \
  -i sample.jpg \
  --size 288 --layout nchw --loops 10 --save-prefix clip_visual
```

출력으로 raw feature와 L2-normalized feature가 `.npy`로 저장됩니다.

### 4. RepVGG A0 person ReID

사람 영역 crop 이미지를 넣는 것을 권장합니다.

```bash
python3 test_reid_image.py \
  -m /home/orangepi/nfs/deepx/models/repvgg_a0_person_reid_2048.dxnn \
  -i person_crop.jpg \
  --height 256 --width 128 --layout nchw --loops 10 \
  --output reid_embedding.npy
```

## 전체 실행 예시

```bash
chmod +x run_dxnn_tests.sh
MODEL_DIR=/home/orangepi/nfs/deepx/models LOOPS=10 ./run_dxnn_tests.sh sample.jpg
```

ReID에 별도 사람 crop을 쓰려면:

```bash
MODEL_DIR=/home/orangepi/nfs/deepx/models PERSON_CROP=person_crop.jpg LOOPS=10 ./run_dxnn_tests.sh sample.jpg
```

## 판정 기준

1. `InferenceEngine` import 성공
2. 모델 load 성공
3. input/output tensor name 및 size 출력
4. warmup/run 성공
5. latency와 DXRT/NPU time 출력
6. task별 결과 파일 생성
   - YOLOv8s: `result_yolov8s.jpg`
   - YOLOv8s pose: `result_yolov8s_pose.jpg`
   - CLIP: `clip_visual_output*.npy`
   - ReID: `reid_embedding.npy`

## 주의

- `test_yolov8s_image.py`와 `test_yolov8s_pose_image.py`는 uint8 NHWC `[1,640,640,3]` 입력을 전제로 합니다.
- `test_clip_visual_image.py`는 기본값으로 CLIP RN50x4에서 일반적인 `288x288`, `float32`, `NCHW` 입력을 사용합니다. 보드에서 출력되는 `input sizes`와 다르면 `--size` 또는 `--layout`을 조정해야 합니다.
- `test_reid_image.py`는 기본값으로 `256x128`, `float32`, `NCHW` 입력을 사용합니다. 보드에서 출력되는 `input sizes`와 다르면 `--height`, `--width`, `--layout`을 조정해야 합니다.
- 모든 스크립트는 가능한 경우 `ie.get_latency_mean()`과 `ie.get_npu_inference_time_mean()`을 출력합니다.
