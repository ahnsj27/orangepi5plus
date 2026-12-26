# Orange Pi 5 Plus + TMC160BB + DX-M1

열화상 프레임에서 YOLO 사람 검출, IoU 기반 multi-tracking, DeepLab semantic person mask를 수행하고 각 ID의 **사람 mask 내부 최고 온도**를 표시한다.

## 설치

```bash
cd ~/nfs/deepx/dx-all-suite
source ~/nfs/thermoeye/.venv-tmsdk/bin/activate
pip install -r thermo_dx_m1/requirements.txt
```

TmSDK의 Linux native library와 Python `TmCore`, DXRT의 `dx_engine`이 먼저 설치되어 있어야 한다. 현재 구성에서는 `tm_sdk_python`을 `/home/orangepi/nfs/thermoeye/TmSDK`로 지정한다. 코드가 `Modules/Shared/Managed/Python[/TmCore]`를 자동 탐색한다.

```bash
python3 thermo_dx_m1/dx_m1_thermo_person.py --config thermo_dx_m1/config.yaml
```

종료는 `q` 또는 `Esc`.

최고 온도를 문자 그대로 사용할 경우 `fusion.temperature_percentile: 100`으로 설정한다. 기본 99.5는 단일 hot-pixel 노이즈를 억제한다.

## 반드시 확인할 사항

1. `v4l2-ctl --list-devices` 및 TmSDK 예제에서 카메라가 보이는지 먼저 확인한다.
2. detector는 COCO class 0(person), DeepLab 기본값은 VOC person class 15이다. 모델 학습 데이터가 다르면 `segmentation_person_class`를 수정한다.
3. AI 모델은 일반 RGB 학습 모델이다. TMC160 열화상 pseudo-color에서 정확도가 낮으면 열화상 데이터로 재학습/컴파일해야 한다.
4. TmSDK 2.1.0의 `TmFrame.get_pixel(x, y, width, height)`를 사용한다. 반환 배열은 `[width][height]`이므로 프로그램에서 transpose하여 mask와 결합한다.

온도 측정에는 `Y16`을 유지해야 한다. `YUYV`는 표시/AI 입력에는 사용할 수 있지만 픽셀의 방사온도 원시값을 제공하지 않는다. 이 프로그램은 Y16을 TmSDK로 받고 `to_bitmap(ColorOrder.COLOR_RGB)`로 변환한 영상을 AI에 입력한다.

```bash
python3 - <<'PY'
import sys
sys.path.insert(0, '/home/orangepi/nfs/thermoeye/TmSDK/Modules/Shared/Managed/Python/TmCore')
from TmCore import TmCamera
print([x for x in dir(TmCamera) if not x.startswith('_')])
PY
```

해당 버전의 `TmFrame`에서 원시 픽셀 배열을 반환하는 이름을 `ThermoEyeCamera.max_temperature()`의 후보 목록에 추가한다. 공식 예제처럼 사각 ROI를 `TmRoiManager`로 측정하는 방식으로도 교체할 수 있다.

현재 배포 모델에서 확인된 텐서 형식은 다음과 같으며 코드가 그대로 지원한다.

- `YOLOV11N.dxnn`: NHWC `uint8 [1,640,640,3]` → `float32 [1,84,8400]`
- `DeepLabV3PlusMobilenet.dxnn`: NHWC `uint8 [1,512,512,3]` → class ID `uint16 [1,512,512]`

## 카메라가 RGB 카메라와 별도인 경우

현재 코드는 동일 열화상 프레임에서 AI와 온도를 처리하므로 좌표 정합이 필요 없다. 별도 RGB 카메라에서 AI를 수행하려면 checkerboard/열원 표적으로 homography를 구해 RGB mask를 160x120 열화상 좌표로 `cv2.warpPerspective`한 뒤 온도를 계산해야 한다.
