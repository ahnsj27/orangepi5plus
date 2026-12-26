# OrangePi 5 Plus UVC + DX-M1 사물 검출

GStreamer → 최신 영상 → GTK3 창. 별도의 AI 스레드에서 DX-APP 전처리 → DX-M1 → 후처리를 실행하고 최신 영상 위에 결과를 표시합니다.

## v4: XCG15357D116 자동 검색 (2026-11-04)

기본 `--device auto`로 실행합니다. 재부팅이나 USB 연결 순서로 `/dev/videoN` 번호가 바뀌어도 시작할 때 다시 검색합니다.

1. Linux sysfs의 카메라 이름/USB 제품명에서 XCG15357D116을 찾습니다.
2. 모델명이 노출되지 않는 경우, 이 대화에서 확인된 USB ID `1bcf:2ccb`를 사용합니다. 이 카메라는 USB 제품명이 `2093`으로 표시되었습니다. USB ID는 다른 제품과 공유될 수 있으므로 모델 자체를 보증하는 값은 아닙니다.
3. 각 후보 노드의 Device Caps와 MJPG/YUYV/NV12 지원 모드를 확인하고 메타데이터 전용 노드를 제외합니다.
4. 후보 캡처 노드가 하나이면 선택하고, 여러 개이면 임의 선택하지 않고 오류와 후보 목록을 표시합니다.

선택한 `/dev/videoN`은 터미널과 창 하단에 표시됩니다. 카메라가 없으면 다른 카메라로 대체하지 않습니다. 실행 중 USB 연결 해제 후 자동 재접속은 지원하지 않습니다. 다시 연결한 뒤 재실행하세요.

기존 `run_orangepi_uvc_dxm1.sh` 및 Launcher로 그대로 실행할 수 있습니다.

```bash
bash run_orangepi_uvc_dxm1.sh
bash run_orangepi_uvc_dxm1.sh --preview
```

카메라가 여러 대이면 실제 USB serial을 지정하거나 장치 경로를 직접 지정할 수 있습니다.

```bash
bash run_orangepi_uvc_dxm1.sh --camera-serial ACTUAL_SERIAL
bash run_orangepi_uvc_dxm1.sh --device /dev/video4
```

serial이 없는 동일 장치가 여러 대이면 `--device /dev/v4l/by-path/...`처럼 USB 포트에 대응하는 영상 노드 링크를 지정하세요.

## v3 수정 사항 (2026-11-04)

- 모델 경로를 `models-2_3_0/YoloV5S.dxnn` 하나로 제한하지 않습니다. `workspace/res/models` 및 `dx_app/assets/models` 하위 버전 폴더를 검색합니다.
- 표준 파일명 `YoloV5S.dxnn`, `yolov5s.dxnn`, `yolov5s_640x640.dxnn`, `yolov5-s_640x640.dxnn` 등을 대소문자와 구분자 차이에 관계없이 찾습니다. 버전이 여러 개이면 높은 버전 폴더를 우선하며, 명시적인 `--model`은 자동 탐색보다 우선합니다.
- Face/Pose/PPU 및 다른 YOLO 계열을 자동 선택하지 않습니다. 파일명은 표준 모델 식별을 위한 것이며, 사용자 모델의 호환성을 보장하지 않습니다.
- 프로그램 폴더에 이미 설치한 `.compat_numpy/numpy`가 있으면 `run.sh`에서 자동 사용합니다. ZIP 덮어쓰기는 기존 `.compat_numpy`를 삭제하지 않습니다.
- 모델이 설치되지 않았다면 자동으로 다운로드하지 않습니다. 검색 실패 메시지에 발견한 모델 파일명을 함께 표시합니다.

## v2 수정 사항 (2026-11-04)

- 잘못 지정된 기본 SDK 경로가 있더라도 실제 모듈이 존재하는 일반 설치 경로를 확인합니다.
- AI 초기화/추론 실패 시 AI를 끄고 카메라 미리보기를 계속 표시합니다. 오류는 하단과 터미널에 표시합니다.
- AI 초기화와 추론을 별도 스레드로 분리했습니다. 모델 로딩 중에도 영상 수신을 계속합니다.
- AI는 최신 입력 한 장만 보관합니다. 화면에는 최신 영상과 최근 검출 결과를 합성하며, 1초 이상 된 검출 박스는 표시하지 않습니다. 움직이는 물체에서는 추론 지연만큼 박스 위치에 시차가 있을 수 있습니다.
- AI 오류를 수정한 후 버튼을 다시 켜면 재시도합니다. AI OFF 및 재시도 시 이전 결과는 버립니다.

기존 폴더에 새 ZIP을 `unzip -o`로 덮어써 주세요. `--preview`는 AI가 꺼진 상태로 시작합니다.

## 적용 환경과 범위

- OrangePi 5 Plus / Linux 데스크톱. Ubuntu 22.04에서는 Python 3.10 권장.
- UVC 카메라: XCG15357D116을 실행 시 자동 검색합니다. 실제 지원 포맷/해상도/FPS를 조회하여 선택합니다.
- 기존 설치된 DX-RT, dx_engine, DX-APP Python 예제를 사용.
- 첨부 트리에 있는 **workspace/res/models/models-2_3_0/YoloV5S.dxnn** 기준.
- 모델은 표준 COCO 80클래스 YOLOv5s. YOLOv11, YOLOv8, PPU, 사용자 학습 모델은 이 프로그램의 지원 대상이 아닙니다. 모델 경로만 다른 계열로 바꾸지 마세요.
- 영상 디코딩/색 변환, 전후처리, GUI는 CPU에서, 모델의 NPU 부분은 DX-M1에서 실행합니다. NPU의 RKNN은 사용하지 않습니다.
- OpenCV의 GStreamer 빌드 여부와 무관하게 PyGObject로 GStreamer appsink를 직접 사용합니다. JPEG 디코더는 호환성을 위해 `jpegdec`를 사용하며 RK MPP 하드웨어 디코더를 강제하지 않습니다.

## 1. 압축 해제와 시스템 패키지

다운로드한 ZIP 파일을 `~/Downloads`에 저장했다고 가정합니다.

```bash
mkdir -p ~/nfs
cd ~/nfs
unzip ~/Downloads/orangepi_uvc_dxm1.zip
cd orangepi_uvc_dxm1
bash install_deps.sh
```

DX SDK가 설치된 **실제 경로**로 아래 변수를 바꾸세요. 첨부 트리는 디렉터리 구조만 제공하므로 절대경로는 알 수 없습니다. v2는 지정 경로에 모듈이 없으면 아래 일반 경로도 순서대로 확인합니다: `~/dx-all-suite`, `~/deepx/dx-all-suite`, `~/nfs/deepx/dx-all-suite`, `~/nfs/dx-all-suite`, `~/ssd/deepx/dx-all-suite`. 여러 SDK가 있으면 `--dx-app`과 `--suite`를 명시하세요.

```bash
export DEEPX_ROOT="$HOME/dx-all-suite"
ls "$DEEPX_ROOT/dx-runtime/dx_app/src/python_example/common/processors/yolo_postprocessor.py"
ls "$DEEPX_ROOT/workspace/res/models/models-2_3_0/YoloV5S.dxnn"
```

예: 실제 위치가 `~/nfs/dx-all-suite`라면 `export DEEPX_ROOT="$HOME/nfs/dx-all-suite"`로 지정합니다.

`run.sh`는 DX_PYTHON 지정값 → 활성화된 가상환경 → `$DEEPX_ROOT/dx-runtime/venv-dx-runtime/bin/python3` → python3 순서로 Python을 선택합니다.

DX Python 환경을 직접 지정하려면:

```bash
export DX_PYTHON="$DEEPX_ROOT/dx-runtime/venv-dx-runtime/bin/python3"
"$DX_PYTHON" -c 'import numpy, cv2; from dx_engine import InferenceEngine; print("DX Python OK")'
```

시스템 PyGObject와 Python 버전이 같아야 합니다. Ubuntu 22.04의 apt PyGObject는 Python 3.10용이므로 Python 3.11/3.12 가상환경에서 그대로 사용할 수 없습니다. 기존 DX Python 환경을 임의 업그레이드하지 마세요.

## 2. 카메라 지원 모드 확인

```bash
v4l2-ctl -d /dev/video0 --all
v4l2-ctl -d /dev/video0 --list-formats-ext
bash run.sh --list-modes
```

`/dev/video1`이 메타데이터 노드인지 영상 노드인지는 `--all`의 Device Caps로 확인합니다. `Video Capture` 노드를 사용하세요.

기본은 지원되는 Discrete MJPG/YUYV/NV12 모드 중 1280×720, 30fps에 가까운 모드입니다. 같은 조건이면 MJPG를 우선합니다. 실제 출력이 다른 해상도라면 카메라 지원 목록에 따른 결과입니다. Stepwise/Continuous 전용 장치는 현재 자동 선택 대상이 아닙니다.

## 3. 카메라 영상만 먼저 확인

```bash
bash run.sh --preview
```

이 모드는 모델/SDK를 로드하지 않습니다. GStreamer/GTK/OpenCV/NumPy만 필요합니다. 색상 막대 테스트도 가능합니다.

```bash
bash run.sh --preview --test-source
```

## 4. DX-M1 사물 검출 실행

OrangePi 바탕화면의 터미널 또는 NoMachine 등 GUI 세션에서 실행합니다.

```bash
bash run.sh
```

경로를 명시하려면:

```bash
bash run.sh \
  --suite "$DEEPX_ROOT" \
  --model "$DEEPX_ROOT/workspace/res/models/models-2_3_0/YoloV5S.dxnn" \
  --device /dev/video0
```

지원 목록에서 1280×720 MJPG 30fps가 확인된 경우에만 다음과 같이 고정할 수 있습니다.

```bash
bash run.sh --format mjpg --width 1280 --height 720 --fps 30
```

YUYV 예시는 목록에서 해당 모드가 지원될 때 사용합니다.

```bash
bash run.sh --format yuyv --width 640 --height 480 --fps 30
```

기타 옵션:

```bash
bash run.sh --fullscreen --confidence 0.40 --nms 0.45
bash run.sh --dx-app /absolute/path/dx_app --model /absolute/path/YoloV5S.dxnn
```

## 화면 기능

- **AI Detection / A**: 사물 검출 켜기·끄기. `--preview`에서 켜면 최초 한 번 모델을 로드합니다.
- **Fullscreen / F**: 전체화면 전환.
- **Save / S**: 현재 검출 표시 영상을 `~/Pictures/uvc_dxm1/`에 JPEG로 저장.
- **Quit / Q / Esc / 창 X / Ctrl+C**: 종료.
- 하단: 선택된 카메라 모드, View FPS, AI 상태, 검출 개수, AI FPS, 추론 호출 시간.

하단의 카메라 모드 FPS는 요청한 입력 속도입니다. View FPS는 영상 수신·박스 그리기 루프 속도로 실제 GTK 그리기 FPS와는 다를 수 있습니다. AI FPS는 전처리·추론·후처리 처리율이며, Inference ms는 DX-RT `run()` 호출 시간입니다. 순수 NPU FPS 측정값이 아닙니다. GUI는 최신 프레임을 표시합니다.

## 오류가 날 때

### Permission denied / Device busy

```bash
id
ls -l /dev/video0 /dev/dxrt*
fuser -v /dev/video0
```

다른 카메라 앱을 종료하고, video 그룹이 없다면 아래 실행 후 로그아웃·로그인합니다.

```bash
sudo usermod -aG video "$USER"
```

DX-M1 권한은 기존 DX SDK 설치 시 제공된 udev 규칙으로 설정합니다. 장치의 영구적인 전체 권한 변경을 이 패키지가 수행하지는 않습니다.

### No module named dx_engine / common

DX Python 환경, `DEEPX_ROOT`, `--dx-app` 경로를 확인합니다. 실제 경로를 찾으려면:

```bash
find "$HOME" -type f -name yolo_postprocessor.py 2>/dev/null
find "$HOME" -type f -iname '*yolo*v5*s*.dxnn' 2>/dev/null
```

첫 결과가 `/home/orangepi/deepx/dx-all-suite/dx-runtime/dx_app/src/python_example/common/processors/yolo_postprocessor.py`라면:

```bash
export DEEPX_ROOT="$HOME/deepx/dx-all-suite"
bash run.sh
```

 이 패키지는 DX SDK/모델을 배포하거나 재설치하지 않습니다. `dx_engine` 이름의 임의 PyPI 패키지를 설치하는 대신 기존 SDK 설치 절차를 사용하세요.

### No module named gi / gi._gi / cairo

`install_deps.sh`를 실행했는지와 Python 버전을 확인합니다. 앱은 기존 가상환경 모듈을 우선하고 `/usr/lib/python3/dist-packages`를 검색 경로 마지막에 추가합니다. GTK draw용 python3-gi-cairo도 필요합니다.

### not-negotiated / No camera frame

```bash
v4l2-ctl -d /dev/video0 --list-formats-ext
gst-inspect-1.0 v4l2src
gst-inspect-1.0 jpegdec
gst-inspect-1.0 appsink
```

지원되는 해상도와 FPS를 사용하세요. 우선 `--preview`로 카메라만 확인한 후 AI를 켭니다. 필요하면 USB 케이블/포트/허브를 확인합니다. 영상 오류는 하단과 터미널에 표시되며 창을 닫고 원인을 수정한 뒤 재실행하세요. 자동 재접속은 하지 않습니다.

### 검출 결과가 없거나 후처리 shape 오류

표준 `YoloV5S.dxnn`과 DX-APP 버전 호환 여부를 확인하세요. 터미널에 모델 입력 정보와 최초 출력 shape가 기록됩니다. 다른 모델은 해당 모델용 전처리·후처리가 필요합니다. 문제 발생 시 실행 로그, `--list-formats-ext`, 사용 모델 경로, SDK 버전을 전달해 주세요.

## 검증 범위

개발 환경에서는 Python 문법, shell 문법, 지원 모드 파싱/선택, 파이프라인 구성, 입력 레이아웃, SDK 탐색, AI 실패 복구, 느린 AI 로딩 중 프레임 제출 테스트를 확인했습니다. OrangePi 보드, UVC 실영상, DX-M1 추론 및 실제 GUI 표시 테스트는 이 환경에서 수행하지 못했습니다. 최초 보드 실행 시 위 2→3→4 순서로 확인하세요.

```bash
python3 -m unittest discover -s tests -v
```

## 참고한 공식 구현

- DEEPX DX-APP: https://github.com/DEEPX-AI/dx_app
- DX-APP Python 예제: https://github.com/DEEPX-AI/dx_app/tree/main/src/python_example
- GStreamer appsink: https://gstreamer.freedesktop.org/documentation/app/appsink.html

공식 DX-APP 소스를 복사 배포하지 않고 보드에 설치된 모듈을 불러옵니다.
