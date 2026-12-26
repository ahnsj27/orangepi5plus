OrangePi 5 Plus Four Dashboard — 실제 단독 실행 코드 반영판
============================================================

화면: 좌상 스테레오+DX-M1 / 우상 RGB·IR 얼굴인식(RKNN)
      좌하 BMS / 우하 ZEH100·ZPHS01C·ZCE04B
1920x1080 이상 X11 데스크톱에서 실행하세요. Wayland는 지원하지 않습니다.

이번 변경
---------
사용자가 제공한 run_xcg11860_stereo_depth_deepx_person_v1_3.sh와
xcg11860_stereo_depth_deepx_person_v1_2.py를 스테레오 기준으로 사용합니다.
기존 MEC용 v2 스테레오 앱/runner와 모델 자동 검색기는 더 이상 사용하지 않습니다.

실제 구성:
  스테레오 원본 폴더: ~/nfs/stereo
  보정: 원본 폴더의 stereo_calibration.yml
  모델: SDK/workspace/res/models/models-2_3_0/YoloV5S.dxnn
  설정: SDK/dx-runtime/dx_app/src/python_example/object_detection/yolov5s/config.json
  Python: SDK/dx-runtime/venv-dx-runtime/bin/python
  SDK: DX_SDK_ROOT 또는 DX_ROOT 지정값, 없으면 ~/nfs/dx-all-suite
       (경로가 없으면 ~/nfs/deepx/dx-all-suite 사용)
  카메라 자동 선택: --device -1
  처리: process-scale 0.5, num-disparities 96, block-size 5,
        skip 1, detect-skip 1, person-score 0.30
  기본 캡처: 3840x1080, 15 FPS (첨부 Python의 기본값)

스테레오의 추론/보정/깊이 계산/장치 검색 함수와 클래스는 첨부 원본과 같습니다.
영상 표시만 대시보드의 Tk 뷰에 연결하며 종횡비를 유지합니다.
DX_ROOT의 기존 radxa 사용자 고정값은 실행 shell에서 지정한 SDK 경로를 사용합니다.
Q/Esc 종료, R 측정점 해제, S 좌우 입력 전환 키는 영상을 클릭한 뒤 사용하세요.
스테레오 입력 좌우 순서는 유지합니다. 표시 사본은 얼굴 영상과 방향을 맞추기 위해 수평 반전합니다.

얼굴인식은 앞서 정상 확인한 apps/face_gui_rknn_demo.py를 유지합니다.
원본 폴더의 run_gui_face_recognition.sh를 기반으로 가상환경 활성화와
RGB=2/IR=0, retinaface 480x640, auraface nchw/bgr/none 옵션을 재사용합니다.
원본 얼굴 앱/실행 shell/모델/등록 DB는 덮어쓰지 않습니다.
DB는 원본 폴더의 faces_db.npz를 사용합니다.

업데이트 (기존 설정 유지)
-------------------------
개별 프로그램과 대시보드를 종료하고 실행하세요.
  cd ~/nfs
  tar --exclude='orangepi_four_dashboard/dashboard_config.json' \
      -xzf ~/Downloads/orangepi_four_dashboard.tar.gz
  cd orangepi_four_dashboard
  ./run_orangepi_four_dashboard.sh --check
  ./run_orangepi_four_dashboard.sh
다운로드 경로가 다르면 압축 경로를 변경하세요.
기존 폴더의 v2 스테레오 파일이 남아 있어도 이번 실행기는 사용하지 않습니다.

신규 설치는 --exclude 없이 ~/nfs에 압축을 풀면 됩니다.
기본 config의 stereo.directory는 ~/nfs/stereo,
face.directory는 ~/nfs/rgb_ir/face_recognition 입니다.
BMS/센서는 ~/nfs 내의 기존 단독 실행 파일 쌍을 자동 검색합니다.
후보가 여러 개면 dashboard_config.json의 directory에 원본 폴더를 지정하세요.

필요 시 설치:
  sudo apt install -y python3-tk python3-pil python3-pil.imagetk libx11-6 fonts-noto-cjk
DX 가상환경에도 tkinter/Pillow/ImageTk를 import할 수 있어야 합니다.
RKNN/PyQt5/시리얼 드라이버는 단독 실행과 같은 환경을 사용합니다.
sudo로 대시보드를 실행하지 마세요.

설정 / 옵션
-----------
각 역할의 args는 옵션 문자열 배열입니다. 실행 기본값 뒤에 전달됩니다.
  stereo 예: ["--device", "4", "--capture-fps", "15"]
  bms 예: ["--port", "/dev/ttyUSB0", "--baud", "9600"]
  sensor 기본: ["--autoconnect"]
BMS 기본 포트는 /dev/ttyUSB0입니다. 실제 단독 실행 포트에 맞추세요.

스테레오 리소스 경로는 실행 전 환경변수로 지정할 수 있습니다:
  DX_SDK_ROOT, DX_PYTHON, DX_MODEL, DX_CONFIG, STEREO_CALIBRATION
예: DX_SDK_ROOT="$HOME/nfs/deepx/dx-all-suite" ./run_orangepi_four_dashboard.sh
모델/보정/SDK 경로를 바꾸려면 이 환경변수를 사용하세요.
모델명을 바꾸거나 PPU 모델로 자동 대체하지 않습니다.

--check는 대시보드 설정/원본 폴더를 확인하며 실제 장치를 열지 않습니다.
스테레오 리소스와 DX import를 별도로 점검하려면:
  ORANGEPI_DASH_LIB="$PWD" \
  ORANGEPI_ORIGINAL_DIR="$HOME/nfs/stereo" \
  ORANGEPI_DASH_APP="$PWD/apps/xcg11860_stereo_depth_deepx_person_v1_2.py" \
  bash runners/run_xcg11860_stereo_depth_deepx_person_v1_3.sh --check
이 점검도 카메라와 NPU 엔진을 열지 않습니다.

버튼
----
전체화면: 선택한 프로세스를 유지하고 나머지 3개를 종료합니다.
2x2 화면: 종료된 프로그램을 다시 실행합니다. 재실행 앱의 임시 상태는 초기화됩니다.
전체종료: 이 대시보드가 시작한 프로세스 그룹을 종료합니다.
종료가 지연되면 최대 6초 후 강제 종료합니다.
오류로 종료된 앱은 무한 재실행하지 않습니다. 2x2 버튼으로 재시도할 수 있습니다.

화면만 시험: ./run_orangepi_four_dashboard.sh --demo
Launcher 설치: bash install_orangepi_four_dashboard_launcher.sh
로그: log/stereo.log, log/face.log, log/bms.log, log/sensor.log

센서 JSON 기본 경로: ~/nfs/orangepi_sensor_web/data/latest.json
기존 웹서버와 경로가 다르면 SENSOR_JSON 환경변수로 실제 경로를 지정하세요.
외부 URL/예열 표시는 기존 센서 코드 동작을 유지합니다.

검증 범위
---------
22개 회귀 테스트, Python/Shell 문법 검사, 첨부 스테레오 원본과 모든 클래스/
main 이외 함수 일치 검사를 통과했습니다. SDK Python stub으로 실제 runner의
모델·보정·처리 옵션·추가 인자·PYTHONPATH 전달도 확인했습니다.
이 환경에는 실제 X11 서버/카메라/NPU/시리얼 장치가 없어 화면 표시와
4개 프로그램 동시 구동은 OrangePi 보드에서 확인이 필요합니다.
모델/보정 파일/SDK는 이 압축에 포함하지 않습니다.

RGB/IR 번호 충돌 수정
--------------------
얼굴 앱 시작 시 face_cameras.py가 sysfs 이름/USB ID와 V4L2 QUERYCAP으로
RGB CAMERA / IR CAMERA 캡처 노드를 구분합니다. 영상을 열지 않고 조회합니다.
원본 shell의 RGB=2/IR=0이 현재 장치와 다르면 감지된 번호로 변경하며
원본 shell은 수정하지 않습니다. 버튼 라벨과 실제 영상 장치를 함께 갱신합니다.
XCG11860 (USB 1bcf:0b15 또는 stereo/XCG11860 이름), 메타데이터 노드는 제외합니다.
정확한 장치 이름이 없으면 지정된 번호가 유효한지 검증하며, 스테레오 번호를
얼굴 카메라로 사용하는 경우 오류를 표시합니다. 다른 RGB/IR 후보가 여럿이면
임의로 선택하지 않고 --rgb-camera/--ir-camera로 지정하도록 안내합니다.
실제 장치 목록 출력:
  cd ~/nfs/orangepi_four_dashboard
  python3 face_cameras.py
로그의 [CAMERA] RGB=... IR=... START=... 에서 최종 연결을 확인하세요.
얼굴 인식 모델/전처리/DB와 스테레오 추론 설정은 이번 변경에서 유지했습니다.
22개 회귀 테스트와 문법 검사를 통과했으며 실제 전환은 보드 확인이 필요합니다.

스테레오 화면 모드 / 방향 수정
-----------------------------
스테레오 영상 위 RGB ONLY / RGB & DEPTH 버튼은 표시 방식만 전환합니다.
기본값은 RGB & DEPTH이며 선택된 버튼은 녹색으로 표시됩니다.
RGB ONLY: 컬러 영상을 크게 표시하며, 깊이 계산과 사람 인식을 계속 수행합니다.
RGB & DEPTH: 컬러 영상과 시차 컬러맵을 나란히 표시합니다.
두 모드 모두 중심점 거리(Center Z), 사람 거리(Person ... Z), 클릭한 점의
거리(Z=...)를 표시합니다. 깊이 계산의 skip 값은 기존 설정을 유지합니다.
전환 시 카메라와 NPU 엔진은 유지하고 깊이 캐시/이전 측정점을 초기화합니다.
다음 프레임에서 새 깊이를 계산합니다.

좌우 방향은 stereo_display.py에서 표시 사본만 수평 반전합니다.
원본 좌우 입력/보정/깊이 계산/AI 입력에는 반전을 적용하지 않습니다.
RGB, 깊이/시차 맵, 그레이 맵, 사람 검출 좌표를 함께 반전한 후
박스와 글자를 그려서 텍스트는 읽을 수 있고 거리 측정 위치도 일치합니다.
RGB & DEPTH 모드에서는 각 패널 내부만 반전하며 패널 순서는 유지합니다.
필요 시 STEREO_DISPLAY_MIRROR=0으로 표시 반전을 끌 수 있습니다.
영상 클릭 후 V=RGB ONLY, D=RGB & DEPTH, Tab=전환도 사용할 수 있습니다.

22개 회귀 테스트 및 문법 검사 통과. 합성 프레임으로 RGB ONLY와
RGB & DEPTH 모두 깊이 계산/사람·중심 거리 출력, 모드별 영상 크기,
미러링 후 깊이 픽셀/검출 좌표 정합과 원본 입력 보존을 검증했습니다.
실제 카메라 영상의 방향과 GUI 표시는 보드에서 확인하세요.
