OrangePi 5 Plus + XCG1200 RGB/IR 수정본 (2026-11-04)

1. 설치
카메라 앱을 종료한 뒤 기존 face_recognition 폴더에 ZIP의 내용을 덮어씁니다.
models/ 및 faces_db.npz는 포함하지 않으며 기존 것을 사용합니다.
기존 코드 3개와 새 xcg1200_camera.py가 같은 폴더에 있어야 합니다.

cd ~/nfs/rgb_ir/face_recognition
tar -czf "xcg1200_before_fix_$(date +%Y%m%d_%H%M%S).tar.gz" face_gui_rknn_demo.py run_gui_face_recognition.sh install_face_recognition_launcher.sh
unzip -o ~/Downloads/orangepi_xcg1200_fix.zip -d .
chmod +x run_gui_face_recognition.sh install_face_recognition_launcher.sh

ZIP 다운로드 위치가 다르면 위 경로를 실제 위치로 변경하세요.
필요시: sudo apt install v4l-utils
기존 RKNN/OpenCV/PyQt 가상환경 및 모델 파일을 그대로 사용합니다.

2. 검색 결과 확인 (영상 스트리밍/LED 변경 없음)
./run_gui_face_recognition.sh --list-cameras

필터: USB VID:PID=0bda:2719 + USB product 이름 완전 일치 + uvcvideo
      + 해당 노드의 single-planar video capture/streaming 기능.
metadata 전용 노드, 2093(1bcf:2ccb), 다른 이름/ID의 카메라는 선택하지 않습니다.
실제 영상 노드는 VIDIOC_QUERYCAP으로 확인하며 짝수 번호라고 가정하지 않습니다.
USB ID만 같은 경우에도 이름이 다르면 제외합니다.
역할별 후보가 없거나 둘 이상이면 임의 선택하지 않고 종료합니다.
명시적 --rgb-camera/--ir-camera/--camera 숫자도 동일한 검증을 거칩니다.
USB 재연결 중 노드가 변경되면 앱을 종료하고 다시 실행해 검색하세요.
동일 ID/이름을 그대로 복제하는 하드웨어까지 모델명으로 식별할 수는 없습니다.
동일 XCG1200 여러 세트를 연결하면 검증된 번호를 명시해야 합니다.

현재 제공한 목록 기준 예상 선택 (영상 캡처 기능이 확인되는 경우):
RGB = IR USB Camera = /dev/video2 (0bda:2719)
IR  = USB IRCamera  = /dev/video4 (0bda:2719)
제외: 2093 = /dev/video0,1 (1bcf:2ccb)
제외: /dev/video3,5가 metadata 전용 노드인 경우.
번호 변경 시 이름과 USB ID로 새 번호를 찾습니다.

이름만으로 컬러/IR 센서 자체를 확정할 수는 없습니다.
위 RGB 지정은 기존 RGB=2가 연결된 장치 이름에 근거했습니다.
실제 영상을 보고 반대라면 아래처럼 이름을 바꿔 실행하세요:
./run_gui_face_recognition.sh --rgb-name 'USB IRCamera' --ir-name 'IR USB Camera'
이 설정을 런처에서도 유지하려면 run_gui_face_recognition.sh 상단
XCG1200_RGB_NAME / XCG1200_IR_NAME의 기본 이름을 서로 바꾸세요.

3. LED OFF 설정만 확인 (RKNN/GUI 로드 없음)
./run_gui_face_recognition.sh --check-led-off

두 장치의 backlight_compensation=0을 설정하고 다시 읽습니다.
기존 코드에서 사용한 제어만 유지했으며 제조사 LED 사양은 제공되지 않았습니다.
이는 '제어값 확인'이며 물리 LED 소등을 센서로 측정한 것이 아닙니다.
RGB 표시등/화이트 조명/IR 조명 중 어떤 LED가 이 제어에 연결되는지는
실물에서 확인해야 합니다. 펌웨어가 스트리밍 표시 LED를 자동으로 켜는 경우
backlight_compensation만으로는 해당 표시 LED를 끌 수 없을 수 있습니다.

0이 실제 ON, 1이 OFF로 동작하는 것이 확인된 경우에만:
./run_gui_face_recognition.sh --check-led-off --led-off-value 1 --led-on-value 0
./run_gui_face_recognition.sh --led-off-value 1 --led-on-value 0
런처에도 적용하려면 실행 스크립트 상단 LED OFF/ON 기본값을 바꾸세요.
두 장치의 극성이 서로 다르거나 제어가 지원되지 않으면 추가 펌웨어 정보가 필요합니다.

OFF 설정/읽기 실패 시 GUI 스트리밍 시작을 중단하고 오류를 출력합니다.
권한 오류면: id / ls -l /dev/video* 를 확인하고 video 그룹 설정 후 재로그인하세요.
앱 시작 전 두 장치를 OFF 처리하고, 영상 포맷 설정 후 및 첫 프레임 후 OFF를 재적용합니다.
카메라 전환 시 두 장치를 OFF 처리하며, 정상 종료에도 OFF를 시도합니다.
LED 버튼 명령은 영상 worker에서 직렬 처리합니다.
강제 종료/전원 인가 직후의 펌웨어 기본 LED 상태는 앱이 보장하지 못합니다.

4. GUI 실행 및 런처 갱신
./run_gui_face_recognition.sh
./install_face_recognition_launcher.sh

기본 RGB 시작, --start-mode ir 지정 시 IR 시작.
가상환경 기본 경로: $HOME/venv-rknn-gui
다른 환경 사용 예: XCG1200_VENV=/path/to/venv ./run_gui_face_recognition.sh
런처는 진단 오류를 볼 수 있도록 Terminal=true로 설정됩니다.

5. 보드에서 확인할 항목
- 2093이 연결된 상태에서도 RGB/IR 두 영상만 선택되는지
- USB 연결 순서 변경 후 새 /dev/video 번호가 출력되는지
- RGB/IR 전환 영상과 실제 센서 역할이 일치하는지
- 최초 실행/전환/종료 후 실제 LED가 꺼지는지
- LED 버튼 ON/OFF 및 얼굴 등록/판독이 정상인지

검증 범위:
호스트에서 검색/중복/오선택 차단/LED readback/worker 초기화 회귀 테스트,
Python 컴파일, bash 구문 검사를 수행합니다.
OrangePi/RKNN 및 카메라 실물 동작은 이 환경에서 시험하지 못했습니다.
첨부 로그의 NCHW→NHWC 경고는 이번 USB 검색/LED 문제와 별개이며,
이미 동작하던 인식 모델의 전처리 설정은 유지했습니다.

테스트 재실행:
python3 -m unittest discover -s tests -v
