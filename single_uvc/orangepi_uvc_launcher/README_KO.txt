OrangePi 5 Plus UVC + DX-M1 실행 및 Launcher 설치

1. 이 ZIP을 ~/nfs/single_uvc/에 저장합니다.
2. 다음 명령을 실행합니다. sudo는 사용하지 않습니다.

cd ~/nfs/single_uvc
unzip -o orangepi_uvc_launcher.zip
cd orangepi_uvc_launcher
bash install_orangepi_uvc_dxm1_launcher.sh

설치 대상 프로그램:
~/nfs/single_uvc/orangepi_uvc_dxm1

설치 스크립트는 실행 스크립트를 위 프로그램 폴더로 복사하고,
현재 사용자의 바탕화면과 앱 메뉴에 OrangePi UVC + DX-M1을 등록합니다.
프로그램, SDK, 모델, .compat_numpy는 기존 파일을 사용합니다.
바탕화면에서 실행 허용/신뢰 여부를 물으면 허용합니다.

터미널에서 직접 실행:
bash ~/nfs/single_uvc/orangepi_uvc_dxm1/run_orangepi_uvc_dxm1.sh

전체화면으로 실행:
bash ~/nfs/single_uvc/orangepi_uvc_dxm1/run_orangepi_uvc_dxm1.sh --fullscreen

고정 SDK: ~/nfs/dx-all-suite
Python: dx-runtime/venv-dx-runtime/bin/python3
모델: workspace/res/models/models-2_4_0/yolov5-s_640x640.dxnn
NumPy: 프로그램 폴더의 .compat_numpy
로그: 프로그램 폴더의 log/uvc_dxm1_날짜_시간_PID.log
Launcher는 별도 터미널 없이 실행합니다.

프로그램 폴더가 다른 경우 설치 명령의 첫 번째 인수로 전달할 수 있습니다.
bash install_orangepi_uvc_dxm1_launcher.sh /absolute/path/orangepi_uvc_dxm1

검증: 두 shell script의 bash 문법 검사를 통과했습니다.
실제 보드의 Launcher 등록/실행은 설치 후 확인해야 합니다.
