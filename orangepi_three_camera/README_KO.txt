OrangePi 5 Plus — Three Camera Dashboard

1. 설치 및 실행
압축 파일을 ~/nfs 에 저장한 경우:
  cd ~/nfs
  unzip -o orangepi_three_camera.zip
  cd orangepi_three_camera
  bash install_dependencies.sh
  bash run_orangepi_three_camera.sh

OrangePi의 X11 데스크톱에서 실행하세요. Wayland는 지원하지 않습니다.
데스크톱 해상도는 1920x1080 이상이어야 합니다. 화면 왼쪽 위의
1920x1080 영역을 사용하며 해상도를 변경하지 않습니다.
기존에 개별 실행한 카메라 앱은 종료한 뒤 실행하세요.

2. 배치 (전체 1920x1080)
상단 제어 바: x=0,    y=0,   width=1920, height=36
Single UVC:  x=0,    y=36,  width=960,  height=522
RGB_IR:      x=960,  y=36,  width=960,  height=522
Stereo:      x=0,    y=558, width=1920, height=522
각 앱의 네이티브 창을 배치하며 원래 앱의 버튼과 영상 기능을 사용합니다.
창 장식은 제거합니다. 영상 비율과 내부 레이아웃은 각 앱이 결정합니다.
앱의 최소 창 크기나 고정 영상 크기가 크면 일부 항목이 잘릴 수 있습니다.
이 경우 해당 앱의 화면 크기 대응 수정이 필요합니다.

3. 실행 스크립트 선택
Single UVC 기본 탐색 폴더:
  ~/nfs/single_uvc/orangepi_uvc_dxm1
  run_orangepi_uvc_dxm1.sh를 우선 선택합니다.
  해당 파일이 없으면 run*.sh가 하나인 경우 자동 선택합니다.
RGB_IR 기본:
  ~/nfs/rgb_ir/face_recognition/run_gui_face_recognition.sh
Stereo 기본:
  ~/nfs/stereo/run_xcg11860_stereo_depth_deepx_person_v1_3.sh

선택 가능한 스크립트가 없거나 여러 개면 파일 선택창을 표시합니다.
Single UVC는 이전에 정상 동작한 실행용 shell script를 선택하세요.
선택 경로는 camera_scripts.json에 저장됩니다.
선택을 다시 하려면 camera_scripts.json을 삭제한 뒤 실행하세요.
설치용 스크립트나 이 통합 실행 스크립트를 카메라 실행 파일로 선택하지 마세요.
각 실행 스크립트는 앱을 포그라운드로 실행해야 합니다.
setsid, daemon, 별도 터미널로 앱을 분리하는 스크립트는 지원하지 않습니다.

기존 앱의 카메라 자동 검색 및 모델 설정을 그대로 사용합니다.
Stereo는 정상 확인한 models-2_4_0/yolov5-s_640x640.dxnn 경로와
--device -1 --capture-fps 30 설정을 유지하세요.

4. 전체종료
상단 오른쪽의 '전체종료 / EXIT ALL'을 누르면 이 대시보드가 실행한
세 앱의 프로세스 그룹에 종료 신호를 보냅니다.
최대 5초 대기 후 남은 프로세스는 강제 종료합니다.
기존에 별도로 실행한 앱은 종료 대상으로 삼지 않습니다.
얼굴 이름 등록 등 추가 대화상자는 배치 대상으로 삼지 않습니다.

5. 로그
  orangepi_three_camera/log/날짜_시간/uvc.log
  orangepi_three_camera/log/날짜_시간/face.log
  orangepi_three_camera/log/날짜_시간/stereo.log
상단의 상태는 프로세스/창 존재 여부이며 카메라 프레임 수신 검사는 아닙니다.
창이 나타나지 않으면 가장 최근 로그 폴더를 확인하세요.
wmctrl -lp에 PID를 노출하는 일반 X11 앱을 대상으로 합니다.

6. 검증 범위
Python/shell 구문, 배치 계산, Linux 프로세스 그룹 식별 로직을 점검했습니다.
세 카메라 동시 실행, 실제 창 크기와 버튼 표시, DX-M1 동시 추론 성능은
OrangePi 보드에서 확인해야 합니다. Single UVC와 Stereo가 DX-M1을
동시에 사용하므로 개별 실행 때보다 FPS가 낮아질 수 있습니다.

7. 창 가림 수정 (2026-11-04)
배경과 제어 바를 WM 관리 창으로 변경하고 배경은 below, 제어 바는 above로 배치합니다.
wmctrl 상태 변경 요청은 한 번에 두 개 이하로 나눕니다.
대시보드 자체 로그: log/dashboard_날짜_시간_PID.log
재실행 전 기존 실행 터미널에서 Ctrl+C 또는 전체종료로 이전 대시보드를 종료하세요.
이번 수정은 창 제어 명령 단위 검증과 구문 검사까지 완료했으며 실제 X11 화면 확인은 필요합니다.
