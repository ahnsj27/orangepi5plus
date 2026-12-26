RGB_IR 설정 패널 표시 수정

기존 대시보드에서 전체종료를 누른 뒤 설치하세요.
  cd ~/nfs
  unzip -o rgb_ir_layout_fix.zip
  cd rgb_ir_layout_fix
  bash install_rgb_ir_layout_fix.sh
  cd ~/nfs/orangepi_three_camera
  bash run_orangepi_three_camera.sh

기본 수정 파일:
~/nfs/rgb_ir/face_recognition/face_gui_rknn_demo.py

영상 QLabel의 최소 크기 증가를 방지하고 영상 비율을 유지해 축소합니다.
설정 패널은 우측 240픽셀을 확보하고 글자와 간격을 조정합니다.
화면 높이가 부족한 경우 설정 패널에 세로 스크롤이 표시됩니다.
현재 파일은 .bak_layout_날짜_시간 형식으로 자동 백업됩니다.
지원하는 코드 패턴이 일치하지 않으면 파일을 수정하지 않고 중단합니다.
카메라 선택, IR LED, 얼굴 등록, AI 추론 관련 코드는 변경하지 않습니다.
기존 대시보드 패키지를 교체할 필요는 없습니다.

다른 위치에 설치한 경우:
  bash install_rgb_ir_layout_fix.sh /absolute/path/face_gui_rknn_demo.py

검증: 실제 39665바이트 GUI 소스에 적용, 구문 검사, 중복 적용,
지원하지 않는 소스의 변경 거부를 확인했습니다.
카메라와 Qt GUI의 실제 출력 확인은 OrangePi에서 필요합니다.
