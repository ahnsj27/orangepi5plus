OrangePi 5 Plus 센서 웹 설치/연동 패키지
======================================

대상: Ubuntu 22.04 / Debian 12, arm64, systemd 환경.
이전 MEC sensor_web_lt7 원본을 OrangePi 경로와 현재 센서 JSON 형식에 맞게 수정했습니다.
첨부된 latest.json 샘플은 examples/latest.sample.json으로만 보관합니다.
실제 data/latest.json 또는 collector.lock 파일은 패키지에 넣지 않아 덮어쓰지 않습니다.

설치
----
최신 OrangePi Four Dashboard가 ~/nfs/orangepi_four_dashboard에 있어야 합니다.
현재 정상 동작 중인 센서 GUI/시리얼 통신 코드를 덮어쓰지 않습니다.

다운로드한 압축을 ~/nfs에 저장한 경우:
  cd ~/nfs
  tar -xzf orangepi_sensor_web.tar.gz
  cd orangepi_sensor_web
  bash install_orangepi_sensor_web.sh

installer 자체에 sudo를 붙이지 마세요. 패키지/서비스 설치 단계에서 sudo를 요청합니다.
OrangePi 보드에 직접 접속한 터미널에서 실행합니다. 이 파일만 다운로드했다고
보드의 패키지와 서비스가 설치되는 것은 아닙니다.

설치되는 항목:
  apt: python3-venv, python3-tk, python3-serial, python3-pil.imagetk,
       curl, ca-certificates, iproute2, fonts-noto-cjk
  전용 .venv: FastAPI, Uvicorn 및 해당 의존성 (시스템 Python/AI 가상환경과 분리)
  cloudflared: 없을 때 공식 GitHub의 현재 arm64 .deb 설치 (amd64도 지원)
  서비스: orangepi-sensor-web.service, 부팅 시 자동 시작
  설정: ~/nfs/orangepi_sensor_web/server_config.json
  서버: 127.0.0.1:8000
  센서 JSON: ~/nfs/orangepi_sensor_web/data/latest.json
  URL 상태: 같은 data 폴더의 web_tunnel.json

다른 포트를 사용하려면:
  bash install_orangepi_sensor_web.sh --port 8001
다른 서비스가 8000을 쓰면 종료하지 않고 다른 포트를 지정하도록 안내합니다.
기존 MEC/다른 sensor-web 서비스를 임의로 중단하거나 삭제하지 않습니다.
외부 터널 없이 로컬 서버만 설치:
  bash install_orangepi_sensor_web.sh --no-tunnel
센서 스크립트 경로가 다른 경우:
  bash install_orangepi_sensor_web.sh --sensor-script /실제/경로/three_sensor_monitor.py
이 경우에도 최신 orangepi_snapshot 기반 JSON 연동이 있어야 합니다.
설치 스크립트는 파일/JSON 연동을 확인한 뒤 패키지 설치를 시작합니다.

실행/확인
---------
센서 수집은 기존 방식 그대로 대시보드를 실행하면 됩니다.
  cd ~/nfs/orangepi_four_dashboard
  ./run_orangepi_four_dashboard.sh

웹서버는 시리얼 포트를 열지 않습니다. GUI가 저장한 JSON만 읽습니다.
웹서버를 부팅 시 자동 실행해도 센서 수집 GUI가 자동으로 실행되지는 않습니다.
GUI를 종료하면 웹 페이지에 "센서 수집 종료 · 마지막 저장값"으로 표시됩니다.
웹 갱신: 2초. 수집 JSON이 10초 이상 오래되면 갱신 중단으로 표시합니다.

보드의 브라우저:
  http://127.0.0.1:8000
외부 접속 주소:
  curl -s http://127.0.0.1:8000/api/tunnel
주소 생성에는 시간이 걸릴 수 있습니다. state=connected 확인 후 접속하세요.
터널이 연결되면 기존 센서 GUI 상단에도 외부 주소가 표시됩니다.
기존 GUI가 같은 data/latest.json 경로를 쓰는 구성이어야 합니다.
포트를 변경했다면 위 URL에서도 해당 포트를 사용하세요.
Quick Tunnel 주소는 터널을 새로 만들 때 변경될 수 있습니다.
TinyURL 단축 기능은 포함하지 않습니다.

독립 센서 GUI 실행
------------------
대시보드를 먼저 종료하고 다음을 실행하세요.
  cd ~/nfs/orangepi_sensor_web
  ./run_orangepi_sensor_monitor.sh
현재 대시보드의 동일 센서 Python 파일을 별도 창으로 실행하며,
대시보드 설정 파일의 sensor.args도 재사용합니다.
대시보드와 독립 센서 GUI를 동시에 실행하지 마세요. 동일 JSON collector lock을
사용하여 센서 포트의 중복 수집을 방지합니다.
기존 ~/nfs/winsen/three_sensor_monitor 프로그램을 직접 실행하는 대신,
위 wrapper로 실행하면 동일 JSON/외부 URL 연동을 유지할 수 있습니다.

수동 웹 실행 / 관리
-------------------
서비스가 이미 실행 중이면 별도 서버를 추가로 실행할 필요가 없습니다.
수동 실행을 원할 때:
  sudo systemctl stop orangepi-sensor-web.service
  cd ~/nfs/orangepi_sensor_web
  ./run_orangepi_sensor_web.sh
자동 실행 복귀:
  sudo systemctl start orangepi-sensor-web.service
재시작: sudo systemctl restart orangepi-sensor-web.service
중지: sudo systemctl stop orangepi-sensor-web.service
부팅 자동 실행 해제: sudo systemctl disable --now orangepi-sensor-web.service

진단:
  bash ~/nfs/orangepi_sensor_web/check_orangepi_sensor_web.sh
로그:
  journalctl -u orangepi-sensor-web.service -n 80 --no-pager
  ~/nfs/orangepi_sensor_web/log/cloudflared.log
서비스가 실행돼도 외부 URL이 생성되지 않으면 /api/tunnel 상태와 cloudflared 로그를
확인하세요. 로컬 웹/데이터 수집과 인터넷 터널 연결은 별도로 확인할 수 있습니다.

검증
----
11개 회귀 테스트를 통과했습니다. 실제 FastAPI/Uvicorn 환경에서 API, 업로드 JSON 스키마, 중지/지연/미수신 구분,
외부 URL 상태 기록, 터널 자식 프로세스 시작/종료, 설정/서비스 생성,
GUI 코드 보존을 테스트했습니다. 테스트용 터널 프로세스는 인터넷에 연결하지 않습니다.
실제 로컬 HTTP 서버 응답과 systemd-analyze 서비스 파일 검증도 통과했습니다.
Python/Shell/웹 JavaScript 문법을 검사했습니다.
실제 OrangePi apt 설치/부팅 서비스/인터넷 터널은 보드에서 확인이 필요합니다.

근거 원본
---------
MEC: mec_sensor_web_lt7.zip (이전 작업의 최신 원본)
데이터 형식: 사용자가 첨부한 orangepi_sensor_web/data/latest.json
Cloudflare 배포/Quick Tunnel 문서:
https://developers.cloudflare.com/tunnel/downloads/
https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/
