ZEH100 + IDEA3588 RS-485 센서 읽기

1. 연결과 전원
IDEA3588 매뉴얼 6.16절의 RS-485 장치는 /dev/ttyS7입니다.
센서 2번 A -> 보드 A, 센서 3번 B -> 보드 B,
센서 4번 G -> 전원 음극 및 보드 RS-485 GND.
센서 1번 V에는 별도 12~30V DC 전원을 공급하세요.
보드의 A/B 단자는 통신 단자입니다. 센서 전원선을 연결하지 마세요.
센서 매뉴얼의 1~4번 단자 그룹을 사용합니다.

2. 설치 및 실행 (Ubuntu/Debian)
sudo apt install python3-serial
ls -l /dev/ttyS7
python3 zeh100_reader.py --port /dev/ttyS7

기본 통신 설정: 9600bps, 8N1, 주소 1.
매뉴얼은 9600bps와 주소 1을 명시하며 parity/stop bit는 명시하지 않습니다.
8N1으로 먼저 테스트하고 펌웨어 요구가 다르면 --parity N/E/O로 변경하세요.
BSP에서 포트가 다르게 할당되었으면 --port로 지정하세요.

권한 오류가 나면 해당 장치의 그룹을 확인하세요.
장치 그룹이 dialout인 경우:
sudo usermod -aG dialout "$USER"
로그아웃 후 다시 로그인해야 그룹 변경이 적용됩니다.
다른 시리얼 리더/com/minicom이 같은 포트를 사용하지 않게 종료하세요.

3. 예열 및 옵션
보통 예열: 3분. 기본값은 프로그램 시작부터 180초입니다.
첫 전원 투입 때 제조사 권고는 20분 이상입니다.
python3 zeh100_reader.py --warmup 1200
이미 전원을 넣고 충분히 예열된 경우:
python3 zeh100_reader.py --warmup 0
예열 중에도 값을 출력하지만 '예열 중' 표시를 붙입니다.
프로그램은 센서의 실제 전원 투입 시간을 알 수 없습니다.

python3 zeh100_reader.py --interval 2 --timeout 1.5 --address 0x01
python3 zeh100_reader.py --warmup 0 --once --debug
python3 zeh100_reader.py --jsonl records/zeh100_samples.jsonl
python3 zeh100_reader.py --self-test

--interval: 한 번 측정/실패 처리 후 대기 시간(초).
--debug: 콘솔에서도 송수신 HEX 표시.
--jsonl: 측정값과 경보/고장/예열 정보, 원시 프레임을 JSON Lines로 추가 저장.
로그는 기본적으로 스크립트 옆 zeh100_logs/zeh100.log에 저장하며
TX/RX와 측정값을 기록합니다. 5MiB 순환 로그, 백업 3개.
--log-dir로 변경할 수 있습니다.

4. 읽는 값
CO ppm, H2 ppm, VOC ppm, 온도 °C, 연기 경보 ON/OFF,
CO/H2/VOC/연기/온도 경보 및 CO/H2/VOC 고장.
연기는 수치형 농도 레지스터가 없으므로 경보만 표시합니다.
온도 = 응답 byte9 - 40. 상태 = byte10.
상태 0x41은 CO 경보 + H2 고장입니다.
경보가 없다는 표시는 '공기가 안전하다'는 판정이 아닙니다.
고장/예열 표시가 있으면 해당 측정값을 참고용으로 취급하세요.

5. 프로토콜과 오류 확인
요청: 01 03 00 01 00 04 15 C9
응답 예: 01 03 08 01 2C 00 00 00 64 41 41 08 66
문서 예의 결과: CO=300ppm, H2=0ppm, VOC=100ppm, 온도=25°C,
CO 경보 및 H2 고장.
CRC 표의 High/Low 제목과 예시 순서가 서로 다릅니다.
코드는 두 예시의 실제 계산 결과와 일치하는 Modbus CRC16 low-first 사용.
유효한 주소/길이/CRC 응답만 해석하고 분할 수신, 잡음, 요청 에코를 처리합니다.
0x83 Modbus 예외 응답은 별도로 표시합니다.
측정 읽기(03)만 전송하고 주소 변경(06), 교정 명령은 전송하지 않습니다.

기본값은 보드 BSP의 RS-485 방향 제어 설정을 그대로 사용합니다.
매뉴얼의 com 예제도 별도 방향 제어 설정 없이 /dev/ttyS7을 사용합니다.
응답이 없으면 전원, A/B/GND, 주소, 예열, UART 장치를 먼저 확인하세요.
커널 RS485/RTS 설정이 필요한 BSP라면:
python3 zeh100_reader.py --rs485-kernel --debug
송신 RTS 극성이 반대인 하드웨어에 한해서:
python3 zeh100_reader.py --rs485-kernel --rts-low --debug
이 옵션은 드라이버가 TIOCSRS485를 지원해야 합니다.
지원되지 않으면 오류를 출력하며 임의의 소프트웨어 RTS로 전환하지 않습니다.
직접 연결한 보드의 RS485 방향 제어/핀 할당은 BSP에 따라 확인이 필요합니다.

6. 검증 범위
첨부 문서 프레임의 CRC·값·상태 비트 해석과 모의 통신을 검증했습니다.
실제 IDEA3588/ZEH100 하드웨어에서는 실행 결과로 추가 확인해야 합니다.
센서 측정 정확도와 교정은 검증하지 않았습니다.
