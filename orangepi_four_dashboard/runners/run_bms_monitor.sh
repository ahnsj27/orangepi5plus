#!/usr/bin/env bash
# bms_monitor.py와 같은 폴더에 저장하세요.
# 기본 실행: ./run_bms_monitor.sh
# 옵션 예시: ./run_bms_monitor.sh --port /dev/ttyUSB1 --baud 9600
# 데모 실행: ./run_bms_monitor.sh --demo
set -euo pipefail
export PYTHONPATH="${ORANGEPI_DASH_LIB:?}:${ORANGEPI_ORIGINAL_DIR:?}${PYTHONPATH:+:${PYTHONPATH}}"

BMS_DIR="${ORANGEPI_ORIGINAL_DIR:?Original application directory is required}"
BMS_APP="${ORANGEPI_DASH_APP:?}"

if [[ ! -f "$BMS_APP" ]]; then
    printf '오류: Python 파일이 없습니다: %s\n스크립트와 bms_monitor.py를 같은 폴더에 저장하세요.\n' "$BMS_APP" >&2
    exit 1
fi

cd -- "$BMS_DIR"
exec /usr/bin/python3 -u "$BMS_APP" --port /dev/ttyUSB0 --baud 9600 "$@"
