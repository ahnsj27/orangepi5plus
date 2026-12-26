#!/usr/bin/env bash
set -euo pipefail
fail() { printf '[ERROR] %s\n' "$*" >&2; exit 1; }
[[ $EUID -ne 0 ]] || fail 'sudo 없이 orangepi 사용자로 실행하세요. 필요한 단계에서만 sudo를 사용합니다.'
BUNDLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$HOME/nfs/orangepi_sensor_web"
SENSOR_SCRIPT="$HOME/nfs/orangepi_four_dashboard/apps/three_sensor_monitor.py"
PORT=8000
NO_TUNNEL=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --sensor-script) [[ $# -ge 2 ]] || fail 'Missing sensor script'; SENSOR_SCRIPT="$2"; shift 2 ;;
        --port) [[ $# -ge 2 ]] || fail 'Missing port'; PORT="$2"; shift 2 ;;
        --no-tunnel) NO_TUNNEL=1; shift ;;
        -h|--help) echo "Usage: bash $0 [--sensor-script FILE] [--port 8000] [--no-tunnel]"; exit 0 ;;
        *) fail "Unknown option: $1" ;;
    esac
done
[[ "$PORT" =~ ^[0-9]+$ ]] || fail 'Port must be numeric'
PORT=$((10#$PORT))
(( PORT >= 1 && PORT <= 65535 )) || fail 'Port must be 1..65535'
command -v systemctl >/dev/null || fail 'systemd가 필요합니다.'
python3 "$BUNDLE_DIR/web_setup.py" --sensor-script "$SENSOR_SCRIPT" --verify-only
SENSOR_SCRIPT="$(realpath -- "$SENSOR_SCRIPT")"
# Detect an unrelated listener before installing or replacing anything.
OWN_PORT=''
if systemctl is-active --quiet orangepi-sensor-web.service && [[ -f "$APP_DIR/server_config.json" ]]; then
    OWN_PORT="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("port",""))' "$APP_DIR/server_config.json")"
fi
if [[ "$OWN_PORT" != "$PORT" ]]; then
    python3 - "$PORT" <<'PY'
import socket,sys
with socket.socket() as sock:
    try:
        sock.bind(('127.0.0.1',int(sys.argv[1])))
    except OSError as exc:
        raise SystemExit(f'포트 {sys.argv[1]} 사용 중: {exc}. --port 8001 등 다른 포트를 지정하세요.')
PY
fi
sudo apt-get update
sudo apt-get install -y python3-venv python3-tk python3-serial python3-pil.imagetk curl ca-certificates iproute2 fonts-noto-cjk
if [[ "$NO_TUNNEL" == 0 ]] && ! command -v cloudflared >/dev/null 2>&1; then
    ARCH="$(dpkg --print-architecture)"
    [[ "$ARCH" == arm64 || "$ARCH" == amd64 ]] || fail "Unsupported architecture: $ARCH"
    DEB_FILE="$(mktemp --suffix=.deb)"
    trap 'rm -f -- "${DEB_FILE:-}" "${UNIT_FILE:-}"' EXIT
    curl --fail --location --retry 3 --connect-timeout 20 --max-time 300 \
        -o "$DEB_FILE" "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-${ARCH}.deb"
    sudo dpkg -i "$DEB_FILE"
fi
mkdir -p "$APP_DIR/data" "$APP_DIR/log" "$APP_DIR/backups"
python3 -m venv "$APP_DIR/.venv"
"$APP_DIR/.venv/bin/python" -m pip install -r "$BUNDLE_DIR/requirements.txt"
for name in sensor_web.py web_page.html launch_web.py run_sensor_gui.py web_setup.py \
            run_orangepi_sensor_web.sh run_orangepi_sensor_monitor.sh check_orangepi_sensor_web.sh README_KO.txt requirements.txt; do
    if [[ "$(realpath -m -- "$BUNDLE_DIR/$name")" != "$(realpath -m -- "$APP_DIR/$name")" ]]; then
        cp -- "$BUNDLE_DIR/$name" "$APP_DIR/$name"
    fi
done
chmod +x "$APP_DIR/run_orangepi_sensor_web.sh" "$APP_DIR/run_orangepi_sensor_monitor.sh" "$APP_DIR/check_orangepi_sensor_web.sh"
UNIT_FILE="$(mktemp --suffix=.service)"
trap 'rm -f -- "${DEB_FILE:-}" "${UNIT_FILE:-}"' EXIT
OPTIONS=()
[[ "$NO_TUNNEL" == 0 ]] || OPTIONS+=(--no-tunnel)
python3 "$APP_DIR/web_setup.py" --app-dir "$APP_DIR" --sensor-script "$SENSOR_SCRIPT" \
    --port "$PORT" --user "$(id -un)" --unit-output "$UNIT_FILE" "${OPTIONS[@]}"
"$APP_DIR/.venv/bin/python" -m py_compile "$APP_DIR/sensor_web.py" "$APP_DIR/launch_web.py"
"$APP_DIR/.venv/bin/python" -c 'import fastapi,uvicorn; print("Web Python dependencies: OK")'
sudo systemd-analyze verify "$UNIT_FILE"
sudo install -m 0644 "$UNIT_FILE" /etc/systemd/system/orangepi-sensor-web.service
sudo systemctl daemon-reload
sudo systemctl enable orangepi-sensor-web.service
sudo systemctl restart orangepi-sensor-web.service
READY=0
for attempt in {1..20}; do
    if curl --fail --silent --max-time 2 "http://127.0.0.1:$PORT/api/health" > /dev/null; then READY=1; break; fi
    sleep 1
done
if [[ "$READY" != 1 ]]; then
    sudo journalctl -u orangepi-sensor-web.service -n 40 --no-pager
    fail '웹서버 시작 실패. 위 로그를 확인하세요.'
fi
printf '\n[OK] Local web: http://127.0.0.1:%s\n' "$PORT"
printf '[OK] Sensor source: %s\n' "$SENSOR_SCRIPT"
printf '[OK] JSON: %s/data/latest.json\n' "$APP_DIR"
echo '[OK] Service: orangepi-sensor-web.service (enabled at boot)'
echo '센서 GUI 파일과 시리얼 포트 설정은 변경하지 않았습니다.'
echo '센서 값 갱신은 기존 대시보드 또는 run_orangepi_sensor_monitor.sh로 시작하세요.'
curl --silent --show-error --max-time 3 "http://127.0.0.1:$PORT/api/tunnel" || true
echo
