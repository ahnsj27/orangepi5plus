#!/usr/bin/env bash
set -u
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PORT="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("port",8000))' "$APP_DIR/server_config.json")" || exit 1
echo '[Network]'
ip -br addr
ip route get 1.1.1.1 || true
echo '[Service]'
systemctl --no-pager --full status orangepi-sensor-web.service || true
echo '[Health]'
curl --fail --silent --show-error --max-time 5 "http://127.0.0.1:$PORT/api/health"
echo
echo '[External URL]'
curl --fail --silent --show-error --max-time 5 "http://127.0.0.1:$PORT/api/tunnel"
echo
echo '[Recent logs]'
journalctl -u orangepi-sensor-web.service -n 35 --no-pager
