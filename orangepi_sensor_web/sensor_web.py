#!/usr/bin/env python3
"""Read-only Winsen JSON web viewer. Install: python3 -m pip install fastapi uvicorn
Run: python3 sensor_web.py (localhost:8000 + automatic Quick Tunnel).
Ctrl+C stops both. --no-tunnel disables external sharing.
Override input with --json PATH. Keep the sensor GUI running to update its JSON.
"""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import logging
from logging.handlers import RotatingFileHandler
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

DATA_FILE = Path(os.environ.get('SENSOR_JSON', str(
    Path.home() / 'nfs/orangepi_sensor_web/data/latest.json'))).expanduser()
STALE_SECONDS = 10.0
TUNNEL_ENABLED = True
SERVER_PORT = 8000
TUNNEL = None


class TunnelManager:
    """Own one Quick Tunnel subprocess and publish a short-lived status file."""
    URL_RE = re.compile(r'https://[a-z0-9]+(?:-[a-z0-9]+)*\.trycloudflare\.com\b')

    def __init__(self, status_file, port):
        self.path = Path(status_file)
        self.port = port
        self.guard = threading.Lock()
        self.stop_event = threading.Event()
        self.process = None
        self.worker = None
        self.lock_file = None
        self.state = {'state': 'starting', 'url': '', 'message': '외부 주소 생성 중'}
        self.logger = logging.getLogger('sensor-tunnel-' + str(id(self)))
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        log_dir = self.path.parent.parent / 'log'
        log_dir.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(log_dir / 'cloudflared.log',
                                      maxBytes=2_000_000, backupCount=2, encoding='utf-8')
        self.logger.addHandler(handler)

    def snapshot(self):
        with self.guard:
            return dict(self.state)

    def publish(self, state=None, url=None, message=None):
        with self.guard:
            for key, value in [('state', state), ('url', url), ('message', message)]:
                if value is not None:
                    self.state[key] = value
            self.state['updated_at'] = datetime.now(timezone.utc).isoformat()
            data = dict(self.state)
            temp = self.path.with_name(self.path.name + '.' + str(os.getpid()) + '.tmp')
            try:
                temp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
                temp.replace(self.path)
            except OSError as exc:
                self.logger.error('Status write failed: %s', exc)
        return data

    def start(self):
        import fcntl
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_file = self.path.with_suffix('.lock').open('a')
        try:
            fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.lock_file.close()
            self.lock_file = None
            for handler in list(self.logger.handlers):
                handler.close()
                self.logger.removeHandler(handler)
            raise RuntimeError('같은 센서 데이터 폴더의 웹서버/터널이 이미 실행 중입니다.')
        self.publish()
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()

    def read_output(self, process):
        for line in process.stdout:
            self.logger.info(line.rstrip())
            print(line.rstrip(), flush=True)
            if self.stop_event.is_set():
                continue
            match = self.URL_RE.search(line)
            if match:
                self.publish('connecting', match.group(0), '주소 생성됨 · 터널 연결 중')
                print('외부 접속 주소:', match.group(0), flush=True)
            if 'Registered tunnel connection' in line:
                self.publish('connected', message='외부 터널 연결됨')
            elif ('Unregistered tunnel connection' in line or
                  'failed to serve tunnel connection' in line.lower()):
                self.publish('reconnecting', message='터널 재연결 중')

    def run(self):
        while not self.stop_event.is_set():
            binary = shutil.which('cloudflared')
            if binary is None:
                self.publish('missing', '', 'cloudflared 설치 필요')
                self.stop_event.wait(5)
                continue
            self.publish('starting', '', '외부 주소 생성 중')
            try:
                # Keep the verified Quick Tunnel command; never use a shell.
                process = subprocess.Popen(
                    [binary, 'tunnel', '--protocol', os.environ.get('TUNNEL_PROTOCOL', 'http2'), '--url', 'http://127.0.0.1:' + str(self.port)],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding='utf-8', errors='replace', bufsize=1)
                self.process = process
                reader = threading.Thread(target=self.read_output, args=(process,), daemon=True)
                reader.start()
                while process.poll() is None:
                    if self.stop_event.wait(1):
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                        break
                    self.publish()
                reader.join(timeout=2)
                process.stdout.close()
                self.process = None
                if not self.stop_event.is_set():
                    self.publish('retrying', '', '터널 종료 · 5초 후 재시도')
            except OSError as exc:
                self.logger.error('cloudflared launch failed: %s', exc)
                self.publish('error', '', '터널 실행 실패 · 로그 확인')
            self.stop_event.wait(5)

    def stop(self):
        self.stop_event.set()
        if self.worker is not None:
            self.worker.join(timeout=10)
        self.publish('stopped', '', '웹서버 종료')
        if self.lock_file is not None:
            self.lock_file.close()
        for handler in list(self.logger.handlers):
            handler.close()
            self.logger.removeHandler(handler)


@asynccontextmanager
async def lifespan(application):
    global TUNNEL
    if TUNNEL_ENABLED:
        TUNNEL = TunnelManager(DATA_FILE.parent / 'web_tunnel.json', SERVER_PORT)
        TUNNEL.start()
    try:
        yield
    finally:
        if TUNNEL is not None:
            TUNNEL.stop()
            TUNNEL = None


app = FastAPI(title='Sensor monitor', docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


def read_snapshot():
    try:
        if DATA_FILE.stat().st_size > 2_000_000:
            raise ValueError('JSON file too large')
        data = json.loads(DATA_FILE.read_text(encoding='utf-8'),
                          parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
        if not isinstance(data, dict) or not isinstance(data.get('sensors'), list):
            raise ValueError('Invalid snapshot schema')
        stamp = datetime.fromisoformat(data['timestamp'].replace('Z', '+00:00'))
        if stamp.tzinfo is None:
            raise ValueError('Timestamp must include timezone')
        age = (datetime.now(timezone.utc) - stamp).total_seconds()
        state = ('stopped' if data.get('phase') == 'stopped' else
                 'clock_error' if age < -5 else
                 'stale' if age > STALE_SECONDS else
                 'scanning' if data.get('phase') == 'scanning' else 'updating')
        return data, {'state': state, 'timestamp': data['timestamp'],
                      'age_s': round(age, 1), 'simulated': bool(data.get('simulated'))}
    except FileNotFoundError:
        return None, {'state': 'waiting_for_file'}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None, {'state': 'unreadable_data'}


@app.get('/api/tunnel')
def tunnel_status():
    status = TUNNEL.snapshot() if TUNNEL is not None else {
        'state': 'disabled', 'url': '', 'message': '자동 터널 사용 안 함'}
    return JSONResponse(status, headers={'Cache-Control': 'no-store'})


@app.get('/api/health')
def health():
    _, status = read_snapshot()
    return JSONResponse({'server': 'ok', 'data': status}, headers={'Cache-Control': 'no-store'})


@app.get('/api/latest')
def latest():
    data, status = read_snapshot()
    if data is None:
        return JSONResponse({'error': status['state'], '_web': status}, status_code=503,
                            headers={'Cache-Control': 'no-store'})
    return JSONResponse({**data, '_web': status}, headers={'Cache-Control': 'no-store'})


HTML = Path(__file__).with_name('web_page.html').read_text(encoding='utf-8')


@app.get('/', response_class=HTMLResponse)
def index():
    return HTMLResponse(HTML, headers={'Cache-Control': 'no-store',
                                      'X-Content-Type-Options': 'nosniff'})


def main():
    global DATA_FILE, STALE_SECONDS, SERVER_PORT, TUNNEL_ENABLED
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', type=Path, default=DATA_FILE)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--no-tunnel', action='store_true', help='로컬 웹서버만 실행')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--stale-seconds', type=float, default=10)
    args = parser.parse_args()
    if not math.isfinite(args.stale_seconds) or args.stale_seconds <= 0:
        parser.error('--stale-seconds must be positive and finite')
    DATA_FILE = args.json.expanduser().resolve()
    STALE_SECONDS = args.stale_seconds
    SERVER_PORT = args.port
    TUNNEL_ENABLED = not args.no_tunnel
    print('Sensor JSON:', DATA_FILE, flush=True)
    print('Web address: http://{}:{}'.format(args.host, args.port), flush=True)
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
