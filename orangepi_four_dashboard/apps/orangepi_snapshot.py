"""Atomic read-only web snapshots; UART is owned by the existing GUI only."""
import dataclasses
from datetime import datetime, timezone
import fcntl
import json
import logging
import os
from pathlib import Path
import re
import time


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class SnapshotStore:
    def __init__(self, sensors, path=None):
        self.path = Path(path or os.environ.get('SENSOR_JSON',
                         str(Path.home() / 'nfs/orangepi_sensor_web/data/latest.json'))).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = self.path.with_suffix('.collector.lock').open('a')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.lock.close()
            raise RuntimeError('3종 센서 수집 프로그램이 이미 실행 중입니다. 기존 프로그램을 먼저 종료하세요.')
        self.items = {s: {'model': s, 'quality': 'waiting', 'port': '',
                         'sample_timestamp': None, 'rows': [], 'raw': None,
                         'note': '측정값 수신 대기', 'warning': False} for s in sensors}
        self.received = {}
        self.last_write = -float('inf')
        self.closed = False
        self.publish(force=True)

    def connecting(self, sensor, port, variant):
        self.received.pop(sensor, None)
        self.items[sensor].update(quality='connecting', port=port, variant=variant,
                                 sample_timestamp=None, rows=[], raw=None,
                                 note='첫 응답 대기', warning=False)

    def sample(self, sensor, raw, rows, note, warning, received, connected):
        self.received[sensor] = received
        self.items[sensor].update(
            quality='valid', sample_timestamp=timestamp(),
            rows=[{'label': name, 'text': value} for name, value in rows],
            raw=dataclasses.asdict(raw) if dataclasses.is_dataclass(raw) else dict(raw),
            note=note, warning=bool(warning),
            warming=sensor in ('ZEH100', 'ZPHS01C') and received-connected < 180)

    def state(self, sensor, quality, note):
        self.items[sensor].update(quality=quality, note=note)

    def finished(self, sensor):
        if self.items[sensor]['quality'] != 'error':
            self.state(sensor, 'stopped', '측정 중지 · 마지막 수신값')

    def publish(self, force=False, stopped=False):
        now = time.monotonic()
        if self.closed or (not force and now-self.last_write < 1):
            return
        items = []
        for name, item in self.items.items():
            value = dict(item)
            age = now-self.received[name] if name in self.received else None
            value['sample_age_s'] = round(max(0, age), 1) if age is not None else None
            if stopped:
                value['quality'] = 'stopped'
            elif value['quality'] == 'valid' and age is not None and age > 5:
                value.update(quality='stale', note='5초 이상 새 데이터 없음 · 마지막 수신값')
            items.append(value)
        payload = {'schema_version': 1, 'timestamp': timestamp(),
                   'phase': 'stopped' if stopped else 'running', 'sensors': items}
        temp = self.path.with_name(self.path.name + '.' + str(os.getpid()) + '.tmp')
        try:
            temp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding='utf-8')
            temp.replace(self.path)
            self.last_write = now
        except (OSError, ValueError):
            logging.exception('센서 JSON 저장 실패: %s', self.path)
            self.last_write = now
        finally:
            temp.unlink(missing_ok=True)

    def tunnel_status(self):
        try:
            path = self.path.parent / 'web_tunnel.json'
            if time.time()-path.stat().st_mtime > 15:
                return {}
            value = json.loads(path.read_text(encoding='utf-8'))
            return value if isinstance(value, dict) else {}
        except (OSError, ValueError):
            return {}

    def tunnel_url(self):
        status = self.tunnel_status()
        url = status.get('url', '')
        if status.get('state') == 'connected' and isinstance(url, str) and re.fullmatch(
                r'https://[a-z0-9]+(?:-[a-z0-9]+)*\.trycloudflare\.com', url):
            return url
        return ''

    def tunnel_label(self):
        url = self.tunnel_url()
        status = self.tunnel_status()
        return '외부 웹: ' + url if url else '외부 웹: ' + str(status.get('message', '웹서버 실행 대기'))

    def close(self):
        if not self.closed:
            self.publish(force=True, stopped=True)
            self.closed = True
            self.lock.close()
