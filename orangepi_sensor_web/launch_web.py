"""Use one configuration for manual starts and the systemd service."""
import json
import os
from pathlib import Path
import sys

BASE=Path(__file__).resolve().parent


def arguments(config,extra=()):
    data=Path(os.environ.get('SENSOR_JSON') or config['sensor_json']).expanduser().resolve()
    result=[str(BASE/'sensor_web.py'),'--json',str(data),'--host',config.get('host','127.0.0.1'),
            '--port',str(config.get('port',8000))]
    if not config.get('tunnel',True):
        result.append('--no-tunnel')
    return result+list(extra)


if __name__=='__main__':
    config_path=BASE/'server_config.json'
    if not config_path.is_file():
        raise SystemExit('먼저 bash install_orangepi_sensor_web.sh 를 실행하세요.')
    config=json.loads(config_path.read_text(encoding='utf-8'))
    os.environ.setdefault('TUNNEL_PROTOCOL','http2')
    os.chdir(BASE)
    os.execv(sys.executable,[sys.executable,*arguments(config,sys.argv[1:])])
