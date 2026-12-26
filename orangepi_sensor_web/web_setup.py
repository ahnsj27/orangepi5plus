"""Prepare OrangePi web configuration without changing the working sensor GUI."""
import argparse
import ast
from datetime import datetime
import json
from pathlib import Path
import shutil


def verify_sensor_script(path):
    path=Path(path).expanduser().resolve()
    text=path.read_text(encoding='utf-8')
    ast.parse(text,filename=str(path))
    if 'SnapshotStore(' not in text or 'from orangepi_snapshot import SnapshotStore' not in text:
        raise ValueError('센서 JSON 연동이 없는 파일입니다. 최신 OrangePi 대시보드 apps/three_sensor_monitor.py를 지정하세요.')
    helper=path.with_name('orangepi_snapshot.py')
    content=helper.read_text(encoding='utf-8')
    if 'nfs/orangepi_sensor_web/data/latest.json' not in content:
        raise ValueError('센서 JSON 경로가 다릅니다. 최신 OrangePi 대시보드의 orangepi_snapshot.py를 사용하세요.')
    return path


def service_unit(app_dir,user):
    app_dir=Path(app_dir).resolve()
    if any(c in str(app_dir) for c in '\n\r'):
        raise ValueError('Invalid application path')
    def q(text):
        return json.dumps(str(text).replace('%','%%'),ensure_ascii=False)
    if not user or any(c in user for c in '\n\r='):
        raise ValueError('Invalid service user')
    return f'''[Unit]
Description=OrangePi 5 Plus sensor web and Quick Tunnel
Wants=network-online.target
After=network-online.target

[Service]
Type=simple
User={user}
WorkingDirectory={str(app_dir).replace('%','%%')}
Environment=PYTHONUNBUFFERED=1
Environment=TUNNEL_PROTOCOL=http2
Environment=PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ExecStart={q(app_dir/'.venv/bin/python')} {q(app_dir/'launch_web.py')}
Restart=always
RestartSec=5
TimeoutStopSec=20
KillMode=control-group
UMask=0022

[Install]
WantedBy=multi-user.target
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sensor-script',type=Path,required=True)
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--app-dir',type=Path)
    parser.add_argument('--port',type=int,default=8000)
    parser.add_argument('--no-tunnel',action='store_true')
    parser.add_argument('--user')
    parser.add_argument('--unit-output',type=Path)
    args=parser.parse_args()
    if not 1<=args.port<=65535:
        parser.error('port must be 1..65535')
    script=verify_sensor_script(args.sensor_script)
    if args.verify_only:
        print('Sensor GUI JSON integration: OK ('+str(script)+')')
        return
    if args.app_dir is None or args.unit_output is None or not args.user:
        parser.error('--app-dir, --user, --unit-output required')
    app_dir=args.app_dir.expanduser().resolve()
    app_dir.mkdir(parents=True,exist_ok=True)
    config=app_dir/'server_config.json'
    if config.is_file():
        backup=app_dir/'backups'/('server_config_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json')
        backup.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(config,backup)
    config.write_text(json.dumps(dict(host='127.0.0.1',port=args.port,tunnel=not args.no_tunnel,
        sensor_json=str(app_dir/'data/latest.json'),sensor_script=str(script)),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    args.unit_output.write_text(service_unit(app_dir,args.user),encoding='utf-8')


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError) as exc:
        raise SystemExit('[ERROR] '+str(exc))
