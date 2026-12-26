"""Run the existing sensor GUI independently, with the same JSON and serial options."""
import json
import os
from pathlib import Path
import sys
BASE=Path(__file__).resolve().parent

if __name__=='__main__':
    config_file=BASE/'server_config.json'
    if not config_file.is_file():
        raise SystemExit('먼저 bash install_orangepi_sensor_web.sh 를 실행하세요.')
    config=json.loads(config_file.read_text(encoding='utf-8'))
    script=Path(config['sensor_script']).expanduser().resolve()
    options=['--autoconnect']
    # Preserve configured UART overrides when reusing the dashboard's app copy.
    dashboard_config=script.parent.parent/'dashboard_config.json'
    if dashboard_config.is_file():
        settings=json.loads(dashboard_config.read_text(encoding='utf-8'))
        options=settings.get('sensor',{}).get('args',options)
    if not isinstance(options,list) or not all(isinstance(value,str) for value in options):
        raise SystemExit('sensor.args는 문자열 배열이어야 합니다.')
    env=dict(os.environ)
    env.pop('ORANGEPI_DASH_PARENT',None)
    env['SENSOR_JSON']=str(Path(config['sensor_json']).expanduser())
    env['PYTHONUNBUFFERED']='1'
    python=env.get('SENSOR_PYTHON','/usr/bin/python3')
    os.chdir(script.parent)
    os.execvpe(python,[python,str(script),*options,*sys.argv[1:]],env)
