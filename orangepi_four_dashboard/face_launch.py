"""Reuse the verified face launcher options with the embedded application copy."""
import os
from pathlib import Path
import re
import shlex
import sys


def adapted_script(path, app):
    source = Path(path).read_text(encoding='utf-8')
    name = r'(?:face_gui_rknn_demo|face_gui_rk3588)\.py'
    word = r'"[^"\n]*' + name + r'"|\x27[^\x27\n]*' + name + r'\x27|[^\s"\x27=;]*' + name
    source, count = re.subn(word, lambda _: shlex.quote(str(app)), source)
    if not count:
        raise ValueError(f'{path}: face_gui_rknn_demo.py 실행 구문이 없습니다. '
                         'face.args에 모델/카메라 옵션 전체를 지정하세요.')
    source = source.replace('${BASH_SOURCE[0]}', '${ORANGEPI_FACE_ORIGINAL_SCRIPT}')
    source = source.replace('$BASH_SOURCE', '${ORANGEPI_FACE_ORIGINAL_SCRIPT}')
    # The supplied standalone launcher ends at --threshold and has no "$@".
    # Append dashboard overrides to that final exec command when needed.
    if '"$@"' not in source and '${@}' not in source:
        source = source.rstrip() + ' "$@"\n'
    return source


def main():
    directory = Path(os.environ['ORANGEPI_ORIGINAL_DIR'])
    script = directory / 'run_gui_face_recognition.sh'
    app = Path(os.environ['ORANGEPI_DASH_APP'])
    if os.environ.get('ORANGEPI_FACE_EXPLICIT_ARGS') == '1':
        python = os.environ.get('FACE_PYTHON') or os.environ.get('PYTHON')
        if not python:
            venv = directory / '.venv/bin/python'
            python = str(venv) if venv.is_file() else 'python3'
        os.chdir(directory)
        os.execvpe(python, [python, '-u', str(app), *sys.argv[1:]], os.environ)
    source = adapted_script(script, app)
    env = dict(os.environ, ORANGEPI_FACE_ORIGINAL_SCRIPT=str(script))
    os.chdir(directory)
    os.execve('/bin/bash', ['/bin/bash', '-c', source, str(script), *sys.argv[1:]], env)


if __name__ == '__main__':
    main()
