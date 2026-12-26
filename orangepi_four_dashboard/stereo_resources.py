"""Locate the model required by the existing DX App YOLOv5 postprocessor."""
import os
from pathlib import Path
import sys

MODEL_NAME = 'yolov5-s_640x640.dxnn'


def resolve_model(sdk, original, explicit=None):
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f'DX_MODEL file not found: {path}')
        return path
    matches = set()
    for root in (Path(sdk), Path(original)):
        for directory, subdirs, files in os.walk(root):
            subdirs[:] = [name for name in subdirs if not name.startswith(('.', 'venv-', 'orangepi_four_dashboard', 'mec_four_dashboard'))
                          and name not in ('venv', 'env', '__pycache__', 'node_modules', 'log', 'logs')]
            if MODEL_NAME in files:
                path = (Path(directory) / MODEL_NAME).resolve()
                if path.is_file():
                    matches.add(path)
    paths = sorted(matches)
    if len(paths) == 1:
        return paths[0]
    if not paths:
        raise FileNotFoundError(
            f'{MODEL_NAME} not found under SDK/original directory. '
            'Set DX_MODEL to the model used by the verified standalone stereo app. '
            'Other model names are not substituted automatically.')
    raise ValueError('Multiple model files found; set DX_MODEL explicitly:\n' + '\n'.join(map(str, paths)))


if __name__ == '__main__':
    try:
        print(resolve_model(sys.argv[1], sys.argv[2], os.environ.get('DX_MODEL')))
    except (OSError, ValueError) as exc:
        print(f'[ERROR] {exc}', file=sys.stderr)
        raise SystemExit(1)
