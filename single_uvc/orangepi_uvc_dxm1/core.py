"""Camera caps and model metadata helpers (no hardware dependencies)."""
from dataclasses import dataclass
from fractions import Fraction
import re

@dataclass(frozen=True)
class Mode:
    fourcc: str
    width: int
    height: int
    fps: float

    def __str__(self):
        return f'{self.fourcc} {self.width}x{self.height} @ {self.fps:g} fps'


def parse_modes(text):
    modes, fourcc, size = [], None, None
    for line in text.splitlines():
        match = re.search(r"\[\d+\]:\s*'([^']+)'", line)
        if match:
            fourcc, size = match.group(1), None
        match = re.search(r'Size: Discrete (\d+)x(\d+)', line)
        if match:
            size = tuple(map(int, match.groups()))
        if 'Size:' in line and not match:
            size = None
        match = re.search(r'Interval: Discrete .*\(([\d.]+) fps\)', line)
        if match and size and fourcc in ('MJPG', 'YUYV', 'NV12'):
            mode = Mode(fourcc, *size, float(match.group(1)))
            if mode not in modes:
                modes.append(mode)
    return modes


def select_mode(modes, fourcc=None, width=None, height=None, fps=None):
    eligible = [m for m in modes if
                (fourcc is None or m.fourcc == fourcc) and
                (width is None or m.width == width) and
                (height is None or m.height == height) and
                (fps is None or abs(m.fps-fps) < 0.1)]
    if not eligible:
        supported = '\n'.join(str(m) for m in modes) or '(No discrete MJPG/YUYV/NV12 modes found)'
        raise ValueError('Requested mode is not supported. Supported modes:\n' + supported)
    def score(m):
        return (abs(m.width-1280)/1280 + abs(m.height-720)/720 +
                abs(m.fps-30)/300 + {'MJPG':0, 'YUYV':0.03, 'NV12':0.02}[m.fourcc])
    return min(eligible, key=score)


def pipeline_text(device, mode, test_source=False):
    if not re.fullmatch(r'/dev/[A-Za-z0-9_./:+-]+', device):
        raise ValueError('Device must be a /dev/ path without spaces or GStreamer syntax.')
    if mode.width <= 0 or mode.height <= 0 or mode.fps <= 0:
        raise ValueError('Resolution and frame rate must be positive.')
    rate = Fraction(str(mode.fps)).limit_denominator(1001)
    caps = f'width={mode.width},height={mode.height},framerate={rate.numerator}/{rate.denominator}'
    if test_source:
        source = f'videotestsrc is-live=true ! video/x-raw,{caps}'
    elif mode.fourcc == 'MJPG':
        source = f'v4l2src device="{device}" io-mode=2 ! image/jpeg,{caps} ! jpegdec'
    elif mode.fourcc in ('YUYV','NV12'):
        fmt = 'YUY2' if mode.fourcc == 'YUYV' else 'NV12'
        source = f'v4l2src device="{device}" io-mode=2 ! video/x-raw,format={fmt},{caps}'
    else:
        raise ValueError('Only MJPG, YUYV and NV12 capture are supported.')
    return (source + ' ! queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream'
            ' ! videoconvert ! video/x-raw,format=BGR'
            ' ! appsink name=frames max-buffers=1 drop=true sync=false enable-last-sample=false')


def input_geometry(shape):
    shape = tuple(map(int,shape))
    if len(shape) != 4 or shape[0] != 1:
        raise ValueError(f'Expected batch-1 image model, got {shape}')
    if shape[-1] == 3:
        return shape[2],shape[1],False
    if shape[1] == 3:
        return shape[3],shape[2],True
    raise ValueError(f'Expected 3-channel NHWC/NCHW image model, got {shape}')


def resolve_sdk(suite=None, dx_app=None, home=None):
    """Resolve only installations with the required DX-APP Python modules."""
    from pathlib import Path
    home = Path(home) if home is not None else Path.home()
    if dx_app is not None:
        app = Path(dx_app).expanduser().resolve()
        if (app/'src/python_example/common/processors/yolo_postprocessor.py').is_file():
            root = Path(suite).expanduser().resolve() if suite else app.parent.parent
            return root, app
        raise RuntimeError(f'Invalid --dx-app: {app}; src/python_example/common/processors/yolo_postprocessor.py missing')
    roots = ([Path(suite).expanduser()] if suite else []) + [
        home/'dx-all-suite',home/'deepx/dx-all-suite',
        home/'nfs/deepx/dx-all-suite',home/'nfs/dx-all-suite',
        home/'ssd/deepx/dx-all-suite']
    for root in roots:
        for app in (root/'dx-runtime/dx_app',root/'dx_app'):
            if (app/'src/python_example/common/processors/yolo_postprocessor.py').is_file():
                return root.resolve(),app.resolve()
    raise RuntimeError('DX-APP Python package not found. Locate it with: '
                       'find "$HOME" -type f -name yolo_postprocessor.py 2>/dev/null; '
                       'then pass --dx-app /actual/path/dx_app and --suite /actual/path/dx-all-suite')


def find_yolov5_model(suite, app):
    """Find standard SDK YOLOv5s detection models, across versioned directories."""
    from pathlib import Path
    roots = [Path(suite)/'workspace/res/models',Path(app)/'assets/models']
    allowed = {'yolov5s','yolov5s640x640'}
    candidates = []
    inspected = []
    for root in roots:
        if not root.is_dir(): continue
        for file in root.rglob('*'):
            if not file.is_file() or file.suffix.lower() != '.dxnn': continue
            inspected.append(file)
            name = re.sub(r'[^a-z0-9]', '',file.stem.lower())
            if name in allowed: candidates.append(file)
    if candidates:
        def key(file):
            versions = re.findall(r'models[-_](\d+(?:[_.]\d+)*)',str(file.parent))
            version = tuple(map(int,re.split('[_.]',versions[-1]))) if versions else ()
            return version,str(file)
        return sorted(candidates,key=key,reverse=True)[0]
    found = ', '.join(p.name for p in sorted(inspected)[:20]) or '(none)'
    raise RuntimeError('Standard YOLOv5s model not found under '+', '.join(map(str,roots))+
        '. Use --model /absolute/path/to/standard/yolov5s.dxnn. '
        'Available model filenames (up to 20): '+found)
