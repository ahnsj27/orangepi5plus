"""Resolve a matching USB camera to a current usable V4L2 capture node."""
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
from core import parse_modes


@dataclass(frozen=True)
class CameraNode:
    device: str
    name: str
    product: str
    usb_id: str
    serial: str


def read_text(file):
    try: return file.read_text().strip()
    except OSError: return ''


def inventory(sysfs_root):
    nodes=[]
    for node in sorted(Path(sysfs_root).glob('video*'),key=lambda p:int(p.name[5:]) if p.name[5:].isdigit() else 99999):
        device=(node/'device').resolve()
        for ancestor in (device,*device.parents):
            vendor=read_text(ancestor/'idVendor')
            product_id=read_text(ancestor/'idProduct')
            if vendor and product_id:
                nodes.append(CameraNode('/dev/'+node.name,read_text(node/'name'),
                    read_text(ancestor/'product'),(vendor+':'+product_id).lower(),read_text(ancestor/'serial')))
                break
    return nodes


def capture_modes(device):
    # Device Caps describe this node, rather than the capabilities of sibling nodes.
    details=subprocess.run(['v4l2-ctl','-d',device,'--all'],text=True,
                           capture_output=True,timeout=5,check=True)
    caps=re.search(r'Device Caps\s*:\s*(0x[0-9a-fA-F]+)',details.stdout)
    if caps and not (int(caps.group(1),16) & (0x00000001|0x00001000)):
        return []  # Metadata-only nodes are not image capture devices.
    formats=subprocess.run(['v4l2-ctl','-d',device,'--list-formats-ext'],text=True,
                           capture_output=True,timeout=5,check=True)
    return parse_modes(formats.stdout)


def discover_camera(model='XCG15357D116',usb_id='1bcf:2ccb',serial=None,
                    sysfs_root=Path('/sys/class/video4linux'),probe=None):
    probe=probe or capture_modes
    if not re.fullmatch(r'[0-9a-fA-F]{4}:[0-9a-fA-F]{4}',usb_id):
        raise ValueError('USB ID must use format 1bcf:2ccb')
    nodes=inventory(sysfs_root)
    if serial is not None: nodes=[n for n in nodes if n.serial==serial]
    normalize=lambda s:re.sub('[^a-z0-9]','',s.lower())
    target=normalize(model)
    exact=[n for n in nodes if target and target in normalize(n.name+' '+n.product)]
    # The confirmed camera reports generic USB product name "2093".
    candidates=exact or [n for n in nodes if n.usb_id==usb_id.lower()]
    usable,errors=[],[]
    for node in candidates:
        try:
            if probe(node.device): usable.append(node)
        except (OSError,subprocess.SubprocessError) as exc:
            detail=getattr(exc,'stderr','') or str(exc)
            errors.append(node.device+': '+detail.strip())
    if len(usable)==1: return usable[0]
    if len(usable)>1:
        listing='; '.join(f'{n.device} serial={n.serial or "(none)"}' for n in usable)
        raise RuntimeError('Multiple matching camera capture nodes: '+listing+
                           '. Select --camera-serial SERIAL or --device /dev/v4l/by-id/...')
    detected='; '.join(f'{n.device} {n.product} [{n.usb_id}]' for n in nodes) or '(none)'
    raise RuntimeError(f'{model} capture device not found (USB ID {usb_id}). '
                       f'USB cameras: {detected}. '+('Probe errors: '+'; '.join(errors) if errors else
                       'Check camera connection and supported MJPG/YUYV/NV12 modes.'))
