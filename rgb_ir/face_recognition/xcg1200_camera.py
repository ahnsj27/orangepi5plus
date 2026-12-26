#!/usr/bin/env python3
"""XCG1200 camera identity checks. No OpenCV/Qt/RKNN dependencies."""
import argparse
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import re
import struct
import subprocess

RGB_NAME = 'IR USB Camera'
IR_NAME = 'USB IRCamera'

@dataclass(frozen=True)
class CameraNode:
    index: int
    name: str
    vid: str
    pid: str
    usb_path: str
    driver: str
    capture: bool

    @property
    def device(self):
        return '/dev/video' + str(self.index)


def supports_capture(capabilities, device_caps):
    flags = device_caps if capabilities & 0x80000000 else capabilities
    # OpenCV V4L2 uses the single-planar streaming interface.
    return bool(flags & 0x00000001 and flags & 0x04000000)


def inspect_node(index, sysfs=Path('/sys/class/video4linux')):
    entry = sysfs / ('video' + str(index))
    physical = (entry / 'device').resolve(strict=True)
    usb = next((p for p in (physical, *physical.parents)
                if (p / 'idVendor').is_file() and (p / 'idProduct').is_file()), None)
    if usb is None:
        raise RuntimeError('not a USB video device')
    vid = (usb / 'idVendor').read_text().strip().lower()
    pid = (usb / 'idProduct').read_text().strip().lower()
    name = (usb / 'product').read_text().strip()
    with open('/dev/video' + str(index), 'rb', buffering=0) as handle:
        data = bytearray(104)
        fcntl.ioctl(handle.fileno(), 0x80685600, data, True)  # VIDIOC_QUERYCAP
    driver = bytes(data[:16]).split(b'\0')[0].decode('ascii', 'replace')
    _, caps, device_caps = struct.unpack_from('=III', data, 80)
    return CameraNode(index, name, vid, pid, str(usb), driver,
                      supports_capture(caps, device_caps))


def scan_nodes():
    nodes = []
    entries = sorted(Path('/sys/class/video4linux').glob('video*'),
                     key=lambda p: int(p.name[5:]))
    for entry in entries:
        try:
            n = inspect_node(int(entry.name[5:]))
            nodes.append(n)
            eligible = n.vid == '0bda' and n.pid == '2719' and n.capture and n.driver == 'uvcvideo'
            print(f"[CAMERA] {n.device} {n.vid}:{n.pid} {n.name!r} "
                  f"capture={n.capture} {'candidate' if eligible else 'excluded'}", flush=True)
        except (OSError, RuntimeError) as exc:
            print(f'[CAMERA] {entry.name}: excluded ({exc})', flush=True)
    return nodes


def select_pair(nodes, rgb_name=RGB_NAME, ir_name=IR_NAME, rgb_index=None, ir_index=None):
    def choose(role, name, index):
        matches = [n for n in nodes if n.vid == '0bda' and n.pid == '2719'
                   and n.driver == 'uvcvideo' and n.capture and n.name == name
                   and (index is None or n.index == index)]
        if len(matches) != 1:
            raise RuntimeError(f'{role}: {len(matches)} matching capture nodes (missing or ambiguous). '
                               f'Required 0bda:2719, exact name={name!r}, index={index}. '
                               'No fallback camera will be opened.')
        return matches[0]
    rgb, ir = choose('RGB', rgb_name, rgb_index), choose('IR', ir_name, ir_index)
    if rgb.index == ir.index or rgb.usb_path == ir.usb_path:
        raise RuntimeError('RGB and IR must be two different USB devices')
    return rgb, ir


def validate_node(node):
    current = inspect_node(node.index)
    if current != node:
        raise RuntimeError(f'{node.device}: USB identity changed; restart camera discovery')


def control_command(node, option):
    validate_node(node)
    try:
        result = subprocess.run(['v4l2-ctl', '-d', node.device, option],
                                check=True, capture_output=True, text=True, timeout=3)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError((exc.stderr or str(exc)).strip()) from exc
    return result.stdout.strip()


def set_led(node, enabled, off_value=0, on_value=1):
    value = on_value if enabled else off_value
    control_command(node, f'--set-ctrl=backlight_compensation={value}')
    result = control_command(node, '--get-ctrl=backlight_compensation')
    match = re.search(r'backlight_compensation\s*:\s*(-?\d+)', result)
    if not match or int(match.group(1)) != value:
        raise RuntimeError(f'{node.device}: LED control readback mismatch: {result!r}')


def resolve_args(args):
    rgb, ir = select_pair(scan_nodes(), args.rgb_name, args.ir_name,
                          args.rgb_camera, args.ir_camera)
    args.camera_nodes = {rgb.index: rgb, ir.index: ir}
    args.rgb_camera, args.ir_camera = rgb.index, ir.index
    if args.camera is None:
        args.camera = rgb.index if args.start_mode == 'rgb' else ir.index
    if args.camera not in args.camera_nodes:
        raise RuntimeError('--camera must be one of the validated XCG1200 capture nodes')
    print(f'[SELECTED] RGB={rgb.device} ({rgb.name}); IR={ir.device} ({ir.name})', flush=True)
    return rgb, ir


def add_camera_args(parser):
    parser.add_argument('--camera', type=int, default=None)
    parser.add_argument('--rgb-camera', type=int, default=None)
    parser.add_argument('--ir-camera', type=int, default=None)
    parser.add_argument('--rgb-name', default=RGB_NAME)
    parser.add_argument('--ir-name', default=IR_NAME)
    parser.add_argument('--start-mode', choices=['rgb', 'ir'], default='rgb')
    parser.add_argument('--led-off-value', type=int, default=0)
    parser.add_argument('--led-on-value', type=int, default=1)
    parser.add_argument('--list-cameras', action='store_true')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    add_camera_args(parser)
    parser.add_argument('--led-off', action='store_true', help='Set and read back OFF on the validated pair')
    args = parser.parse_args()
    try:
        pair = resolve_args(args)
        if args.led_off:
            errors = []
            for node in pair:
                try:
                    set_led(node, False, args.led_off_value, args.led_on_value)
                    print(f'[LED] {node.device}: OFF control verified')
                except Exception as exc:
                    errors.append(str(exc))
            if errors:
                raise RuntimeError('; '.join(errors))
    except Exception as exc:
        parser.exit(1, f'[ERROR] {exc}\n')
