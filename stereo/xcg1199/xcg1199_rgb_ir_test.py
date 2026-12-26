#!/usr/bin/env python3
"""
NEWMOSHINE XCG1199 RGB + IR USB camera test for Linux/Radxa Rock 5B+.

Features:
  - Finds the "RGB CAMERA" and "IR CAMERA" V4L2 devices automatically.
  - Opens both cameras with MJPEG (default: 1920x1080 @ 30 fps).
  - Shows RGB and IR side-by-side with measured FPS.
  - Saves screenshots and optional AVI recordings.

Keys:
  q / ESC : quit
  s       : save a screenshot from both cameras
  r       : start/stop recording both cameras
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


USB_VID = "0bda"
USB_PID = "2719"


@dataclass
class VideoDevice:
    path: str
    index: int
    name: str
    product: str
    vid: str
    pid: str
    capture: bool

    @property
    def description(self) -> str:
        text = f"{self.name} {self.product}".strip()
        return re.sub(r"\s+", " ", text)


def read_text(path: Path) -> str:
    try:
        return path.read_text(errors="replace").strip()
    except OSError:
        return ""


def udev_properties(device: str) -> dict[str, str]:
    try:
        result = subprocess.run(
            ["udevadm", "info", "--query=property", "--name", device],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}

    props: dict[str, str] = {}
    for line in result.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            props[key] = value
    return props


def is_video_capture(device: str) -> bool:
    """Reject metadata-only V4L2 nodes when v4l2-ctl is available."""
    try:
        result = subprocess.run(
            ["v4l2-ctl", "-d", device, "--all"],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        # OpenCV will perform the final validation if v4l-utils is absent.
        return True
    text = result.stdout.lower()
    return (
        "video capture" in text
        and "metadata capture" not in text
        and "device caps" in text
    )


def enumerate_devices() -> list[VideoDevice]:
    devices: list[VideoDevice] = []
    sys_class = Path("/sys/class/video4linux")
    if not sys_class.exists():
        return devices

    for node in sorted(sys_class.glob("video*"), key=lambda p: int(p.name[5:])):
        device = f"/dev/{node.name}"
        props = udev_properties(device)
        name = read_text(node / "name")
        product = (
            props.get("ID_V4L_PRODUCT", "")
            or props.get("ID_MODEL_FROM_DATABASE", "")
            or props.get("ID_MODEL", "")
        ).replace("_", " ")
        vid = props.get("ID_VENDOR_ID", "").lower()
        pid = props.get("ID_MODEL_ID", "").lower()
        devices.append(
            VideoDevice(
                path=device,
                index=int(node.name[5:]),
                name=name,
                product=product,
                vid=vid,
                pid=pid,
                capture=is_video_capture(device),
            )
        )
    return devices


def print_devices(devices: list[VideoDevice]) -> None:
    print("\nDetected V4L2 devices:")
    if not devices:
        print("  (none)")
        return
    for dev in devices:
        usb_id = f"{dev.vid}:{dev.pid}" if dev.vid and dev.pid else "unknown"
        cap = "capture" if dev.capture else "non-capture"
        print(f"  {dev.path:<12} {usb_id:<10} {cap:<11} {dev.description}")


def select_xcg1199(
    devices: list[VideoDevice], role: str, explicit: Optional[str]
) -> str:
    if explicit:
        if not Path(explicit).exists():
            raise RuntimeError(f"{role.upper()} device does not exist: {explicit}")
        return explicit

    role_upper = role.upper()
    candidates = [
        d
        for d in devices
        if d.capture
        and d.vid == USB_VID
        and d.pid == USB_PID
        and role_upper in d.description.upper()
    ]
    if not candidates:
        # Some udev versions omit the USB product string. Try the V4L2 name.
        candidates = [
            d
            for d in devices
            if d.capture
            and d.vid == USB_VID
            and d.pid == USB_PID
            and role_upper in d.name.upper()
        ]
    if not candidates:
        raise RuntimeError(
            f"Could not identify the {role_upper} CAMERA capture node. "
            f"Run with --list, then specify --{role}-device /dev/videoN."
        )
    return candidates[0].path


def open_camera(
    path: str, width: int, height: int, fps: int, fourcc: str
) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {path}")

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Warm-up and verify that frames really arrive.
    frame = None
    for _ in range(30):
        ok, frame = cap.read()
        if ok and frame is not None:
            break
        time.sleep(0.03)
    if frame is None:
        cap.release()
        raise RuntimeError(
            f"{path} opened but returned no frame. Check its formats with: "
            f"v4l2-ctl -d {path} --list-formats-ext"
        )

    actual_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    actual_fourcc_text = "".join(chr((actual_fourcc >> (8 * i)) & 0xFF) for i in range(4))
    print(
        f"[INFO] {path}: "
        f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
        f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ "
        f"{cap.get(cv2.CAP_PROP_FPS):.1f} fps, {actual_fourcc_text!r}"
    )
    return cap


def normalize_ir(frame: np.ndarray, grayscale: bool) -> np.ndarray:
    if frame.ndim == 2:
        gray = frame
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if grayscale:
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return frame


def fit_for_display(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x, y = (width - new_w) // 2, (height - new_h) // 2
    canvas[y : y + new_h, x : x + new_w] = resized
    return canvas


def overlay(frame: np.ndarray, title: str, fps: float, device: str) -> None:
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 66), (0, 0, 0), -1)
    cv2.putText(
        frame, title, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2
    )
    cv2.putText(
        frame,
        f"{device}   FPS: {fps:.1f}",
        (14, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )


def make_writer(
    path: Path, fps: float, frame: np.ndarray
) -> cv2.VideoWriter:
    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        max(1.0, fps),
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create recording: {path}")
    return writer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NEWMOSHINE XCG1199 RGB + IR dual-camera test"
    )
    parser.add_argument("--rgb-device", help="RGB V4L2 node, e.g. /dev/video0")
    parser.add_argument("--ir-device", help="IR V4L2 node, e.g. /dev/video2")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--fourcc", choices=("MJPG", "YUYV"), default="MJPG",
        help="Capture format (MJPG is recommended for 1080p/30 over USB 2.0)",
    )
    parser.add_argument("--display-width", type=int, default=800)
    parser.add_argument("--display-height", type=int, default=450)
    parser.add_argument(
        "--ir-color",
        action="store_true",
        help="Do not convert the IR camera image to grayscale",
    )
    parser.add_argument(
        "--output-dir", default="xcg1199_capture", help="Screenshot/recording folder"
    )
    parser.add_argument("--record", action="store_true", help="Start recording at launch")
    parser.add_argument("--list", action="store_true", help="List devices and exit")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    devices = enumerate_devices()
    print_devices(devices)
    if args.list:
        return 0

    try:
        rgb_device = select_xcg1199(devices, "rgb", args.rgb_device)
        ir_device = select_xcg1199(devices, "ir", args.ir_device)
    except RuntimeError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 2

    if os.path.realpath(rgb_device) == os.path.realpath(ir_device):
        print("[ERROR] RGB and IR devices resolved to the same node.", file=sys.stderr)
        return 2

    print(f"\n[INFO] RGB device: {rgb_device}")
    print(f"[INFO] IR device : {ir_device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rgb_cap: Optional[cv2.VideoCapture] = None
    ir_cap: Optional[cv2.VideoCapture] = None
    rgb_writer: Optional[cv2.VideoWriter] = None
    ir_writer: Optional[cv2.VideoWriter] = None
    recording = False
    request_recording = args.record

    try:
        rgb_cap = open_camera(
            rgb_device, args.width, args.height, args.fps, args.fourcc
        )
        ir_cap = open_camera(
            ir_device, args.width, args.height, args.fps, args.fourcc
        )

        cv2.namedWindow("XCG1199 RGB + IR Test", cv2.WINDOW_NORMAL)
        last_time = time.monotonic()
        rgb_frames = ir_frames = 0
        rgb_fps = ir_fps = 0.0

        while True:
            rgb_ok, rgb_frame = rgb_cap.read()
            ir_ok, ir_frame = ir_cap.read()
            if not rgb_ok or rgb_frame is None:
                print("[WARN] RGB frame read failed")
                continue
            if not ir_ok or ir_frame is None:
                print("[WARN] IR frame read failed")
                continue

            rgb_frames += 1
            ir_frames += 1
            now = time.monotonic()
            elapsed = now - last_time
            if elapsed >= 1.0:
                rgb_fps = rgb_frames / elapsed
                ir_fps = ir_frames / elapsed
                rgb_frames = ir_frames = 0
                last_time = now

            ir_frame = normalize_ir(ir_frame, grayscale=not args.ir_color)

            if request_recording:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                rgb_writer = make_writer(
                    output_dir / f"xcg1199_rgb_{stamp}.avi", args.fps, rgb_frame
                )
                ir_writer = make_writer(
                    output_dir / f"xcg1199_ir_{stamp}.avi", args.fps, ir_frame
                )
                recording = True
                request_recording = False
                print(f"[INFO] Recording started: {output_dir.resolve()}")

            if recording and rgb_writer is not None and ir_writer is not None:
                rgb_writer.write(rgb_frame)
                ir_writer.write(ir_frame)

            rgb_view = fit_for_display(
                rgb_frame, args.display_width, args.display_height
            )
            ir_view = fit_for_display(
                ir_frame, args.display_width, args.display_height
            )
            overlay(rgb_view, "XCG1199 RGB", rgb_fps, rgb_device)
            overlay(ir_view, "XCG1199 IR", ir_fps, ir_device)
            combined = np.hstack((rgb_view, ir_view))

            status = "REC" if recording else "s: screenshot   r: record   q: quit"
            color = (0, 0, 255) if recording else (220, 220, 220)
            cv2.putText(
                combined,
                status,
                (combined.shape[1] // 2 - 110, combined.shape[0] - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2 if recording else 1,
            )
            cv2.imshow("XCG1199 RGB + IR Test", combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                rgb_path = output_dir / f"xcg1199_rgb_{stamp}.jpg"
                ir_path = output_dir / f"xcg1199_ir_{stamp}.jpg"
                cv2.imwrite(str(rgb_path), rgb_frame)
                cv2.imwrite(str(ir_path), ir_frame)
                print(f"[INFO] Saved: {rgb_path}, {ir_path}")
            if key == ord("r"):
                if recording:
                    assert rgb_writer is not None and ir_writer is not None
                    rgb_writer.release()
                    ir_writer.release()
                    rgb_writer = ir_writer = None
                    recording = False
                    print("[INFO] Recording stopped")
                else:
                    request_recording = True

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted")
    except RuntimeError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1
    finally:
        if rgb_writer is not None:
            rgb_writer.release()
        if ir_writer is not None:
            ir_writer.release()
        if rgb_cap is not None:
            rgb_cap.release()
        if ir_cap is not None:
            ir_cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
