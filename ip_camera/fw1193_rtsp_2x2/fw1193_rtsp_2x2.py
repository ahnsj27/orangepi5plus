#!/usr/bin/env python3
"""
FW1193-PEF 4-channel RTSP 2x2 viewer for OrangePi 5 Plus.

Default RTSP URL:
    rtsp://root:root@<IP>/cam0_1

cameras.txt examples:
    192.168.0.88
    192.168.0.89
    192.168.0.172
    192.168.0.173

Optional named format:
    CAM1,192.168.0.88

Controls:
    q / ESC : quit
    f       : toggle fullscreen
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraConfig:
    name: str
    address: str
    url: str


class RTSPReader:
    """Receive one RTSP stream in an independent worker thread."""

    def __init__(
        self,
        config: CameraConfig,
        tile_width: int,
        tile_height: int,
        backend: str,
        decoder: str,
        latency_ms: int,
        reconnect_sec: float,
    ) -> None:
        self.config = config
        self.tile_width = tile_width
        self.tile_height = tile_height
        self.backend = backend
        self.decoder = decoder
        self.latency_ms = latency_ms
        self.reconnect_sec = reconnect_sec

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._capture: Optional[cv2.VideoCapture] = None

        self._frame: Optional[np.ndarray] = None
        self._fps = 0.0
        self._status = "STARTING"
        self._active_backend = "-"
        self._last_frame_time = 0.0
        self._last_error = ""

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._worker,
            name=f"rtsp-{self.config.name}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def join(self, timeout: float = 2.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def snapshot(self):
        with self._lock:
            frame = None if self._frame is None else self._frame.copy()
            return {
                "frame": frame,
                "fps": self._fps,
                "status": self._status,
                "backend": self._active_backend,
                "last_frame_time": self._last_frame_time,
                "last_error": self._last_error,
            }

    def _set_state(
        self,
        *,
        status: Optional[str] = None,
        backend: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._lock:
            if status is not None:
                self._status = status
            if backend is not None:
                self._active_backend = backend
            if error is not None:
                self._last_error = error

    def _publish_frame(self, frame: np.ndarray, fps: float) -> None:
        with self._lock:
            self._frame = frame
            self._fps = fps
            self._status = "PLAYING"
            self._last_frame_time = time.monotonic()
            self._last_error = ""

    def _gstreamer_pipeline(self) -> str:
        return (
            f'rtspsrc location="{self.config.url}" '
            f'protocols=tcp latency={self.latency_ms} '
            f'drop-on-latency=true tcp-timeout=5000000 ! '
            f'rtph264depay ! h264parse ! {self.decoder} ! '
            f'videoconvert ! videoscale ! '
            f'video/x-raw,format=BGR,width={self.tile_width},height={self.tile_height} ! '
            f'appsink max-buffers=1 drop=true sync=false'
        )

    def _open_gstreamer(self) -> Optional[cv2.VideoCapture]:
        pipeline = self._gstreamer_pipeline()
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if cap.isOpened():
            return cap
        cap.release()
        return None

    def _open_ffmpeg(self) -> Optional[cv2.VideoCapture]:
        # OpenCV reads this environment variable when the FFmpeg backend opens.
        os.environ.setdefault(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS",
            "rtsp_transport;tcp|fflags;nobuffer|max_delay;500000",
        )

        cap = cv2.VideoCapture(self.config.url, cv2.CAP_FFMPEG)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
        return None

    def _open_stream(self):
        self._set_state(status="CONNECTING", backend="-", error="")

        if self.backend in ("auto", "gstreamer"):
            cap = self._open_gstreamer()
            if cap is not None:
                return cap, "GSTREAMER"
            if self.backend == "gstreamer":
                return None, "GSTREAMER"

        if self.backend in ("auto", "ffmpeg"):
            cap = self._open_ffmpeg()
            if cap is not None:
                return cap, "FFMPEG"
            return None, "FFMPEG"

        return None, "-"

    def _worker(self) -> None:
        fps_count = 0
        fps_value = 0.0
        fps_start = time.monotonic()

        while not self._stop_event.is_set():
            cap, active_backend = self._open_stream()
            self._capture = cap

            if cap is None:
                self._set_state(
                    status="RECONNECTING",
                    backend=active_backend,
                    error="RTSP open failed",
                )
                self._stop_event.wait(self.reconnect_sec)
                continue

            self._set_state(status="CONNECTED", backend=active_backend, error="")
            fps_count = 0
            fps_value = 0.0
            fps_start = time.monotonic()

            try:
                while not self._stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None or frame.size == 0:
                        self._set_state(
                            status="RECONNECTING",
                            backend=active_backend,
                            error="Frame read failed",
                        )
                        break

                    if (
                        frame.shape[1] != self.tile_width
                        or frame.shape[0] != self.tile_height
                    ):
                        frame = cv2.resize(
                            frame,
                            (self.tile_width, self.tile_height),
                            interpolation=cv2.INTER_AREA,
                        )

                    fps_count += 1
                    now = time.monotonic()
                    elapsed = now - fps_start
                    if elapsed >= 1.0:
                        current_fps = fps_count / elapsed
                        fps_value = (
                            current_fps
                            if fps_value <= 0.0
                            else (fps_value * 0.7 + current_fps * 0.3)
                        )
                        fps_count = 0
                        fps_start = now

                    self._publish_frame(frame, fps_value)

            except Exception as exc:
                self._set_state(
                    status="RECONNECTING",
                    backend=active_backend,
                    error=str(exc),
                )
            finally:
                cap.release()
                self._capture = None

            self._stop_event.wait(self.reconnect_sec)

        if self._capture is not None:
            self._capture.release()
        self._set_state(status="STOPPED")


def gst_element_exists(element: str) -> bool:
    try:
        result = subprocess.run(
            ["gst-inspect-1.0", element],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=3,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def choose_decoder(mode: str) -> str:
    if mode == "mpp":
        return "mppvideodec"
    if mode == "software":
        return "avdec_h264"
    if mode == "decodebin":
        return "decodebin"

    # auto: prefer RK3588 hardware decoding when the plugin exists.
    if gst_element_exists("mppvideodec"):
        return "mppvideodec"
    return "decodebin"


def redact_url(url: str) -> str:
    if "://" not in url or "@" not in url:
        return url
    scheme, rest = url.split("://", 1)
    return f"{scheme}://***:***@{rest.split('@', 1)[1]}"


def make_rtsp_url(
    address: str,
    username: str,
    password: str,
    path: str,
    port: int,
) -> str:
    if address.lower().startswith(("rtsp://", "rtsps://")):
        return address

    normalized_path = "/" + path.lstrip("/")
    if username:
        auth = f"{username}:{password}@"
    else:
        auth = ""
    return f"rtsp://{auth}{address}:{port}{normalized_path}"


def load_cameras(
    filename: str,
    username: str,
    password: str,
    path: str,
    port: int,
) -> list[CameraConfig]:
    file_path = Path(filename)
    if not file_path.is_file():
        raise FileNotFoundError(f"Camera list not found: {file_path}")

    cameras: list[CameraConfig] = []

    for raw_line in file_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        if "," in line:
            name, address = [part.strip() for part in line.split(",", 1)]
        else:
            address = line
            name = f"CAM{len(cameras) + 1}"

        url = make_rtsp_url(address, username, password, path, port)
        display_address = address
        if address.lower().startswith(("rtsp://", "rtsps://")):
            display_address = address.split("@")[-1].split("/")[0]

        cameras.append(
            CameraConfig(
                name=name or f"CAM{len(cameras) + 1}",
                address=display_address,
                url=url,
            )
        )

    if len(cameras) != 4:
        raise ValueError(
            f"Exactly 4 cameras are required, but {len(cameras)} entries were found."
        )

    return cameras


def draw_text(
    image: np.ndarray,
    text: str,
    position: tuple[int, int],
    scale: float = 0.55,
    thickness: int = 1,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    x, y = position
    (text_w, text_h), baseline = cv2.getTextSize(
        text, font, scale, thickness
    )
    cv2.rectangle(
        image,
        (x - 5, y - text_h - 5),
        (x + text_w + 5, y + baseline + 5),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        image,
        text,
        (x, y),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def create_tile(
    reader: RTSPReader,
    tile_width: int,
    tile_height: int,
    stale_sec: float,
) -> np.ndarray:
    state = reader.snapshot()
    frame = state["frame"]

    if frame is None:
        tile = np.zeros((tile_height, tile_width, 3), dtype=np.uint8)
        message = state["status"]
        text_size = cv2.getTextSize(
            message, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2
        )[0]
        cv2.putText(
            tile,
            message,
            (
                max(10, (tile_width - text_size[0]) // 2),
                max(40, tile_height // 2),
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    else:
        tile = frame

    now = time.monotonic()
    age = (
        now - state["last_frame_time"]
        if state["last_frame_time"] > 0
        else float("inf")
    )
    effective_status = state["status"]
    if frame is not None and age > stale_sec:
        effective_status = f"STALE {age:.1f}s"

    line1 = (
        f"{reader.config.name}  {reader.config.address}  "
        f"FPS:{state['fps']:.1f}"
    )
    line2 = f"{effective_status} / {state['backend']}"

    draw_text(tile, line1, (10, 25), scale=0.58, thickness=1)
    draw_text(tile, line2, (10, tile_height - 12), scale=0.48, thickness=1)

    return tile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FW1193-PEF 4-channel RTSP 2x2 viewer"
    )
    parser.add_argument(
        "--config",
        default="cameras.txt",
        help="Camera IP list file (default: cameras.txt)",
    )
    parser.add_argument("--username", default="root")
    parser.add_argument("--password", default="root")
    parser.add_argument(
        "--path",
        default="/cam0_1",
        help="RTSP path appended to each IP (default: /cam0_1)",
    )
    parser.add_argument("--port", type=int, default=554)
    parser.add_argument("--tile-width", type=int, default=640)
    parser.add_argument("--tile-height", type=int, default=360)
    parser.add_argument(
        "--backend",
        choices=("auto", "gstreamer", "ffmpeg"),
        default="auto",
    )
    parser.add_argument(
        "--decoder",
        choices=("auto", "mpp", "software", "decodebin"),
        default="auto",
        help="GStreamer H.264 decoder",
    )
    parser.add_argument(
        "--latency",
        type=int,
        default=120,
        help="GStreamer RTSP latency in milliseconds",
    )
    parser.add_argument("--reconnect-sec", type=float, default=2.0)
    parser.add_argument("--stale-sec", type=float, default=2.0)
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--window-name", default="FW1193-PEF RTSP 2x2")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.tile_width <= 0 or args.tile_height <= 0:
        print("[ERROR] Tile width and height must be positive.", file=sys.stderr)
        return 2

    try:
        cameras = load_cameras(
            args.config,
            args.username,
            args.password,
            args.path,
            args.port,
        )
    except (OSError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    decoder = choose_decoder(args.decoder)

    print("[INFO] FW1193-PEF 4-camera RTSP viewer")
    print(f"[INFO] backend       : {args.backend}")
    print(f"[INFO] gst decoder   : {decoder}")
    print(
        f"[INFO] output size   : "
        f"{args.tile_width * 2}x{args.tile_height * 2}"
    )
    for index, camera in enumerate(cameras, start=1):
        print(
            f"[INFO] camera {index}      : "
            f"{camera.name} / {redact_url(camera.url)}"
        )

    build_info = cv2.getBuildInformation()
    if args.backend in ("auto", "gstreamer") and "GStreamer:                   YES" not in build_info:
        print(
            "[WARN] This OpenCV build may not include GStreamer. "
            "The program will use FFmpeg when --backend auto is selected."
        )

    readers = [
        RTSPReader(
            camera,
            args.tile_width,
            args.tile_height,
            args.backend,
            decoder,
            args.latency,
            args.reconnect_sec,
        )
        for camera in cameras
    ]

    stop_requested = threading.Event()

    def request_stop(_signum=None, _frame=None) -> None:
        stop_requested.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    for reader in readers:
        reader.start()

    cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(
        args.window_name,
        args.tile_width * 2,
        args.tile_height * 2,
    )

    fullscreen = args.fullscreen
    if fullscreen:
        cv2.setWindowProperty(
            args.window_name,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN,
        )

    try:
        while not stop_requested.is_set():
            tiles = [
                create_tile(
                    reader,
                    args.tile_width,
                    args.tile_height,
                    args.stale_sec,
                )
                for reader in readers
            ]

            top = np.hstack((tiles[0], tiles[1]))
            bottom = np.hstack((tiles[2], tiles[3]))
            mosaic = np.vstack((top, bottom))

            cv2.imshow(args.window_name, mosaic)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):
                break
            if key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    args.window_name,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN
                    if fullscreen
                    else cv2.WINDOW_NORMAL,
                )

            # Handle a window closed with the desktop close button.
            try:
                if cv2.getWindowProperty(
                    args.window_name,
                    cv2.WND_PROP_VISIBLE,
                ) < 1:
                    break
            except cv2.error:
                break

    finally:
        for reader in readers:
            reader.stop()
        for reader in readers:
            reader.join()
        cv2.destroyAllWindows()

    print("[INFO] Viewer stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
