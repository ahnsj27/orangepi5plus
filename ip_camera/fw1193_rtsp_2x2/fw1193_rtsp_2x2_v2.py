#!/usr/bin/env python3
"""
FW1193-PEF 4-channel RTSP 2x2 viewer for OrangePi 5 Plus.

Changes in v2:
- MPP-specific NV12 caps before conversion to BGR.
- Disable AFBC automatically when mppvideodec exposes arm-afbc.
- Add leaky queues to keep latency low.
- Rotate to software decoder/FFmpeg when MPP opens but returns no frame.
- Display the decoder actually being used for each camera.

Controls:
    q / ESC : quit
    f       : toggle fullscreen
"""

from __future__ import annotations

import argparse
import os
import re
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


@dataclass(frozen=True)
class CaptureSource:
    kind: str
    label: str
    pipeline: Optional[str] = None


def run_gst_inspect(element: str) -> str:
    try:
        result = subprocess.run(
            ["gst-inspect-1.0", element],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
            timeout=4,
        )
        if result.returncode == 0:
            return result.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return ""


def gst_element_exists(element: str) -> bool:
    return bool(run_gst_inspect(element))


def gst_element_has_property(element: str, property_name: str) -> bool:
    output = run_gst_inspect(element)
    if not output:
        return False
    return bool(re.search(rf"^\s*{re.escape(property_name)}\s+:", output, re.MULTILINE))


def redact_url(text: str) -> str:
    return re.sub(r"(rtsp[s]?://)[^/@\s]+@", r"\1***:***@", text)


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
    auth = f"{username}:{password}@" if username else ""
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


def build_gstreamer_pipeline(
    url: str,
    codec: str,
    decoder_mode: str,
    tile_width: int,
    tile_height: int,
    latency_ms: int,
    mpp_disable_afbc: bool,
) -> str:
    if codec == "h264":
        depay_parse = "rtph264depay ! h264parse config-interval=-1"
    elif codec == "h265":
        depay_parse = "rtph265depay ! h265parse config-interval=-1"
    else:
        raise ValueError(f"Unknown codec: {codec}")

    source = (
        f'rtspsrc location="{url}" protocols=tcp '
        f'latency={latency_ms} drop-on-latency=true tcp-timeout=5000000 ! '
        f'{depay_parse} ! '
        f'queue max-size-buffers=4 max-size-bytes=0 max-size-time=0 '
        f'leaky=downstream ! '
    )

    if decoder_mode == "mpp":
        mpp_options = ""
        if mpp_disable_afbc:
            mpp_options += " arm-afbc=false"

        # mppvideodec normally outputs NV12. Force a conventional raw NV12
        # buffer before converting to BGR for OpenCV appsink.
        decoder = (
            f'mppvideodec{mpp_options} ! '
            f'video/x-raw,format=NV12 ! '
            f'queue max-size-buffers=2 max-size-bytes=0 max-size-time=0 '
            f'leaky=downstream ! '
            f'videoscale ! '
            f'video/x-raw,format=NV12,width={tile_width},height={tile_height} ! '
            f'videoconvert ! video/x-raw,format=BGR ! '
        )
    elif decoder_mode == "software":
        software_decoder = "avdec_h264" if codec == "h264" else "avdec_h265"
        decoder = (
            f'{software_decoder} max-threads=2 ! '
            f'queue max-size-buffers=2 max-size-bytes=0 max-size-time=0 '
            f'leaky=downstream ! '
            f'videoconvert ! videoscale ! '
            f'video/x-raw,format=BGR,width={tile_width},height={tile_height} ! '
        )
    elif decoder_mode == "decodebin":
        decoder = (
            f'decodebin ! '
            f'queue max-size-buffers=2 max-size-bytes=0 max-size-time=0 '
            f'leaky=downstream ! '
            f'videoconvert ! videoscale ! '
            f'video/x-raw,format=BGR,width={tile_width},height={tile_height} ! '
        )
    else:
        raise ValueError(f"Unknown decoder mode: {decoder_mode}")

    sink = "appsink max-buffers=1 drop=true sync=false wait-on-eos=false"
    return source + decoder + sink


def build_capture_sources(
    camera: CameraConfig,
    backend: str,
    requested_decoder: str,
    requested_codec: str,
    strict_decoder: bool,
    tile_width: int,
    tile_height: int,
    latency_ms: int,
) -> list[CaptureSource]:
    sources: list[CaptureSource] = []

    have_mpp = gst_element_exists("mppvideodec")
    have_avdec_h264 = gst_element_exists("avdec_h264")
    have_avdec_h265 = gst_element_exists("avdec_h265")
    have_any_avdec = have_avdec_h264 or have_avdec_h265
    disable_afbc = gst_element_has_property("mppvideodec", "arm-afbc")

    decoder_order: list[str] = []

    if requested_decoder == "auto":
        if have_mpp:
            decoder_order.append("mpp")
        if have_any_avdec:
            decoder_order.append("software")
        decoder_order.append("decodebin")
    else:
        decoder_order.append(requested_decoder)
        if not strict_decoder:
            if requested_decoder != "software" and have_any_avdec:
                decoder_order.append("software")
            if requested_decoder != "decodebin":
                decoder_order.append("decodebin")

    # Preserve order while removing duplicates.
    decoder_order = list(dict.fromkeys(decoder_order))

    codec_order = ["h264", "h265"] if requested_codec == "auto" else [requested_codec]

    if backend in ("auto", "gstreamer"):
        for decoder_mode in decoder_order:
            if decoder_mode == "mpp" and not have_mpp:
                continue
            for codec in codec_order:
                if decoder_mode == "software":
                    if codec == "h264" and not have_avdec_h264:
                        continue
                    if codec == "h265" and not have_avdec_h265:
                        continue

                pipeline = build_gstreamer_pipeline(
                    camera.url,
                    codec,
                    decoder_mode,
                    tile_width,
                    tile_height,
                    latency_ms,
                    disable_afbc,
                )
                decoder_label = {
                    "mpp": "MPP",
                    "software": "SW",
                    "decodebin": "DECODEBIN",
                }[decoder_mode]
                label = f"GST/{decoder_label}-{codec.upper()}"
                sources.append(CaptureSource("gstreamer", label, pipeline))

    if backend in ("auto", "ffmpeg"):
        sources.append(CaptureSource("ffmpeg", "FFMPEG", None))

    if not sources:
        raise RuntimeError("No usable capture backend/decoder was found.")

    return sources


class RTSPReader:
    def __init__(
        self,
        config: CameraConfig,
        sources: list[CaptureSource],
        tile_width: int,
        tile_height: int,
        reconnect_sec: float,
        read_timeout_ms: int,
        show_pipeline: bool,
    ) -> None:
        self.config = config
        self.sources = sources
        self.tile_width = tile_width
        self.tile_height = tile_height
        self.reconnect_sec = reconnect_sec
        self.read_timeout_ms = read_timeout_ms
        self.show_pipeline = show_pipeline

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
        self._source_index = 0

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._worker,
            name=f"rtsp-{self.config.name}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def join(self, timeout: float = 3.0) -> None:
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

    def _open_gstreamer(self, source: CaptureSource) -> Optional[cv2.VideoCapture]:
        assert source.pipeline is not None

        if self.show_pipeline:
            print(
                f"[PIPELINE] {self.config.name} {source.label}: "
                f"{redact_url(source.pipeline)}"
            )

        params = []
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            params += [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000]
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            params += [cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.read_timeout_ms]

        cap: Optional[cv2.VideoCapture] = None
        if params:
            try:
                cap = cv2.VideoCapture(
                    source.pipeline,
                    cv2.CAP_GSTREAMER,
                    params,
                )
            except (TypeError, cv2.error):
                cap = None

        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            cap = cv2.VideoCapture(source.pipeline, cv2.CAP_GSTREAMER)

        if cap.isOpened():
            return cap

        cap.release()
        return None

    def _open_ffmpeg(self) -> Optional[cv2.VideoCapture]:
        os.environ.setdefault(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS",
            "rtsp_transport;tcp|fflags;nobuffer|max_delay;500000|stimeout;5000000",
        )

        params = []
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            params += [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000]
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            params += [cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.read_timeout_ms]

        cap: Optional[cv2.VideoCapture] = None
        if params:
            try:
                cap = cv2.VideoCapture(
                    self.config.url,
                    cv2.CAP_FFMPEG,
                    params,
                )
            except (TypeError, cv2.error):
                cap = None

        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            cap = cv2.VideoCapture(self.config.url, cv2.CAP_FFMPEG)

        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap

        cap.release()
        return None

    def _open_source(self, source: CaptureSource) -> Optional[cv2.VideoCapture]:
        self._set_state(status="CONNECTING", backend=source.label, error="")
        if source.kind == "gstreamer":
            return self._open_gstreamer(source)
        if source.kind == "ffmpeg":
            return self._open_ffmpeg()
        return None

    def _advance_source(self) -> None:
        self._source_index = (self._source_index + 1) % len(self.sources)

    def _worker(self) -> None:
        while not self._stop_event.is_set():
            source = self.sources[self._source_index]
            cap = self._open_source(source)
            self._capture = cap

            if cap is None:
                error = f"Open failed; next={self.sources[(self._source_index + 1) % len(self.sources)].label}"
                print(f"[WARN] {self.config.name} {source.label}: {error}")
                self._set_state(status="FALLBACK", backend=source.label, error=error)
                self._advance_source()
                self._stop_event.wait(self.reconnect_sec)
                continue

            self._set_state(status="CONNECTED", backend=source.label, error="")
            fps_count = 0
            fps_value = 0.0
            fps_start = time.monotonic()
            frame_count = 0

            try:
                while not self._stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None or frame.size == 0:
                        next_label = self.sources[
                            (self._source_index + 1) % len(self.sources)
                        ].label
                        error = f"No frame; next={next_label}"
                        print(f"[WARN] {self.config.name} {source.label}: {error}")
                        self._set_state(
                            status="FALLBACK",
                            backend=source.label,
                            error=error,
                        )
                        self._advance_source()
                        break

                    frame_count += 1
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
                            else fps_value * 0.7 + current_fps * 0.3
                        )
                        fps_count = 0
                        fps_start = now

                    self._publish_frame(frame, fps_value)

            except Exception as exc:
                next_label = self.sources[
                    (self._source_index + 1) % len(self.sources)
                ].label
                error = f"{exc}; next={next_label}"
                print(f"[WARN] {self.config.name} {source.label}: {error}")
                self._set_state(
                    status="FALLBACK",
                    backend=source.label,
                    error=error,
                )
                self._advance_source()
            finally:
                cap.release()
                self._capture = None

            self._stop_event.wait(self.reconnect_sec)

        if self._capture is not None:
            self._capture.release()
        self._set_state(status="STOPPED")


def draw_text(
    image: np.ndarray,
    text: str,
    position: tuple[int, int],
    scale: float = 0.55,
    thickness: int = 1,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    x, y = position
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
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

    line1 = f"{reader.config.name}  {reader.config.address}  FPS:{state['fps']:.1f}"
    line2 = f"{effective_status} / {state['backend']}"

    draw_text(tile, line1, (10, 25), scale=0.58, thickness=1)
    draw_text(tile, line2, (10, tile_height - 12), scale=0.48, thickness=1)
    return tile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FW1193-PEF 4-channel RTSP 2x2 viewer v2"
    )
    parser.add_argument("--config", default="cameras.txt")
    parser.add_argument("--username", default="root")
    parser.add_argument("--password", default="root")
    parser.add_argument("--path", default="/cam0_1")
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
    )
    parser.add_argument(
        "--codec",
        choices=("auto", "h264", "h265"),
        default="auto",
        help="RTSP video codec; auto tries H.264 and then H.265",
    )
    parser.add_argument(
        "--strict-decoder",
        action="store_true",
        help="Do not fall back from the requested GStreamer decoder",
    )
    parser.add_argument("--latency", type=int, default=150)
    parser.add_argument("--reconnect-sec", type=float, default=1.0)
    parser.add_argument("--read-timeout-ms", type=int, default=4000)
    parser.add_argument("--stale-sec", type=float, default=2.0)
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--show-pipeline", action="store_true")
    parser.add_argument("--window-name", default="FW1193-PEF RTSP 2x2")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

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

    print("[INFO] FW1193-PEF 4-camera RTSP viewer v2")
    print(f"[INFO] backend         : {args.backend}")
    print(f"[INFO] decoder request : {args.decoder}")
    print(f"[INFO] codec request   : {args.codec}")
    print(f"[INFO] mppvideodec     : {'YES' if gst_element_exists('mppvideodec') else 'NO'}")
    print(
        f"[INFO] mpp arm-afbc    : "
        f"{'disable' if gst_element_has_property('mppvideodec', 'arm-afbc') else 'not exposed'}"
    )
    print(f"[INFO] output size     : {args.tile_width * 2}x{args.tile_height * 2}")

    readers: list[RTSPReader] = []
    for camera in cameras:
        sources = build_capture_sources(
            camera,
            args.backend,
            args.decoder,
            args.codec,
            args.strict_decoder,
            args.tile_width,
            args.tile_height,
            args.latency,
        )
        print(
            f"[INFO] {camera.name} {camera.address}: "
            + " -> ".join(source.label for source in sources)
        )
        readers.append(
            RTSPReader(
                camera,
                sources,
                args.tile_width,
                args.tile_height,
                args.reconnect_sec,
                args.read_timeout_ms,
                args.show_pipeline,
            )
        )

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
                create_tile(reader, args.tile_width, args.tile_height, args.stale_sec)
                for reader in readers
            ]
            mosaic = np.vstack(
                (
                    np.hstack((tiles[0], tiles[1])),
                    np.hstack((tiles[2], tiles[3])),
                )
            )

            cv2.imshow(args.window_name, mosaic)
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):
                break
            if key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    args.window_name,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                )

            try:
                if cv2.getWindowProperty(args.window_name, cv2.WND_PROP_VISIBLE) < 1:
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
