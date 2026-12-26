#!/usr/bin/env python3
"""
FW1193-PEF 4-channel RTSP 2x2 viewer for OrangePi 5 Plus.

Strict video path:
    rtspsrc -> rtph264depay -> h264parse -> mppvideodec
    -> NV12 -> textoverlay -> compositor -> NV12 -> xvimagesink

Overlay per channel:
    CAMERA NAME | IP | decoded FPS | input resolution

Notes:
- H.264 decoding uses four mppvideodec instances.
- No OpenCV, FFmpeg, avdec_h264, or decodebin fallback.
- textoverlay is used only to draw labels; it is not a decoder.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import gi

gi.require_version("Gst", "1.0")
gi.require_version("GLib", "2.0")
from gi.repository import GLib, Gst


@dataclass
class Camera:
    name: str
    address: str
    url: str
    frames: int = 0
    width: int = 0
    height: int = 0
    last_frame_time: float = 0.0


def load_cameras(
    filename: str,
    username: str,
    password: str,
    port: int,
    stream_path: str,
) -> list[Camera]:
    path = Path(filename)
    if not path.is_file():
        raise FileNotFoundError(f"camera list not found: {path}")

    cameras: list[Camera] = []

    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        if "," in line:
            name, address = [item.strip() for item in line.split(",", 1)]
        else:
            address = line
            name = f"CAM{len(cameras) + 1}"

        if address.startswith(("rtsp://", "rtsps://")):
            url = address
            display_address = address.split("@")[-1].split("/")[0]
        else:
            auth = ""
            if username:
                auth = (
                    f"{quote(username, safe='')}:"
                    f"{quote(password, safe='')}@"
                )
            url = (
                f"rtsp://{auth}{address}:{port}/"
                f"{stream_path.lstrip('/')}"
            )
            display_address = address

        cameras.append(
            Camera(
                name=name or f"CAM{len(cameras) + 1}",
                address=display_address,
                url=url,
            )
        )

    if len(cameras) != 4:
        raise ValueError(
            f"exactly 4 cameras are required, found {len(cameras)}"
        )

    return cameras


def redact_url(url: str) -> str:
    if "@" not in url:
        return url

    scheme, remainder = url.split("://", 1)
    return f"{scheme}://***:***@{remainder.split('@', 1)[1]}"


def require_plugins() -> None:
    required = [
        "rtspsrc",
        "rtph264depay",
        "h264parse",
        "mppvideodec",
        "queue",
        "textoverlay",
        "compositor",
        "capsfilter",
        "xvimagesink",
    ]

    missing = [
        factory
        for factory in required
        if Gst.ElementFactory.find(factory) is None
    ]

    if missing:
        raise RuntimeError(
            "missing GStreamer plugins: " + ", ".join(missing)
        )


def build_pipeline_description(
    cameras: list[Camera],
    tile_width: int,
    tile_height: int,
    output_fps: int,
    latency_ms: int,
    font_size: int,
) -> str:
    output_width = tile_width * 2
    output_height = tile_height * 2

    parts = [
        "compositor name=mix background=black "
        f"sink_0::xpos=0 sink_0::ypos=0 "
        f"sink_0::width={tile_width} sink_0::height={tile_height} "
        f"sink_1::xpos={tile_width} sink_1::ypos=0 "
        f"sink_1::width={tile_width} sink_1::height={tile_height} "
        f"sink_2::xpos=0 sink_2::ypos={tile_height} "
        f"sink_2::width={tile_width} sink_2::height={tile_height} "
        f"sink_3::xpos={tile_width} sink_3::ypos={tile_height} "
        f"sink_3::width={tile_width} sink_3::height={tile_height} "
        f"! video/x-raw,format=NV12,width={output_width},"
        f"height={output_height},framerate={output_fps}/1 "
        "! queue max-size-buffers=2 max-size-bytes=0 "
        "max-size-time=0 leaky=downstream "
        "! xvimagesink name=display sync=false qos=false"
    ]

    for index, camera in enumerate(cameras):
        initial_text = (
            f"{camera.name} | {camera.address} | -- FPS | detecting"
        )

        parts.append(
            f'rtspsrc name=src{index} location="{camera.url}" '
            f"protocols=tcp latency={latency_ms} drop-on-latency=true "
            "! application/x-rtp,media=video,encoding-name=H264 "
            f"! rtph264depay name=depay{index} "
            f"! h264parse name=parse{index} config-interval=-1 "
            f"! mppvideodec name=dec{index} "
            f"! video/x-raw,format=NV12,framerate={output_fps}/1 "
            "! queue max-size-buffers=2 max-size-bytes=0 "
            "max-size-time=0 leaky=downstream "
            f'! textoverlay name=overlay{index} '
            f'text="{initial_text}" '
            "halignment=left valignment=top "
            "xpad=12 ypad=10 "
            "shaded-background=true "
            "draw-shadow=true draw-outline=true "
            f'font-desc="Sans Bold {font_size}" '
            f"! mix.sink_{index}"
        )

    return " ".join(parts)


class Viewer:
    def __init__(
        self,
        pipeline: Gst.Pipeline,
        cameras: list[Camera],
        tile_width: int,
        tile_height: int,
    ) -> None:
        self.pipeline = pipeline
        self.cameras = cameras
        self.tile_width = tile_width
        self.tile_height = tile_height
        self.loop = GLib.MainLoop()
        self.exit_code = 0
        self.overlays: list[Gst.Element] = []

        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self._on_bus_message)

        for index, camera in enumerate(self.cameras):
            decoder = self.pipeline.get_by_name(f"dec{index}")
            overlay = self.pipeline.get_by_name(f"overlay{index}")

            if decoder is None:
                raise RuntimeError(f"decoder dec{index} not found")
            if overlay is None:
                raise RuntimeError(f"overlay overlay{index} not found")

            decoder_src = decoder.get_static_pad("src")
            if decoder_src is None:
                raise RuntimeError(
                    f"decoder dec{index} src pad not found"
                )

            decoder_src.add_probe(
                Gst.PadProbeType.BUFFER,
                self._on_decoded_frame,
                index,
            )
            self.overlays.append(overlay)

        GLib.timeout_add_seconds(1, self._update_status)

    def _on_decoded_frame(
        self,
        pad: Gst.Pad,
        info: Gst.PadProbeInfo,
        index: int,
    ) -> Gst.PadProbeReturn:
        if not (info.type & Gst.PadProbeType.BUFFER):
            return Gst.PadProbeReturn.OK

        camera = self.cameras[index]
        camera.frames += 1
        camera.last_frame_time = time.monotonic()

        caps = pad.get_current_caps()
        if caps is not None and caps.get_size() > 0:
            structure = caps.get_structure(0)

            if structure.has_field("width"):
                camera.width = int(structure.get_value("width"))
            if structure.has_field("height"):
                camera.height = int(structure.get_value("height"))

        return Gst.PadProbeReturn.OK

    def _update_status(self) -> bool:
        now = time.monotonic()
        console_items: list[str] = []

        for index, camera in enumerate(self.cameras):
            fps = camera.frames
            camera.frames = 0

            if camera.width > 0 and camera.height > 0:
                resolution = f"{camera.width}x{camera.height}"
            else:
                resolution = "detecting"

            stale = (
                camera.last_frame_time == 0.0
                or now - camera.last_frame_time > 3.0
            )

            if stale:
                fps_text = "NO SIGNAL"
                console_state = "STALE"
            else:
                fps_text = f"{fps} FPS"
                console_state = f"{fps:2d}fps"

            overlay_text = (
                f"{camera.name} | {camera.address} | "
                f"{fps_text} | {resolution}"
            )
            self.overlays[index].set_property("text", overlay_text)

            console_items.append(
                f"{camera.name}:{console_state}/{resolution}"
            )

        print("[STATUS] " + " | ".join(console_items), flush=True)
        return True

    def _on_bus_message(
        self,
        _bus: Gst.Bus,
        message: Gst.Message,
    ) -> None:
        if message.type == Gst.MessageType.ERROR:
            error, debug = message.parse_error()
            source_name = (
                message.src.get_name()
                if message.src is not None
                else "unknown"
            )

            print(
                f"[GST ERROR] {source_name}: {error.message}",
                file=sys.stderr,
            )
            if debug:
                print(f"[GST DEBUG] {debug}", file=sys.stderr)

            self.exit_code = 1
            self.loop.quit()

        elif message.type == Gst.MessageType.WARNING:
            warning, debug = message.parse_warning()
            source_name = (
                message.src.get_name()
                if message.src is not None
                else "unknown"
            )

            print(
                f"[GST WARN] {source_name}: {warning.message}",
                file=sys.stderr,
            )
            if debug:
                print(f"[GST DEBUG] {debug}", file=sys.stderr)

        elif message.type == Gst.MessageType.EOS:
            print("[INFO] end of stream")
            self.loop.quit()

        elif (
            message.type == Gst.MessageType.STATE_CHANGED
            and message.src == self.pipeline
        ):
            old, new, pending = message.parse_state_changed()
            print(
                f"[STATE] {old.value_nick} -> {new.value_nick} "
                f"(pending={pending.value_nick})"
            )

    def stop(self, *_args) -> None:
        if self.loop.is_running():
            self.loop.quit()

    def run(self) -> int:
        result = self.pipeline.set_state(Gst.State.PLAYING)

        if result == Gst.StateChangeReturn.FAILURE:
            print(
                "[ERROR] pipeline failed to enter PLAYING",
                file=sys.stderr,
            )
            self.pipeline.set_state(Gst.State.NULL)
            return 1

        try:
            self.loop.run()
        finally:
            self.pipeline.set_state(Gst.State.NULL)

        return self.exit_code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "FW1193 four-channel MPP hardware-decoded X11 viewer "
            "with per-camera IP/FPS/resolution overlay"
        )
    )
    parser.add_argument("--config", default="cameras.txt")
    parser.add_argument("--username", default="root")
    parser.add_argument("--password", default="root")
    parser.add_argument("--port", type=int, default=554)
    parser.add_argument("--path", default="/cam0_1")
    parser.add_argument("--tile-width", type=int, default=640)
    parser.add_argument("--tile-height", type=int, default=360)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--latency", type=int, default=150)
    parser.add_argument("--font-size", type=int, default=18)
    parser.add_argument("--display", default=":0")
    parser.add_argument("--show-pipeline", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if (
        args.tile_width <= 0
        or args.tile_height <= 0
        or args.fps <= 0
        or args.font_size <= 0
    ):
        print("[ERROR] invalid numeric option", file=sys.stderr)
        return 2

    os.environ.setdefault("DISPLAY", args.display)
    Gst.init(None)

    try:
        require_plugins()

        cameras = load_cameras(
            filename=args.config,
            username=args.username,
            password=args.password,
            port=args.port,
            stream_path=args.path,
        )

        pipeline_description = build_pipeline_description(
            cameras=cameras,
            tile_width=args.tile_width,
            tile_height=args.tile_height,
            output_fps=args.fps,
            latency_ms=args.latency,
            font_size=args.font_size,
        )

        print("[INFO] Decoder    : mppvideodec x 4")
        print("[INFO] Overlay    : IP / FPS / input resolution")
        print("[INFO] Compositor : compositor")
        print("[INFO] Display    : xvimagesink / X11")
        print("[INFO] FFmpeg     : not used")
        print("[INFO] OpenCV     : not used")
        print(f"[INFO] DISPLAY    : {os.environ.get('DISPLAY')}")
        print(
            f"[INFO] Output     : "
            f"{args.tile_width * 2}x{args.tile_height * 2}"
        )

        for camera in cameras:
            print(f"[INFO] {camera.name}: {redact_url(camera.url)}")

        if args.show_pipeline:
            print("[PIPELINE]", pipeline_description)

        pipeline = Gst.parse_launch(pipeline_description)
        viewer = Viewer(
            pipeline=pipeline,
            cameras=cameras,
            tile_width=args.tile_width,
            tile_height=args.tile_height,
        )

        signal.signal(signal.SIGINT, viewer.stop)
        signal.signal(signal.SIGTERM, viewer.stop)

        return viewer.run()

    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
