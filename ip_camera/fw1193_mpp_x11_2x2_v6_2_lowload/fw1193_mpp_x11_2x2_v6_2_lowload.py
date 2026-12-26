#!/usr/bin/env python3
"""
FW1193-PEF 4-channel low-load RTSP viewer for OrangePi 5 Plus.

Optimized pipeline per channel:
    rtspsrc
      -> rtph264depay
      -> h264parse
      -> mppvideodec              # Rockchip HW decode
      -> queue
      -> videorate                # drop decoded frames
      -> NV12 at display FPS
      -> textoverlay
      -> queue
      -> compositor
      -> NV12
      -> xvimagesink

Default low-load mode:
    Source     : 720x480 @ 30 FPS
    Display    : 360x240 per tile @ 15 FPS
    Output     : 720x480 @ 15 FPS

The FPS shown on each tile is counted after videorate, immediately before
textoverlay/compositor. It is therefore the frame rate actually being sent
to the display composition path, not the raw decoder output rate.

Stream selection:
    --stream cam0_1
    --stream cam0_2

No OpenCV, FFmpeg, avdec_h264, or decodebin fallback is used.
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
    displayed_frames: int = 0
    source_width: int = 0
    source_height: int = 0
    last_display_frame: float = 0.0


def require_plugins(overlay_enabled: bool) -> None:
    required = [
        "rtspsrc",
        "rtph264depay",
        "h264parse",
        "mppvideodec",
        "queue",
        "videorate",
        "compositor",
        "capsfilter",
        "xvimagesink",
    ]
    if overlay_enabled:
        required.append("textoverlay")

    missing = [
        name for name in required
        if Gst.ElementFactory.find(name) is None
    ]
    if missing:
        raise RuntimeError(
            "missing GStreamer plugins: " + ", ".join(missing)
        )


def load_cameras(
    filename: str,
    username: str,
    password: str,
    port: int,
    stream_path: str,
) -> list[Camera]:
    config_path = Path(filename)
    if not config_path.is_file():
        raise FileNotFoundError(f"camera list not found: {config_path}")

    cameras: list[Camera] = []

    for raw_line in config_path.read_text(
        encoding="utf-8-sig"
    ).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        if "," in line:
            name, address = [part.strip() for part in line.split(",", 1)]
        else:
            address = line
            name = f"CAM{len(cameras) + 1}"

        if address.startswith(("rtsp://", "rtsps://")):
            url = address
            display_address = address.split("@")[-1].split("/")[0]
            display_address = display_address.split(":")[0]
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


def build_pipeline_description(
    cameras: list[Camera],
    tile_width: int,
    tile_height: int,
    display_fps: int,
    latency_ms: int,
    font_size: int,
    overlay_enabled: bool,
) -> str:
    output_width = tile_width * 2
    output_height = tile_height * 2

    parts = [
        "compositor name=mix background=black "
        "ignore-inactive-pads=true "
        f"sink_0::xpos=0 sink_0::ypos=0 "
        f"sink_0::width={tile_width} sink_0::height={tile_height} "
        f"sink_1::xpos={tile_width} sink_1::ypos=0 "
        f"sink_1::width={tile_width} sink_1::height={tile_height} "
        f"sink_2::xpos=0 sink_2::ypos={tile_height} "
        f"sink_2::width={tile_width} sink_2::height={tile_height} "
        f"sink_3::xpos={tile_width} sink_3::ypos={tile_height} "
        f"sink_3::width={tile_width} sink_3::height={tile_height} "
        f"! video/x-raw,format=NV12,width={output_width},"
        f"height={output_height},framerate={display_fps}/1 "
        "! identity name=output_probe silent=true "
        "! queue max-size-buffers=1 max-size-bytes=0 "
        "max-size-time=0 leaky=downstream "
        "! xvimagesink name=display sync=false qos=false "
        "force-aspect-ratio=true"
    ]

    for index, camera in enumerate(cameras):
        branch = (
            f'rtspsrc name=src{index} location="{camera.url}" '
            f"protocols=tcp latency={latency_ms} "
            "drop-on-latency=true "
            "! application/x-rtp,media=video,encoding-name=H264 "
            f"! rtph264depay name=depay{index} "
            f"! h264parse name=parse{index} config-interval=-1 "
            f"! mppvideodec name=dec{index} "
            "! queue max-size-buffers=1 max-size-bytes=0 "
            "max-size-time=0 leaky=downstream "
            f"! videorate name=rate{index} drop-only=true "
            f"! video/x-raw,format=NV12,framerate={display_fps}/1 "
            f"! identity name=display_probe{index} silent=true "
        )

        if overlay_enabled:
            initial_text = (
                f"{camera.name} | {camera.address} | "
                f"-- FPS | detecting -> {tile_width}x{tile_height}"
            )
            branch += (
                f'! textoverlay name=overlay{index} '
                f'text="{initial_text}" '
                "halignment=left valignment=top "
                "xpad=8 ypad=6 "
                "shaded-background=true "
                "draw-shadow=true draw-outline=true "
                f'font-desc="Sans Bold {font_size}" '
            )

        branch += (
            "! queue max-size-buffers=1 max-size-bytes=0 "
            "max-size-time=0 leaky=downstream "
            f"! mix.sink_{index}"
        )
        parts.append(branch)

    return " ".join(parts)


class Viewer:
    def __init__(
        self,
        pipeline: Gst.Pipeline,
        cameras: list[Camera],
        tile_width: int,
        tile_height: int,
        overlay_enabled: bool,
    ) -> None:
        self.pipeline = pipeline
        self.cameras = cameras
        self.tile_width = tile_width
        self.tile_height = tile_height
        self.overlay_enabled = overlay_enabled
        self.loop = GLib.MainLoop()
        self.exit_code = 0
        self.output_frames = 0
        self.last_output_frame = 0.0
        self.overlays: list[Gst.Element | None] = []

        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self._on_bus_message)

        output_probe = self.pipeline.get_by_name("output_probe")
        if output_probe is None:
            raise RuntimeError("output_probe element not found")
        output_probe_src = output_probe.get_static_pad("src")
        if output_probe_src is None:
            raise RuntimeError("output_probe src pad not found")
        output_probe_src.add_probe(
            Gst.PadProbeType.BUFFER,
            self._on_output_frame,
        )

        for index in range(4):
            decoder = self.pipeline.get_by_name(f"dec{index}")
            display_probe = self.pipeline.get_by_name(
                f"display_probe{index}"
            )

            if decoder is None:
                raise RuntimeError(f"decoder dec{index} not found")
            if display_probe is None:
                raise RuntimeError(
                    f"display_probe{index} element not found"
                )

            decoder_src = decoder.get_static_pad("src")
            probe_src = display_probe.get_static_pad("src")

            if decoder_src is None:
                raise RuntimeError(
                    f"decoder dec{index} src pad not found"
                )
            if probe_src is None:
                raise RuntimeError(
                    f"display_probe{index} src pad not found"
                )

            decoder_src.add_probe(
                Gst.PadProbeType.EVENT_DOWNSTREAM,
                self._on_decoder_event,
                index,
            )
            probe_src.add_probe(
                Gst.PadProbeType.BUFFER,
                self._on_display_frame,
                index,
            )

            if self.overlay_enabled:
                overlay = self.pipeline.get_by_name(f"overlay{index}")
                if overlay is None:
                    raise RuntimeError(
                        f"overlay overlay{index} not found"
                    )
                self.overlays.append(overlay)
            else:
                self.overlays.append(None)

        GLib.timeout_add_seconds(1, self._update_status)

    def _on_decoder_event(
        self,
        _pad: Gst.Pad,
        info: Gst.PadProbeInfo,
        index: int,
    ) -> Gst.PadProbeReturn:
        event = info.get_event()
        if event is None or event.type != Gst.EventType.CAPS:
            return Gst.PadProbeReturn.OK

        caps = event.parse_caps()
        if caps is None or caps.get_size() == 0:
            return Gst.PadProbeReturn.OK

        structure = caps.get_structure(0)
        camera = self.cameras[index]

        if structure.has_field("width"):
            camera.source_width = int(structure.get_value("width"))
        if structure.has_field("height"):
            camera.source_height = int(structure.get_value("height"))

        return Gst.PadProbeReturn.OK

    def _on_display_frame(
        self,
        _pad: Gst.Pad,
        info: Gst.PadProbeInfo,
        index: int,
    ) -> Gst.PadProbeReturn:
        if info.type & Gst.PadProbeType.BUFFER:
            camera = self.cameras[index]
            camera.displayed_frames += 1
            camera.last_display_frame = time.monotonic()

        return Gst.PadProbeReturn.OK

    def _on_output_frame(
        self,
        _pad: Gst.Pad,
        info: Gst.PadProbeInfo,
    ) -> Gst.PadProbeReturn:
        if info.type & Gst.PadProbeType.BUFFER:
            self.output_frames += 1
            self.last_output_frame = time.monotonic()
        return Gst.PadProbeReturn.OK

    def _update_status(self) -> bool:
        now = time.monotonic()
        status_items: list[str] = []
        output_fps = self.output_frames
        self.output_frames = 0
        output_stale = (
            self.last_output_frame == 0.0
            or now - self.last_output_frame > 3.0
        )
        output_text = "STALE" if output_stale else f"{output_fps}fps"

        for index, camera in enumerate(self.cameras):
            displayed_fps = camera.displayed_frames
            camera.displayed_frames = 0

            if camera.source_width > 0 and camera.source_height > 0:
                source_resolution = (
                    f"{camera.source_width}x{camera.source_height}"
                )
            else:
                source_resolution = "detecting"

            stale = (
                camera.last_display_frame == 0.0
                or now - camera.last_display_frame > 3.0
            )

            if stale:
                fps_text = "NO SIGNAL"
                console_fps = "STALE"
            else:
                fps_text = f"{displayed_fps} FPS"
                console_fps = f"{displayed_fps:2d}fps"

            if self.overlay_enabled:
                overlay = self.overlays[index]
                if overlay is not None:
                    overlay.set_property(
                        "text",
                        (
                            f"{camera.name} | {camera.address} | "
                            f"{fps_text} | "
                            f"{source_resolution} -> "
                            f"{self.tile_width}x{self.tile_height}"
                        ),
                    )

            status_items.append(
                f"{camera.name}:{console_fps}/"
                f"{source_resolution}->{self.tile_width}x"
                f"{self.tile_height}"
            )

        print(
            f"[DISPLAY] OUT:{output_text} | " + " | ".join(status_items),
            flush=True,
        )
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
            "FW1193 four-channel low-load MPP viewer with "
            "actual display-path FPS"
        )
    )
    parser.add_argument("--config", default="cameras.txt")
    parser.add_argument("--username", default="root")
    parser.add_argument("--password", default="root")
    parser.add_argument("--port", type=int, default=554)
    parser.add_argument(
        "--stream",
        choices=("cam0_1", "cam0_2"),
        default="cam0_1",
        help=(
            "Select the RTSP stream path: cam0_1 or cam0_2 "
            "(default: cam0_1)"
        ),
    )
    parser.add_argument(
        "--path",
        default=None,
        help=(
            "Optional custom RTSP path. When specified, this overrides "
            "--stream. Example: /Streaming/Channels/102"
        ),
    )
    parser.add_argument("--tile-width", type=int, default=360)
    parser.add_argument("--tile-height", type=int, default=240)
    parser.add_argument("--display-fps", type=int, default=15)
    parser.add_argument("--latency", type=int, default=150)
    parser.add_argument("--font-size", type=int, default=12)
    parser.add_argument("--display", default=":0")
    parser.add_argument("--no-overlay", action="store_true")
    parser.add_argument("--show-pipeline", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if (
        args.tile_width <= 0
        or args.tile_height <= 0
        or args.display_fps <= 0
        or args.font_size <= 0
    ):
        print("[ERROR] invalid numeric option", file=sys.stderr)
        return 2

    overlay_enabled = not args.no_overlay

    os.environ.setdefault("DISPLAY", args.display)
    Gst.init(None)

    try:
        require_plugins(overlay_enabled)

        selected_path = args.path or f"/{args.stream}"

        cameras = load_cameras(
            filename=args.config,
            username=args.username,
            password=args.password,
            port=args.port,
            stream_path=selected_path,
        )

        pipeline_description = build_pipeline_description(
            cameras=cameras,
            tile_width=args.tile_width,
            tile_height=args.tile_height,
            display_fps=args.display_fps,
            latency_ms=args.latency,
            font_size=args.font_size,
            overlay_enabled=overlay_enabled,
        )

        print("[INFO] FW1193 low-load 4-channel viewer")
        print("[INFO] Decoder      : mppvideodec x 4")
        print("[INFO] Rate limiter : videorate drop-only")
        print("[INFO] FPS counter  : post-videorate display path")
        print("[INFO] Compositor   : compositor")
        print("[INFO] Display      : xvimagesink / X11")
        print(f"[INFO] Overlay      : {overlay_enabled}")
        print("[INFO] FFmpeg       : not used")
        print("[INFO] OpenCV       : not used")
        print(f"[INFO] DISPLAY      : {os.environ.get('DISPLAY')}")
        print(f"[INFO] Stream       : {args.stream}")
        print(f"[INFO] RTSP path    : {selected_path}")
        print(
            f"[INFO] Output       : "
            f"{args.tile_width * 2}x{args.tile_height * 2} "
            f"@ {args.display_fps} FPS"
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
            overlay_enabled=overlay_enabled,
        )

        signal.signal(signal.SIGINT, viewer.stop)
        signal.signal(signal.SIGTERM, viewer.stop)

        return viewer.run()

    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
