#!/usr/bin/env python3
"""
FW1193-PEF 4-channel RTSP 2x2 viewer v3
Strict RK3588 MPP hardware decode + OpenGL composition.

Important:
- Does NOT import OpenCV.
- Does NOT use FFmpeg.
- Does NOT fall back to a software decoder.
- All four streams are decoded by mppvideodec.
- glvideomixer performs 2x2 scaling/composition with OpenGL.

cameras.txt formats:
    192.168.0.88
    CAM1,192.168.0.88
    CAM1,192.168.0.88,h264
    CAM1,rtsp://root:root@192.168.0.88:554/cam0_1,h264

Stop:
    Ctrl+C
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import gi

gi.require_version("Gst", "1.0")
gi.require_version("GLib", "2.0")
from gi.repository import GLib, Gst  # noqa: E402


@dataclass(frozen=True)
class CameraConfig:
    name: str
    address: str
    url: str
    codec: str


@dataclass
class CameraRuntime:
    config: CameraConfig
    frames: int = 0
    total_frames: int = 0
    linked: bool = False


def element_exists(name: str) -> bool:
    return Gst.ElementFactory.find(name) is not None


def require_elements(names: list[str]) -> None:
    missing = sorted({name for name in names if not element_exists(name)})
    if missing:
        raise RuntimeError(
            "Required GStreamer elements are missing: " + ", ".join(missing)
        )


def set_if_supported(element: Gst.Element, prop: str, value) -> bool:
    if element.find_property(prop) is None:
        return False
    element.set_property(prop, value)
    return True


def link_elements(*elements: Gst.Element) -> None:
    for left, right in zip(elements, elements[1:]):
        if not left.link(right):
            raise RuntimeError(
                f"Cannot link {left.get_name()} -> {right.get_name()}"
            )


def create_element(factory: str, name: str) -> Gst.Element:
    element = Gst.ElementFactory.make(factory, name)
    if element is None:
        raise RuntimeError(f"Cannot create GStreamer element: {factory}")
    return element


def sanitize_name(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value)


def make_rtsp_url(
    address: str,
    username: str,
    password: str,
    path: str,
    port: int,
) -> str:
    if address.lower().startswith(("rtsp://", "rtsps://")):
        return address

    auth = ""
    if username:
        auth = f"{quote(username, safe='')}:{quote(password, safe='')}@"

    rtsp_path = "/" + path.lstrip("/")
#    return f"rtsp://{auth}{address}:{port}{rtsp_path}"
    return f"rtsp://{auth}{address}{rtsp_path}"


def redact_url(url: str) -> str:
    if "://" not in url or "@" not in url:
        return url
    scheme, remainder = url.split("://", 1)
    host_part = remainder.split("@", 1)[1]
    return f"{scheme}://***:***@{host_part}"


def load_cameras(args: argparse.Namespace) -> list[CameraConfig]:
    config_path = Path(args.config)
    if not config_path.is_file():
        raise FileNotFoundError(f"Camera file does not exist: {config_path}")

    result: list[CameraConfig] = []

    for raw_line in config_path.read_text(
        encoding="utf-8-sig"
    ).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        fields = [field.strip() for field in line.split(",")]

        if len(fields) == 1:
            name = f"CAM{len(result) + 1}"
            address = fields[0]
            codec = args.codec
        elif len(fields) == 2:
            name, address = fields
            codec = args.codec
        elif len(fields) == 3:
            name, address, codec = fields
        else:
            raise ValueError(f"Invalid cameras.txt line: {raw_line}")

        codec = codec.lower()
        if codec not in ("h264", "h265"):
            raise ValueError(
                f"{name}: codec must be h264 or h265, got {codec!r}"
            )

        url = make_rtsp_url(
            address,
            args.username,
            args.password,
            args.path,
            args.port,
        )

        if address.lower().startswith(("rtsp://", "rtsps://")):
            display_address = address.split("@")[-1].split("/")[0]
        else:
            display_address = address

        result.append(
            CameraConfig(
                name=name or f"CAM{len(result) + 1}",
                address=display_address,
                url=url,
                codec=codec,
            )
        )

    if len(result) != 4:
        raise ValueError(
            f"Exactly four cameras are required; found {len(result)}"
        )

    return result


class MPPGridViewer:
    def __init__(
        self,
        cameras: list[CameraConfig],
        args: argparse.Namespace,
    ) -> None:
        self.cameras = cameras
        self.args = args
        self.pipeline: Optional[Gst.Pipeline] = None
        self.loop: Optional[GLib.MainLoop] = None
        self.exit_code = 0
        self.stop_requested = False
        self.runtime: list[CameraRuntime] = [
            CameraRuntime(camera) for camera in cameras
        ]

    def build(self) -> None:
        required = [
            "rtspsrc",
            "queue",
            "capsfilter",
            "mppvideodec",
            "glupload",
            "glcolorconvert",
            "glvideomixer",
            "glimagesink",
        ]

        for camera in self.cameras:
            if camera.codec == "h264":
                required.extend(["rtph264depay", "h264parse"])
            else:
                required.extend(["rtph265depay", "h265parse"])

        require_elements(required)

        self.pipeline = Gst.Pipeline.new("fw1193-mpp-grid")
        if self.pipeline is None:
            raise RuntimeError("Cannot create GStreamer pipeline")

        mixer = create_element("glvideomixer", "grid_mixer")
        sink = create_element("glimagesink", "display_sink")

        # Do not put a GLMemory capsfilter after glvideomixer.
        # glvideomixer is a GstGLMixerBin and some OrangePi GStreamer builds
        # cannot establish the static mixer -> capsfilter link even though
        # runtime GL caps negotiation would be valid. The official GStreamer
        # topology is simply: glvideomixer ! glimagesink.
        #
        # The output canvas size is derived from each requested mixer pad's
        # xpos/ypos/width/height properties below. Four 640x360 pads arranged
        # at (0,0), (640,0), (0,360), (640,360) produce 1280x720.
        set_if_supported(mixer, "background", 1)  # black when supported
        set_if_supported(sink, "sync", False)
        set_if_supported(sink, "qos", False)
        set_if_supported(sink, "force-aspect-ratio", True)

        self.pipeline.add(mixer)
        self.pipeline.add(sink)
        if not mixer.link(sink):
            raise RuntimeError("Cannot link grid_mixer -> display_sink")

        positions = [
            (0, 0),
            (self.args.tile_width, 0),
            (0, self.args.tile_height),
            (self.args.tile_width, self.args.tile_height),
        ]

        for index, camera in enumerate(self.cameras):
            self._add_camera_branch(
                index=index,
                camera=camera,
                runtime=self.runtime[index],
                mixer=mixer,
                xpos=positions[index][0],
                ypos=positions[index][1],
            )

        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self._on_bus_message)

        GLib.timeout_add_seconds(1, self._report_fps)
        GLib.timeout_add_seconds(5, self._check_stream_health)

    def _add_camera_branch(
        self,
        index: int,
        camera: CameraConfig,
        runtime: CameraRuntime,
        mixer: Gst.Element,
        xpos: int,
        ypos: int,
    ) -> None:
        assert self.pipeline is not None

        suffix = sanitize_name(f"{index}_{camera.name}")

        source = create_element("rtspsrc", f"src_{suffix}")
        depay_name = (
            "rtph264depay" if camera.codec == "h264" else "rtph265depay"
        )
        parse_name = "h264parse" if camera.codec == "h264" else "h265parse"

        depay = create_element(depay_name, f"depay_{suffix}")
        parser = create_element(parse_name, f"parse_{suffix}")
        queue_in = create_element("queue", f"queue_in_{suffix}")
        decoder = create_element("mppvideodec", f"mpp_{suffix}")
        raw_caps = create_element("capsfilter", f"raw_caps_{suffix}")
        queue_gl = create_element("queue", f"queue_gl_{suffix}")
        glupload = create_element("glupload", f"glupload_{suffix}")
        glconvert = create_element("glcolorconvert", f"glconvert_{suffix}")

        source.set_property("location", camera.url)
        source.set_property("latency", self.args.latency)

        # GstRTSPLowerTrans.TCP has the flag value 4.
        # Numeric use avoids requiring the optional GstRtsp introspection module.
        source.set_property("protocols", 4)

        set_if_supported(source, "drop-on-latency", True)
        set_if_supported(source, "tcp-timeout", self.args.tcp_timeout * 1_000_000)
        set_if_supported(source, "retry", self.args.rtsp_retry)
        set_if_supported(source, "do-rtsp-keep-alive", True)

        set_if_supported(parser, "config-interval", -1)

        for queue in (queue_in, queue_gl):
            queue.set_property("max-size-buffers", 4)
            queue.set_property("max-size-bytes", 0)
            queue.set_property("max-size-time", 0)
            # GstQueueLeaky.DOWNSTREAM = 2
            queue.set_property("leaky", 2)

        # Disable Rockchip AFBC output because glupload commonly receives
        # linear NV12 more reliably on OrangePi desktop images.
        afbc_disabled = set_if_supported(decoder, "arm-afbc", False)
        if afbc_disabled:
            print(f"[INFO] {camera.name}: mppvideodec arm-afbc=false")

        raw_caps.set_property(
            "caps",
            Gst.Caps.from_string("video/x-raw,format=NV12"),
        )

        elements = [
            source,
            depay,
            parser,
            queue_in,
            decoder,
            raw_caps,
            queue_gl,
            glupload,
            glconvert,
        ]
        for element in elements:
            self.pipeline.add(element)

        # rtspsrc has dynamic pads, so source -> depay is connected in
        # _on_rtsp_pad_added().
        link_elements(
            depay,
            parser,
            queue_in,
            decoder,
            raw_caps,
            queue_gl,
            glupload,
            glconvert,
        )

        source.connect(
            "pad-added",
            self._on_rtsp_pad_added,
            depay,
            runtime,
        )

        mixer_pad = mixer.request_pad_simple("sink_%u")
        if mixer_pad is None:
            template = mixer.get_pad_template("sink_%u")
            if template is None:
                raise RuntimeError("glvideomixer sink pad template not found")
            mixer_pad = mixer.request_pad(template, None, None)

        if mixer_pad is None:
            raise RuntimeError(f"{camera.name}: cannot request mixer sink pad")

        mixer_pad.set_property("xpos", xpos)
        mixer_pad.set_property("ypos", ypos)
        mixer_pad.set_property("width", self.args.tile_width)
        mixer_pad.set_property("height", self.args.tile_height)
        set_if_supported(mixer_pad, "alpha", 1.0)

        gl_src_pad = glconvert.get_static_pad("src")
        if gl_src_pad is None:
            raise RuntimeError(f"{camera.name}: glcolorconvert src pad missing")

        link_result = gl_src_pad.link(mixer_pad)
        if link_result != Gst.PadLinkReturn.OK:
            raise RuntimeError(
                f"{camera.name}: cannot link GL branch to mixer: "
                f"{link_result.value_nick}"
            )

        decoder_src = decoder.get_static_pad("src")
        if decoder_src is None:
            raise RuntimeError(f"{camera.name}: MPP decoder src pad missing")

        decoder_src.add_probe(
            Gst.PadProbeType.BUFFER,
            self._fps_probe,
            runtime,
        )

    def _on_rtsp_pad_added(
        self,
        source: Gst.Element,
        new_pad: Gst.Pad,
        depay: Gst.Element,
        runtime: CameraRuntime,
    ) -> None:
        if runtime.linked:
            return

        caps = new_pad.get_current_caps()
        if caps is None:
            caps = new_pad.query_caps(None)
        if caps is None or caps.get_size() == 0:
            return

        structure = caps.get_structure(0)
        media = structure.get_string("media") or ""
        encoding = structure.get_string("encoding-name") or ""

        if media.lower() != "video":
            return

        expected = runtime.config.codec.upper()
        normalized_encoding = encoding.upper()

        if expected == "H264" and "H264" not in normalized_encoding:
            print(
                f"[WARN] {runtime.config.name}: received {encoding}, "
                "but cameras.txt specifies h264"
            )
            return

        if expected == "H265" and not (
            "H265" in normalized_encoding or "HEVC" in normalized_encoding
        ):
            print(
                f"[WARN] {runtime.config.name}: received {encoding}, "
                "but cameras.txt specifies h265"
            )
            return

        sink_pad = depay.get_static_pad("sink")
        if sink_pad is None or sink_pad.is_linked():
            return

        result = new_pad.link(sink_pad)
        if result == Gst.PadLinkReturn.OK:
            runtime.linked = True
            print(
                f"[INFO] {runtime.config.name}: RTSP {encoding} pad linked"
            )
        else:
            print(
                f"[ERROR] {runtime.config.name}: RTSP pad link failed: "
                f"{result.value_nick}",
                file=sys.stderr,
            )

    @staticmethod
    def _fps_probe(
        _pad: Gst.Pad,
        info: Gst.PadProbeInfo,
        runtime: CameraRuntime,
    ) -> Gst.PadProbeReturn:
        if info.type & Gst.PadProbeType.BUFFER:
            runtime.frames += 1
            runtime.total_frames += 1
        return Gst.PadProbeReturn.OK

    def _report_fps(self) -> bool:
        if self.stop_requested:
            return False

        report = []
        for runtime in self.runtime:
            report.append(
                f"{runtime.config.name}:{runtime.frames:2d}fps"
            )
            runtime.frames = 0

        print("[FPS] " + " | ".join(report), flush=True)
        return True

    def _check_stream_health(self) -> bool:
        if self.stop_requested:
            return False

        stalled = [
            runtime.config.name
            for runtime in self.runtime
            if runtime.total_frames == 0
        ]
        if stalled:
            print(
                "[WARN] No decoded frame yet: " + ", ".join(stalled),
                file=sys.stderr,
            )
        return True

    def _on_bus_message(
        self,
        _bus: Gst.Bus,
        message: Gst.Message,
    ) -> None:
        message_type = message.type

        if message_type == Gst.MessageType.ERROR:
            error, debug = message.parse_error()
            source_name = (
                message.src.get_name() if message.src is not None else "unknown"
            )
            print(
                f"[GST ERROR] source={source_name}: {error.message}",
                file=sys.stderr,
            )
            if debug:
                print(f"[GST DEBUG] {debug}", file=sys.stderr)

            # Strict hardware mode: never switch to avdec or FFmpeg.
            self.exit_code = 1
            self.request_stop()

        elif message_type == Gst.MessageType.EOS:
            print("[INFO] End of stream")
            self.exit_code = 0
            self.request_stop()

        elif message_type == Gst.MessageType.WARNING:
            warning, debug = message.parse_warning()
            source_name = (
                message.src.get_name() if message.src is not None else "unknown"
            )
            print(
                f"[GST WARN] source={source_name}: {warning.message}",
                file=sys.stderr,
            )
            if self.args.gst_debug_messages and debug:
                print(f"[GST DEBUG] {debug}", file=sys.stderr)

        elif message_type == Gst.MessageType.STATE_CHANGED:
            if message.src == self.pipeline:
                old, new, pending = message.parse_state_changed()
                print(
                    f"[STATE] {old.value_nick} -> {new.value_nick} "
                    f"(pending={pending.value_nick})"
                )

    def request_stop(self) -> None:
        self.stop_requested = True
        if self.loop is not None and self.loop.is_running():
            self.loop.quit()

    def run(self) -> int:
        if self.pipeline is None:
            self.build()
        assert self.pipeline is not None

        self.loop = GLib.MainLoop()

        state_result = self.pipeline.set_state(Gst.State.PLAYING)
        if state_result == Gst.StateChangeReturn.FAILURE:
            print(
                "[ERROR] Failed to start strict MPP GStreamer pipeline",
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
            "FW1193-PEF 4-camera RTSP 2x2 viewer using strict "
            "RK3588 MPP hardware decoding"
        )
    )
    parser.add_argument("--config", default="cameras.txt")
    parser.add_argument("--username", default="root")
    parser.add_argument("--password", default="root")
    parser.add_argument("--path", default="/cam0_1")
    parser.add_argument("--port", type=int, default=554)

    parser.add_argument(
        "--codec",
        choices=("h264", "h265"),
        default="h264",
        help="Default codec when a cameras.txt line omits it",
    )
    parser.add_argument("--tile-width", type=int, default=640)
    parser.add_argument("--tile-height", type=int, default=360)
    parser.add_argument("--latency", type=int, default=150)
    parser.add_argument(
        "--tcp-timeout",
        type=int,
        default=5,
        help="RTSP TCP timeout in seconds",
    )
    parser.add_argument(
        "--rtsp-retry",
        type=int,
        default=3,
        help="rtspsrc retry count",
    )
    parser.add_argument(
        "--restart-sec",
        type=float,
        default=3.0,
        help="Restart the full hardware pipeline after a GStreamer error; "
             "0 disables restart",
    )
    parser.add_argument("--gst-debug-messages", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.tile_width <= 0 or args.tile_height <= 0:
        print("[ERROR] Invalid tile size", file=sys.stderr)
        return 2

    Gst.init(None)

    try:
        cameras = load_cameras(args)
    except (OSError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    print("[INFO] FW1193 strict hardware viewer v3")
    print("[INFO] Decoder     : mppvideodec only")
    print("[INFO] Compositor  : glvideomixer")
    print("[INFO] Display     : glimagesink")
    print("[INFO] OpenCV      : not used")
    print("[INFO] FFmpeg      : not used")
    print(
        f"[INFO] Output      : "
        f"{args.tile_width * 2}x{args.tile_height * 2}"
    )

    for camera in cameras:
        print(
            f"[INFO] {camera.name}: {redact_url(camera.url)} "
            f"codec={camera.codec}"
        )

    viewer_holder: list[Optional[MPPGridViewer]] = [None]
    terminating = False

    def handle_signal(_signum, _frame) -> None:
        nonlocal terminating
        terminating = True
        viewer = viewer_holder[0]
        if viewer is not None:
            viewer.request_stop()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    while not terminating:
        try:
            viewer = MPPGridViewer(cameras, args)
            viewer_holder[0] = viewer
            viewer.build()
            exit_code = viewer.run()
        except Exception as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            exit_code = 1
        finally:
            viewer_holder[0] = None

        if terminating or exit_code == 0:
            return 0

        if args.restart_sec <= 0:
            return exit_code

        print(
            f"[INFO] Strict hardware pipeline restart in "
            f"{args.restart_sec:.1f}s"
        )
        deadline = time.monotonic() + args.restart_sec
        while not terminating and time.monotonic() < deadline:
            time.sleep(0.1)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
