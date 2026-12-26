#!/usr/bin/env python3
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
from gi.repository import Gst, GLib


@dataclass
class Camera:
    name: str
    address: str
    url: str


def load_cameras(path: str, user: str, password: str, port: int, stream_path: str):
    cfg = Path(path)
    if not cfg.is_file():
        raise FileNotFoundError(f"camera list not found: {cfg}")

    cams = []
    for raw in cfg.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue

        if "," in line:
            name, address = [x.strip() for x in line.split(",", 1)]
        else:
            address = line
            name = f"CAM{len(cams) + 1}"

        if address.startswith(("rtsp://", "rtsps://")):
            url = address
            display_address = address.split("@")[-1].split("/")[0]
        else:
            auth = ""
            if user:
                auth = f"{quote(user, safe='')}:{quote(password, safe='')}@"
            url = f"rtsp://{auth}{address}:{port}/" + stream_path.lstrip("/")
            display_address = address

        cams.append(Camera(name or f"CAM{len(cams)+1}", display_address, url))

    if len(cams) != 4:
        raise ValueError(f"exactly 4 cameras are required, found {len(cams)}")
    return cams


def redact(url: str):
    if "@" not in url:
        return url
    scheme, rest = url.split("://", 1)
    return scheme + "://***:***@" + rest.split("@", 1)[1]


def plugin_check():
    required = [
        "rtspsrc", "rtph264depay", "h264parse", "mppvideodec",
        "queue", "compositor", "capsfilter", "xvimagesink"
    ]
    missing = [x for x in required if Gst.ElementFactory.find(x) is None]
    if missing:
        raise RuntimeError("missing GStreamer plugins: " + ", ".join(missing))


def build_pipeline(cams, tile_w, tile_h, fps, latency):
    out_w = tile_w * 2
    out_h = tile_h * 2

    parts = [
        "compositor name=mix background=black "
        f"sink_0::xpos=0 sink_0::ypos=0 "
        f"sink_0::width={tile_w} sink_0::height={tile_h} "
        f"sink_1::xpos={tile_w} sink_1::ypos=0 "
        f"sink_1::width={tile_w} sink_1::height={tile_h} "
        f"sink_2::xpos=0 sink_2::ypos={tile_h} "
        f"sink_2::width={tile_w} sink_2::height={tile_h} "
        f"sink_3::xpos={tile_w} sink_3::ypos={tile_h} "
        f"sink_3::width={tile_w} sink_3::height={tile_h} "
        f"! video/x-raw,format=NV12,width={out_w},height={out_h},framerate={fps}/1 "
        "! queue max-size-buffers=2 max-size-bytes=0 max-size-time=0 leaky=downstream "
        "! xvimagesink name=display sync=false qos=false"
    ]

    for i, cam in enumerate(cams):
        parts.append(
            f'rtspsrc name=src{i} location="{cam.url}" '
            f'protocols=tcp latency={latency} drop-on-latency=true '
            "! application/x-rtp,media=video,encoding-name=H264 "
            f"! rtph264depay name=depay{i} "
            f"! h264parse name=parse{i} config-interval=-1 "
            f"! mppvideodec name=dec{i} "
            f"! video/x-raw,format=NV12,framerate={fps}/1 "
            f"! queue name=q{i} max-size-buffers=2 "
            "max-size-bytes=0 max-size-time=0 leaky=downstream "
            f"! mix.sink_{i}"
        )

    return " ".join(parts)


class Viewer:
    def __init__(self, pipeline, cams):
        self.pipeline = pipeline
        self.cams = cams
        self.loop = GLib.MainLoop()
        self.frames = [0, 0, 0, 0]
        self.last_frame = [0.0, 0.0, 0.0, 0.0]
        self.exit_code = 0

        bus = pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self.on_bus)

        for i in range(4):
            dec = pipeline.get_by_name(f"dec{i}")
            if dec is None:
                raise RuntimeError(f"decoder dec{i} not found")
            pad = dec.get_static_pad("src")
            if pad is None:
                raise RuntimeError(f"decoder dec{i} src pad not found")
            pad.add_probe(Gst.PadProbeType.BUFFER, self.on_frame, i)

        GLib.timeout_add_seconds(1, self.report_fps)

    def on_frame(self, _pad, info, index):
        if info.type & Gst.PadProbeType.BUFFER:
            self.frames[index] += 1
            self.last_frame[index] = time.monotonic()
        return Gst.PadProbeReturn.OK

    def report_fps(self):
        values = []
        now = time.monotonic()
        for i, cam in enumerate(self.cams):
            age = now - self.last_frame[i] if self.last_frame[i] else 999.0
            state = f"{self.frames[i]:2d}fps"
            if age > 3.0:
                state += "/STALE"
            values.append(f"{cam.name}:{state}")
            self.frames[i] = 0
        print("[FPS] " + " | ".join(values), flush=True)
        return True

    def on_bus(self, _bus, msg):
        if msg.type == Gst.MessageType.ERROR:
            err, debug = msg.parse_error()
            src = msg.src.get_name() if msg.src else "unknown"
            print(f"[GST ERROR] {src}: {err.message}", file=sys.stderr)
            if debug:
                print(f"[GST DEBUG] {debug}", file=sys.stderr)
            self.exit_code = 1
            self.loop.quit()

        elif msg.type == Gst.MessageType.WARNING:
            warn, debug = msg.parse_warning()
            src = msg.src.get_name() if msg.src else "unknown"
            print(f"[GST WARN] {src}: {warn.message}", file=sys.stderr)
            if debug:
                print(f"[GST DEBUG] {debug}", file=sys.stderr)

        elif msg.type == Gst.MessageType.EOS:
            print("[INFO] EOS")
            self.loop.quit()

        elif msg.type == Gst.MessageType.STATE_CHANGED and msg.src == self.pipeline:
            old, new, pending = msg.parse_state_changed()
            print(f"[STATE] {old.value_nick} -> {new.value_nick} "
                  f"(pending={pending.value_nick})")

    def stop(self, *_args):
        if self.loop.is_running():
            self.loop.quit()

    def run(self):
        ret = self.pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            print("[ERROR] failed to start pipeline", file=sys.stderr)
            return 1
        try:
            self.loop.run()
        finally:
            self.pipeline.set_state(Gst.State.NULL)
        return self.exit_code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="cameras.txt")
    ap.add_argument("--username", default="root")
    ap.add_argument("--password", default="root")
    ap.add_argument("--port", type=int, default=554)
    ap.add_argument("--path", default="/cam0_1")
    ap.add_argument("--tile-width", type=int, default=640)
    ap.add_argument("--tile-height", type=int, default=360)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--latency", type=int, default=150)
    ap.add_argument("--display", default=":0")
    ap.add_argument("--show-pipeline", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("DISPLAY", args.display)
    Gst.init(None)

    try:
        plugin_check()
        cams = load_cameras(
            args.config, args.username, args.password, args.port, args.path
        )
        pipeline_desc = build_pipeline(
            cams, args.tile_width, args.tile_height, args.fps, args.latency
        )

        print("[INFO] Decoder    : mppvideodec x 4")
        print("[INFO] Compositor : compositor")
        print("[INFO] Display    : xvimagesink / X11")
        print("[INFO] FFmpeg     : not used")
        print("[INFO] OpenCV     : not used")
        print(f"[INFO] DISPLAY    : {os.environ.get('DISPLAY')}")
        print(f"[INFO] Output     : {args.tile_width*2}x{args.tile_height*2}")
        for cam in cams:
            print(f"[INFO] {cam.name}: {redact(cam.url)}")
        if args.show_pipeline:
            print("[PIPELINE]", pipeline_desc)

        pipeline = Gst.parse_launch(pipeline_desc)
        viewer = Viewer(pipeline, cams)
        signal.signal(signal.SIGINT, viewer.stop)
        signal.signal(signal.SIGTERM, viewer.stop)
        return viewer.run()

    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
