#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
XCG11860/1 USB stereo camera test tool

Features
--------
- Opens two UVC/V4L2 camera nodes
- Configures MJPG, resolution, and FPS
- Uses grab() on both cameras before retrieve() to reduce software capture skew
- Displays left/right images side-by-side
- Shows per-camera FPS and approximate frame acquisition skew
- Snapshot save: S
- Recording toggle: R
- Swap left/right: X
- Fullscreen toggle: F
- Quit: Q or ESC

Example
-------
python3 xcg11860_stereo_test.py --left 0 --right 2 --width 1920 --height 1080 --fps 30
"""

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(
        description="XCG11860/1 USB stereo camera test",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--left", type=int, default=0, help="Left camera /dev/video index")
    p.add_argument("--right", type=int, default=2, help="Right camera /dev/video index")
    p.add_argument("--width", type=int, default=1920, help="Requested frame width")
    p.add_argument("--height", type=int, default=1080, help="Requested frame height")
    p.add_argument("--fps", type=float, default=30.0, help="Requested frame rate")
    p.add_argument(
        "--fourcc",
        default="MJPG",
        choices=["MJPG", "YUYV"],
        help="Requested V4L2 pixel format",
    )
    p.add_argument(
        "--display-width",
        type=int,
        default=1600,
        help="Maximum side-by-side display width; 0 keeps native size",
    )
    p.add_argument(
        "--output-dir",
        default="./xcg11860_output",
        help="Snapshot and recording output directory",
    )
    p.add_argument(
        "--backend",
        default="v4l2",
        choices=["v4l2", "any"],
        help="OpenCV capture backend",
    )
    p.add_argument(
        "--buffersize",
        type=int,
        default=1,
        help="Requested OpenCV/V4L2 capture buffer count",
    )
    p.add_argument(
        "--mirror",
        action="store_true",
        help="Horizontally mirror both images",
    )
    return p.parse_args()


def open_camera(index, args):
    backend = cv2.CAP_V4L2 if args.backend == "v4l2" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open /dev/video{index}")

    fourcc = cv2.VideoWriter_fourcc(*args.fourcc)
    cap.set(cv2.CAP_PROP_FOURCC, fourcc)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, args.buffersize)

    # Warm-up. Some UVC devices need several frames before stable streaming.
    for _ in range(8):
        cap.grab()
        time.sleep(0.01)

    return cap


def capture_info(cap, label, index):
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4))
    print(
        f"[INFO] {label}: /dev/video{index}, "
        f"{width}x{height}, FPS={fps:.2f}, FOURCC={fourcc!r}"
    )


def fit_same_height(left, right):
    if left.shape[0] == right.shape[0]:
        return left, right

    target_h = min(left.shape[0], right.shape[0])

    def resize_to_h(img, h):
        scale = h / img.shape[0]
        w = max(1, int(img.shape[1] * scale))
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    return resize_to_h(left, target_h), resize_to_h(right, target_h)


def resize_for_display(frame, max_width):
    if max_width <= 0 or frame.shape[1] <= max_width:
        return frame
    scale = max_width / frame.shape[1]
    h = max(1, int(frame.shape[0] * scale))
    return cv2.resize(frame, (max_width, h), interpolation=cv2.INTER_AREA)


def draw_overlay(
    image,
    label,
    measured_fps,
    frame_count,
    requested_size,
    requested_fps,
):
    out = image.copy()
    h, w = out.shape[:2]

    text_lines = [
        label,
        f"Measured FPS: {measured_fps:.1f}",
        f"Frame: {frame_count}",
        f"Requested: {requested_size[0]}x{requested_size[1]} @ {requested_fps:g}",
    ]

    y = 34
    for text in text_lines:
        cv2.putText(
            out,
            text,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            text,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y += 31

    # Optical-center marker
    cx, cy = w // 2, h // 2
    cv2.drawMarker(
        out,
        (cx, cy),
        (0, 255, 255),
        cv2.MARKER_CROSS,
        28,
        2,
        cv2.LINE_AA,
    )
    return out


def create_writer(path, width, height, fps):
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, max(1.0, fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create video file: {path}")
    return writer


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.left == args.right:
        print("[ERROR] --left and --right must be different.", file=sys.stderr)
        return 2

    cap_left = None
    cap_right = None
    writer = None
    recording = False
    swapped = False
    fullscreen = False

    try:
        print("[INFO] Opening stereo camera streams...")
        cap_left = open_camera(args.left, args)
        cap_right = open_camera(args.right, args)

        capture_info(cap_left, "LEFT", args.left)
        capture_info(cap_right, "RIGHT", args.right)

        window_name = "XCG11860/1 USB Stereo Camera Test"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        frame_count = 0
        fps_value = 0.0
        fps_count = 0
        fps_t0 = time.perf_counter()
        last_valid_pair = None

        print("[KEY] S: snapshot, R: record on/off, X: swap, F: fullscreen, Q/ESC: quit")

        while True:
            # Grab both first, then retrieve. This reduces software-induced skew.
            grab_start_left = time.perf_counter_ns()
            ok_grab_left = cap_left.grab()
            grab_end_left = time.perf_counter_ns()

            grab_start_right = time.perf_counter_ns()
            ok_grab_right = cap_right.grab()
            grab_end_right = time.perf_counter_ns()

            if not ok_grab_left or not ok_grab_right:
                print(
                    f"[WARN] grab failed: left={ok_grab_left}, right={ok_grab_right}"
                )
                time.sleep(0.02)
                continue

            ok_left, frame_left = cap_left.retrieve()
            left_done_ns = time.perf_counter_ns()

            ok_right, frame_right = cap_right.retrieve()
            right_done_ns = time.perf_counter_ns()

            if not ok_left or frame_left is None or not ok_right or frame_right is None:
                print(
                    f"[WARN] retrieve failed: left={ok_left}, right={ok_right}"
                )
                time.sleep(0.02)
                continue

            if args.mirror:
                frame_left = cv2.flip(frame_left, 1)
                frame_right = cv2.flip(frame_right, 1)

            if swapped:
                frame_left, frame_right = frame_right, frame_left

            frame_left, frame_right = fit_same_height(frame_left, frame_right)

            frame_count += 1
            fps_count += 1
            now = time.perf_counter()
            elapsed = now - fps_t0
            if elapsed >= 1.0:
                fps_value = fps_count / elapsed
                fps_count = 0
                fps_t0 = now

            left_vis = draw_overlay(
                frame_left,
                "LEFT" if not swapped else "RIGHT (swapped)",
                fps_value,
                frame_count,
                (args.width, args.height),
                args.fps,
            )
            right_vis = draw_overlay(
                frame_right,
                "RIGHT" if not swapped else "LEFT (swapped)",
                fps_value,
                frame_count,
                (args.width, args.height),
                args.fps,
            )

            pair = np.hstack((left_vis, right_vis))

            # This is software timing only, not sensor-exposure timing.
            acquire_skew_ms = abs(right_done_ns - left_done_ns) / 1_000_000.0
            grab_call_gap_ms = abs(grab_start_right - grab_start_left) / 1_000_000.0

            status = (
                f"Software retrieve skew: {acquire_skew_ms:.3f} ms | "
                f"grab call gap: {grab_call_gap_ms:.3f} ms"
            )
            cv2.rectangle(pair, (0, pair.shape[0] - 42), (pair.shape[1], pair.shape[0]), (0, 0, 0), -1)
            cv2.putText(
                pair,
                status,
                (14, pair.shape[0] - 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            if recording:
                cv2.circle(pair, (pair.shape[1] - 30, 30), 12, (0, 0, 255), -1)
                cv2.putText(
                    pair,
                    "REC",
                    (pair.shape[1] - 92, 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
                writer.write(pair)

            last_valid_pair = pair
            display = resize_for_display(pair, args.display_width)
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q"), ord("Q")):
                break

            if key in (ord("s"), ord("S")):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                left_path = output_dir / f"{stamp}_left.jpg"
                right_path = output_dir / f"{stamp}_right.jpg"
                pair_path = output_dir / f"{stamp}_stereo.jpg"

                cv2.imwrite(str(left_path), frame_left)
                cv2.imwrite(str(right_path), frame_right)
                cv2.imwrite(str(pair_path), pair)
                print(f"[SAVE] {left_path}")
                print(f"[SAVE] {right_path}")
                print(f"[SAVE] {pair_path}")

            if key in (ord("x"), ord("X")):
                swapped = not swapped
                print(f"[INFO] swapped={swapped}")

            if key in (ord("f"), ord("F")):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    window_name,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                )

            if key in (ord("r"), ord("R")):
                if not recording:
                    if last_valid_pair is None:
                        print("[WARN] No valid stereo frame yet.")
                        continue
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    video_path = output_dir / f"{stamp}_stereo.avi"
                    writer = create_writer(
                        video_path,
                        last_valid_pair.shape[1],
                        last_valid_pair.shape[0],
                        args.fps,
                    )
                    recording = True
                    print(f"[REC] started: {video_path}")
                else:
                    recording = False
                    if writer is not None:
                        writer.release()
                        writer = None
                    print("[REC] stopped")

        return 0

    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    finally:
        if writer is not None:
            writer.release()
        if cap_left is not None:
            cap_left.release()
        if cap_right is not None:
            cap_right.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
