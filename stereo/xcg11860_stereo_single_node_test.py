#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description='XCG11860 single-node SBS stereo camera test')
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--width', type=int, default=3840)
    p.add_argument('--height', type=int, default=1080)
    p.add_argument('--fps', type=float, default=15.0)
    p.add_argument('--fourcc', default='MJPG', choices=['MJPG', 'YUYV'])
    p.add_argument('--display-width', type=int, default=1600)
    p.add_argument('--output-dir', default='./xcg11860_output')
    p.add_argument('--mirror', action='store_true')
    return p.parse_args()


def fourcc_string(value):
    value = int(value)
    return ''.join(chr((value >> (8 * i)) & 0xFF) for i in range(4))


def resize_for_display(frame, max_width):
    if max_width <= 0 or frame.shape[1] <= max_width:
        return frame
    scale = max_width / frame.shape[1]
    return cv2.resize(frame, (max_width, int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)


def add_overlay(frame, label, fps_value, frame_no):
    out = frame.copy()
    lines = [label, f'{out.shape[1]}x{out.shape[0]}', f'FPS: {fps_value:.1f}', f'Frame: {frame_no}']
    y = 34
    for text in lines:
        cv2.putText(out, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 1, cv2.LINE_AA)
        y += 31
    h, w = out.shape[:2]
    cv2.drawMarker(out, (w // 2, h // 2), (0, 255, 255), cv2.MARKER_CROSS, 30, 2, cv2.LINE_AA)
    return out


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f'[ERROR] Cannot open /dev/video{args.device}', file=sys.stderr)
        return 1

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
#    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

#    for _ in range(10):
#        cap.grab()
#        time.sleep(0.01)

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    actual_fourcc = fourcc_string(cap.get(cv2.CAP_PROP_FOURCC))

    print(f'[INFO] Device       : /dev/video{args.device}')
    print(f'[INFO] Actual format: {actual_width}x{actual_height}')
    print(f'[INFO] Actual FPS   : {actual_fps:.2f}')
    print(f'[INFO] Actual FOURCC: {actual_fourcc!r}')
    print(f'[INFO] Each eye     : {actual_width // 2}x{actual_height}')
    print('[KEY] S: snapshot, R: record, X: swap, F: fullscreen, Q/ESC: quit')

    window_name = 'XCG11860/1 Stereo Camera Test'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    frame_no = 0
    fps_value = 0.0
    fps_count = 0
    fps_start = time.perf_counter()
    swapped = False
    fullscreen = False
    recording = False
    writer = None

    try:
        while True:
            ok, combined = cap.read()
            if not ok or combined is None:
                print('[WARN] Frame capture failed')
                time.sleep(0.02)
                continue

            h, w = combined.shape[:2]
            if w % 2:
                print(f'[WARN] Odd frame width: {w}')
                continue

            half = w // 2
            left = combined[:, :half]
            right = combined[:, half:]

            if args.mirror:
                left = cv2.flip(left, 1)
                right = cv2.flip(right, 1)
            if swapped:
                left, right = right, left

            frame_no += 1
            fps_count += 1
            now = time.perf_counter()
            elapsed = now - fps_start
            if elapsed >= 1.0:
                fps_value = fps_count / elapsed
                fps_count = 0
                fps_start = now

            left_view = add_overlay(left, 'LEFT' if not swapped else 'RIGHT (swapped)', fps_value, frame_no)
            right_view = add_overlay(right, 'RIGHT' if not swapped else 'LEFT (swapped)', fps_value, frame_no)
            stereo_view = np.hstack((left_view, right_view))

            cv2.rectangle(stereo_view, (0, stereo_view.shape[0] - 38), (stereo_view.shape[1], stereo_view.shape[0]), (0, 0, 0), -1)
            mode_text = f'Input: {w}x{h} {actual_fourcc.strip()} | Each eye: {half}x{h}'
            cv2.putText(stereo_view, mode_text, (14, stereo_view.shape[0] - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 1, cv2.LINE_AA)

            if recording and writer is not None:
                cv2.circle(stereo_view, (stereo_view.shape[1] - 30, 30), 12, (0, 0, 255), -1)
                cv2.putText(stereo_view, 'REC', (stereo_view.shape[1] - 94, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2, cv2.LINE_AA)
                writer.write(stereo_view)

            cv2.imshow(window_name, resize_for_display(stereo_view, args.display_width))
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord('q'), ord('Q')):
                break
            if key in (ord('s'), ord('S')):
                stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
                cv2.imwrite(str(output_dir / f'{stamp}_left.jpg'), left)
                cv2.imwrite(str(output_dir / f'{stamp}_right.jpg'), right)
                cv2.imwrite(str(output_dir / f'{stamp}_stereo.jpg'), stereo_view)
                print(f'[SAVE] {output_dir}/{stamp}_*.jpg')
            if key in (ord('x'), ord('X')):
                swapped = not swapped
                print(f'[INFO] swapped={swapped}')
            if key in (ord('f'), ord('F')):
                fullscreen = not fullscreen
                cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            if key in (ord('r'), ord('R')):
                if not recording:
                    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    video_path = output_dir / f'{stamp}_stereo.avi'
                    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'MJPG'), max(1.0, args.fps), (stereo_view.shape[1], stereo_view.shape[0]))
                    if not writer.isOpened():
                        print(f'[ERROR] Cannot create {video_path}')
                        writer = None
                    else:
                        recording = True
                        print(f'[REC] started: {video_path}')
                else:
                    recording = False
                    writer.release()
                    writer = None
                    print('[REC] stopped')
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
