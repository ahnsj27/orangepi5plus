#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


@dataclass
class Target:
    box: Tuple[int, int, int, int]
    confidence: float
    center_x: int
    center_y: int
    distance_m: Optional[float]


class MotorOutput:
    def __init__(self, port: Optional[str], baudrate: int, dry_run: bool):
        self.dry_run = dry_run or not port
        self.serial = None
        self.last = None
        self.last_t = 0.0
        if not self.dry_run:
            try:
                import serial
            except ImportError as exc:
                raise RuntimeError('pip3 install pyserial') from exc
            self.serial = serial.Serial(port, baudrate, timeout=0.1, write_timeout=0.1)
            time.sleep(0.5)

    def send(self, command: str, speed: int = 0, force: bool = False):
        now = time.monotonic()
        msg = 'STOP' if command == 'STOP' else f'{command} {int(speed)}'
        if not force and msg == self.last and now - self.last_t < 0.25:
            return
        self.last, self.last_t = msg, now
        if self.dry_run:
            print('[MOTOR]', msg)
        else:
            self.serial.write((msg + '\n').encode('ascii'))
            self.serial.flush()

    def close(self):
        try:
            self.send('STOP', force=True)
        except Exception:
            pass
        if self.serial is not None:
            self.serial.close()


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--width', type=int, default=3840)
    p.add_argument('--height', type=int, default=1080)
    p.add_argument('--fps', type=float, default=15.0)
    p.add_argument('--model', default='yolo11n.pt')
    p.add_argument('--confidence', type=float, default=0.45)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--baseline-m', type=float, default=0.050)
    p.add_argument('--focal-px', type=float, default=920.0)
    p.add_argument('--process-width', type=int, default=960)
    p.add_argument('--follow-distance', type=float, default=1.5)
    p.add_argument('--distance-deadband', type=float, default=0.20)
    p.add_argument('--turn-deadband', type=float, default=0.12)
    p.add_argument('--lost-stop-sec', type=float, default=0.4)
    p.add_argument('--motor-port', default=None)
    p.add_argument('--baudrate', type=int, default=115200)
    p.add_argument('--max-speed', type=int, default=60)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--no-depth-window', action='store_true')
    return p.parse_args()


def make_matcher():
    num_disp = 16 * 12
    block = 5
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=block,
        P1=8 * 3 * block * block,
        P2=32 * 3 * block * block,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def median_depth(depth, box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    rx1, rx2 = int(x1 + 0.30 * w), int(x1 + 0.70 * w)
    ry1, ry2 = int(y1 + 0.25 * h), int(y1 + 0.75 * h)
    roi = depth[max(0, ry1):max(0, ry2), max(0, rx1):max(0, rx2)]
    if roi.size == 0:
        return None
    v = roi[np.isfinite(roi)]
    v = v[(v > 0.15) & (v < 20.0)]
    return float(np.median(v)) if v.size >= 30 else None


def choose_target(targets, frame_width):
    if not targets:
        return None
    cx = frame_width / 2.0
    return min(
        targets,
        key=lambda t: 0.65 * abs(t.center_x - cx) / frame_width
        + 0.35 * min((t.distance_m if t.distance_m else 10.0) / 8.0, 1.0),
    )


def decide_motion(target, frame_width, args):
    if target is None:
        return 'STOP', 0, 0.0
    error_x = (target.center_x - frame_width / 2.0) / (frame_width / 2.0)
    if abs(error_x) > args.turn_deadband:
        speed = int(np.clip(25 + 35 * abs(error_x), 20, args.max_speed))
        return ('RIGHT' if error_x > 0 else 'LEFT'), speed, error_x
    if target.distance_m is None:
        return 'STOP', 0, error_x
    d = target.distance_m - args.follow_distance
    if d > args.distance_deadband:
        return 'FORWARD', int(np.clip(25 + 25 * d, 20, args.max_speed)), error_x
    if d < -args.distance_deadband:
        return 'BACK', int(np.clip(20 + 25 * abs(d), 20, args.max_speed)), error_x
    return 'STOP', 0, error_x


def colorize_depth(depth, min_d=0.25, max_d=8.0):
    valid = np.isfinite(depth)
    clipped = np.full(depth.shape, max_d, np.float32)
    clipped[valid] = np.clip(depth[valid], min_d, max_d)
    norm = 255 - (((clipped - min_d) / (max_d - min_d)) * 255).astype(np.uint8)
    out = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    out[~valid] = 0
    return out


def main():
    args = parse_args()
    if YOLO is None:
        print('[ERROR] pip3 install ultralytics', file=sys.stderr)
        return 1

    model = YOLO(args.model)
    matcher = make_matcher()
    motor = MotorOutput(args.motor_port, args.baudrate, args.dry_run)

    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f'[ERROR] cannot open /dev/video{args.device}', file=sys.stderr)
        return 1

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    eye_w = actual_w // 2
    scale = args.process_width / eye_w
    process_h = int(actual_h * scale)
    process_size = (args.process_width, process_h)

    print(f'[INFO] input={actual_w}x{actual_h}, each-eye={eye_w}x{actual_h}')
    print(f'[INFO] process={process_size[0]}x{process_size[1]}')
    print('[KEY] Q/ESC quit, SPACE emergency stop')

    last_target_t = 0.0
    emergency = False
    fps_val, fps_count, fps_t0 = 0.0, 0, time.perf_counter()

    try:
        while True:
            ok, combined = cap.read()
            if not ok or combined is None:
                motor.send('STOP')
                continue

            h, w = combined.shape[:2]
            half = w // 2
            left = cv2.resize(combined[:, :half], process_size, interpolation=cv2.INTER_AREA)
            right = cv2.resize(combined[:, half:], process_size, interpolation=cv2.INTER_AREA)

            gray_l = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
            disparity = matcher.compute(gray_l, gray_r).astype(np.float32) / 16.0
            disparity[disparity <= 0.5] = np.nan
            depth = args.focal_px * args.baseline_m / np.maximum(disparity, 0.1)
            depth[~np.isfinite(disparity)] = np.nan

            result = model.predict(left, imgsz=args.imgsz, conf=args.confidence,
                                   classes=[0], verbose=False)[0]
            targets = []
            if result.boxes is not None:
                for xyxy, conf in zip(result.boxes.xyxy.cpu().numpy(),
                                      result.boxes.conf.cpu().numpy()):
                    x1, y1, x2, y2 = map(int, xyxy)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(process_size[0] - 1, x2), min(process_size[1] - 1, y2)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    dist = median_depth(depth, (x1, y1, x2, y2))
                    targets.append(Target((x1, y1, x2, y2), float(conf),
                                          (x1 + x2) // 2, (y1 + y2) // 2, dist))

            target = choose_target(targets, process_size[0])
            now = time.monotonic()
            if target is not None:
                last_target_t = now
            control_target = target if now - last_target_t <= args.lost_stop_sec else None
            cmd, speed, _ = decide_motion(control_target, process_size[0], args)
            if emergency:
                cmd, speed = 'STOP', 0
            motor.send(cmd, speed)

            view = left.copy()
            for t in targets:
                selected = t is target
                color = (0, 255, 0) if selected else (0, 180, 255)
                x1, y1, x2, y2 = t.box
                cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
                label = f'person {t.confidence:.2f}'
                if t.distance_m is not None:
                    label += f' {t.distance_m:.2f}m'
                cv2.putText(view, label, (x1, max(24, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

            fps_count += 1
            elapsed = time.perf_counter() - fps_t0
            if elapsed >= 1.0:
                fps_val = fps_count / elapsed
                fps_count, fps_t0 = 0, time.perf_counter()

            status = 'EMERGENCY STOP' if emergency else f'{cmd} speed={speed} FPS={fps_val:.1f}'
            cv2.rectangle(view, (0, 0), (view.shape[1], 42), (0, 0, 0), -1)
            cv2.putText(view, status, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.78,
                        (0, 0, 255) if emergency else (255, 255, 255), 2, cv2.LINE_AA)
            cv2.line(view, (process_size[0] // 2, 0),
                     (process_size[0] // 2, process_size[1]), (255, 255, 0), 1)

            cv2.imshow('XCG11860 Person Following', view)
            if not args.no_depth_window:
                cv2.imshow('Stereo Depth', colorize_depth(depth))

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q'), ord('Q')):
                break
            if key == ord(' '):
                emergency = not emergency
                motor.send('STOP', force=True)
                print('[INFO] emergency_stop=', emergency)

    except KeyboardInterrupt:
        pass
    finally:
        motor.close()
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
