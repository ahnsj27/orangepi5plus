#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
XCG11860/1 Stereo Camera depth test

Camera:
    /dev/video1
    MJPG 3840x1080 @ 15 FPS
    Left  : frame[:, 0:1920]
    Right : frame[:, 1920:3840]

Controls:
    Q / ESC : quit
    D       : disparity window on/off
    L       : horizontal guide lines on/off
    S       : save current rectified/disparity images
    R       : reset selected point
    Mouse   : click point to measure distance
"""

import argparse
import os
import time
from datetime import datetime

import cv2
import numpy as np


WINDOW_LEFT = "XCG11860 Rectified Left"
WINDOW_DISPARITY = "XCG11860 Disparity"

mouse_x = -1
mouse_y = -1


def parse_args():
    parser = argparse.ArgumentParser(
        description="XCG11860 stereo rectification and depth test"
    )

    parser.add_argument(
        "--device",
        type=int,
        default=1,
        help="V4L2 camera index, default: 1",
    )

    parser.add_argument(
        "--calibration",
        default="stereo_calibration.yml",
        help="Stereo calibration YAML file",
    )

    parser.add_argument(
        "--width",
        type=int,
        default=3840,
        help="SBS capture width",
    )

    parser.add_argument(
        "--height",
        type=int,
        default=1080,
        help="SBS capture height",
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=15.0,
        help="Requested capture FPS",
    )

    parser.add_argument(
        "--num-disparities",
        type=int,
        default=160,
        help="Disparity range; must be multiple of 16",
    )

    parser.add_argument(
        "--block-size",
        type=int,
        default=5,
        help="StereoSGBM block size; odd number",
    )

    parser.add_argument(
        "--min-disparity",
        type=int,
        default=0,
        help="Minimum disparity",
    )

    parser.add_argument(
        "--max-depth-mm",
        type=float,
        default=10000.0,
        help="Maximum displayed valid depth",
    )

    parser.add_argument(
        "--display-scale",
        type=float,
        default=0.65,
        help="GUI display scale",
    )

    parser.add_argument(
        "--measure-radius",
        type=int,
        default=5,
        help="Median measurement radius in pixels",
    )

    return parser.parse_args()


def read_matrix(fs, names, required=True):
    """
    Read the first available matrix from several possible YAML key names.
    """

    for name in names:
        node = fs.getNode(name)

        if not node.empty():
            value = node.mat()

            if value is not None:
                return value

    if required:
        raise KeyError(
            f"Calibration matrix not found. Tried keys: {', '.join(names)}"
        )

    return None


def read_scalar(fs, names, default=None):
    for name in names:
        node = fs.getNode(name)

        if not node.empty():
            value = node.real()
            return value

    return default


def load_calibration(filename, image_size):
    if not os.path.isfile(filename):
        raise FileNotFoundError(f"Calibration file not found: {filename}")

    fs = cv2.FileStorage(filename, cv2.FILE_STORAGE_READ)

    if not fs.isOpened():
        raise RuntimeError(f"Could not open calibration file: {filename}")

    try:
        k1 = read_matrix(
            fs,
            ["K1", "cameraMatrix1", "camera_matrix_left", "M1"],
        )

        d1 = read_matrix(
            fs,
            ["D1", "distCoeffs1", "distortion_left", "dist1"],
        )

        k2 = read_matrix(
            fs,
            ["K2", "cameraMatrix2", "camera_matrix_right", "M2"],
        )

        d2 = read_matrix(
            fs,
            ["D2", "distCoeffs2", "distortion_right", "dist2"],
        )

        r = read_matrix(
            fs,
            ["R", "rotation_matrix"],
        )

        t = read_matrix(
            fs,
            ["T", "translation_vector"],
        )

        r1 = read_matrix(fs, ["R1"], required=False)
        r2 = read_matrix(fs, ["R2"], required=False)
        p1 = read_matrix(fs, ["P1"], required=False)
        p2 = read_matrix(fs, ["P2"], required=False)
        q = read_matrix(fs, ["Q"], required=False)

    finally:
        fs.release()

    # Recalculate rectification matrices when they are not stored.
    if any(value is None for value in (r1, r2, p1, p2, q)):
        print("[INFO] R1/R2/P1/P2/Q are not all present.")
        print("[INFO] Recalculating stereo rectification matrices.")

        r1, r2, p1, p2, q, _, _ = cv2.stereoRectify(
            cameraMatrix1=k1,
            distCoeffs1=d1,
            cameraMatrix2=k2,
            distCoeffs2=d2,
            imageSize=image_size,
            R=r,
            T=t,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0,
        )

    baseline_mm = float(np.linalg.norm(t))

    focal_px = float(p1[0, 0])

    print("========== CALIBRATION ==========")
    print(f"file       : {os.path.abspath(filename)}")
    print(f"image size : {image_size[0]}x{image_size[1]}")
    print(f"baseline   : {baseline_mm:.3f} mm")
    print(f"focal      : {focal_px:.3f} px")
    print("=================================")

    return {
        "K1": k1,
        "D1": d1,
        "K2": k2,
        "D2": d2,
        "R": r,
        "T": t,
        "R1": r1,
        "R2": r2,
        "P1": p1,
        "P2": p2,
        "Q": q,
        "baseline_mm": baseline_mm,
        "focal_px": focal_px,
    }


def create_rectification_maps(calib, image_size):
    map1_x, map1_y = cv2.initUndistortRectifyMap(
        calib["K1"],
        calib["D1"],
        calib["R1"],
        calib["P1"],
        image_size,
        cv2.CV_32FC1,
    )

    map2_x, map2_y = cv2.initUndistortRectifyMap(
        calib["K2"],
        calib["D2"],
        calib["R2"],
        calib["P2"],
        image_size,
        cv2.CV_32FC1,
    )

    return map1_x, map1_y, map2_x, map2_y


def create_stereo_matcher(num_disparities, block_size, min_disparity):
    num_disparities = max(16, (num_disparities // 16) * 16)

    if block_size < 3:
        block_size = 3

    if block_size % 2 == 0:
        block_size += 1

    channels = 1

    matcher = cv2.StereoSGBM_create(
        minDisparity=min_disparity,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * channels * block_size * block_size,
        P2=32 * channels * block_size * block_size,
        disp12MaxDiff=1,
        preFilterCap=31,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    print("========== STEREO SGBM =========")
    print(f"min disparity : {min_disparity}")
    print(f"num disparity : {num_disparities}")
    print(f"block size    : {block_size}")
    print("=================================")

    return matcher, num_disparities


def mouse_callback(event, x, y, flags, userdata):
    del flags, userdata

    global mouse_x, mouse_y

    if event == cv2.EVENT_LBUTTONDOWN:
        mouse_x = x
        mouse_y = y


def median_depth_at(
    depth_map,
    disparity,
    x,
    y,
    radius,
    max_depth_mm,
):
    height, width = depth_map.shape

    x1 = max(0, x - radius)
    y1 = max(0, y - radius)
    x2 = min(width, x + radius + 1)
    y2 = min(height, y + radius + 1)

    depth_roi = depth_map[y1:y2, x1:x2]
    disparity_roi = disparity[y1:y2, x1:x2]

    valid = (
        np.isfinite(depth_roi)
        & (depth_roi > 0.0)
        & (depth_roi <= max_depth_mm)
        & (disparity_roi > 0.5)
    )

    valid_depths = depth_roi[valid]
    valid_disparities = disparity_roi[valid]

    if valid_depths.size < 3:
        return None, None, int(valid_depths.size)

    return (
        float(np.median(valid_depths)),
        float(np.median(valid_disparities)),
        int(valid_depths.size),
    )


def make_disparity_color(disparity, min_disparity, num_disparities):
    normalized = (
        disparity.astype(np.float32) - float(min_disparity)
    ) / float(num_disparities)

    normalized = np.clip(normalized, 0.0, 1.0)

    disparity_8u = np.uint8(normalized * 255.0)

    color = cv2.applyColorMap(disparity_8u, cv2.COLORMAP_TURBO)

    invalid = disparity <= float(min_disparity)
    color[invalid] = 0

    return color


def draw_horizontal_lines(image, step=80):
    output = image.copy()

    for y in range(0, output.shape[0], step):
        cv2.line(
            output,
            (0, y),
            (output.shape[1] - 1, y),
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    return output


def put_text(
    image,
    text,
    position,
#    scale=0.65,
    scale=1.00,
    thickness=2,
    color=(0, 255, 0),
):
    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        thickness + 3,
        cv2.LINE_AA,
    )

    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def resize_for_display(image, scale):
    if abs(scale - 1.0) < 0.001:
        return image

    width = max(1, int(image.shape[1] * scale))
    height = max(1, int(image.shape[0] * scale))

    return cv2.resize(
        image,
        (width, height),
        interpolation=cv2.INTER_AREA,
    )


def open_camera(device, width, height, fps):
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open /dev/video{device}")

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Discard initial frames while camera settings settle.
    for _ in range(10):
        cap.grab()

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)

    print("============= CAMERA ============")
    print(f"device     : /dev/video{device}")
    print(f"resolution : {actual_width}x{actual_height}")
    print(f"fps        : {actual_fps:.2f}")
    print("=================================")

    if actual_width != width or actual_height != height:
        cap.release()

        raise RuntimeError(
            f"Requested {width}x{height}, "
            f"but camera returned {actual_width}x{actual_height}"
        )

    return cap


def main():
    global mouse_x, mouse_y

    args = parse_args()

    if args.width % 2 != 0:
        raise ValueError("SBS width must be an even number")

    eye_width = args.width // 2
    eye_height = args.height
    image_size = (eye_width, eye_height)

    calibration = load_calibration(
        args.calibration,
        image_size,
    )

    map1_x, map1_y, map2_x, map2_y = create_rectification_maps(
        calibration,
        image_size,
    )

    stereo, num_disparities = create_stereo_matcher(
        args.num_disparities,
        args.block_size,
        args.min_disparity,
    )

    cap = open_camera(
        args.device,
        args.width,
        args.height,
        args.fps,
    )

    cv2.namedWindow(WINDOW_LEFT, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WINDOW_DISPARITY, cv2.WINDOW_NORMAL)

    cv2.setMouseCallback(WINDOW_LEFT, mouse_callback)

    show_disparity = True
    show_lines = True

    fps_value = 0.0
    fps_count = 0
    fps_start = time.monotonic()

    last_left_view = None
    last_right_rectified = None
    last_disparity_color = None

    print("[KEY] Q/ESC: quit")
    print("[KEY] D: disparity window")
    print("[KEY] L: horizontal lines")
    print("[KEY] S: save images")
    print("[KEY] R: reset selected point")
    print("[MOUSE] Left click: measure distance")

    try:
        while True:
            ret, frame = cap.read()

            if not ret or frame is None:
                print("[WARN] Camera frame read failed")
                continue

            if frame.shape[1] != args.width or frame.shape[0] != args.height:
                print(
                    f"[WARN] Unexpected frame: "
                    f"{frame.shape[1]}x{frame.shape[0]}"
                )
                continue

            left_raw = frame[:, :eye_width]
            right_raw = frame[:, eye_width:]

            left_rectified = cv2.remap(
                left_raw,
                map1_x,
                map1_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )

            right_rectified = cv2.remap(
                right_raw,
                map2_x,
                map2_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )

            left_gray = cv2.cvtColor(
                left_rectified,
                cv2.COLOR_BGR2GRAY,
            )

            right_gray = cv2.cvtColor(
                right_rectified,
                cv2.COLOR_BGR2GRAY,
            )

            disparity = stereo.compute(
                left_gray,
                right_gray,
            ).astype(np.float32) / 16.0

            points_3d = cv2.reprojectImageTo3D(
                disparity,
                calibration["Q"],
                handleMissingValues=False,
            )

            # Z is in the same unit as calibration T: millimetres.
            depth_map = points_3d[:, :, 2]

            invalid = (
                ~np.isfinite(depth_map)
                | (disparity <= float(args.min_disparity))
                | (depth_map <= 0.0)
                | (depth_map > args.max_depth_mm)
            )

            depth_map[invalid] = np.nan

            fps_count += 1
            now = time.monotonic()
            elapsed = now - fps_start

            if elapsed >= 1.0:
                fps_value = fps_count / elapsed
                fps_count = 0
                fps_start = now

            left_view = left_rectified.copy()

            if show_lines:
                left_view = draw_horizontal_lines(left_view)

            center_x = eye_width // 2
            center_y = eye_height // 2

            center_depth, center_disp, center_count = median_depth_at(
                depth_map,
                disparity,
                center_x,
                center_y,
                args.measure_radius,
                args.max_depth_mm,
            )

            cv2.drawMarker(
                left_view,
                (center_x, center_y),
                (255, 255, 0),
                cv2.MARKER_CROSS,
                24,
                2,
                cv2.LINE_AA,
            )

            put_text(
                left_view,
                f"FPS: {fps_value:.1f}",
                (20, 35),
            )

            put_text(
                left_view,
                (
                    f"Baseline: {calibration['baseline_mm']:.2f} mm  "
                    f"Focal: {calibration['focal_px']:.2f} px"
                ),
                (20, 70),
            )

            if center_depth is not None:
                put_text(
                    left_view,
                    (
                        f"Center: {center_depth / 1000.0:.3f} m  "
                        f"disp={center_disp:.2f} px  "
                        f"samples={center_count}"
                    ),
                    (20, 105),
                    color=(255, 255, 0),
                )
            else:
                put_text(
                    left_view,
                    "Center: invalid depth",
                    (20, 105),
                    color=(0, 0, 255),
                )

            if 0 <= mouse_x < eye_width and 0 <= mouse_y < eye_height:
                selected_depth, selected_disp, selected_count = median_depth_at(
                    depth_map,
                    disparity,
                    mouse_x,
                    mouse_y,
                    args.measure_radius,
                    args.max_depth_mm,
                )

                cv2.drawMarker(
                    left_view,
                    (mouse_x, mouse_y),
                    (0, 0, 255),
                    cv2.MARKER_CROSS,
                    30,
                    2,
                    cv2.LINE_AA,
                )

                if selected_depth is not None:
                    selected_point = points_3d[mouse_y, mouse_x]

                    x_mm = float(selected_point[0])
                    y_mm = float(selected_point[1])

                    label = (
                        f"X={x_mm:.0f} mm  "
                        f"Y={y_mm:.0f} mm  "
                        f"Z={selected_depth:.0f} mm  "
                        f"d={selected_disp:.1f}"
                    )

                    text_y = max(135, mouse_y - 15)

                    put_text(
                        left_view,
                        label,
                        (max(10, mouse_x - 100), text_y),
                        scale=0.55,
                        color=(0, 0, 255),
                    )
                else:
                    put_text(
                        left_view,
                        "Selected point: invalid depth",
                        (20, 140),
                        color=(0, 0, 255),
                    )

            disparity_color = make_disparity_color(
                disparity,
                args.min_disparity,
                num_disparities,
            )

            put_text(
                disparity_color,
                "Near",
                (20, 35),
                color=(255, 255, 255),
            )

            put_text(
                disparity_color,
                "Far / invalid",
                (20, 70),
                color=(255, 255, 255),
            )

            left_display = resize_for_display(
                left_view,
                args.display_scale,
            )

            disparity_display = resize_for_display(
                disparity_color,
                args.display_scale,
            )

            cv2.imshow(WINDOW_LEFT, left_display)

            if show_disparity:
                cv2.imshow(WINDOW_DISPARITY, disparity_display)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            if key in (ord("d"), ord("D")):
                show_disparity = not show_disparity

                if not show_disparity:
                    cv2.destroyWindow(WINDOW_DISPARITY)
                else:
                    cv2.namedWindow(
                        WINDOW_DISPARITY,
                        cv2.WINDOW_NORMAL,
                    )

            elif key in (ord("l"), ord("L")):
                show_lines = not show_lines

            elif key in (ord("r"), ord("R")):
                mouse_x = -1
                mouse_y = -1

            elif key in (ord("s"), ord("S")):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

                left_name = f"rectified_left_{timestamp}.png"
                right_name = f"rectified_right_{timestamp}.png"
                disparity_name = f"disparity_{timestamp}.png"

                cv2.imwrite(left_name, left_rectified)
                cv2.imwrite(right_name, right_rectified)
                cv2.imwrite(disparity_name, disparity_color)

                print(f"[SAVE] {left_name}")
                print(f"[SAVE] {right_name}")
                print(f"[SAVE] {disparity_name}")

            last_left_view = left_view
            last_right_rectified = right_rectified
            last_disparity_color = disparity_color

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted")

    finally:
        cap.release()
        cv2.destroyAllWindows()

    del last_left_view
    del last_right_rectified
    del last_disparity_color

    print("[INFO] Finished")


if __name__ == "__main__":
    main()

