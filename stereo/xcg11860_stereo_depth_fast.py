
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import time

import cv2
import numpy as np


mouse_x = -1
mouse_y = -1


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--device", type=int, default=1)
    parser.add_argument(
        "--calibration",
        default="stereo_calibration.yml",
    )

    parser.add_argument("--capture-width", type=int, default=3840)
    parser.add_argument("--capture-height", type=int, default=1080)
    parser.add_argument("--capture-fps", type=float, default=15.0)

    # 각 카메라 영상 처리 배율
    parser.add_argument(
        "--process-scale",
        type=float,
        default=0.5,
        help="0.5 = 960x540 stereo processing",
    )

    parser.add_argument(
        "--num-disparities",
        type=int,
        default=96,
    )

    parser.add_argument(
        "--block-size",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--max-depth-mm",
        type=float,
        default=10000.0,
    )

    parser.add_argument(
        "--measure-radius",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--skip",
        type=int,
        default=0,
        help="Disparity frame skip. 0=every frame, 1=every second frame",
    )

    return parser.parse_args()


def read_matrix(fs, names, required=True):
    for name in names:
        node = fs.getNode(name)

        if not node.empty():
            value = node.mat()

            if value is not None:
                return value

    if required:
        raise RuntimeError(
            f"Missing calibration key: {names}"
        )

    return None


def load_calibration(filename):
    if not os.path.isfile(filename):
        raise FileNotFoundError(filename)

    fs = cv2.FileStorage(
        filename,
        cv2.FILE_STORAGE_READ,
    )

    if not fs.isOpened():
        raise RuntimeError(
            f"Cannot open calibration file: {filename}"
        )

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

    finally:
        fs.release()

    baseline_raw = float(np.linalg.norm(t))

    # YAML T가 0.049981처럼 meter 단위이면 mm로 변환
    if baseline_raw < 1.0:
        baseline_mm = baseline_raw * 1000.0
        t_for_rectify = t
        t_unit = "meter"
    else:
        baseline_mm = baseline_raw
        t_for_rectify = t
        t_unit = "millimeter"

    return {
        "K1": k1,
        "D1": d1,
        "K2": k2,
        "D2": d2,
        "R": r,
        "T": t_for_rectify,
        "R1": r1,
        "R2": r2,
        "P1": p1,
        "P2": p2,
        "baseline_mm": baseline_mm,
        "t_unit": t_unit,
    }


def scale_camera_matrix(matrix, scale):
    result = matrix.copy().astype(np.float64)

    result[0, 0] *= scale
    result[1, 1] *= scale
    result[0, 2] *= scale
    result[1, 2] *= scale

    return result


def scale_projection_matrix(matrix, scale):
    result = matrix.copy().astype(np.float64)

    result[0, :] *= scale
    result[1, :] *= scale

    return result


def prepare_rectification(
    calib,
    original_size,
    process_size,
    scale,
):
    original_width, original_height = original_size

    if any(
        value is None
        for value in (
            calib["R1"],
            calib["R2"],
            calib["P1"],
            calib["P2"],
        )
    ):
        r1, r2, p1, p2, _, _, _ = cv2.stereoRectify(
            calib["K1"],
            calib["D1"],
            calib["K2"],
            calib["D2"],
            (original_width, original_height),
            calib["R"],
            calib["T"],
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0,
        )
    else:
        r1 = calib["R1"]
        r2 = calib["R2"]
        p1 = calib["P1"]
        p2 = calib["P2"]

    k1_scaled = scale_camera_matrix(
        calib["K1"],
        scale,
    )

    k2_scaled = scale_camera_matrix(
        calib["K2"],
        scale,
    )

    p1_scaled = scale_projection_matrix(
        p1,
        scale,
    )

    p2_scaled = scale_projection_matrix(
        p2,
        scale,
    )

    map1_x, map1_y = cv2.initUndistortRectifyMap(
        k1_scaled,
        calib["D1"],
        r1,
        p1_scaled,
        process_size,
        cv2.CV_16SC2,
    )

    map2_x, map2_y = cv2.initUndistortRectifyMap(
        k2_scaled,
        calib["D2"],
        r2,
        p2_scaled,
        process_size,
        cv2.CV_16SC2,
    )

    focal_px = float(p1_scaled[0, 0])

    return (
        map1_x,
        map1_y,
        map2_x,
        map2_y,
        focal_px,
    )


def create_matcher(num_disparities, block_size):
    num_disparities = max(
        16,
        int(np.ceil(num_disparities / 16.0)) * 16,
    )

    block_size = max(3, block_size)

    if block_size % 2 == 0:
        block_size += 1

    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,

        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,

        disp12MaxDiff=1,
        preFilterCap=31,
        uniquenessRatio=8,

        # 속도를 위해 speckle 처리를 줄임
        speckleWindowSize=50,
        speckleRange=2,

        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    return matcher, num_disparities


def open_camera(args):
    cap = cv2.VideoCapture(
        args.device,
        cv2.CAP_V4L2,
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open /dev/video{args.device}"
        )

    cap.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG"),
    )

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        args.capture_width,
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        args.capture_height,
    )

    cap.set(
        cv2.CAP_PROP_FPS,
        args.capture_fps,
    )

    cap.set(
        cv2.CAP_PROP_BUFFERSIZE,
        1,
    )

    for _ in range(5):
        cap.grab()

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print("========== CAMERA ==========")
    print(f"device     : /dev/video{args.device}")
    print(f"resolution : {width}x{height}")
    print(f"fps        : {fps:.2f}")
    print("============================")

    return cap


def mouse_callback(event, x, y, flags, userdata):
    del flags
    del userdata

    global mouse_x, mouse_y

    if event == cv2.EVENT_LBUTTONDOWN:
        mouse_x = x
        mouse_y = y


def median_value(array, x, y, radius):
    height, width = array.shape

    x1 = max(0, x - radius)
    x2 = min(width, x + radius + 1)

    y1 = max(0, y - radius)
    y2 = min(height, y + radius + 1)

    roi = array[y1:y2, x1:x2]

    valid = roi[
        np.isfinite(roi) & (roi > 0.0)
    ]

    if valid.size < 3:
        return None

    return float(np.median(valid))


def disparity_to_color(
    disparity,
    num_disparities,
):
    normalized = np.clip(
        disparity / float(num_disparities),
        0.0,
        1.0,
    )

    image_8u = np.uint8(normalized * 255.0)

    color = cv2.applyColorMap(
        image_8u,
        cv2.COLORMAP_TURBO,
    )

    color[disparity <= 0.0] = 0

    return color


def draw_text(
    image,
    text,
    position,
    color=(0, 255, 0),
    scale=0.55,
):
    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )

    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1,
        cv2.LINE_AA,
    )


def main():
    global mouse_x, mouse_y

    cv2.setUseOptimized(True)
    cv2.setNumThreads(8)

    print(f"[INFO] OpenCV optimized: {cv2.useOptimized()}")
    print(f"[INFO] OpenCV threads  : {cv2.getNumThreads()}")

    args = parse_args()

    eye_width = args.capture_width // 2
    eye_height = args.capture_height

    scale = args.process_scale

    process_width = int(eye_width * scale)
    process_height = int(eye_height * scale)

    # 짝수 크기 유지
    process_width -= process_width % 2
    process_height -= process_height % 2

    process_size = (
        process_width,
        process_height,
    )

    calib = load_calibration(
        args.calibration,
    )

    (
        map1_x,
        map1_y,
        map2_x,
        map2_y,
        focal_px,
    ) = prepare_rectification(
        calib,
        (eye_width, eye_height),
        process_size,
        scale,
    )

    baseline_mm = calib["baseline_mm"]

    matcher, num_disparities = create_matcher(
        args.num_disparities,
        args.block_size,
    )

    print("========== STEREO =========")
    print(
        f"process    : "
        f"{process_width}x{process_height}"
    )
    print(f"scale      : {scale:.3f}")
    print(f"baseline   : {baseline_mm:.3f} mm")
    print(f"T unit     : {calib['t_unit']}")
    print(f"focal      : {focal_px:.3f} px")
    print(f"disparity  : {num_disparities}")
    print("===========================")

    cap = open_camera(args)

    window_name = "XCG11860 Fast Stereo Depth"

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL,
    )

    cv2.setMouseCallback(
        window_name,
        mouse_callback,
    )

    frame_index = 0

    last_disparity = None
    last_depth = None
    last_disparity_color = None

    fps_count = 0
    fps_value = 0.0
    fps_start = time.monotonic()

    try:
        while True:
            ret, frame = cap.read()

            if not ret or frame is None:
                continue

            left_raw = frame[:, :eye_width]
            right_raw = frame[:, eye_width:]

            # remap 전에 축소하여 CPU 사용량 감소
            left_small = cv2.resize(
                left_raw,
                process_size,
                interpolation=cv2.INTER_AREA,
            )

            right_small = cv2.resize(
                right_raw,
                process_size,
                interpolation=cv2.INTER_AREA,
            )

            left_rect = cv2.remap(
                left_small,
                map1_x,
                map1_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )

            right_rect = cv2.remap(
                right_small,
                map2_x,
                map2_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )

            calculate_this_frame = (
                frame_index % (args.skip + 1) == 0
            )

            if calculate_this_frame:
                left_gray = cv2.cvtColor(
                    left_rect,
                    cv2.COLOR_BGR2GRAY,
                )

                right_gray = cv2.cvtColor(
                    right_rect,
                    cv2.COLOR_BGR2GRAY,
                )

                disparity = matcher.compute(
                    left_gray,
                    right_gray,
                ).astype(np.float32) / 16.0

                depth = np.full(
                    disparity.shape,
                    np.nan,
                    dtype=np.float32,
                )

                valid = disparity > 0.5

                # Z(mm) = focal(px) * baseline(mm) / disparity(px)
                depth[valid] = (
                    focal_px
                    * baseline_mm
                    / disparity[valid]
                )

                depth[
                    (depth <= 0.0)
                    | (depth > args.max_depth_mm)
                ] = np.nan

                last_disparity = disparity
                last_depth = depth

                last_disparity_color = disparity_to_color(
                    disparity,
                    num_disparities,
                )

            frame_index += 1

            if last_depth is None:
                continue

            left_view = left_rect.copy()

            center_x = process_width // 2
            center_y = process_height // 2

            center_depth = median_value(
                last_depth,
                center_x,
                center_y,
                args.measure_radius,
            )

            cv2.drawMarker(
                left_view,
                (center_x, center_y),
                (255, 255, 0),
                cv2.MARKER_CROSS,
                20,
                2,
            )

            fps_count += 1
            now = time.monotonic()
            elapsed = now - fps_start

            if elapsed >= 1.0:
                fps_value = fps_count / elapsed
                fps_count = 0
                fps_start = now

            draw_text(
                left_view,
                f"FPS: {fps_value:.1f}",
                (10, 25),
            )

            draw_text(
                left_view,
                (
                    f"Baseline: {baseline_mm:.2f} mm  "
                    f"Focal: {focal_px:.2f} px"
                ),
                (10, 50),
            )

            if center_depth is not None:
                draw_text(
                    left_view,
                    f"Center Z: {center_depth / 1000.0:.3f} m",
                    (10, 75),
                    color=(255, 255, 0),
                )
            else:
                draw_text(
                    left_view,
                    "Center Z: invalid",
                    (10, 75),
                    color=(0, 0, 255),
                )

            # 통합 창의 왼쪽 절반 좌표만 측정
            if (
                0 <= mouse_x < process_width
                and 0 <= mouse_y < process_height
            ):
                selected_depth = median_value(
                    last_depth,
                    mouse_x,
                    mouse_y,
                    args.measure_radius,
                )

                cv2.drawMarker(
                    left_view,
                    (mouse_x, mouse_y),
                    (0, 0, 255),
                    cv2.MARKER_CROSS,
                    24,
                    2,
                )

                if selected_depth is not None:
                    selected_disparity = median_value(
                        last_disparity,
                        mouse_x,
                        mouse_y,
                        args.measure_radius,
                    )

                    label = (
                        f"Z={selected_depth / 1000.0:.3f} m"
                    )

                    if selected_disparity is not None:
                        label += (
                            f"  d={selected_disparity:.1f}px"
                        )

                    text_y = max(100, mouse_y - 10)

                    draw_text(
                        left_view,
                        label,
                        (
                            max(5, mouse_x - 80),
                            text_y,
                        ),
                        color=(0, 0, 255),
                    )

            # 비교용 수평선
            for y in range(0, process_height, 80):
                cv2.line(
                    left_view,
                    (0, y),
                    (process_width - 1, y),
                    (0, 120, 0),
                    1,
                )

            combined = np.hstack(
                (
                    left_view,
                    last_disparity_color,
                )
            )

            cv2.imshow(
                window_name,
                combined,
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q"), ord("Q")):
                break

            if key in (ord("r"), ord("R")):
                mouse_x = -1
                mouse_y = -1

    except KeyboardInterrupt:
        pass

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()