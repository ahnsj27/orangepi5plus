
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import glob
import json
import os
import struct
import subprocess
import sys
import time

import cv2
import numpy as np


mouse_x = -1
mouse_y = -1


DEFAULT_DX_ROOT = "/home/radxa/nfs/dx-all-suite"
DEFAULT_DX_CONFIG = (
    DEFAULT_DX_ROOT
    + "/dx-runtime/dx_app/src/python_example/object_detection/yolov5s/config.json"
)
DEFAULT_DX_MODEL = (
    DEFAULT_DX_ROOT
    + "/workspace/res/models/models-2_3_0/YoloV5S.dxnn"
)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        type=int,
        default=-1,
        help="V4L2 index. Use -1 for automatic XCG11860 USB camera detection",
    )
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
        "--swap-eyes",
        action="store_true",
        help="Swap left/right images before rectification (S key toggles at runtime)",
    )
    parser.add_argument(
        "--surface-mode",
        action="store_true",
        help="Relax SGBM filtering to produce denser disparity on surfaces",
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

    parser.add_argument(
        "--dx-config",
        default=DEFAULT_DX_CONFIG,
        help="dx_app YOLO metadata JSON",
    )
    parser.add_argument(
        "--dx-model",
        default=DEFAULT_DX_MODEL,
        help="DXNN model path override",
    )
    parser.add_argument(
        "--dx-stream-config",
        default=None,
        help="DX Stream model config directory containing preprocess/inference/postprocess JSON",
    )
    parser.add_argument(
        "--detect-skip",
        type=int,
        default=1,
        help="DX inference frame skip. 0=every frame, 1=every second frame",
    )
    parser.add_argument(
        "--person-score",
        type=float,
        default=None,
        help="Person confidence threshold (default: JSON score_threshold)",
    )
    parser.add_argument(
        "--person-depth-width",
        type=float,
        default=0.40,
        help="Center ROI width ratio used for person distance",
    )
    parser.add_argument(
        "--person-depth-height",
        type=float,
        default=0.55,
        help="Center ROI height ratio used for person distance",
    )
    parser.add_argument(
        "--patlite",
        action="store_true",
        help="Enable PATLITE LR6-USBW person-distance alarm",
    )
    parser.add_argument("--patlite-red-m", type=float, default=1.0)
    parser.add_argument("--patlite-yellow-m", type=float, default=2.0)
    parser.add_argument(
        "--patlite-hysteresis-m",
        type=float,
        default=0.10,
        help="Distance margin that prevents rapid alarm-state changes",
    )
    parser.add_argument(
        "--patlite-no-person-timeout",
        type=float,
        default=1.0,
        help="Seconds to retain the last state during temporary detection loss",
    )
    parser.add_argument(
        "--patlite-required",
        action="store_true",
        help="Stop the application if LR6-USBW cannot be opened",
    )

    return parser.parse_args()


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def letter_box(image, new_shape, fill_color=(114, 114, 114)):
    src_h, src_w = image.shape[:2]
    dst_h, dst_w = new_shape
    ratio = min(dst_w / src_w, dst_h / src_h)
    new_w = int(round(src_w * ratio))
    new_h = int(round(src_h * ratio))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    dw = (dst_w - new_w) / 2.0
    dh = (dst_h - new_h) / 2.0
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=fill_color,
    )
    return cv2.cvtColor(padded, cv2.COLOR_BGR2RGB), ratio, (dw, dh)


def decode_yolov5(outputs, layer_config, num_classes):
    decoded = []
    for i, output in enumerate(outputs):
        output = np.squeeze(output).copy()
        layer = layer_config[i + 1]
        grid_size = output.shape[2]
        gx, gy = np.meshgrid(np.arange(grid_size), np.arange(grid_size))
        for anchor_index in range(len(layer["anchor_width"])):
            start = anchor_index * (num_classes + 5)
            end = start + num_classes + 5
            part = output[start:end]
            part[4:] = sigmoid(part[4:])
            part[0] = (sigmoid(part[0]) * 2.0 - 0.5 + gx) * layer["stride"]
            part[1] = (sigmoid(part[1]) * 2.0 - 0.5 + gy) * layer["stride"]
            part[2] = ((sigmoid(part[2]) * 2.0) ** 2) * layer["anchor_width"][anchor_index]
            part[3] = ((sigmoid(part[3]) * 2.0) ** 2) * layer["anchor_height"][anchor_index]
            decoded.append(part.reshape(num_classes + 5, -1))
    return np.concatenate(decoded, axis=1).T


def xywh_to_xyxy(boxes):
    result = boxes.copy()
    result[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    result[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    result[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    result[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    return result


def numpy_nms(boxes, scores, iou_threshold):
    if len(boxes) == 0:
        return np.empty(0, dtype=np.int32)
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = inter / np.maximum(union, 1e-9)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int32)


class DxPersonDetector:
    """DX-M1 YOLOv5 person detector for DX Runtime 3.3.x examples."""

    def __init__(
        self,
        config_path=None,
        score_override=None,
        stream_config_dir=None,
        model_override=None,
    ):
        del stream_config_dir  # DX App 3.3.x path does not use legacy stream metadata.

        try:
            from dx_engine import Configuration, InferenceEngine
        except ImportError as exc:
            raise RuntimeError(
                "dx_engine Python module not found. Activate venv-dx-runtime first."
            ) from exc

        if config_path is None:
            config_path = DEFAULT_DX_CONFIG
        if model_override is None:
            model_override = DEFAULT_DX_MODEL

        config_path = os.path.abspath(config_path)
        model_path = os.path.abspath(model_override)

        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"DX config not found: {config_path}")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"DXNN model not found: {model_path}")

        with open(config_path, "r", encoding="utf-8") as config_file:
            config = json.load(config_file)

        # DX App Python postprocessor uses conf_threshold, while the supplied
        # yolov5s/config.json uses score_threshold. Normalize the key here.
        config = dict(config)
        if "conf_threshold" not in config and "score_threshold" in config:
            config["conf_threshold"] = config["score_threshold"]
        if score_override is not None:
            config["obj_threshold"] = float(score_override)
            config["conf_threshold"] = float(score_override)
        config.setdefault("num_classes", 80)

        python_example_root = os.path.join(
            DEFAULT_DX_ROOT,
            "dx-runtime/dx_app/src/python_example",
        )
        if python_example_root not in sys.path:
            sys.path.insert(0, python_example_root)

        try:
            from common.processors import YOLOv5Postprocessor
        except ImportError as exc:
            raise RuntimeError(
                "Cannot import DEEPX YOLOv5Postprocessor from: "
                f"{python_example_root}"
            ) from exc

        self.engine = InferenceEngine(model_path)
        input_size = int(self.engine.get_input_size())
        input_side = int(round(np.sqrt(input_size / 3.0)))
        if input_side * input_side * 3 != input_size:
            raise RuntimeError(
                f"Unexpected YOLO input size: {input_size} bytes; "
                "expected square RGB/BGR uint8 input"
            )

        self.input_width = input_side
        self.input_height = input_side
        self.input_shape = (input_side, input_side)
        self.pad_value = 114
        self.person_id = 0  # COCO person
        self.score_threshold = float(config["conf_threshold"])
        self.postprocessor = YOLOv5Postprocessor(
            self.input_width,
            self.input_height,
            config,
        )

        print(f"[INFO] DX-RT version : {Configuration().get_version()}")
        print(f"[INFO] DX model      : {model_path}")
        print(f"[INFO] DX input      : {input_side}x{input_side}")
        print(f"[INFO] DX outputs    : {self.engine.get_output_tensor_names()}")
        print(
            f"[INFO] person class  : {self.person_id}, "
            f"score >= {self.score_threshold:.2f}"
        )

    def detect(self, image):
        from types import SimpleNamespace

        input_image, ratio, (pad_x, pad_y) = letter_box(
            image,
            self.input_shape,
            fill_color=(self.pad_value, self.pad_value, self.pad_value),
        )
        input_image = np.ascontiguousarray(input_image, dtype=np.uint8)

        outputs = self.engine.run([input_image])
        outputs = [np.asarray(output) for output in outputs]

        # YOLOv5Postprocessor only needs these fields from PreprocessContext.
        ctx = SimpleNamespace(
            scale=float(ratio),
            pad_x=float(pad_x),
            pad_y=float(pad_y),
            original_width=int(image.shape[1]),
            original_height=int(image.shape[0]),
        )
        results = self.postprocessor.process(outputs, ctx)

        detections = []
        for result in results:
            if int(result.class_id) != self.person_id:
                continue
            if float(result.confidence) < self.score_threshold:
                continue
            x1, y1, x2, y2 = result.box
            x1 = int(round(x1))
            y1 = int(round(y1))
            x2 = int(round(x2))
            y2 = int(round(y2))
            if x2 > x1 and y2 > y1:
                detections.append(
                    (x1, y1, x2, y2, float(result.confidence))
                )
        return detections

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


def create_matcher(num_disparities, block_size, surface_mode=False):
    num_disparities = max(
        16,
        int(np.ceil(num_disparities / 16.0)) * 16,
    )

    block_size = max(3, block_size)

    if block_size % 2 == 0:
        block_size += 1

    if surface_mode:
        uniqueness_ratio = 3
        speckle_window_size = 0
        disp12_max_diff = 2
    else:
        uniqueness_ratio = 8
        speckle_window_size = 50
        disp12_max_diff = 1

    matcher = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,

        P1=8 * block_size * block_size,
        P2=32 * block_size * block_size,

        disp12MaxDiff=disp12_max_diff,
        preFilterCap=31,
        uniquenessRatio=uniqueness_ratio,

        # 속도를 위해 speckle 처리를 줄임
        speckleWindowSize=speckle_window_size,
        speckleRange=2,

        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    return matcher, num_disparities


def analyze_center(disparity, depth, gray, x, y, radius):
    height, width = disparity.shape
    x1 = max(0, x - radius)
    x2 = min(width, x + radius + 1)
    y1 = max(0, y - radius)
    y2 = min(height, y + radius + 1)
    disp_roi = disparity[y1:y2, x1:x2]
    depth_roi = depth[y1:y2, x1:x2]
    gray_roi = gray[y1:y2, x1:x2]
    total = int(disp_roi.size)
    disp_valid = np.isfinite(disp_roi) & (disp_roi > 0.5)
    depth_valid = np.isfinite(depth_roi) & (depth_roi > 0.0)
    disp_count = int(np.count_nonzero(disp_valid))
    depth_count = int(np.count_nonzero(depth_valid))
    texture_std = float(np.std(gray_roi)) if gray_roi.size else 0.0
    saturated_ratio = (
        float(np.count_nonzero((gray_roi <= 5) | (gray_roi >= 250))) / gray_roi.size
        if gray_roi.size else 0.0
    )
    raw_median = (
        float(np.median(disp_roi[disp_valid])) if disp_count else None
    )

    if depth_count >= 3:
        reason = "OK"
    elif saturated_ratio >= 0.40:
        reason = "SATURATED"
    elif texture_std < 5.0:
        reason = "LOW TEXTURE"
    elif disp_count < 3:
        reason = "NO MATCH / CHECK L-R"
    else:
        reason = "OUT OF DEPTH RANGE"

    return {
        "total": total,
        "disp_count": disp_count,
        "depth_count": depth_count,
        "texture_std": texture_std,
        "saturated_ratio": saturated_ratio,
        "raw_median": raw_median,
        "reason": reason,
    }


def _video_index(path):
    try:
        return int(os.path.basename(path).replace("video", ""))
    except ValueError:
        return None


def _udev_properties(path):
    try:
        result = subprocess.run(
            ["udevadm", "info", "--query=property", "--name", path],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}

    props = {}
    for line in result.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            props[key] = value
    return props


def _camera_candidates(requested_index):
    candidates = []

    def add(index):
        if index is not None and index >= 0 and index not in candidates:
            candidates.append(index)

    # 사용자가 지정한 장치를 가장 먼저 시도한다.
    add(requested_index)

    # XCG11860/Sunplus USB VID:PID 1bcf:0b15 장치를 우선 탐색한다.
    all_nodes = sorted(
        glob.glob("/dev/video*"),
        key=lambda p: _video_index(p) if _video_index(p) is not None else 9999,
    )
    for path in all_nodes:
        props = _udev_properties(path)
        vendor = props.get("ID_VENDOR_ID", "").lower()
        product = props.get("ID_MODEL_ID", "").lower()
        if vendor == "1bcf" and product == "0b15":
            add(_video_index(path))

    return candidates


def _try_open_camera(index, args):
    path = f"/dev/video{index}"
    if not os.path.exists(path):
        print(f"[WARN] Camera node does not exist: {path}")
        return None

    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        print(f"[WARN] Cannot open camera node: {path}")
        return None

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.capture_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.capture_height)
    cap.set(cv2.CAP_PROP_FPS, args.capture_fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    frame = None
    for _ in range(10):
        ok, current = cap.read()
        if ok and current is not None and current.size > 0:
            frame = current
            break
        time.sleep(0.03)

    if frame is None:
        cap.release()
        print(f"[WARN] Opened {path}, but no video frame was received")
        return None

    height, width = frame.shape[:2]
    if width != args.capture_width or height != args.capture_height:
        cap.release()
        print(
            f"[WARN] {path} returned {width}x{height}; "
            f"required stereo frame is {args.capture_width}x{args.capture_height}"
        )
        return None

    return cap


def open_camera(args):
    candidates = _camera_candidates(args.device)

    if not candidates:
        nodes = ", ".join(sorted(glob.glob("/dev/video*"))) or "none"
        raise RuntimeError(
            "XCG11860 camera node was not found. "
            f"Available V4L2 nodes: {nodes}"
        )

    print(
        "[INFO] Camera candidates: "
        + ", ".join(f"/dev/video{i}" for i in candidates)
    )

    cap = None
    selected = None
    for index in candidates:
        cap = _try_open_camera(index, args)
        if cap is not None:
            selected = index
            break

    if cap is None or selected is None:
        nodes = ", ".join(sorted(glob.glob("/dev/video*"))) or "none"
        raise RuntimeError(
            "Cannot open an XCG11860 capture node with "
            f"MJPG {args.capture_width}x{args.capture_height}@{args.capture_fps:g}. "
            f"Available V4L2 nodes: {nodes}. "
            "Check v4l2-ctl --list-devices and whether another process is using the camera."
        )

    args.device = selected
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print("========== CAMERA ==========")
    print(f"device     : /dev/video{selected}")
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


def person_box_depth(depth, box, width_ratio, height_ratio):
    x1, y1, x2, y2 = box
    box_w = x2 - x1
    box_h = y2 - y1
    roi_w = max(3, int(box_w * np.clip(width_ratio, 0.1, 1.0)))
    roi_h = max(3, int(box_h * np.clip(height_ratio, 0.1, 1.0)))
    center_x = (x1 + x2) // 2
    # 사람 상단/하단 끝부분보다 몸통 중심을 우선 측정
    center_y = int(y1 + box_h * 0.48)
    rx1 = max(x1, center_x - roi_w // 2)
    rx2 = min(x2, rx1 + roi_w)
    ry1 = max(y1, center_y - roi_h // 2)
    ry2 = min(y2, ry1 + roi_h)
    roi = depth[ry1:ry2, rx1:rx2]
    valid = roi[np.isfinite(roi) & (roi > 0.0)]
    # 작은 수의 오검출 disparity가 거리값이 되는 것을 방지
    minimum = max(20, int(roi.size * 0.03))
    value = float(np.median(valid)) if valid.size >= minimum else None
    return value, (rx1, ry1, rx2, ry2), int(valid.size)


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


class PatliteController:
    """Persistent USB controller for PATLITE LR6-USBW (191a:8003)."""

    VENDOR_ID = 0x191A
    PRODUCT_ID = 0x8003
    ENDPOINT_ADDRESS = 1
    SEND_TIMEOUT_MS = 1000

    LED_OFF = 0x0
    LED_ON = 0x1
    LED_PATTERN1 = 0x2
    BUZZER_OFF = 0x0
    BUZZER_PATTERN1 = 0x2
    BUZZER_PITCH_DEFAULT_A = 0xE
    BUZZER_PITCH_DEFAULT_B = 0xF

    STATE_OFF = "OFF"
    STATE_RED = "RED ALERT"
    STATE_YELLOW = "YELLOW WARNING"
    STATE_GREEN = "GREEN SAFE"

    def __init__(
        self,
        red_m=1.0,
        yellow_m=2.0,
        hysteresis_m=0.10,
        no_person_timeout=1.0,
    ):
        if red_m <= 0.0 or yellow_m <= red_m:
            raise ValueError("PATLITE thresholds require 0 < red < yellow")

        try:
            import usb.core
            import usb.util
        except ImportError as exc:
            raise RuntimeError(
                "PyUSB is not installed. Run: python3 -m pip install pyusb"
            ) from exc

        self.usb_core = usb.core
        self.usb_util = usb.util
        self.red_m = float(red_m)
        self.yellow_m = float(yellow_m)
        self.hysteresis_m = max(0.0, float(hysteresis_m))
        self.no_person_timeout = max(0.0, float(no_person_timeout))
        self.dev = None
        self.state = None
        self.last_distance_m = None
        self.last_valid_time = None
        self.last_error = None
        self._open()
        self.set_state(self.STATE_OFF, force=True)

    def _open(self):
        self.dev = self.usb_core.find(
            idVendor=self.VENDOR_ID,
            idProduct=self.PRODUCT_ID,
        )
        if self.dev is None:
            raise RuntimeError(
                "PATLITE LR6-USBW not found (USB ID 191a:8003)"
            )

        if sys.platform.startswith("linux"):
            try:
                if self.dev.is_kernel_driver_active(0):
                    self.dev.detach_kernel_driver(0)
            except (NotImplementedError, self.usb_core.USBError):
                pass

        self.dev.set_configuration()
        print("[INFO] PATLITE      : LR6-USBW connected (191a:8003)")

    def _command_for_state(self, state):
        red = yellow = green = blue = white = self.LED_OFF
        buzzer = self.BUZZER_OFF
        buzzer_pitch = 0

        if state == self.STATE_RED:
            red = self.LED_PATTERN1
            buzzer = self.BUZZER_PATTERN1
            buzzer_pitch = (
                (self.BUZZER_PITCH_DEFAULT_A << 4)
                | self.BUZZER_PITCH_DEFAULT_B
            )
        elif state == self.STATE_YELLOW:
            yellow = self.LED_ON
        elif state == self.STATE_GREEN:
            green = self.LED_PATTERN1

        return struct.pack(
            "BBBBBBBx",
            0x00,
            0x00,
            buzzer,
            buzzer_pitch,
            (red << 4) | yellow,
            (green << 4) | blue,
            white << 4,
        )

    def set_state(self, state, force=False):
        if not force and state == self.state:
            return True

        try:
            data = self._command_for_state(state)
            written = self.dev.write(
                self.ENDPOINT_ADDRESS,
                data,
                self.SEND_TIMEOUT_MS,
            )
            if sys.platform == "win32":
                written -= 1
            if written != len(data):
                raise RuntimeError(
                    f"PATLITE short USB write: {written}/{len(data)}"
                )
            self.state = state
            self.last_error = None
            print(f"[PATLITE] state -> {state}")
            return True
        except Exception as exc:
            self.last_error = str(exc)
            print(f"[WARN] PATLITE command failed: {exc}")
            return False

    def _classify(self, distance_m):
        h = self.hysteresis_m

        if self.state == self.STATE_RED:
            if distance_m < self.red_m + h:
                return self.STATE_RED
            if distance_m <= self.yellow_m:
                return self.STATE_YELLOW
            return self.STATE_GREEN

        if self.state == self.STATE_YELLOW:
            if distance_m < self.red_m:
                return self.STATE_RED
            if distance_m <= self.yellow_m + h:
                return self.STATE_YELLOW
            return self.STATE_GREEN

        if self.state == self.STATE_GREEN:
            if distance_m < self.red_m:
                return self.STATE_RED
            if distance_m < self.yellow_m - h:
                return self.STATE_YELLOW
            return self.STATE_GREEN

        if distance_m < self.red_m:
            return self.STATE_RED
        if distance_m <= self.yellow_m:
            return self.STATE_YELLOW
        return self.STATE_GREEN

    def update(self, nearest_distance_m, now):
        if nearest_distance_m is not None:
            self.last_distance_m = float(nearest_distance_m)
            self.last_valid_time = now
            self.set_state(self._classify(self.last_distance_m))
            return

        if (
            self.last_valid_time is None
            or now - self.last_valid_time >= self.no_person_timeout
        ):
            self.last_distance_m = None
            self.set_state(self.STATE_OFF)

    def close(self):
        try:
            if self.dev is not None:
                self.set_state(self.STATE_OFF, force=True)
        finally:
            if self.dev is not None:
                try:
                    self.usb_util.dispose_resources(self.dev)
                except Exception:
                    pass
            self.dev = None


def main():
    global mouse_x, mouse_y

    cv2.setUseOptimized(True)
    cv2.setNumThreads(8)

    print(f"[INFO] OpenCV optimized: {cv2.useOptimized()}")
    print(f"[INFO] OpenCV threads  : {cv2.getNumThreads()}")

    args = parse_args()

    print(f"[INFO] DX root       : {DEFAULT_DX_ROOT}")
    print(f"[INFO] DX config     : {args.dx_config}")
    print(f"[INFO] DX model      : {args.dx_model}")

    if args.skip < 0 or args.detect_skip < 0:
        raise ValueError("--skip and --detect-skip must be 0 or greater")
    if (
        args.patlite_red_m <= 0.0
        or args.patlite_yellow_m <= args.patlite_red_m
    ):
        raise ValueError(
            "PATLITE thresholds require 0 < red distance < yellow distance"
        )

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
        args.surface_mode,
    )

    detector = None
    if args.dx_config or args.dx_stream_config:
        if args.dx_config and not os.path.isfile(args.dx_config):
            raise FileNotFoundError(f"DX config not found: {args.dx_config}")
        if args.dx_model and not os.path.isfile(args.dx_model):
            raise FileNotFoundError(f"DX model not found: {args.dx_model}")
        detector = DxPersonDetector(
            config_path=args.dx_config,
            score_override=args.person_score,
            stream_config_dir=args.dx_stream_config,
            model_override=args.dx_model,
        )
    else:
        print(
            "[INFO] DX person detection disabled "
            "(--dx-config/--dx-stream-config not specified)"
        )

    patlite = None
    if args.patlite:
        try:
            patlite = PatliteController(
                red_m=args.patlite_red_m,
                yellow_m=args.patlite_yellow_m,
                hysteresis_m=args.patlite_hysteresis_m,
                no_person_timeout=args.patlite_no_person_timeout,
            )
        except Exception as exc:
            if args.patlite_required:
                raise
            print(f"[WARN] PATLITE disabled: {exc}")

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
    print(f"surface    : {args.surface_mode}")
    print(f"swap eyes  : {args.swap_eyes}")
    print("===========================")

    cap = open_camera(args)

    window_name = "XCG11860 Stereo Depth + DEEPX Person"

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
    last_left_gray = None
    disparity_valid_ratio = 0.0
    swap_eyes = args.swap_eyes
    last_detections = []
    detection_ms = 0.0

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

            if swap_eyes:
                left_raw, right_raw = right_raw, left_raw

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

            detect_this_frame = (
                detector is not None
                and frame_index % (args.detect_skip + 1) == 0
            )
            if detect_this_frame:
                detect_start = time.monotonic()
                try:
                    last_detections = detector.detect(left_rect)
                except Exception as exc:
                    print(f"[ERROR] DX inference failed: {exc}")
                    raise
                detection_ms = (time.monotonic() - detect_start) * 1000.0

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
                last_left_gray = left_gray

                # minDisparity=0일 때 왼쪽 numDisparities 폭은 구조적으로
                # invalid가 많으므로 통계에서 제외한다.
                stats_roi = disparity[:, num_disparities:]
                if stats_roi.size:
                    disparity_valid_ratio = (
                        100.0
                        * np.count_nonzero(np.isfinite(stats_roi) & (stats_roi > 0.5))
                        / stats_roi.size
                    )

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

            center_diag = analyze_center(
                last_disparity,
                last_depth,
                last_left_gray,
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

            if detector is not None:
                draw_text(
                    left_view,
                    f"DX-M1: {detection_ms:.1f} ms  Persons: {len(last_detections)}",
                    (10, 100),
                    color=(0, 255, 255),
                )

            draw_text(
                left_view,
                (
                    f"Disp valid: {disparity_valid_ratio:.1f}%  "
                    f"Eyes: {'SWAPPED' if swap_eyes else 'NORMAL'}  "
                    f"Mode: {'SURFACE' if args.surface_mode else 'NORMAL'}"
                ),
                (10, 125),
                color=(255, 255, 0),
            )

            raw_d = center_diag["raw_median"]
            raw_d_text = f"{raw_d:.2f}" if raw_d is not None else "none"
            draw_text(
                left_view,
                (
                    f"Center diag: {center_diag['reason']}  "
                    f"valid={center_diag['depth_count']}/{center_diag['total']}  "
                    f"d={raw_d_text}px  texture={center_diag['texture_std']:.1f}  "
                    f"sat={center_diag['saturated_ratio'] * 100.0:.0f}%"
                ),
                (10, 150),
                color=(0, 255, 255) if center_diag["reason"] == "OK" else (0, 165, 255),
                scale=0.48,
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

            person_distances_m = []
            for person_index, detection in enumerate(last_detections, start=1):
                x1, y1, x2, y2, confidence = detection
                person_depth, depth_roi, valid_count = person_box_depth(
                    last_depth,
                    (x1, y1, x2, y2),
                    args.person_depth_width,
                    args.person_depth_height,
                )
                color = (0, 255, 0) if person_depth is not None else (0, 165, 255)
                cv2.rectangle(left_view, (x1, y1), (x2, y2), color, 2)
                rx1, ry1, rx2, ry2 = depth_roi
                cv2.rectangle(left_view, (rx1, ry1), (rx2, ry2), (255, 255, 0), 1)
                if person_depth is None:
                    label = f"Person {person_index} {confidence:.2f}  Z: invalid"
                else:
                    person_distances_m.append(person_depth / 1000.0)
                    label = (
                        f"Person {person_index} {confidence:.2f}  "
                        f"Z: {person_depth / 1000.0:.2f} m"
                    )
                label_y = y1 - 8 if y1 >= 25 else min(process_height - 8, y1 + 20)
                draw_text(left_view, label, (x1, label_y), color=color, scale=0.55)

            if patlite is not None:
                nearest_person_m = (
                    min(person_distances_m)
                    if person_distances_m
                    else None
                )
                patlite.update(nearest_person_m, now)

                if patlite.state == PatliteController.STATE_RED:
                    patlite_color = (0, 0, 255)
                elif patlite.state == PatliteController.STATE_YELLOW:
                    patlite_color = (0, 165, 255)
                elif patlite.state == PatliteController.STATE_GREEN:
                    patlite_color = (0, 255, 0)
                else:
                    patlite_color = (180, 180, 180)

                patlite_distance = (
                    f"{patlite.last_distance_m:.2f} m"
                    if patlite.last_distance_m is not None
                    else "no person"
                )
                draw_text(
                    left_view,
                    (
                        f"PATLITE: {patlite.state or 'OFF'}  "
                        f"nearest={patlite_distance}"
                    ),
                    (10, 175),
                    color=patlite_color,
                    scale=0.52,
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

            if key in (ord("s"), ord("S")):
                swap_eyes = not swap_eyes
                last_disparity = None
                last_depth = None
                last_disparity_color = None
                print(
                    f"[INFO] Eye order changed: "
                    f"{'SWAPPED' if swap_eyes else 'NORMAL'}"
                )

    except KeyboardInterrupt:
        pass

    finally:
        if patlite is not None:
            patlite.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
