
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

import cv2
import numpy as np


mouse_x = -1
mouse_y = -1


DEFAULT_DX_ROOT = os.environ.get("DX_ROOT", os.path.expanduser("~/nfs/deepx/dx-all-suite"))
DEFAULT_DX_CONFIG = (
    DEFAULT_DX_ROOT
    + "/dx-runtime/dx_app/src/python_example/object_detection/yolov5s/config.json"
)
DEFAULT_DX_MODEL = (
    DEFAULT_DX_ROOT
    + "/workspace/res/models/models-2_4_0/yolov5-s_640x640.dxnn"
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
        default="stereo_calibration_xcg11860_1920x1080_baseline50mm.yml",
    )

    parser.add_argument('--display-mirror', dest='display_mirror', action='store_true', default=True,
                        help='Mirror only displayed RGB/depth and overlay coordinates (default)')
    parser.add_argument('--no-display-mirror', dest='display_mirror', action='store_false',
                        help='Restore the original display orientation')
    parser.add_argument("--capture-width", type=int, default=3840)
    parser.add_argument("--capture-height", type=int, default=1080)
    parser.add_argument("--capture-fps", type=float, default=30.0)
    parser.add_argument("--process-width", type=int, default=0)
    parser.add_argument("--process-height", type=int, default=0)
    parser.add_argument("--calibration-width", type=int, default=1920,
                        help="Calibration image width for ONE eye")
    parser.add_argument("--calibration-height", type=int, default=1080,
                        help="Calibration image height for ONE eye")

    # 각 카메라 영상 처리 배율
    parser.add_argument(
        "--process-scale",
        type=float,
        default=1.0/3.0,
        help="1/3 = 640x360; 0.5 = 960x540 stereo processing",
    )

    parser.add_argument(
        "--num-disparities",
        type=int,
        default=64,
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

    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--remap-mode', choices=('direct','resize'), default='direct')
    parser.add_argument('--view-mode', choices=('depth','rgb'), default='depth')
    parser.add_argument('--duration', type=float, default=0, help='Seconds; 0=unlimited')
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


def resize_intrinsics(matrix, source_size, target_size):
    result = matrix.copy()
    result[0, :] *= target_size[0] / source_size[0]
    result[1, :] *= target_size[1] / source_size[1]
    return result


def prepare_rectification(
    calib,
    original_size,
    process_size,
    scale,
    direct=False,
    calibration_size=None,
):
    calibration_size = calibration_size or original_size
    original_width, original_height = calibration_size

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

    # K describes source pixels. P describes the fixed output coordinate system.
    # Half-width SBS capture has different horizontal and vertical scale factors.
    source_size = original_size if direct else process_size
    k1_scaled = resize_intrinsics(calib['K1'], calibration_size, source_size)
    k2_scaled = resize_intrinsics(calib['K2'], calibration_size, source_size)
    p1_scaled = resize_intrinsics(p1, calibration_size, process_size)
    p2_scaled = resize_intrinsics(p2, calibration_size, process_size)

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


def _supports_stereo_mjpg(path, width, height):
    """Query formats without opening a streaming session on unrelated cameras."""
    try:
        result = subprocess.run(
            ["v4l2-ctl", "--device", path, "--list-formats-ext"],
            check=False, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, timeout=3.0,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Automatic camera detection requires v4l2-ctl. "
            "Install it with: sudo apt install v4l-utils"
        ) from exc
    except (OSError, subprocess.TimeoutExpired):
        return False
    if result.returncode != 0:
        return False
    mjpg = False
    for line in result.stdout.splitlines():
        if re.search(r"\[\d+\]:\s*'[^']+'", line):
            mjpg = "'MJPG'" in line
        size = re.search(r"Size:\s*Discrete\s+(\d+)x(\d+)\b", line)
        if mjpg and size and (int(size[1]), int(size[2])) == (width, height):
            return True
    return False


def _camera_candidates(requested_index, width=3840, height=1080):
    # Explicit selection is still available for diagnostics.
    if requested_index >= 0:
        return [requested_index]

    candidates = []
    all_nodes = sorted(
        glob.glob("/dev/video*"),
        key=lambda p: _video_index(p) if _video_index(p) is not None else 9999,
    )
    for path in all_nodes:
        index = _video_index(path)
        if index is None or not _supports_stereo_mjpg(path, width, height):
            continue
        props = _udev_properties(path)
        name = props.get("ID_V4L_PRODUCT", props.get("ID_MODEL", ""))
        normalized_name = re.sub(r"[^a-z0-9]", "", name.lower())
        vendor = props.get("ID_VENDOR_ID", "").lower()
        product = props.get("ID_MODEL_ID", "").lower()
        if "xcg11860" in normalized_name or "hscamera1080" in normalized_name:
            priority = 0
        elif vendor == "1bcf" and product == "0b15":
            priority = 1
        else:
            priority = 2
        # 1920x1080 is also a common MONO RGB/IR mode. Never treat an
        # unidentified camera as a side-by-side stereo source in this test.
        if width <= 1920 and priority == 2:
            print(f"[INFO] Skip non-stereo/unknown 1920 capture: {path} ({name or 'unknown name'})")
            continue
        candidates.append((priority, index))
        print(f"[INFO] Stereo candidate: {path} ({name or 'unknown name'}), "
              f"MJPG {width}x{height}")

    return [index for _, index in sorted(candidates)]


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
    candidates = _camera_candidates(args.device, args.capture_width, args.capture_height)

    if not candidates:
        nodes = ", ".join(sorted(glob.glob("/dev/video*"))) or "none"
        raise RuntimeError(
            f"No camera advertises MJPG {args.capture_width}x{args.capture_height}. "
            "Check camera connection, permissions, and v4l2-ctl --list-formats-ext. "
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


class ViewState:
    toolbar_height = 82
    buttons = ((12, 8, 210, 46, 'depth', 'DEPTH & RGB'),
               (224, 8, 378, 46, 'rgb', 'RGB ONLY'))

    def __init__(self, mode, width, height):
        self.mode = mode
        self.width, self.height = width, height
        self.revision = 0
        self.clear()

    def clear(self):
        self.depth = None
        self.disparity = None
        self.depth_color = None
        self.selection = None
        self.detections = []
        self.force_detect = True
        self.detection_ms = 0.0
        self.depth_ms = 0.0

    def set_mode(self, mode):
        if mode not in ('depth', 'rgb'):
            raise ValueError('mode must be depth or rgb')
        if mode == self.mode:
            return
        self.mode = mode
        self.clear()
        self.revision += 1

    def select(self, x, y):
        if self.mode == 'depth' and 0 <= x < self.width and 0 <= y < self.height:
            self.selection = (x, y)

    def click(self, x, y):
        for x1, y1, x2, y2, mode, label in self.buttons:
            if x1 <= x < x2 and y1 <= y < y2:
                self.set_mode(mode)
                return True
        if y >= self.toolbar_height:
            self.select(x, y - self.toolbar_height)
        return False

    def needs_depth(self, frame_number, skip):
        return self.mode == 'depth' and (self.depth is None or frame_number % (skip + 1) == 0)


def render_toolbar(state, rates, threads, remap_mode):
    toolbar = np.full((state.toolbar_height, state.width * 2, 3), (30, 30, 30), dtype=np.uint8)
    for x1, y1, x2, y2, mode, label in state.buttons:
        active = state.mode == mode
        cv2.rectangle(toolbar, (x1, y1), (x2, y2), (65, 125, 35) if active else (65, 65, 65), -1)
        cv2.rectangle(toolbar, (x1, y1), (x2, y2), (160, 210, 140) if active else (110, 110, 110), 1)
        cv2.putText(toolbar, label, (x1 + 12, y1 + 25), cv2.FONT_HERSHEY_SIMPLEX, .62,
                    (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(toolbar, f"FPS {rates['view']:.1f}   Depth {rates['depth']:.1f}   AI {rates['ai']:.1f}",
                (398, 32), cv2.FONT_HERSHEY_SIMPLEX, .56, (230, 230, 230), 1, cv2.LINE_AA)
    status = f"DX-M1 {state.detection_ms:.1f} ms | Persons {len(state.detections)} | {threads} threads | {remap_mode}"
    if state.mode == 'rgb':
        status += ' | Depth OFF'
    else:
        status += f' | Depth {state.depth_ms:.1f} ms'
    cv2.putText(toolbar, status, (12, 69), cv2.FONT_HERSHEY_SIMPLEX, .48,
                (200, 210, 220), 1, cv2.LINE_AA)
    return toolbar


def prepare_display(rgb, depth, depth_color, detections, mirror):
    """Transform display coordinates only; preserve stereo/AI calculation inputs."""
    if not mirror:
        return rgb.copy(), depth, depth_color, list(detections)
    width = rgb.shape[1]
    boxes = [(width - x2, y1, width - x1, y2, score)
             for x1, y1, x2, y2, score in detections]
    return (cv2.flip(rgb, 1),
            None if depth is None else cv2.flip(depth, 1),
            None if depth_color is None else cv2.flip(depth_color, 1),
            boxes)


def main():
    args = parse_args()
    if args.skip < 0 or args.detect_skip < 0 or args.threads < 1:
        raise ValueError('skip/detect-skip must be >=0 and threads must be >=1')
    if args.capture_width <= 0 or args.capture_width % 2 or args.capture_height <= 0:
        raise ValueError('capture-width must be positive and even; capture-height must be positive')
    if args.calibration_width <= 0 or args.calibration_height <= 0:
        raise ValueError('calibration size must be positive')
    eye_width, eye_height = args.capture_width // 2, args.capture_height
    if args.process_width or args.process_height:
        if args.process_width < 32 or args.process_height < 32:
            raise ValueError('Specify both process-width and process-height >=32')
        process_size = (args.process_width, args.process_height)
    else:
        size_f = (eye_width * args.process_scale, eye_height * args.process_scale)
        process_size = tuple(int(round(v)) for v in size_f)
        if not 0 < args.process_scale <= 1 or min(process_size) < 32 or any(abs(a-b)>1e-5 for a,b in zip(size_f,process_size)):
            raise ValueError('process-scale must produce integer dimensions >=32; alternatively specify process-width/height')
    width, height = process_size
    if width < 480:
        raise ValueError('Toolbar requires processing width >=480')
    cv2.setUseOptimized(True)
    cv2.setNumThreads(args.threads)
    print(f'[INFO] OpenCV threads: {cv2.getNumThreads()}')
    print(f'[INFO] Capture target: {args.capture_width}x{args.capture_height}@{args.capture_fps:g}; eye: {eye_width}x{eye_height}')
    print(f'[INFO] Calibration per eye: {args.calibration_width}x{args.calibration_height}')
    print(f'[INFO] Processing: {width}x{height}; remap: {args.remap_mode}; initial view: {args.view_mode}')
    calib = load_calibration(args.calibration)
    map1x, map1y, map2x, map2y, focal = prepare_rectification(
        calib, (eye_width, eye_height), process_size, args.process_scale,
        direct=(args.remap_mode == 'direct'),
        calibration_size=(args.calibration_width, args.calibration_height))
    baseline = calib['baseline_mm']
    matcher, disparities = create_matcher(args.num_disparities, args.block_size, args.surface_mode)
    detector = DxPersonDetector(config_path=args.dx_config, score_override=args.person_score,
                                stream_config_dir=args.dx_stream_config, model_override=args.dx_model)
    state = ViewState(args.view_mode, width, height)
    window = 'XCG11860 DX-M1 Person v1.4'
    print(f'[INFO] Display mirror: {args.display_mirror}; stereo input order and depth calculation unchanged', flush=True)
    cap = open_camera(args)
    frame_number = 0
    swap_eyes = args.swap_eyes
    rates = dict(view=0.0, depth=0.0, ai=0.0)
    counts = dict(view=0, depth=0, ai=0)
    rate_start = time.monotonic()
    run_start = rate_start
    revision = state.revision
    failures = 0

    def on_mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            state.click(x, y)

    from stereo_timing import FrameTimer
    stage_timer = FrameTimer()
    print('[INFO] Stage profiling: ON; mean milliseconds per loop, 5-second windows', flush=True)
    viewer = None
    try:
        if os.environ.get('ORANGEPI_DASH_PARENT'):
            from orangepi_embed import StereoView
            viewer = StereoView(on_mouse)
        else:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, min(width*2, 1280), min(height+state.toolbar_height, 720))
            cv2.setMouseCallback(window, on_mouse)
        print('[INFO] Buttons: DEPTH & RGB / RGB ONLY. Keys: D=depth, V=RGB, Tab=toggle, R=clear point, S=swap eyes, Q/Esc=exit')
        while True:
            if args.duration and time.monotonic() - run_start >= args.duration:
                break
            if revision != state.revision:
                counts = dict(view=0, depth=0, ai=0)
                rates = dict(view=0.0, depth=0.0, ai=0.0)
                rate_start = time.monotonic()
                revision = state.revision
                print(f'[INFO] View changed: {state.mode}; previous depth cleared')
            stage_timer.begin()
            ok, frame = cap.read()
            stage_timer.mark('capture')
            if not ok or frame is None:
                failures += 1
                if failures >= 30:
                    raise RuntimeError('30 consecutive camera read failures')
                time.sleep(.01)
                stage_timer.finish()
                continue
            failures = 0
            if frame.shape[:2] != (args.capture_height, args.capture_width):
                raise RuntimeError(f'Unexpected capture resolution: {frame.shape}')
            left_raw, right_raw = frame[:, :eye_width], frame[:, eye_width:]
            if swap_eyes:
                left_raw, right_raw = right_raw, left_raw
            calculate_depth = state.needs_depth(frame_number, args.skip)
            if args.remap_mode == 'resize':
                left_source = cv2.resize(left_raw, process_size, interpolation=cv2.INTER_AREA)
                right_source = cv2.resize(right_raw, process_size, interpolation=cv2.INTER_AREA) if calculate_depth else None
            else:
                left_source, right_source = left_raw, right_raw if calculate_depth else None
            left_rect = cv2.remap(left_source, map1x, map1y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            stage_timer.mark('remap')
            if state.force_detect or frame_number % (args.detect_skip + 1) == 0:
                start = time.monotonic()
                state.detections = detector.detect(left_rect)
                state.detection_ms = (time.monotonic() - start) * 1000
                state.force_detect = False
                counts['ai'] += 1
            stage_timer.mark('ai')
            if calculate_depth:
                start = time.monotonic()
                right_rect = cv2.remap(right_source, map2x, map2y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                left_gray = cv2.cvtColor(left_rect, cv2.COLOR_BGR2GRAY)
                right_gray = cv2.cvtColor(right_rect, cv2.COLOR_BGR2GRAY)
                disparity = matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0
                depth = np.full(disparity.shape, np.nan, dtype=np.float32)
                valid = disparity > .5
                np.divide(focal * baseline, disparity, out=depth, where=valid)
                depth[(depth <= 0) | (depth > args.max_depth_mm)] = np.nan
                state.disparity, state.depth = disparity, depth
                state.depth_color = disparity_to_color(disparity, disparities)
                state.depth_ms = (time.monotonic()-start)*1000
                counts['depth'] += 1
            stage_timer.mark('depth')
            frame_number += 1
            image, display_depth, display_color, display_detections = prepare_display(
                left_rect, state.depth, state.depth_color, state.detections, args.display_mirror)
            if state.mode == 'depth':
                cx, cy = width//2, height//2
                value = median_value(display_depth,cx,cy,args.measure_radius)
                cv2.drawMarker(image,(cx,cy),(255,255,0),cv2.MARKER_CROSS,18,1)
                label = 'Center Z: invalid' if value is None else f'Center Z: {value/1000:.3f} m'
                draw_text(image,label,(10,24),color=(0,180,255) if value is None else (255,255,0),scale=.52)
                if state.selection:
                    x,y = state.selection
                    selected = median_value(display_depth,x,y,args.measure_radius)
                    cv2.drawMarker(image,(x,y),(0,0,255),cv2.MARKER_CROSS,18,1)
                    label = 'Point: invalid' if selected is None else f'Point Z: {selected/1000:.3f} m'
                    draw_text(image,label,(max(5,min(x,width-180)),max(48,y-10)),color=(0,180,255),scale=.48)
            for i, detection in enumerate(display_detections,1):
                x1,y1,x2,y2,score = detection
                box = tuple(map(int,(x1,y1,x2,y2)))
                x1,y1,x2,y2 = box
                color = (0,255,0)
                label = f'Person {i} {score:.2f}'
                if state.mode == 'depth':
                    distance,roi,valid_count = person_box_depth(display_depth,box,args.person_depth_width,args.person_depth_height)
                    color = (0,255,0) if distance is not None else (0,165,255)
                    cv2.rectangle(image,(roi[0],roi[1]),(roi[2],roi[3]),(255,255,0),1)
                    label += ' Z: invalid' if distance is None else f' Z: {distance/1000:.2f} m'
                cv2.rectangle(image,(x1,y1),(x2,y2),color,2)
                draw_text(image,label,(max(0,x1),y1-8 if y1>=24 else min(height-8,y1+20)),color=color,scale=.48)
            counts['view'] += 1
            now = time.monotonic()
            elapsed = now - rate_start
            if elapsed >= 1.0:
                rates = {name:count/elapsed for name,count in counts.items()}
                print(f"[FPS] Mode={state.mode} View={rates['view']:.1f} Depth={rates['depth']:.1f} AI={rates['ai']:.1f}",flush=True)
                counts = dict(view=0, depth=0, ai=0)
                rate_start = now
            if state.mode == 'depth':
                content = np.hstack((image,display_color))
            else:
                # Enlarge the RGB view without changing detection/processing coordinates.
                content = cv2.resize(image,(width*2,height*2),interpolation=cv2.INTER_LINEAR)
            canvas = np.vstack((render_toolbar(state,rates,args.threads,args.remap_mode),content))
            stage_timer.mark('overlay')
            if viewer is not None:
                key = viewer.show(canvas)
            else:
                cv2.imshow(window,canvas)
                key = cv2.waitKey(1) & 0xFF
            stage_timer.mark('display')
            stage_timer.finish()
            if key in (27,ord('q'),ord('Q')):
                break
            if key in (ord('d'),ord('D')):
                state.set_mode('depth')
            elif key in (ord('v'),ord('V')):
                state.set_mode('rgb')
            elif key == 9:
                state.set_mode('rgb' if state.mode=='depth' else 'depth')
            elif key in (ord('r'),ord('R')):
                state.selection = None
            elif key in (ord('s'),ord('S')):
                swap_eyes = not swap_eyes
                state.clear()
                print(f'[INFO] Swap eyes: {swap_eyes}')
            if (viewer is not None and not viewer.alive) or (viewer is None and cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE) < 1):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if viewer is not None:
            viewer.close()
        else:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
