#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_yolov8s_pose_image.py

YOLOv8s-Pose DXNN image test script for OrangePi 5 Plus / DXRT.

Expected model behavior:
- Input : uint8 image tensor, normally [1, 640, 640, 3] flattened
- Output: YOLOv8 pose raw output, normally [1, 56, 8400] or [1, 8400, 56]
          56 = 4 bbox xywh + 1 person score + 17 keypoints * 3(x,y,conf)

This script:
- loads a DXNN model with dx_engine.InferenceEngine
- letterboxes an image to 640x640
- runs inference
- decodes bbox + COCO 17 pose keypoints
- applies NMS
- restores coordinates to the original image size
- draws bbox, keypoints, and skeleton
"""

import os
import sys
import time
import argparse
import traceback

import numpy as np

try:
    import cv2
except Exception:
    print("[ERROR] OpenCV import failed. Install python3-opencv or opencv-python.")
    traceback.print_exc()
    sys.exit(1)

try:
    from dx_engine import InferenceEngine
except Exception:
    print("[ERROR] Failed to import dx_engine.InferenceEngine")
    traceback.print_exc()
    sys.exit(1)


COCO_KPT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

# COCO skeleton, 0-based keypoint indices.
COCO_SKELETON = [
    (15, 13),
    (13, 11),
    (16, 14),
    (14, 12),
    (11, 12),
    (5, 11),
    (6, 12),
    (5, 6),
    (5, 7),
    (6, 8),
    (7, 9),
    (8, 10),
    (1, 2),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
]


def letterbox_bgr(im, new_shape=640, color=(114, 114, 114)):
    h, w = im.shape[:2]
    r = min(new_shape / h, new_shape / w)

    new_unpad_w = int(round(w * r))
    new_unpad_h = int(round(h * r))

    dw = new_shape - new_unpad_w
    dh = new_shape - new_unpad_h
    dw /= 2
    dh /= 2

    if (w, h) != (new_unpad_w, new_unpad_h):
        im = cv2.resize(im, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    im = cv2.copyMakeBorder(
        im,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=color,
    )

    return im, r, left, top


def xywh_to_xyxy(x):
    y = np.empty_like(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def nms_numpy(boxes, scores, iou_thres=0.45):
    if boxes.size == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]

    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(i)

        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter_w = np.maximum(0, xx2 - xx1)
        inter_h = np.maximum(0, yy2 - yy1)
        inter = inter_w * inter_h

        union = areas[i] + areas[order[1:]] - inter + 1e-9
        iou = inter / union

        remain = np.where(iou <= iou_thres)[0]
        order = order[remain + 1]

    return keep


def decode_yolov8_pose_output(output, conf_thres):
    arr = np.asarray(output)

    # Expected output: [1, 56, 8400] or [1, 8400, 56]
    if arr.ndim == 3:
        arr = arr[0]

    if arr.ndim != 2:
        raise RuntimeError(f"unexpected output ndim: {arr.ndim}, shape={arr.shape}")

    # Convert to [num_predictions, channels].
    # Common raw output is [56, 8400], so transpose it to [8400, 56].
    if arr.shape[0] < arr.shape[1]:
        pred = arr.T
    else:
        pred = arr

    if pred.shape[1] < 56:
        raise RuntimeError(
            f"unexpected YOLOv8-pose channel count: {pred.shape[1]}, "
            "expected at least 56 = 4 box + 1 score + 17*3 keypoints"
        )

    # YOLOv8-pose single-class person output:
    # [x, y, w, h, person_score, kpt0_x, kpt0_y, kpt0_conf, ...]
    boxes_xywh = pred[:, :4]
    scores = pred[:, 4]
    keypoints = pred[:, 5:56].reshape(-1, 17, 3)

    mask = scores >= conf_thres

    boxes_xywh = boxes_xywh[mask]
    scores = scores[mask]
    keypoints = keypoints[mask]

    boxes_xyxy = xywh_to_xyxy(boxes_xywh)

    return boxes_xyxy, scores, keypoints


def restore_boxes_and_keypoints(boxes, keypoints, ratio, pad_x, pad_y, orig_w, orig_h):
    if len(boxes) == 0:
        return boxes, keypoints

    boxes[:, [0, 2]] -= pad_x
    boxes[:, [1, 3]] -= pad_y
    boxes /= ratio

    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, orig_w - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, orig_h - 1)

    keypoints[:, :, 0] -= pad_x
    keypoints[:, :, 1] -= pad_y
    keypoints[:, :, 0] /= ratio
    keypoints[:, :, 1] /= ratio

    keypoints[:, :, 0] = keypoints[:, :, 0].clip(0, orig_w - 1)
    keypoints[:, :, 1] = keypoints[:, :, 1].clip(0, orig_h - 1)

    return boxes, keypoints


def draw_label(img, x1, y1, label):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2

    text_size, baseline = cv2.getTextSize(label, font, font_scale, thickness)
    tw, th = text_size

    y_text = max(0, y1 - th - baseline - 4)
    x_text = max(0, x1)

    cv2.rectangle(
        img,
        (x_text, y_text),
        (x_text + tw + 4, y_text + th + baseline + 4),
        (0, 255, 0),
        -1,
    )

    cv2.putText(
        img,
        label,
        (x_text + 2, y_text + th + 1),
        font,
        font_scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )


def draw_pose(img, keypoints, kpt_conf_thres=0.30):
    # Draw skeleton lines first.
    for a, b in COCO_SKELETON:
        xa, ya, ca = keypoints[a]
        xb, yb, cb = keypoints[b]

        if ca < kpt_conf_thres or cb < kpt_conf_thres:
            continue

        pa = (int(round(xa)), int(round(ya)))
        pb = (int(round(xb)), int(round(yb)))
        cv2.line(img, pa, pb, (255, 0, 0), 2, cv2.LINE_AA)

    # Draw keypoints.
    for x, y, c in keypoints:
        if c < kpt_conf_thres:
            continue

        p = (int(round(x)), int(round(y)))
        cv2.circle(img, p, 4, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(img, p, 5, (255, 255, 255), 1, cv2.LINE_AA)


def get_first_output(outputs):
    if isinstance(outputs, dict):
        if not outputs:
            raise RuntimeError("InferenceEngine returned empty dict")
        return list(outputs.values())[0]

    if isinstance(outputs, (list, tuple)):
        if len(outputs) == 0:
            raise RuntimeError("InferenceEngine returned empty list/tuple")
        return outputs[0]

    return outputs


def print_size_check(input_buf, engine_input_sizes):
    print(
        f"[INFO] prepared input: dtype={input_buf.dtype}, "
        f"elements={input_buf.size}, nbytes={input_buf.nbytes}"
    )

    if not engine_input_sizes:
        print("[WARN] engine returned empty input size list")
        return

    engine_size = int(engine_input_sizes[0])

    if input_buf.size == engine_size:
        print(f"[INFO] input size check: OK, element count matches engine input size ({engine_size})")
    elif input_buf.nbytes == engine_size:
        print(f"[INFO] input size check: OK, byte count matches engine input size ({engine_size})")
    else:
        print(
            "[WARN] input size mismatch: "
            f"prepared elements={input_buf.size}, "
            f"prepared nbytes={input_buf.nbytes}, "
            f"engine input size={engine_size}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", default="./yolov8s-pose.dxnn")
    parser.add_argument("-i", "--image", required=True)
    parser.add_argument("-o", "--output", default="result_yolov8s_pose.jpg")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25, help="person detection confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--kpt-conf", type=float, default=0.30, help="keypoint drawing confidence threshold")
    parser.add_argument("--loops", type=int, default=1)
    parser.add_argument("--rgb", action="store_true", help="convert BGR image to RGB before feeding model")
    args = parser.parse_args()

    print(f"[INFO] model    : {args.model}")
    print(f"[INFO] image    : {args.image}")
    print(f"[INFO] output   : {args.output}")
    print(f"[INFO] imgsz    : {args.imgsz}")
    print(f"[INFO] conf     : {args.conf}")
    print(f"[INFO] iou      : {args.iou}")
    print(f"[INFO] kpt-conf : {args.kpt_conf}")
    print(f"[INFO] rgb input: {args.rgb}")

    if not os.path.exists(args.model):
        print(f"[ERROR] model not found: {args.model}")
        sys.exit(1)

    img0 = cv2.imread(args.image)
    if img0 is None:
        print(f"[ERROR] failed to read image: {args.image}")
        sys.exit(1)

    orig_h, orig_w = img0.shape[:2]

    img640, ratio, pad_x, pad_y = letterbox_bgr(img0, args.imgsz)

    if args.rgb:
        img_input = cv2.cvtColor(img640, cv2.COLOR_BGR2RGB)
    else:
        img_input = img640

    # DXNN input: uint8 [1, 640, 640, 3] flattened.
    # Use np.empty() + assignment to avoid special zero-page/DMA edge cases.
    flat = img_input.reshape(-1)
    input_buf = np.empty(flat.size, dtype=np.uint8)
    input_buf[:] = flat

    print("[INFO] loading model...")

    outputs = None

    with InferenceEngine(args.model) as ie:
        print("[INFO] model loaded")
        print("[INFO] input names :", ie.get_input_tensor_names())
        input_sizes = ie.get_input_tensor_sizes()
        print("[INFO] input sizes :", input_sizes)
        print("[INFO] output names:", ie.get_output_tensor_names())
        output_sizes = ie.get_output_tensor_sizes()
        print("[INFO] output sizes:", output_sizes)

        print_size_check(input_buf, input_sizes)

        print("[INFO] warmup...")
        outputs = ie.run([input_buf])

        times = []
        for n in range(args.loops):
            t0 = time.perf_counter()
            outputs = ie.run([input_buf])
            t1 = time.perf_counter()

            ms = (t1 - t0) * 1000.0
            times.append(ms)
            print(f"[{n:03d}] latency = {ms:.3f} ms")

        print(f"[INFO] avg latency = {np.mean(times):.3f} ms")

        try:
            print(f"[INFO] dxrt latency mean  = {ie.get_latency_mean()} us")
            print(f"[INFO] dxrt npu time mean = {ie.get_npu_inference_time_mean()} us")
        except Exception:
            pass

    output = get_first_output(outputs)
    out_arr = np.asarray(output)

    print(
        f"[INFO] raw output shape={out_arr.shape}, "
        f"dtype={out_arr.dtype}, min={out_arr.min()}, max={out_arr.max()}"
    )

    if output_sizes:
        engine_out_size = int(output_sizes[0])
        if out_arr.size == engine_out_size:
            print(f"[INFO] output size check: OK, element count matches engine output size ({engine_out_size})")
        elif out_arr.nbytes == engine_out_size:
            print(f"[INFO] output size check: OK, byte count matches engine output size ({engine_out_size})")
        else:
            print(
                "[WARN] output size mismatch: "
                f"elements={out_arr.size}, nbytes={out_arr.nbytes}, engine={engine_out_size}"
            )

    boxes, scores, keypoints = decode_yolov8_pose_output(out_arr, args.conf)
    print(f"[INFO] candidates after conf: {len(scores)}")

    keep = nms_numpy(boxes, scores, args.iou)

    boxes = boxes[keep]
    scores = scores[keep]
    keypoints = keypoints[keep]

    print(f"[INFO] detections after NMS: {len(scores)}")

    boxes, keypoints = restore_boxes_and_keypoints(
        boxes,
        keypoints,
        ratio=ratio,
        pad_x=pad_x,
        pad_y=pad_y,
        orig_w=orig_w,
        orig_h=orig_h,
    )

    vis = img0.copy()

    for det_idx, (box, score, kpts) in enumerate(zip(boxes, scores, keypoints)):
        x1, y1, x2, y2 = box.astype(int)

        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        draw_label(vis, x1, y1, f"person {float(score):.2f}")
        draw_pose(vis, kpts, args.kpt_conf)

        visible_kpts = int(np.sum(kpts[:, 2] >= args.kpt_conf))

        print(
            f"[DET] idx={det_idx} class=person "
            f"score={float(score):.4f} "
            f"box={[int(x1), int(y1), int(x2), int(y2)]} "
            f"visible_keypoints={visible_kpts}/17"
        )

        for kpt_idx, (x, y, c) in enumerate(kpts):
            if c >= args.kpt_conf:
                print(
                    f"      kpt[{kpt_idx:02d}] {COCO_KPT_NAMES[kpt_idx]:>14s}: "
                    f"x={float(x):7.2f}, y={float(y):7.2f}, conf={float(c):.4f}"
                )

    cv2.imwrite(args.output, vis)
    print(f"[OK] saved: {args.output}")


if __name__ == "__main__":
    main()
