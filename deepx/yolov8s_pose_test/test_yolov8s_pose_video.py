#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_yolov8s_pose_video.py

YOLOv8s-Pose DXNN video test script for OrangePi 5 Plus / DXRT.

Purpose:
- Run yolov8s-pose.dxnn on video file or camera input.
- Draw person bbox + COCO 17 keypoints + skeleton on each frame.
- Save annotated video and print FPS / latency statistics.

Expected model:
- Input : uint8 NHWC image tensor, normally [1, 640, 640, 3] flattened
- Output: YOLOv8 pose raw output, normally [1, 56, 8400] or [1, 8400, 56]
          56 = 4 bbox xywh + 1 person score + 17 keypoints * 3(x,y,conf)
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


def parse_source(source):
    """
    cv2.VideoCapture accepts either a file path/URL or an integer camera index.
    If source is a digit string like "0", use camera index 0.
    """
    if isinstance(source, str) and source.isdigit():
        return int(source)
    return source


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

    if arr.ndim == 3:
        arr = arr[0]

    if arr.ndim != 2:
        raise RuntimeError(f"unexpected output ndim={arr.ndim}, shape={arr.shape}")

    # [56, 8400] -> [8400, 56]
    if arr.shape[0] < arr.shape[1]:
        pred = arr.T
    else:
        pred = arr

    if pred.shape[1] < 56:
        raise RuntimeError(
            f"unexpected YOLOv8-pose output channels={pred.shape[1]}, "
            "expected at least 56"
        )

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


def make_input_buffer(frame_bgr, imgsz=640, rgb=False):
    img640, ratio, pad_x, pad_y = letterbox_bgr(frame_bgr, imgsz)

    if rgb:
        img_input = cv2.cvtColor(img640, cv2.COLOR_BGR2RGB)
    else:
        img_input = img640

    flat = img_input.reshape(-1)

    # Use np.empty + assignment to avoid special zero-page/non-contiguous issues.
    input_buf = np.empty(flat.size, dtype=np.uint8)
    input_buf[:] = flat

    return input_buf, ratio, pad_x, pad_y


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
    for a, b in COCO_SKELETON:
        xa, ya, ca = keypoints[a]
        xb, yb, cb = keypoints[b]

        if ca < kpt_conf_thres or cb < kpt_conf_thres:
            continue

        pa = (int(round(xa)), int(round(ya)))
        pb = (int(round(xb)), int(round(yb)))
        cv2.line(img, pa, pb, (255, 0, 0), 2, cv2.LINE_AA)

    for idx, (x, y, c) in enumerate(keypoints):
        if c < kpt_conf_thres:
            continue

        p = (int(round(x)), int(round(y)))
        cv2.circle(img, p, 4, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(img, p, 5, (255, 255, 255), 1, cv2.LINE_AA)


def draw_status(img, frame_idx, fps, infer_ms, det_count):
    text = f"frame={frame_idx} fps={fps:.2f} infer={infer_ms:.2f}ms det={det_count}"
    cv2.rectangle(img, (5, 5), (5 + 620, 40), (0, 0, 0), -1)
    cv2.putText(
        img,
        text,
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def draw_detections(frame, boxes, scores, keypoints, kpt_conf):
    for det_idx, (box, score, kpts) in enumerate(zip(boxes, scores, keypoints)):
        x1, y1, x2, y2 = box.astype(int)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        draw_label(frame, x1, y1, f"person {float(score):.2f}")
        draw_pose(frame, kpts, kpt_conf)


def print_size_check(input_buf, input_sizes):
    print(
        f"[INFO] prepared input: dtype={input_buf.dtype}, "
        f"elements={input_buf.size}, nbytes={input_buf.nbytes}"
    )

    if not input_sizes:
        print("[WARN] engine returned empty input size list")
        return

    engine_size = int(input_sizes[0])

    if input_buf.size == engine_size:
        print(f"[INFO] input size check: OK, element count matches engine input size ({engine_size})")
    elif input_buf.nbytes == engine_size:
        print(f"[INFO] input size check: OK, byte count matches engine input size ({engine_size})")
    else:
        print(
            "[WARN] input size mismatch: "
            f"prepared elements={input_buf.size}, nbytes={input_buf.nbytes}, engine input size={engine_size}"
        )


def open_video_writer(output_path, fps, width, height, codec):
    if not output_path:
        return None

    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    if writer.isOpened():
        return writer

    print(f"[WARN] failed to open VideoWriter with codec={codec}. Trying XVID AVI fallback.")

    fallback_path = output_path
    if not fallback_path.lower().endswith(".avi"):
        root, _ = os.path.splitext(output_path)
        fallback_path = root + ".avi"

    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(fallback_path, fourcc, fps, (width, height))

    if not writer.isOpened():
        print("[ERROR] failed to open VideoWriter")
        return None

    print(f"[INFO] fallback output path: {fallback_path}")
    return writer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", default="./yolov8s-pose.dxnn")
    parser.add_argument(
        "-s",
        "--source",
        required=True,
        help="video path, RTSP/HTTP URL, or camera index like 0",
    )
    parser.add_argument("-o", "--output", default="result_pose_video.mp4")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--kpt-conf", type=float, default=0.30)
    parser.add_argument("--rgb", action="store_true", help="convert BGR to RGB before inference")
    parser.add_argument("--max-frames", type=int, default=0, help="0 means process all frames")
    parser.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    parser.add_argument("--codec", default="mp4v", help="VideoWriter codec, e.g. mp4v, XVID, MJPG")
    parser.add_argument("--show", action="store_true", help="show preview window. Use only with GUI environment.")
    parser.add_argument("--log-interval", type=int, default=30)
    parser.add_argument("--no-output", action="store_true", help="do not save annotated video")
    args = parser.parse_args()

    if args.stride < 1:
        print("[ERROR] --stride must be >= 1")
        sys.exit(1)

    print(f"[INFO] model       : {args.model}")
    print(f"[INFO] source      : {args.source}")
    print(f"[INFO] output      : {None if args.no_output else args.output}")
    print(f"[INFO] imgsz       : {args.imgsz}")
    print(f"[INFO] conf        : {args.conf}")
    print(f"[INFO] iou         : {args.iou}")
    print(f"[INFO] kpt-conf    : {args.kpt_conf}")
    print(f"[INFO] rgb input   : {args.rgb}")
    print(f"[INFO] max frames  : {args.max_frames}")
    print(f"[INFO] stride      : {args.stride}")

    if not os.path.exists(args.model):
        print(f"[ERROR] model not found: {args.model}")
        sys.exit(1)

    cap = cv2.VideoCapture(parse_source(args.source))
    if not cap.isOpened():
        print(f"[ERROR] failed to open video source: {args.source}")
        sys.exit(1)

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if not np.isfinite(src_fps) or src_fps <= 0:
        src_fps = 30.0

    print(f"[INFO] video fps   : {src_fps:.3f}")
    print(f"[INFO] video size  : {src_w}x{src_h}")
    print(f"[INFO] frame count : {total_frames}")

    writer = None
    if not args.no_output:
        writer = open_video_writer(args.output, src_fps, src_w, src_h, args.codec)
        if writer is None:
            cap.release()
            sys.exit(1)

    ok, first_frame = cap.read()
    if not ok or first_frame is None:
        print("[ERROR] failed to read first frame")
        cap.release()
        if writer:
            writer.release()
        sys.exit(1)

    first_input, _, _, _ = make_input_buffer(first_frame, args.imgsz, args.rgb)

    print("[INFO] loading model...")

    frame_idx = 0
    processed_count = 0
    written_count = 0
    infer_times = []
    total_times = []
    det_counts = []

    # Rewind to first frame for file sources. Camera may not support it, so ignore failures.
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    with InferenceEngine(args.model) as ie:
        print("[INFO] model loaded")
        print("[INFO] input names :", ie.get_input_tensor_names())
        input_sizes = ie.get_input_tensor_sizes()
        print("[INFO] input sizes :", input_sizes)
        print("[INFO] output names:", ie.get_output_tensor_names())
        output_sizes = ie.get_output_tensor_sizes()
        print("[INFO] output sizes:", output_sizes)

        print_size_check(first_input, input_sizes)

        print("[INFO] start video processing...")

        wall_t0 = time.perf_counter()

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame_idx += 1

            if args.max_frames > 0 and processed_count >= args.max_frames:
                break

            # If stride > 1, write original frames for skipped frames to preserve video duration.
            if (frame_idx - 1) % args.stride != 0:
                if writer is not None:
                    writer.write(frame)
                    written_count += 1
                continue

            total_t0 = time.perf_counter()

            input_buf, ratio, pad_x, pad_y = make_input_buffer(frame, args.imgsz, args.rgb)

            infer_t0 = time.perf_counter()
            outputs = ie.run([input_buf])
            infer_t1 = time.perf_counter()

            output = get_first_output(outputs)
            out_arr = np.asarray(output)

            boxes, scores, keypoints = decode_yolov8_pose_output(out_arr, args.conf)

            keep = nms_numpy(boxes, scores, args.iou)
            boxes = boxes[keep]
            scores = scores[keep]
            keypoints = keypoints[keep]

            h, w = frame.shape[:2]
            boxes, keypoints = restore_boxes_and_keypoints(
                boxes,
                keypoints,
                ratio=ratio,
                pad_x=pad_x,
                pad_y=pad_y,
                orig_w=w,
                orig_h=h,
            )

            infer_ms = (infer_t1 - infer_t0) * 1000.0
            infer_times.append(infer_ms)
            det_counts.append(len(scores))

            # Draw after measuring pure ie.run time.
            draw_detections(frame, boxes, scores, keypoints, args.kpt_conf)

            total_t1 = time.perf_counter()
            total_ms = (total_t1 - total_t0) * 1000.0
            total_times.append(total_ms)

            processed_count += 1

            elapsed = max(time.perf_counter() - wall_t0, 1e-9)
            proc_fps = processed_count / elapsed

            draw_status(frame, frame_idx, proc_fps, infer_ms, len(scores))

            if writer is not None:
                writer.write(frame)
                written_count += 1

            if args.show:
                cv2.imshow("YOLOv8s-Pose DXNN", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    print("[INFO] interrupted by user")
                    break

            if args.log_interval > 0 and processed_count % args.log_interval == 0:
                print(
                    f"[FRAME] processed={processed_count}, "
                    f"frame_idx={frame_idx}, "
                    f"fps={proc_fps:.2f}, "
                    f"infer_ms_avg={np.mean(infer_times):.3f}, "
                    f"total_ms_avg={np.mean(total_times):.3f}, "
                    f"det_avg={np.mean(det_counts):.2f}"
                )

        try:
            print(f"[INFO] dxrt latency mean  = {ie.get_latency_mean()} us")
            print(f"[INFO] dxrt npu time mean = {ie.get_npu_inference_time_mean()} us")
        except Exception:
            pass

    cap.release()

    if writer is not None:
        writer.release()

    if args.show:
        cv2.destroyAllWindows()

    if processed_count > 0:
        print("[SUMMARY]")
        print(f"[SUMMARY] frames read       : {frame_idx}")
        print(f"[SUMMARY] frames processed  : {processed_count}")
        print(f"[SUMMARY] frames written    : {written_count}")
        print(f"[SUMMARY] avg ie.run latency: {np.mean(infer_times):.3f} ms")
        print(f"[SUMMARY] min ie.run latency: {np.min(infer_times):.3f} ms")
        print(f"[SUMMARY] max ie.run latency: {np.max(infer_times):.3f} ms")
        print(f"[SUMMARY] avg total/frame   : {np.mean(total_times):.3f} ms")
        print(f"[SUMMARY] avg detections    : {np.mean(det_counts):.2f}")
        if not args.no_output:
            print(f"[OK] saved video: {args.output}")
    else:
        print("[WARN] no frame was processed")


if __name__ == "__main__":
    main()
