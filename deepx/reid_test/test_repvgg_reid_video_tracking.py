#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_repvgg_reid_video_tracking.py

OrangePi 5 Plus / DXRT test script:
- Detector: yolov8s-pose.dxnn
- ReID    : repvgg_a0_person_reid_2048.dxnn
- Input   : video file / RTSP URL / USB camera index
- Output  : annotated tracking video

Pipeline:
    frame -> detector person bbox -> person crop -> RepVGG ReID embedding
          -> greedy tracking by cosine similarity + IoU -> draw track ID

This is a lightweight test tracker, not a production tracker.
"""

import os
import sys
import time
import argparse
import traceback
from dataclasses import dataclass, field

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


COCO_SKELETON = [
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12),
    (5, 11), (6, 12), (5, 6), (5, 7), (6, 8),
    (7, 9), (8, 10), (1, 2), (0, 1), (0, 2),
    (1, 3), (2, 4), (3, 5), (4, 6),
]

IMAGENET_MEAN_RGB = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD_RGB = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class Track:
    track_id: int
    bbox: np.ndarray
    embedding: np.ndarray
    score: float
    last_frame: int
    hits: int = 1
    age: int = 1
    miss: int = 0
    last_similarity: float = 1.0
    last_iou: float = 1.0
    history: list = field(default_factory=list)

    def update(self, bbox, embedding, score, frame_idx, alpha=0.8, sim=1.0, iou=1.0):
        self.bbox = bbox.astype(np.float32)
        mixed = alpha * self.embedding + (1.0 - alpha) * embedding
        norm = np.linalg.norm(mixed)
        if norm > 1e-12:
            mixed = mixed / norm
        self.embedding = mixed.astype(np.float32)
        self.score = float(score)
        self.last_frame = int(frame_idx)
        self.hits += 1
        self.age += 1
        self.miss = 0
        self.last_similarity = float(sim)
        self.last_iou = float(iou)
        cx = float((bbox[0] + bbox[2]) * 0.5)
        cy = float((bbox[1] + bbox[3]) * 0.5)
        self.history.append((cx, cy))
        if len(self.history) > 30:
            self.history = self.history[-30:]

    def mark_missed(self):
        self.age += 1
        self.miss += 1


def parse_source(source):
    if isinstance(source, str) and source.isdigit():
        return int(source)
    return source


def letterbox_bgr(im, new_shape=640, color=(114, 114, 114)):
    h, w = im.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_unpad_w = int(round(w * r))
    new_unpad_h = int(round(h * r))
    dw = (new_shape - new_unpad_w) / 2
    dh = (new_shape - new_unpad_h) / 2
    if (w, h) != (new_unpad_w, new_unpad_h):
        im = cv2.resize(im, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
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
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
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
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter + 1e-9
        iou = inter / union
        remain = np.where(iou <= iou_thres)[0]
        order = order[remain + 1]
    return keep


def bbox_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return float(inter / (area_a + area_b - inter + 1e-9))


def cosine_similarity(a, b):
    return float(np.dot(a, b))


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


def decode_yolov8_pose_output(output, conf_thres):
    arr = np.asarray(output)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise RuntimeError(f"unexpected detector output ndim={arr.ndim}, shape={arr.shape}")
    if arr.shape[0] < arr.shape[1]:
        pred = arr.T
    else:
        pred = arr
    if pred.shape[1] < 56:
        raise RuntimeError(f"unexpected YOLOv8-pose channels={pred.shape[1]}, expected at least 56")
    boxes_xywh = pred[:, :4]
    scores = pred[:, 4]
    keypoints = pred[:, 5:56].reshape(-1, 17, 3)
    mask = scores >= conf_thres
    return xywh_to_xyxy(boxes_xywh[mask]), scores[mask], keypoints[mask]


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


def make_detector_input(frame_bgr, imgsz=640, rgb=False):
    img640, ratio, pad_x, pad_y = letterbox_bgr(frame_bgr, imgsz)
    img_input = cv2.cvtColor(img640, cv2.COLOR_BGR2RGB) if rgb else img640
    flat = img_input.reshape(-1)
    input_buf = np.empty(flat.size, dtype=np.uint8)
    input_buf[:] = flat
    return input_buf, ratio, pad_x, pad_y


def crop_person(frame_bgr, bbox, margin=0.05):
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw = x2 - x1
    bh = y2 - y1
    x1 = int(max(0, np.floor(x1 - bw * margin)))
    y1 = int(max(0, np.floor(y1 - bh * margin)))
    x2 = int(min(w - 1, np.ceil(x2 + bw * margin)))
    y2 = int(min(h - 1, np.ceil(y2 + bh * margin)))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame_bgr[y1:y2, x1:x2].copy()


def make_reid_input_from_crop(crop_bgr, height=256, width=128, color="rgb", normalize="imagenet", layout="nchw"):
    if crop_bgr is None or crop_bgr.size == 0:
        raise RuntimeError("empty crop")
    img = cv2.resize(crop_bgr, (width, height), interpolation=cv2.INTER_LINEAR)
    if color == "rgb":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mean = IMAGENET_MEAN_RGB
        std = IMAGENET_STD_RGB
    elif color == "bgr":
        mean = IMAGENET_MEAN_RGB[::-1]
        std = IMAGENET_STD_RGB[::-1]
    else:
        raise ValueError(f"unsupported ReID color: {color}")
    img = img.astype(np.float32) / 255.0
    if normalize == "imagenet":
        img = (img - mean.reshape(1, 1, 3)) / std.reshape(1, 1, 3)
    elif normalize == "none":
        pass
    else:
        raise ValueError(f"unsupported ReID normalize: {normalize}")
    if layout == "nchw":
        tensor = np.expand_dims(np.transpose(img, (2, 0, 1)), axis=0)
    elif layout == "nhwc":
        tensor = np.expand_dims(img, axis=0)
    else:
        raise ValueError(f"unsupported ReID layout: {layout}")
    tensor = np.ascontiguousarray(tensor)
    flat = tensor.reshape(-1)
    input_buf = np.empty(flat.size, dtype=np.float32)
    input_buf[:] = flat
    return input_buf


def run_detector(det_ie, frame_bgr, args):
    h, w = frame_bgr.shape[:2]
    input_buf, ratio, pad_x, pad_y = make_detector_input(frame_bgr, imgsz=args.det_imgsz, rgb=args.det_rgb)
    outputs = det_ie.run([input_buf])
    boxes, scores, keypoints = decode_yolov8_pose_output(get_first_output(outputs), args.det_conf)
    keep = nms_numpy(boxes, scores, args.det_iou)
    boxes = boxes[keep]
    scores = scores[keep]
    keypoints = keypoints[keep]
    boxes, keypoints = restore_boxes_and_keypoints(boxes, keypoints, ratio, pad_x, pad_y, w, h)
    filtered_boxes, filtered_scores, filtered_kpts = [], [], []
    for box, score, kpts in zip(boxes, scores, keypoints):
        bw = float(box[2] - box[0])
        bh = float(box[3] - box[1])
        area = bw * bh
        if bw < args.min_box_w or bh < args.min_box_h or area < args.min_box_area:
            continue
        filtered_boxes.append(box)
        filtered_scores.append(score)
        filtered_kpts.append(kpts)
    if not filtered_boxes:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0, 17, 3), dtype=np.float32)
    return np.asarray(filtered_boxes, dtype=np.float32), np.asarray(filtered_scores, dtype=np.float32), np.asarray(filtered_kpts, dtype=np.float32)


def run_reid(reid_ie, frame_bgr, bbox, args):
    crop = crop_person(frame_bgr, bbox, margin=args.crop_margin)
    if crop is None:
        return None
    input_buf = make_reid_input_from_crop(
        crop,
        height=args.reid_height,
        width=args.reid_width,
        color=args.reid_color,
        normalize=args.reid_normalize,
        layout=args.reid_layout,
    )
    outputs = reid_ie.run([input_buf])
    emb = np.asarray(get_first_output(outputs)).astype(np.float32).reshape(-1)
    norm = float(np.linalg.norm(emb))
    if not np.isfinite(norm) or norm <= 1e-12:
        return None
    return (emb / norm).astype(np.float32)


def match_tracks(tracks, boxes, scores, embeddings, frame_idx, args):
    active_tracks = [t for t in tracks if t.miss <= args.max_miss]
    candidates = []
    for ti, track in enumerate(active_tracks):
        for di in range(len(boxes)):
            sim = cosine_similarity(track.embedding, embeddings[di])
            iou = bbox_iou(track.bbox, boxes[di])
            combined = args.reid_weight * sim + args.iou_weight * iou
            if sim >= args.reid_match_thres or iou >= args.iou_match_thres:
                candidates.append((combined, sim, iou, ti, di))
    candidates.sort(reverse=True, key=lambda x: x[0])
    matched_tracks, matched_dets = set(), set()
    for combined, sim, iou, ti, di in candidates:
        if ti in matched_tracks or di in matched_dets:
            continue
        active_tracks[ti].update(
            bbox=boxes[di],
            embedding=embeddings[di],
            score=scores[di],
            frame_idx=frame_idx,
            alpha=args.embedding_alpha,
            sim=sim,
            iou=iou,
        )
        matched_tracks.add(ti)
        matched_dets.add(di)
    for ti, track in enumerate(active_tracks):
        if ti not in matched_tracks:
            track.mark_missed()
    unmatched_dets = [di for di in range(len(boxes)) if di not in matched_dets]
    return unmatched_dets


def draw_label(img, x1, y1, label, color=(0, 255, 0)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness = 2
    text_size, baseline = cv2.getTextSize(label, font, font_scale, thickness)
    tw, th = text_size
    y_text = max(0, y1 - th - baseline - 4)
    x_text = max(0, x1)
    cv2.rectangle(img, (x_text, y_text), (min(img.shape[1] - 1, x_text + tw + 4), min(img.shape[0] - 1, y_text + th + baseline + 4)), color, -1)
    cv2.putText(img, label, (x_text + 2, y_text + th + 1), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)


def draw_pose(img, keypoints, kpt_conf_thres=0.30):
    for a, b in COCO_SKELETON:
        xa, ya, ca = keypoints[a]
        xb, yb, cb = keypoints[b]
        if ca < kpt_conf_thres or cb < kpt_conf_thres:
            continue
        cv2.line(img, (int(round(xa)), int(round(ya))), (int(round(xb)), int(round(yb))), (255, 0, 0), 2, cv2.LINE_AA)
    for x, y, c in keypoints:
        if c < kpt_conf_thres:
            continue
        p = (int(round(x)), int(round(y)))
        cv2.circle(img, p, 4, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.circle(img, p, 5, (255, 255, 255), 1, cv2.LINE_AA)


def draw_track_history(img, track):
    if len(track.history) < 2:
        return
    points = [(int(x), int(y)) for x, y in track.history]
    for i in range(1, len(points)):
        cv2.line(img, points[i - 1], points[i], (0, 255, 255), 2, cv2.LINE_AA)


def draw_tracks(frame, tracks, keypoints_by_track_id, args):
    for track in tracks:
        if track.miss > 0:
            continue
        x1, y1, x2, y2 = track.bbox.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"ID {track.track_id} det {track.score:.2f} sim {track.last_similarity:.2f}"
        draw_label(frame, x1, y1, label, color=(0, 255, 0))
        draw_track_history(frame, track)
        if args.draw_pose:
            kpts = keypoints_by_track_id.get(track.track_id)
            if kpts is not None:
                draw_pose(frame, kpts, args.kpt_conf)


def draw_status(frame, frame_idx, fps, det_count, track_count, det_ms, reid_ms, total_ms):
    text = f"frame={frame_idx} fps={fps:.2f} det={det_count} tracks={track_count} det_ms={det_ms:.1f} reid_ms={reid_ms:.1f} total_ms={total_ms:.1f}"
    cv2.rectangle(frame, (5, 5), (min(frame.shape[1] - 1, 1100), 42), (0, 0, 0), -1)
    cv2.putText(frame, text, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)


def open_video_writer(output_path, fps, width, height, codec):
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if writer.isOpened():
        return writer, output_path
    print(f"[WARN] failed to open VideoWriter codec={codec}. Trying XVID AVI fallback.")
    fallback_path = output_path if output_path.lower().endswith(".avi") else os.path.splitext(output_path)[0] + ".avi"
    writer = cv2.VideoWriter(fallback_path, cv2.VideoWriter_fourcc(*"XVID"), fps, (width, height))
    if not writer.isOpened():
        return None, None
    return writer, fallback_path


def print_engine_info(prefix, ie):
    print(f"[INFO] {prefix} input names :", ie.get_input_tensor_names())
    print(f"[INFO] {prefix} input sizes :", ie.get_input_tensor_sizes())
    print(f"[INFO] {prefix} output names:", ie.get_output_tensor_names())
    print(f"[INFO] {prefix} output sizes:", ie.get_output_tensor_sizes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--det-model", default="/home/orangepi/nfs/deepx/models/yolov8s-pose.dxnn")
    parser.add_argument("--reid-model", default="/home/orangepi/nfs/deepx/models/repvgg_a0_person_reid_2048.dxnn")
    parser.add_argument("-s", "--source", required=True, help="video path, RTSP/HTTP URL, or camera index like 0")
    parser.add_argument("-o", "--output", default="result_reid_tracking.mp4")
    parser.add_argument("--det-imgsz", type=int, default=640)
    parser.add_argument("--det-conf", type=float, default=0.25)
    parser.add_argument("--det-iou", type=float, default=0.45)
    parser.add_argument("--det-rgb", action="store_true")
    parser.add_argument("--reid-height", type=int, default=256)
    parser.add_argument("--reid-width", type=int, default=128)
    parser.add_argument("--reid-layout", choices=["nchw", "nhwc"], default="nchw")
    parser.add_argument("--reid-color", choices=["rgb", "bgr"], default="rgb")
    parser.add_argument("--reid-normalize", choices=["imagenet", "none"], default="imagenet")
    parser.add_argument("--crop-margin", type=float, default=0.05)
    parser.add_argument("--reid-match-thres", type=float, default=0.965)
    parser.add_argument("--iou-match-thres", type=float, default=0.30)
    parser.add_argument("--reid-weight", type=float, default=0.80)
    parser.add_argument("--iou-weight", type=float, default=0.20)
    parser.add_argument("--embedding-alpha", type=float, default=0.80)
    parser.add_argument("--max-miss", type=int, default=20)
    parser.add_argument("--min-box-w", type=float, default=20.0)
    parser.add_argument("--min-box-h", type=float, default=40.0)
    parser.add_argument("--min-box-area", type=float, default=800.0)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means process all frames")
    parser.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    parser.add_argument("--codec", default="mp4v")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--no-output", action="store_true")
    parser.add_argument("--log-interval", type=int, default=30)
    parser.add_argument("--draw-pose", action="store_true")
    parser.add_argument("--kpt-conf", type=float, default=0.30)
    args = parser.parse_args()

    if args.stride < 1:
        print("[ERROR] --stride must be >= 1")
        sys.exit(1)
    if not os.path.exists(args.det_model):
        print(f"[ERROR] detector model not found: {args.det_model}")
        sys.exit(1)
    if not os.path.exists(args.reid_model):
        print(f"[ERROR] reid model not found: {args.reid_model}")
        sys.exit(1)

    print("[INFO] ===== ReID Video Tracking Test =====")
    print(f"[INFO] detector model : {args.det_model}")
    print(f"[INFO] reid model     : {args.reid_model}")
    print(f"[INFO] source         : {args.source}")
    print(f"[INFO] output         : {None if args.no_output else args.output}")
    print(f"[INFO] det conf/iou   : {args.det_conf}/{args.det_iou}")
    print(f"[INFO] reid threshold : {args.reid_match_thres}")
    print(f"[INFO] iou threshold  : {args.iou_match_thres}")
    print(f"[INFO] max miss       : {args.max_miss}")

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
    print(f"[INFO] video fps      : {src_fps:.3f}")
    print(f"[INFO] video size     : {src_w}x{src_h}")
    print(f"[INFO] frame count    : {total_frames}")

    writer = None
    actual_output_path = args.output
    if not args.no_output:
        writer, actual_output_path = open_video_writer(args.output, src_fps, src_w, src_h, args.codec)
        if writer is None:
            print("[ERROR] failed to create video writer")
            cap.release()
            sys.exit(1)

    tracks = []
    next_track_id = 1
    frame_idx = 0
    processed_count = 0
    written_count = 0
    det_times, reid_times, total_times = [], [], []
    det_counts, track_counts = [], []
    wall_t0 = time.perf_counter()

    print("[INFO] loading DXNN models...")
    with InferenceEngine(args.det_model) as det_ie, InferenceEngine(args.reid_model) as reid_ie:
        print("[INFO] detector model loaded")
        print_engine_info("detector", det_ie)
        print("[INFO] reid model loaded")
        print_engine_info("reid", reid_ie)
        print("[INFO] start video processing...")

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frame_idx += 1
            if args.max_frames > 0 and processed_count >= args.max_frames:
                break
            if (frame_idx - 1) % args.stride != 0:
                if writer is not None:
                    writer.write(frame)
                    written_count += 1
                continue

            total_t0 = time.perf_counter()
            det_t0 = time.perf_counter()
            boxes, scores, keypoints = run_detector(det_ie, frame, args)
            det_t1 = time.perf_counter()

            embeddings, valid_boxes, valid_scores, valid_keypoints = [], [], [], []
            reid_t0 = time.perf_counter()
            for box, score, kpts in zip(boxes, scores, keypoints):
                emb = run_reid(reid_ie, frame, box, args)
                if emb is None:
                    continue
                embeddings.append(emb)
                valid_boxes.append(box)
                valid_scores.append(score)
                valid_keypoints.append(kpts)
            reid_t1 = time.perf_counter()

            if valid_boxes:
                boxes = np.asarray(valid_boxes, dtype=np.float32)
                scores = np.asarray(valid_scores, dtype=np.float32)
                keypoints = np.asarray(valid_keypoints, dtype=np.float32)
                embeddings = np.asarray(embeddings, dtype=np.float32)
            else:
                boxes = np.empty((0, 4), dtype=np.float32)
                scores = np.empty((0,), dtype=np.float32)
                keypoints = np.empty((0, 17, 3), dtype=np.float32)
                embeddings = np.empty((0, 2048), dtype=np.float32)

            unmatched_dets = match_tracks(tracks, boxes, scores, embeddings, frame_idx, args)

            for di in unmatched_dets:
                new_track = Track(
                    track_id=next_track_id,
                    bbox=boxes[di].astype(np.float32),
                    embedding=embeddings[di].astype(np.float32),
                    score=float(scores[di]),
                    last_frame=frame_idx,
                    last_similarity=1.0,
                    last_iou=1.0,
                )
                cx = float((boxes[di][0] + boxes[di][2]) * 0.5)
                cy = float((boxes[di][1] + boxes[di][3]) * 0.5)
                new_track.history.append((cx, cy))
                tracks.append(new_track)
                next_track_id += 1

            tracks = [t for t in tracks if t.miss <= args.max_miss]

            keypoints_by_track_id = {}
            for track in tracks:
                if track.miss > 0:
                    continue
                best_iou = 0.0
                best_kpts = None
                for box, kpts in zip(boxes, keypoints):
                    iou = bbox_iou(track.bbox, box)
                    if iou > best_iou:
                        best_iou = iou
                        best_kpts = kpts
                if best_iou > 0.5 and best_kpts is not None:
                    keypoints_by_track_id[track.track_id] = best_kpts

            draw_tracks(frame, tracks, keypoints_by_track_id, args)
            total_t1 = time.perf_counter()

            det_ms = (det_t1 - det_t0) * 1000.0
            reid_ms = (reid_t1 - reid_t0) * 1000.0
            total_ms = (total_t1 - total_t0) * 1000.0
            det_times.append(det_ms)
            reid_times.append(reid_ms)
            total_times.append(total_ms)
            det_counts.append(len(boxes))
            active_track_count = len([t for t in tracks if t.miss == 0])
            track_counts.append(active_track_count)
            processed_count += 1
            elapsed = max(time.perf_counter() - wall_t0, 1e-9)
            proc_fps = processed_count / elapsed

            draw_status(frame, frame_idx, proc_fps, len(boxes), active_track_count, det_ms, reid_ms, total_ms)

            if writer is not None:
                writer.write(frame)
                written_count += 1
            if args.show:
                cv2.imshow("RepVGG ReID Tracking DXNN", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    print("[INFO] interrupted by user")
                    break
            if args.log_interval > 0 and processed_count % args.log_interval == 0:
                print(
                    f"[FRAME] processed={processed_count}, frame_idx={frame_idx}, fps={proc_fps:.2f}, "
                    f"det_ms_avg={np.mean(det_times):.3f}, reid_ms_avg={np.mean(reid_times):.3f}, "
                    f"total_ms_avg={np.mean(total_times):.3f}, det_avg={np.mean(det_counts):.2f}, "
                    f"active_tracks={active_track_count}"
                )

        try:
            print(f"[INFO] detector dxrt latency mean  = {det_ie.get_latency_mean()} us")
            print(f"[INFO] detector dxrt npu time mean = {det_ie.get_npu_inference_time_mean()} us")
        except Exception:
            pass
        try:
            print(f"[INFO] reid dxrt latency mean      = {reid_ie.get_latency_mean()} us")
            print(f"[INFO] reid dxrt npu time mean     = {reid_ie.get_npu_inference_time_mean()} us")
        except Exception:
            pass

    cap.release()
    if writer is not None:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()

    if processed_count > 0:
        print("[SUMMARY]")
        print(f"[SUMMARY] frames read          : {frame_idx}")
        print(f"[SUMMARY] frames processed     : {processed_count}")
        print(f"[SUMMARY] frames written       : {written_count}")
        print(f"[SUMMARY] avg detector latency : {np.mean(det_times):.3f} ms")
        print(f"[SUMMARY] avg reid latency     : {np.mean(reid_times):.3f} ms")
        print(f"[SUMMARY] avg total/frame      : {np.mean(total_times):.3f} ms")
        print(f"[SUMMARY] avg detections/frame : {np.mean(det_counts):.2f}")
        print(f"[SUMMARY] total track IDs      : {next_track_id - 1}")
        if not args.no_output:
            print(f"[OK] saved video: {actual_output_path}")
    else:
        print("[WARN] no frame was processed")


if __name__ == "__main__":
    main()
