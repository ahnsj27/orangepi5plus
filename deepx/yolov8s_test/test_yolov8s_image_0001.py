#!/usr/bin/env python3
import os
import sys
import time
import argparse
import traceback
import glob
import re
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


def next_indexed_filename(output_dir=".", prefix="result", ext=".jpg"):
    os.makedirs(output_dir, exist_ok=True)

    pattern = os.path.join(output_dir, f"{prefix}_*{ext}")
    max_idx = 0

    regex = re.compile(rf"^{re.escape(prefix)}_(\d+){re.escape(ext)}$")

    for path in glob.glob(pattern):
        base = os.path.basename(path)
        m = regex.match(base)
        if m:
            max_idx = max(max_idx, int(m.group(1)))

    return os.path.join(output_dir, f"{prefix}_{max_idx + 1:04d}{ext}")


def load_names(path, num_classes=53):
    if not path:
        return [f"class_{i}" for i in range(num_classes)]

    if not os.path.exists(path):
        print(f"[WARN] names file not found: {path}")
        print("[WARN] fallback to class_0, class_1, ...")
        return [f"class_{i}" for i in range(num_classes)]

    names = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            name = line.strip()
            if not name or name.startswith("#"):
                continue
            names.append(name)

    if len(names) < num_classes:
        print(f"[WARN] names count is {len(names)}, but model class count is {num_classes}")
        names += [f"class_{i}" for i in range(len(names), num_classes)]

    if len(names) > num_classes:
        print(f"[WARN] names count is {len(names)}, but model class count is {num_classes}")
        names = names[:num_classes]

    return names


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


def decode_yolov8_output(output, conf_thres):
    arr = np.asarray(output)

    if arr.ndim == 3:
        arr = arr[0]

    if arr.shape[0] < arr.shape[1]:
        pred = arr.T
    else:
        pred = arr

    boxes_xywh = pred[:, :4]
    cls_scores = pred[:, 4:]

    cls_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(cls_scores.shape[0]), cls_ids]

    mask = scores >= conf_thres

    boxes_xywh = boxes_xywh[mask]
    scores = scores[mask]
    cls_ids = cls_ids[mask]

    boxes_xyxy = xywh_to_xyxy(boxes_xywh)

    return boxes_xyxy, scores, cls_ids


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", default="/home/orangepi/nfs/deepx/models/yolov8s.dxnn")
    parser.add_argument("-i", "--image", default="test.jpg")
    parser.add_argument("-o", "--output", default=None)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--prefix", default="result")
    parser.add_argument("--names", default="names.txt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--loops", type=int, default=1)
    args = parser.parse_args()

    if args.output is None:
        args.output = next_indexed_filename(args.output_dir, args.prefix, ".jpg")

    num_classes = 53
    names = load_names(args.names, num_classes=num_classes)

    print(f"[INFO] model      : {args.model}")
    print(f"[INFO] image      : {args.image}")
    print(f"[INFO] output     : {args.output}")
    print(f"[INFO] names      : {args.names}")
    print(f"[INFO] classes    : {len(names)}")
    print(f"[INFO] conf       : {args.conf}")
    print(f"[INFO] iou        : {args.iou}")

    if not os.path.exists(args.model):
        print(f"[ERROR] model not found: {args.model}")
        sys.exit(1)

    if not os.path.exists(args.image):
        print(f"[ERROR] image not found: {args.image}")
        print("        현재 폴더에 test.jpg가 있는지 확인하세요.")
        sys.exit(1)

    img0 = cv2.imread(args.image)
    if img0 is None:
        print(f"[ERROR] failed to read image: {args.image}")
        sys.exit(1)

    orig_h, orig_w = img0.shape[:2]
    img640, ratio, pad_x, pad_y = letterbox_bgr(img0, 640)

    # DXNN input: uint8 [1, 640, 640, 3]
    # np.zeros() 금지. DMA 안정성을 위해 np.empty() + assignment 사용.
    input_buf = np.empty(640 * 640 * 3, dtype=np.uint8)
    input_buf[:] = img640.reshape(-1)

    print("[INFO] loading model...")

    with InferenceEngine(args.model) as ie:
        print("[INFO] model loaded")
        print("[INFO] input names :", ie.get_input_tensor_names())
        print("[INFO] input sizes :", ie.get_input_tensor_sizes())
        print("[INFO] output names:", ie.get_output_tensor_names())
        print("[INFO] output sizes:", ie.get_output_tensor_sizes())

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

    if isinstance(outputs, dict):
        output = list(outputs.values())[0]
    elif isinstance(outputs, (list, tuple)):
        output = outputs[0]
    else:
        output = outputs

    out_arr = np.asarray(output)
    print(
        f"[INFO] raw output shape={out_arr.shape}, "
        f"dtype={out_arr.dtype}, min={out_arr.min()}, max={out_arr.max()}"
    )

    boxes, scores, cls_ids = decode_yolov8_output(out_arr, args.conf)

    print(f"[INFO] candidates after conf: {len(scores)}")

    keep = nms_numpy(boxes, scores, args.iou)

    boxes = boxes[keep]
    scores = scores[keep]
    cls_ids = cls_ids[keep]

    print(f"[INFO] detections after NMS: {len(scores)}")

    if len(scores) > 0:
        boxes[:, [0, 2]] -= pad_x
        boxes[:, [1, 3]] -= pad_y
        boxes /= ratio

        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, orig_w - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, orig_h - 1)

    vis = img0.copy()

    for box, score, cls_id in zip(boxes, scores, cls_ids):
        cls_id = int(cls_id)
        name = names[cls_id] if 0 <= cls_id < len(names) else f"class_{cls_id}"

        x1, y1, x2, y2 = box.astype(int)

        label = f"{name} {float(score):.2f}"

        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        draw_label(vis, x1, y1, label)

        print(
            f"[DET] id={cls_id} name={name} "
            f"score={float(score):.4f} "
            f"box={[int(x1), int(y1), int(x2), int(y2)]}"
        )

    cv2.imwrite(args.output, vis)
    print(f"[OK] saved: {args.output}")


if __name__ == "__main__":
    main()
