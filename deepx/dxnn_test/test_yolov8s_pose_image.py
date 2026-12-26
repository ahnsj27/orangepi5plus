#!/usr/bin/env python3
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


COCO17_SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 6), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (0, 1), (0, 2), (1, 3), (2, 4),
    (0, 5), (0, 6),
]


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
        order = order[np.where(iou <= iou_thres)[0] + 1]
    return keep


def decode_yolov8_pose_output(output, conf_thres):
    arr = np.asarray(output)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim == 1:
        raise ValueError(f"Unexpected flat output shape {arr.shape}; check dx_engine output decoding")

    # Typical YOLOv8-pose output: [56,8400] or [8400,56].
    if arr.shape[0] < arr.shape[1]:
        pred = arr.T
    else:
        pred = arr

    channels = pred.shape[1]
    if channels < 8:
        raise ValueError(f"Unexpected YOLOv8-pose channels={channels}, shape={arr.shape}")

    # Standard single-class pose: 4 bbox + 1 person score + 17*3 keypoints = 56.
    if (channels - 5) > 0 and (channels - 5) % 3 == 0:
        boxes_xywh = pred[:, :4]
        scores = pred[:, 4]
        cls_ids = np.zeros(pred.shape[0], dtype=np.int32)
        kpt_start = 5
        num_kpts = (channels - 5) // 3
    else:
        # Fallback: assume COCO17 keypoints at the tail and class scores before them.
        num_kpts = 17
        kpt_values = num_kpts * 3
        num_classes = channels - 4 - kpt_values
        if num_classes <= 0:
            raise ValueError(f"Cannot infer class/keypoint layout from channels={channels}")
        boxes_xywh = pred[:, :4]
        cls_scores = pred[:, 4:4 + num_classes]
        cls_ids = np.argmax(cls_scores, axis=1).astype(np.int32)
        scores = cls_scores[np.arange(cls_scores.shape[0]), cls_ids]
        kpt_start = 4 + num_classes

    mask = scores >= conf_thres
    boxes_xyxy = xywh_to_xyxy(boxes_xywh[mask])
    scores = scores[mask]
    cls_ids = cls_ids[mask]
    kpts = pred[mask, kpt_start:kpt_start + num_kpts * 3].reshape(-1, num_kpts, 3)
    return boxes_xyxy, scores, cls_ids, kpts


def draw_label(img, x1, y1, label):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    y_text = max(0, y1 - th - baseline - 4)
    x_text = max(0, x1)
    cv2.rectangle(img, (x_text, y_text), (x_text + tw + 4, y_text + th + baseline + 4), (0, 255, 0), -1)
    cv2.putText(img, label, (x_text + 2, y_text + th + 1), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)


def draw_pose(vis, kpts, kpt_conf=0.25):
    num_kpts = kpts.shape[0]
    for i in range(num_kpts):
        x, y, c = kpts[i]
        if c >= kpt_conf:
            cv2.circle(vis, (int(x), int(y)), 3, (0, 0, 255), -1, cv2.LINE_AA)
    if num_kpts == 17:
        for a, b in COCO17_SKELETON:
            if kpts[a, 2] >= kpt_conf and kpts[b, 2] >= kpt_conf:
                p1 = (int(kpts[a, 0]), int(kpts[a, 1]))
                p2 = (int(kpts[b, 0]), int(kpts[b, 1]))
                cv2.line(vis, p1, p2, (255, 0, 0), 2, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", default="/home/orangepi/nfs/deepx/models/yolov8s-pose.dxnn")
    parser.add_argument("-i", "--image", required=True)
    parser.add_argument("-o", "--output", default="result_pose.jpg")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--kpt-conf", type=float, default=0.25)
    parser.add_argument("--loops", type=int, default=1)
    args = parser.parse_args()

    print(f"[INFO] model : {args.model}")
    print(f"[INFO] image : {args.image}")
    print(f"[INFO] output: {args.output}")
    print(f"[INFO] conf  : {args.conf}")
    print(f"[INFO] iou   : {args.iou}")
    print(f"[INFO] kpt   : {args.kpt_conf}")

    if not os.path.exists(args.model):
        print(f"[ERROR] model not found: {args.model}")
        sys.exit(1)

    img0 = cv2.imread(args.image)
    if img0 is None:
        print(f"[ERROR] failed to read image: {args.image}")
        sys.exit(1)

    orig_h, orig_w = img0.shape[:2]
    img640, ratio, pad_x, pad_y = letterbox_bgr(img0, 640)

    # DXNN input: images, uint8, [1,640,640,3]. Use np.empty to avoid DMA zero-page issues.
    input_buf = np.empty(640 * 640 * 3, dtype=np.uint8)
    input_buf[:] = img640.reshape(-1)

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
    print(f"[INFO] raw output shape={out_arr.shape}, dtype={out_arr.dtype}, min={out_arr.min()}, max={out_arr.max()}")

    boxes, scores, cls_ids, kpts = decode_yolov8_pose_output(out_arr, args.conf)
    print(f"[INFO] candidates after conf: {len(scores)}")
    keep = nms_numpy(boxes, scores, args.iou)
    boxes, scores, cls_ids, kpts = boxes[keep], scores[keep], cls_ids[keep], kpts[keep]
    print(f"[INFO] detections after NMS: {len(scores)}")

    if len(scores) > 0:
        boxes[:, [0, 2]] -= pad_x
        boxes[:, [1, 3]] -= pad_y
        boxes /= ratio
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, orig_w - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, orig_h - 1)

        kpts[:, :, 0] -= pad_x
        kpts[:, :, 1] -= pad_y
        kpts[:, :, :2] /= ratio
        kpts[:, :, 0] = kpts[:, :, 0].clip(0, orig_w - 1)
        kpts[:, :, 1] = kpts[:, :, 1].clip(0, orig_h - 1)

    vis = img0.copy()
    for idx, (box, score, kpt) in enumerate(zip(boxes, scores, kpts)):
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        draw_label(vis, x1, y1, f"person {float(score):.2f}")
        draw_pose(vis, kpt, args.kpt_conf)
        visible = int(np.sum(kpt[:, 2] >= args.kpt_conf))
        print(f"[DET] idx={idx} score={float(score):.4f} box={[int(x1), int(y1), int(x2), int(y2)]} visible_kpts={visible}")

    cv2.imwrite(args.output, vis)
    print(f"[OK] saved: {args.output}")


if __name__ == "__main__":
    main()
