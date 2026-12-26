#!/usr/bin/env python3
import os
import sys
import time
import glob
import re
import argparse
import traceback
from collections import deque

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


NUM_CLASSES = 53


def load_names(path, num_classes=NUM_CLASSES):
    if not path or not os.path.exists(path):
        return [f"class_{i}" for i in range(num_classes)]

    names = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                names.append(line)

    if len(names) < num_classes:
        names += [f"class_{i}" for i in range(len(names), num_classes)]

    if len(names) > num_classes:
        names = names[:num_classes]

    return names


def next_indexed_filename(output_dir=".", prefix="frame", ext=".jpg"):
    os.makedirs(output_dir, exist_ok=True)
    pattern = os.path.join(output_dir, f"{prefix}_*{ext}")
    regex = re.compile(rf"^{re.escape(prefix)}_(\d+){re.escape(ext)}$")

    max_idx = 0
    for path in glob.glob(pattern):
        base = os.path.basename(path)
        m = regex.match(base)
        if m:
            max_idx = max(max_idx, int(m.group(1)))

    return os.path.join(output_dir, f"{prefix}_{max_idx + 1:04d}{ext}")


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

    # Expected: [1, 57, 8400]
    if arr.ndim == 3:
        arr = arr[0]

    # [57, 8400] -> [8400, 57]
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


def draw_label(img, x1, y1, label, color=(0, 255, 0)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2

    text_size, baseline = cv2.getTextSize(label, font, font_scale, thickness)
    tw, th = text_size

    y_text = max(0, y1 - th - baseline - 4)
    x_text = max(0, x1)

    cv2.rectangle(
        img,
        (x_text, y_text),
        (x_text + tw + 6, y_text + th + baseline + 6),
        color,
        -1,
    )

    cv2.putText(
        img,
        label,
        (x_text + 3, y_text + th + 2),
        font,
        font_scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )


def postprocess(outputs, orig_shape, ratio, pad_x, pad_y, conf_thres, iou_thres):
    if isinstance(outputs, dict):
        output = list(outputs.values())[0]
    elif isinstance(outputs, (list, tuple)):
        output = outputs[0]
    else:
        output = outputs

    boxes, scores, cls_ids = decode_yolov8_output(output, conf_thres)
    keep = nms_numpy(boxes, scores, iou_thres)

    boxes = boxes[keep]
    scores = scores[keep]
    cls_ids = cls_ids[keep]

    orig_h, orig_w = orig_shape[:2]

    if len(scores) > 0:
        boxes[:, [0, 2]] -= pad_x
        boxes[:, [1, 3]] -= pad_y
        boxes /= ratio

        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, orig_w - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, orig_h - 1)

    return boxes, scores, cls_ids


def make_gst_pipeline(device, width, height, fps, fmt):
    # run_UVC.sh와 유사하게 UVC YUY2 입력을 받고, Python에서는 BGR frame으로 받는다.
    return (
        f"v4l2src device={device} do-timestamp=true ! "
        f"video/x-raw,format={fmt},width={width},height={height},framerate={fps}/1 ! "
        f"queue max-size-buffers=1 leaky=downstream ! "
        f"videoconvert ! video/x-raw,format=BGR ! "
        f"appsink drop=true max-buffers=1 sync=false"
    )


def open_camera(args):
    if args.backend == "gst":
        pipeline = make_gst_pipeline(args.device, args.width, args.height, args.fps, args.format)
        print("[INFO] GStreamer pipeline:")
        print("       " + pipeline)
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        return cap

    if args.backend == "v4l2":
        cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.format))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    # auto: GStreamer 먼저, 실패하면 V4L2
    pipeline = make_gst_pipeline(args.device, args.width, args.height, args.fps, args.format)
    print("[INFO] Trying GStreamer pipeline:")
    print("       " + pipeline)
    cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    if cap.isOpened():
        print("[INFO] camera opened with GStreamer")
        return cap

    print("[WARN] GStreamer open failed. Trying V4L2 backend.")
    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.format))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", default="/home/orangepi/nfs/deepx/models/yolov8s.dxnn")
    parser.add_argument("-d", "--device", default="/dev/video0")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--format", default="YUY2")
    parser.add_argument("--backend", choices=["auto", "gst", "v4l2"], default="auto")
    parser.add_argument("--names", default="", help="optional names.txt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--save-dir", default="", help="save detected frames on key 's', or every N frames with --save-every")
    parser.add_argument("--save-every", type=int, default=0, help="save every N rendered frames. 0 means disabled")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames. 0 means infinite")
    parser.add_argument("--print-every", type=int, default=30)
    args = parser.parse_args()

    print("[INFO] model :", args.model)
    print("[INFO] device:", args.device)
    print("[INFO] input :", f"{args.format}/{args.width}x{args.height}@{args.fps}")
    print("[INFO] conf  :", args.conf)
    print("[INFO] iou   :", args.iou)

    if not os.path.exists(args.model):
        print(f"[ERROR] model not found: {args.model}")
        sys.exit(1)

    if not os.path.exists(args.device):
        print(f"[ERROR] camera device not found: {args.device}")
        print("[INFO] available devices:")
        for p in sorted(glob.glob("/dev/video*")):
            print("  " + p)
        sys.exit(1)

    names = load_names(args.names, NUM_CLASSES)

    cap = open_camera(args)
    if not cap.isOpened():
        print("[ERROR] failed to open camera")
        sys.exit(1)

    actual_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    actual_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[INFO] camera opened: width={actual_w}, height={actual_h}, fps={actual_fps}")

    print("[INFO] loading DXNN model...")
    ie = InferenceEngine(args.model)
    print("[INFO] model loaded")
    print("[INFO] input names :", ie.get_input_tensor_names())
    print("[INFO] input sizes :", ie.get_input_tensor_sizes())
    print("[INFO] output names:", ie.get_output_tensor_names())
    print("[INFO] output sizes:", ie.get_output_tensor_sizes())

    input_size = ie.get_input_size()
    if input_size != 640 * 640 * 3:
        print(f"[WARN] unexpected input size: {input_size}, expected {640 * 640 * 3}")

    # DMA-safe input buffer.
    # np.zeros() 금지. np.empty() + assignment 사용.
    input_buf = np.empty(640 * 640 * 3, dtype=np.uint8)

    rendered = 0
    dropped = 0
    t_start = time.time()
    lat_hist = deque(maxlen=60)
    npu_hist = deque(maxlen=60)

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    print("[INFO] start UVC inference")
    print("[INFO] keys: q=quit, s=save frame")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                dropped += 1
                print("[WARN] failed to read frame")
                time.sleep(0.01)
                continue

            frame_t0 = time.perf_counter()

            img640, ratio, pad_x, pad_y = letterbox_bgr(frame, 640)

            # BGR uint8 그대로 입력.
            # DXNN 내부에 BGR2RGB/div/transpose 전처리가 포함되어 있다고 보고 feed.
            input_buf[:] = img640.reshape(-1)

            infer_t0 = time.perf_counter()
            outputs = ie.run([input_buf])
            infer_t1 = time.perf_counter()

            boxes, scores, cls_ids = postprocess(
                outputs,
                frame.shape,
                ratio,
                pad_x,
                pad_y,
                args.conf,
                args.iou,
            )

            vis = frame.copy()

            for box, score, cls_id in zip(boxes, scores, cls_ids):
                cls_id = int(cls_id)
                name = names[cls_id] if 0 <= cls_id < len(names) else f"class_{cls_id}"

                x1, y1, x2, y2 = box.astype(int)
                label = f"{name} {float(score):.2f}"

                color = (0, 255, 0)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                draw_label(vis, x1, y1, label, color=color)

            frame_t1 = time.perf_counter()

            rendered += 1
            infer_ms = (infer_t1 - infer_t0) * 1000.0
            total_ms = (frame_t1 - frame_t0) * 1000.0
            lat_hist.append(total_ms)

            try:
                npu_us = ie.get_npu_inference_time()
                npu_hist.append(npu_us / 1000.0)
            except Exception:
                pass

            elapsed = max(1e-6, time.time() - t_start)
            current_fps = 1000.0 / max(1e-6, total_ms)
            avg_fps = rendered / elapsed
            avg_lat = sum(lat_hist) / len(lat_hist)

            if npu_hist:
                avg_npu = sum(npu_hist) / len(npu_hist)
                status = (
                    f"rendered: {rendered}, dropped: {dropped}, "
                    f"fps: {current_fps:.2f}, avg: {avg_fps:.2f}, "
                    f"lat: {avg_lat:.1f} ms, npu: {avg_npu:.1f} ms"
                )
            else:
                status = (
                    f"rendered: {rendered}, dropped: {dropped}, "
                    f"fps: {current_fps:.2f}, avg: {avg_fps:.2f}, "
                    f"lat: {avg_lat:.1f} ms"
                )

            cv2.putText(
                vis,
                status,
                (20, max(40, vis.shape[0] - 30)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if args.print_every > 0 and rendered % args.print_every == 0:
                print(f"[INFO] {status}, detections={len(scores)}")

            if args.save_dir and args.save_every > 0 and rendered % args.save_every == 0:
                out_path = next_indexed_filename(args.save_dir, "uvc", ".jpg")
                cv2.imwrite(out_path, vis)
                print(f"[SAVE] {out_path}")

            if not args.no_window:
                cv2.imshow("yolov8s.dxnn UVC", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
                if key == ord("s"):
                    out_dir = args.save_dir or "."
                    out_path = next_indexed_filename(out_dir, "uvc", ".jpg")
                    cv2.imwrite(out_path, vis)
                    print(f"[SAVE] {out_path}")
            else:
                if args.max_frames <= 0:
                    # no-window infinite mode still runs; Ctrl+C to stop
                    pass

            if args.max_frames > 0 and rendered >= args.max_frames:
                break

    except KeyboardInterrupt:
        print("")
        print("[INFO] interrupted")

    finally:
        cap.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

        try:
            del ie
        except Exception:
            pass

    elapsed = max(1e-6, time.time() - t_start)
    print("[DONE]")
    print(f"  rendered : {rendered}")
    print(f"  dropped  : {dropped}")
    print(f"  avg fps  : {rendered / elapsed:.2f}")


if __name__ == "__main__":
    main()
