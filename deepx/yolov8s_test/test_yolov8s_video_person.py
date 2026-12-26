#!/usr/bin/env python3
"""
YOLOv8 video test script for DEEPX DX-RT .dxnn.

Usage:
  python3 test_yolov8s_video.py -m "$MODEL" -i input.mp4 -o result.mp4 --conf 0.25 --iou 0.45 --loops 1

Notes:
  - Input preprocessing: letterbox -> BGR2RGB -> NCHW -> /255 float32 by default.
  - If your image test used uint8 input, run with: --input-type uint8
  - If cv2 import fails with NumPy 2.x ABI error:
      python3 -m pip install --user --force-reinstall "numpy==1.26.4"
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, List, Sequence, Tuple

import numpy as np

try:
    import cv2
except Exception as e:
    print("[ERROR] OpenCV import failed.", file=sys.stderr)
    print('Try: python3 -m pip install --user --force-reinstall "numpy==1.26.4"', file=sys.stderr)
    print(f"Original error: {e}", file=sys.stderr)
    raise


COCO80 = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
    "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
    "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
    "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
    "couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink",
    "refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush",
]


def die(msg: str) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    raise SystemExit(1)


def call_first(obj: Any, names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        fn = getattr(obj, name, None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                pass
    return default


def create_engine(model_path: str) -> Any:
    try:
        from dx_engine import InferenceEngine
    except Exception as e:
        die(f"dx_engine import failed. Activate/install DX-RT Python package. Original error: {e}")

    try:
        return InferenceEngine(model_path)
    except Exception as e:
        die(f"Failed to load model: {model_path}\nOriginal error: {e}")


def flatten_outputs(outputs: Any) -> List[np.ndarray]:
    if outputs is None:
        return []
    if isinstance(outputs, np.ndarray):
        return [outputs]
    if isinstance(outputs, (list, tuple)):
        ret: List[np.ndarray] = []
        for x in outputs:
            ret.extend(flatten_outputs(x))
        return ret
    return [np.asarray(outputs)]


def letterbox(img: np.ndarray, size: int = 640) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    dw, dh = size - nw, size - nh
    left = int(round(dw / 2 - 0.1))
    right = int(round(dw / 2 + 0.1))
    top = int(round(dh / 2 - 0.1))
    bottom = int(round(dh / 2 + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return padded, r, (float(left), float(top))


def preprocess(frame_bgr: np.ndarray, imgsz: int, input_type: str) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    img, ratio, pad = letterbox(frame_bgr, imgsz)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x_u8 = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...])  # [1,3,H,W]

    if input_type == "uint8":
        x = x_u8
    elif input_type == "float32":
        x = x_u8.astype(np.float32) / 255.0
    else:
        die(f"Unsupported input_type: {input_type}")

    return np.ascontiguousarray(x), ratio, pad


def run_engine(engine: Any, x: np.ndarray) -> Any:
    try:
        return engine.run([x])
    except Exception as e1:
        try:
            return engine.run(x)
        except Exception as e2:
            raise RuntimeError(f"engine.run([x]) failed: {e1}\nengine.run(x) failed: {e2}")


def xywh2xyxy(x: np.ndarray) -> np.ndarray:
    y = np.empty_like(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> List[int]:
    if boxes.size == 0:
        return []

    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []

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

        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter + 1e-9
        iou = inter / union
        order = rest[iou <= iou_thr]

    return keep


def scale_boxes(boxes: np.ndarray, ratio: float, pad: Tuple[float, float], frame_shape: Tuple[int, int]) -> np.ndarray:
    px, py = pad
    boxes = boxes.copy()
    boxes[:, [0, 2]] -= px
    boxes[:, [1, 3]] -= py
    boxes[:, :4] /= ratio

    h, w = frame_shape
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w - 1)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h - 1)
    return boxes


def decode_yolov8(
    outputs: Any,
    conf_thr: float,
    iou_thr: float,
    ratio: float,
    pad: Tuple[float, float],
    frame_shape: Tuple[int, int],
    max_det: int,
) -> np.ndarray:
    outs = flatten_outputs(outputs)
    if not outs:
        return np.zeros((0, 6), dtype=np.float32)

    y = np.asarray(outs[0])
    y = np.squeeze(y)

    if y.ndim == 1:
        if y.size % 84 == 0:
            y = y.reshape(84, -1)
        elif y.size % 85 == 0:
            y = y.reshape(85, -1)
        elif y.size % 6 == 0:
            y = y.reshape(-1, 6)

    if y.ndim != 2:
        return np.zeros((0, 6), dtype=np.float32)

    # Already postprocessed: [x1,y1,x2,y2,score,class]
    if y.shape[1] == 6:
        det = y.astype(np.float32)
        det = det[det[:, 4] >= conf_thr]
        if len(det) == 0:
            return np.zeros((0, 6), dtype=np.float32)
        keep = nms(det[:, :4], det[:, 4], iou_thr)
        return det[keep[:max_det]]

    # Raw YOLO: [1,84,8400] or [1,8400,84]
    if y.shape[0] in (84, 85) and y.shape[1] > y.shape[0]:
        pred = y.T.astype(np.float32)
    else:
        pred = y.astype(np.float32)

    if pred.shape[1] < 6:
        return np.zeros((0, 6), dtype=np.float32)

    if pred.shape[1] == 85:
        box_xywh = pred[:, :4]
        scores_all = pred[:, 5:] * pred[:, 4:5]
    else:
        box_xywh = pred[:, :4]
        scores_all = pred[:, 4:]

    cls = np.argmax(scores_all, axis=1)
    scores = np.max(scores_all, axis=1)
    mask = scores >= conf_thr

    if not np.any(mask):
        return np.zeros((0, 6), dtype=np.float32)

    boxes = xywh2xyxy(box_xywh[mask])
    scores = scores[mask].astype(np.float32)
    cls = cls[mask].astype(np.float32)

    boxes = scale_boxes(boxes, ratio, pad, frame_shape)

    # Class-aware NMS
    boxes_nms = boxes + cls.reshape(-1, 1) * 4096
    keep = nms(boxes_nms, scores, iou_thr)[:max_det]

    return np.concatenate([boxes[keep], scores[keep, None], cls[keep, None]], axis=1).astype(np.float32)


def draw(frame: np.ndarray, det: np.ndarray, person_only: bool = True) -> np.ndarray:
    """Draw detection boxes.

    person_only=True:
      draw only COCO class 0(person).

    Label format:
      class=person id=0 conf=0.87
    """
    out = frame.copy()

    for x1, y1, x2, y2, score, cid in det:
        cid_i = int(cid)

        # COCO class id 0 is person.
        if person_only and cid_i != 0:
            continue

        name = COCO80[cid_i] if 0 <= cid_i < len(COCO80) else str(cid_i)
        label = f"class={name} id={cid_i} conf={score:.2f}"

        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))

        # Green box for person, blue-ish for other classes when --all-classes is used.
        color = (0, 255, 0) if cid_i == 0 else (255, 128, 0)

        cv2.rectangle(out, p1, p2, color, 2)

        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        y_text = max(p1[1], th + base + 4)
        x_text = max(0, p1[0])

        cv2.rectangle(
            out,
            (x_text, y_text - th - base - 4),
            (min(out.shape[1] - 1, x_text + tw + 6), y_text + base),
            color,
            -1,
        )
        cv2.putText(
            out,
            label,
            (x_text + 3, y_text - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    return out

def open_writer(path: str, fps: float, w: int, h: int) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*("XVID" if Path(path).suffix.lower() == ".avi" else "mp4v"))
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    if not writer.isOpened():
        die(f"Failed to open output video: {path}")
    return writer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", required=True, help=".dxnn model path")
    ap.add_argument("-i", "--input", required=True, help="input video path")
    ap.add_argument("-o", "--output", default="result.mp4", help="output video path")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--loops", type=int, default=1, help="inference loops per frame")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--max-frames", type=int, default=0, help="0 means all frames")
    ap.add_argument("--skip", type=int, default=0, help="skip N frames after each processed frame")
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--person-only", action="store_true", default=True, help="Draw only detected person class. Default: enabled")
    ap.add_argument("--all-classes", action="store_true", help="Draw all classes instead of person only")
    ap.add_argument("--input-type", choices=["float32", "uint8"], default="float32")
    ap.add_argument("--display", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--print-every", type=int, default=30)
    args = ap.parse_args()

    if not Path(args.model).is_file():
        die(f"model not found: {args.model}")
    if not Path(args.input).is_file():
        die(f"video not found: {args.input}")

    engine = create_engine(args.model)
    input_size = call_first(engine, ["get_input_size", "GetInputSize"], default=None)
    input_infos = call_first(engine, ["get_input_tensors_info", "GetInputTensorsInfo"], default=[])
    output_infos = call_first(engine, ["get_output_tensors_info", "GetOutputTensorsInfo"], default=[])

    print("=== DX-RT ===")
    print(f"model: {args.model}")
    print(f"input_size: {input_size}")
    print(f"input_infos: {input_infos}")
    print(f"output_infos: {output_infos}")

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        die(f"failed to open video: {args.input}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = None if args.no_save else open_writer(args.output, fps, w, h)

    print("\n=== Video ===")
    print(f"input: {args.input}")
    print(f"output: {args.output if writer else '(no save)'}")
    print(f"size: {w}x{h}, fps: {fps:.3f}, frames: {total}")

    # Warmup
    warm = np.zeros((h, w, 3), dtype=np.uint8)
    warm_x, _, _ = preprocess(warm, args.imgsz, args.input_type)
    for _ in range(max(0, args.warmup)):
        _ = run_engine(engine, warm_x)

    frame_idx = 0
    processed = 0
    det_total = 0
    infer_sum = 0.0
    t_all0 = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1

        x, ratio, pad = preprocess(frame, args.imgsz, args.input_type)

        t0 = time.perf_counter()
        outputs = None
        for _ in range(max(1, args.loops)):
            outputs = run_engine(engine, x)
        t1 = time.perf_counter()

        infer_ms = ((t1 - t0) / max(1, args.loops)) * 1000.0
        infer_sum += infer_ms

        det = decode_yolov8(outputs, args.conf, args.iou, ratio, pad, frame.shape[:2], args.max_det)
        det_total += len(det)

        vis = draw(frame, det, person_only=(not args.all_classes))
        person_count = int(np.sum(det[:, 5] == 0)) if len(det) else 0
        shown_count = person_count if not args.all_classes else len(det)

        cv2.putText(
            vis,
            f"frame={frame_idx} person={person_count} shown={shown_count} infer={infer_ms:.1f}ms",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        if writer:
            writer.write(vis)

        if args.display:
            cv2.imshow("YOLOv8 DXNN video", vis)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        processed += 1

        if args.print_every > 0 and processed % args.print_every == 0:
            elapsed = time.perf_counter() - t_all0
            print(
                f"[{processed}] frame={frame_idx}/{total if total > 0 else '?'} "
                f"wall_fps={processed / elapsed:.2f} avg_infer_ms={infer_sum / processed:.2f} det_total={det_total}",
                flush=True,
            )

        if args.max_frames > 0 and processed >= args.max_frames:
            break

        for _ in range(max(0, args.skip)):
            if not cap.grab():
                break
            frame_idx += 1

    elapsed = time.perf_counter() - t_all0
    cap.release()
    if writer:
        writer.release()
    if args.display:
        cv2.destroyAllWindows()

    print("\n=== Summary ===")
    print(f"processed_frames: {processed}")
    print(f"total_detections: {det_total}")
    if processed > 0:
        print(f"avg_infer_ms: {infer_sum / processed:.3f}")
    print(f"wall_time_sec: {elapsed:.3f}")
    if elapsed > 0:
        print(f"wall_fps: {processed / elapsed:.3f}")
    if writer:
        print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
