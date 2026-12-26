#!/usr/bin/env python3
"""
YOLOv8 video test script for DEEPX DX-RT .dxnn.

This version auto-matches DXNN input layout/dtype from dx_engine I/O info.
It supports:
  - NHWC uint8 input: [1,640,640,3]
  - NCHW uint8 input: [1,3,640,640]
  - NHWC/NCHW float32 input
  - YOLOv8 raw output: [1, C, 8400] or [1, 8400, C]
  - Non-COCO class counts, for example [1,57,8400] = 4 box + 53 classes

Usage:
  python3 test_yolov8s_video_person_v2.py \
    -m /home/orangepi/nfs/deepx/models/yolov8s.dxnn \
    -i /home/orangepi/nfs/deepx/videos/input.mp4 \
    -o result_person.mp4 \
    --conf 0.25 \
    --iou 0.45

Debug all detected class IDs first:
  python3 test_yolov8s_video_person_v2.py \
    -m "$MODEL" -i input.mp4 -o debug_all.mp4 \
    --all-classes --debug-classes --max-frames 30

If person is not class 0:
  python3 test_yolov8s_video_person_v2.py \
    -m "$MODEL" -i input.mp4 -o result_person.mp4 \
    --person-class-id <ID>
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def dtype_from_info(info: Dict[str, Any]) -> np.dtype:
    dt = info.get("dtype") or info.get("data_type") or info.get("type")
    if dt is None:
        return np.dtype(np.float32)

    try:
        return np.dtype(dt)
    except Exception:
        pass

    s = str(dt).lower()
    if "uint8" in s:
        return np.dtype(np.uint8)
    if "int8" in s:
        return np.dtype(np.int8)
    if "float16" in s:
        return np.dtype(np.float16)
    if "float32" in s or "float" in s:
        return np.dtype(np.float32)
    return np.dtype(np.float32)


def infer_input_spec(input_infos: list, fallback_imgsz: int) -> Tuple[Tuple[int, ...], np.dtype, str, int]:
    """Return shape, dtype, layout, imgsz.

    layout is NHWC or NCHW.
    Your log:
      shape=[1,640,640,3], dtype=uint8 -> NHWC, imgsz=640
    """
    if not input_infos:
        return (1, fallback_imgsz, fallback_imgsz, 3), np.dtype(np.uint8), "NHWC", fallback_imgsz

    info = input_infos[0]
    shape = tuple(int(x) for x in (info.get("shape") or info.get("Shape")))
    dtype = dtype_from_info(info)

    if len(shape) != 4:
        return shape, dtype, "NHWC", fallback_imgsz

    if shape[-1] == 3:
        layout = "NHWC"
        imgsz = shape[1]
    elif shape[1] == 3:
        layout = "NCHW"
        imgsz = shape[2]
    else:
        layout = "NHWC"
        imgsz = fallback_imgsz

    return shape, dtype, layout, int(imgsz)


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


def preprocess(
    frame_bgr: np.ndarray,
    imgsz: int,
    layout: str,
    dtype: np.dtype,
    color_order: str,
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    img_bgr, ratio, pad = letterbox(frame_bgr, imgsz)

    if color_order.upper() == "RGB":
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    elif color_order.upper() == "BGR":
        img = img_bgr
    else:
        die(f"Unsupported color order: {color_order}")

    if layout.upper() == "NHWC":
        x = img[None, ...]  # [1,H,W,3]
    elif layout.upper() == "NCHW":
        x = np.transpose(img, (2, 0, 1))[None, ...]  # [1,3,H,W]
    else:
        die(f"Unsupported input layout: {layout}")

    if dtype == np.dtype(np.uint8):
        x = x.astype(np.uint8)
    elif dtype == np.dtype(np.int8):
        # Rare case. Keep simple symmetric conversion.
        x = (x.astype(np.int16) - 128).astype(np.int8)
    elif dtype in (np.dtype(np.float32), np.dtype(np.float16)):
        x = x.astype(np.float32) / 255.0
        x = x.astype(dtype)
    else:
        x = x.astype(np.float32) / 255.0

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
) -> Tuple[np.ndarray, int]:
    """Return detections Nx6 and num_classes.

    Detections: x1,y1,x2,y2,score,class_id
    """
    outs = flatten_outputs(outputs)
    if not outs:
        return np.zeros((0, 6), dtype=np.float32), 0

    y = np.asarray(outs[0])
    y = np.squeeze(y)

    if y.ndim == 1:
        # Try common flattened raw output layouts.
        for c in (84, 85, 57, 56):
            if y.size % c == 0:
                y = y.reshape(c, -1)
                break
        if y.ndim == 1 and y.size % 6 == 0:
            y = y.reshape(-1, 6)

    if y.ndim != 2:
        return np.zeros((0, 6), dtype=np.float32), 0

    # Already postprocessed: [x1,y1,x2,y2,score,class]
    if y.shape[1] == 6:
        det = y.astype(np.float32)
        det = det[det[:, 4] >= conf_thr]
        if len(det) == 0:
            return np.zeros((0, 6), dtype=np.float32), 0
        keep = nms(det[:, :4], det[:, 4], iou_thr)[:max_det]
        return det[keep], 0

    # Raw YOLOv8:
    #   [C, N] where C = 4 + num_classes
    #   [N, C] where C = 4 + num_classes
    if y.shape[0] < y.shape[1] and y.shape[0] >= 6:
        pred = y.T.astype(np.float32)  # [N,C]
    else:
        pred = y.astype(np.float32)

    if pred.shape[1] < 6:
        return np.zeros((0, 6), dtype=np.float32), 0

    # YOLOv5-ish C=85: 4 box + objectness + 80 class
    if pred.shape[1] == 85:
        box_xywh = pred[:, :4]
        scores_all = pred[:, 5:] * pred[:, 4:5]
        num_classes = 80
    else:
        box_xywh = pred[:, :4]
        scores_all = pred[:, 4:]
        num_classes = pred.shape[1] - 4

    cls = np.argmax(scores_all, axis=1)
    scores = np.max(scores_all, axis=1)

    mask = scores >= conf_thr
    if not np.any(mask):
        return np.zeros((0, 6), dtype=np.float32), num_classes

    boxes = xywh2xyxy(box_xywh[mask])
    scores = scores[mask].astype(np.float32)
    cls = cls[mask].astype(np.float32)

    boxes = scale_boxes(boxes, ratio, pad, frame_shape)

    # Class-aware NMS
    boxes_nms = boxes + cls.reshape(-1, 1) * 4096
    keep = nms(boxes_nms, scores, iou_thr)[:max_det]

    det = np.concatenate([boxes[keep], scores[keep, None], cls[keep, None]], axis=1)
    return det.astype(np.float32), int(num_classes)


def load_names(path: Optional[str], num_classes: int) -> List[str]:
    if path:
        p = Path(path)
        if not p.is_file():
            die(f"names file not found: {path}")
        names = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        return names

    if num_classes == 80:
        return COCO80

    # Unknown/custom class set. Use class_N labels.
    return [f"class_{i}" for i in range(max(num_classes, 1))]


def draw(
    frame: np.ndarray,
    det: np.ndarray,
    names: Sequence[str],
    person_class_id: int,
    person_only: bool = True,
) -> Tuple[np.ndarray, int, int]:
    """Draw detections.

    Returns: drawn_frame, person_count, shown_count
    """
    out = frame.copy()

    person_count = int(np.sum(det[:, 5].astype(np.int32) == int(person_class_id))) if len(det) else 0
    shown_count = 0

    for x1, y1, x2, y2, score, cid in det:
        cid_i = int(cid)

        if person_only and cid_i != int(person_class_id):
            continue

        shown_count += 1

        if 0 <= cid_i < len(names):
            name = names[cid_i]
        else:
            name = f"class_{cid_i}"

        label = f"class={name} id={cid_i} conf={score:.2f}"

        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))

        color = (0, 255, 0) if cid_i == int(person_class_id) else (255, 128, 0)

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

    return out, person_count, shown_count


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
    ap.add_argument("-o", "--output", default="result_person.mp4", help="output video path")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--loops", type=int, default=1, help="inference loops per frame")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--max-frames", type=int, default=0, help="0 means all frames")
    ap.add_argument("--skip", type=int, default=0, help="skip N frames after each processed frame")
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--person-class-id", type=int, default=0, help="class id to treat as person. COCO person is 0")
    ap.add_argument("--names", default=None, help="optional class names txt file, one class per line")
    ap.add_argument("--all-classes", action="store_true", help="draw all classes instead of person only")
    ap.add_argument("--debug-classes", action="store_true", help="print detected class id histogram")
    ap.add_argument("--color-order", choices=["RGB", "BGR"], default="RGB", help="input color order expected by model")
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

    input_shape, input_dtype, input_layout, actual_imgsz = infer_input_spec(input_infos, args.imgsz)

    # Model input shape wins over command line imgsz.
    args.imgsz = actual_imgsz

    print("=== DX-RT ===")
    print(f"model: {args.model}")
    print(f"input_size: {input_size}")
    print(f"input_infos: {input_infos}")
    print(f"output_infos: {output_infos}")
    print(f"auto input: shape={input_shape}, dtype={input_dtype}, layout={input_layout}, imgsz={args.imgsz}, color={args.color_order}")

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
    warm_x, _, _ = preprocess(warm, args.imgsz, input_layout, input_dtype, args.color_order)
    for _ in range(max(0, args.warmup)):
        _ = run_engine(engine, warm_x)

    frame_idx = 0
    processed = 0
    det_total = 0
    person_total = 0
    shown_total = 0
    infer_sum = 0.0
    t_all0 = time.perf_counter()
    class_counter: Counter = Counter()
    names: Optional[List[str]] = None
    num_classes_last = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1

        x, ratio, pad = preprocess(frame, args.imgsz, input_layout, input_dtype, args.color_order)

        t0 = time.perf_counter()
        outputs = None
        for _ in range(max(1, args.loops)):
            outputs = run_engine(engine, x)
        t1 = time.perf_counter()

        infer_ms = ((t1 - t0) / max(1, args.loops)) * 1000.0
        infer_sum += infer_ms

        det, num_classes = decode_yolov8(
            outputs,
            args.conf,
            args.iou,
            ratio,
            pad,
            frame.shape[:2],
            args.max_det,
        )

        if num_classes:
            num_classes_last = num_classes

        if names is None:
            names = load_names(args.names, num_classes if num_classes else 80)
            # If custom num_classes but user still wants person class id 0, label it as person.
            if num_classes and num_classes != 80 and args.person_class_id < len(names):
                names[args.person_class_id] = "person"

        for cid in det[:, 5].astype(np.int32).tolist() if len(det) else []:
            class_counter[int(cid)] += 1

        vis, person_count, shown_count = draw(
            frame,
            det,
            names,
            person_class_id=args.person_class_id,
            person_only=(not args.all_classes),
        )

        det_total += len(det)
        person_total += person_count
        shown_total += shown_count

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
            msg = (
                f"[{processed}] frame={frame_idx}/{total if total > 0 else '?'} "
                f"wall_fps={processed / elapsed:.2f} avg_infer_ms={infer_sum / processed:.2f} "
                f"det_total={det_total} person_total={person_total} shown_total={shown_total}"
            )
            if args.debug_classes and class_counter:
                msg += f" top_classes={class_counter.most_common(8)}"
            print(msg, flush=True)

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
    print(f"num_classes_detected_from_output: {num_classes_last}")
    print(f"person_class_id: {args.person_class_id}")
    print(f"total_detections_all_classes: {det_total}")
    print(f"total_person_detections: {person_total}")
    print(f"total_shown_boxes: {shown_total}")
    if args.debug_classes:
        print(f"class_histogram_top20: {class_counter.most_common(20)}")
    if processed > 0:
        print(f"avg_infer_ms: {infer_sum / processed:.3f}")
    print(f"wall_time_sec: {elapsed:.3f}")
    if elapsed > 0:
        print(f"wall_fps: {processed / elapsed:.3f}")
    if writer:
        print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
