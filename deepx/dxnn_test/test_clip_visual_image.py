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


CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def resize_short_side_and_center_crop_rgb(img_bgr, size):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = size / min(h, w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    y0 = max(0, (new_h - size) // 2)
    x0 = max(0, (new_w - size) // 2)
    crop = resized[y0:y0 + size, x0:x0 + size]
    if crop.shape[0] != size or crop.shape[1] != size:
        crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)
    return crop


def preprocess_clip(img_bgr, size, layout):
    crop = resize_short_side_and_center_crop_rgb(img_bgr, size)
    x = crop.astype(np.float32) / 255.0
    x = (x - CLIP_MEAN) / CLIP_STD
    if layout == "nchw":
        x = np.transpose(x, (2, 0, 1))[None, ...]
    elif layout == "nhwc":
        x = x[None, ...]
    else:
        raise ValueError(f"Unsupported layout: {layout}")
    return np.ascontiguousarray(x, dtype=np.float32).reshape(-1)


def summarize_output(name, out, save_prefix=None):
    arr = np.asarray(out)
    print(f"[OUT] {name}: shape={arr.shape}, dtype={arr.dtype}, min={arr.min()}, max={arr.max()}, mean={arr.mean()}")
    flat = arr.astype(np.float32).reshape(-1)
    norm = float(np.linalg.norm(flat))
    print(f"[OUT] {name}: elements={flat.size}, l2_norm={norm:.6f}")
    if flat.size:
        print("[OUT] first16:", np.array2string(flat[:16], precision=6, separator=", "))
    if save_prefix:
        raw_path = f"{save_prefix}_{name}.npy"
        norm_path = f"{save_prefix}_{name}_l2norm.npy"
        np.save(raw_path, arr)
        if norm > 0:
            np.save(norm_path, flat / norm)
        print(f"[OK] saved: {raw_path}")
        if norm > 0:
            print(f"[OK] saved: {norm_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", default="/home/orangepi/nfs/deepx/models/clip-resnet-50x4-visual-float32.dxnn")
    parser.add_argument("-i", "--image", required=True)
    parser.add_argument("--size", type=int, default=288, help="CLIP RN50x4 commonly uses 288x288 input")
    parser.add_argument("--layout", choices=["nchw", "nhwc"], default="nchw")
    parser.add_argument("--loops", type=int, default=1)
    parser.add_argument("--save-prefix", default="clip_visual")
    args = parser.parse_args()

    print(f"[INFO] model : {args.model}")
    print(f"[INFO] image : {args.image}")
    print(f"[INFO] size  : {args.size}")
    print(f"[INFO] layout: {args.layout}")

    if not os.path.exists(args.model):
        print(f"[ERROR] model not found: {args.model}")
        sys.exit(1)

    img = cv2.imread(args.image)
    if img is None:
        print(f"[ERROR] failed to read image: {args.image}")
        sys.exit(1)

    input_buf = preprocess_clip(img, args.size, args.layout)
    print(f"[INFO] prepared input: dtype={input_buf.dtype}, elements={input_buf.size}, nbytes={input_buf.nbytes}")

    with InferenceEngine(args.model) as ie:
        print("[INFO] model loaded")
        print("[INFO] input names :", ie.get_input_tensor_names())
        print("[INFO] input sizes :", ie.get_input_tensor_sizes())
        print("[INFO] output names:", ie.get_output_tensor_names())
        print("[INFO] output sizes:", ie.get_output_tensor_sizes())

        expected_sizes = ie.get_input_tensor_sizes()
        if expected_sizes and int(expected_sizes[0]) != input_buf.nbytes:
            print(f"[WARN] prepared nbytes={input_buf.nbytes}, engine input size={expected_sizes[0]}")
            print("[WARN] If run() fails, adjust --size or --layout according to the printed tensor size.")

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
        items = list(outputs.items())
    elif isinstance(outputs, (list, tuple)):
        items = [(f"output{i}", x) for i, x in enumerate(outputs)]
    else:
        items = [("output0", outputs)]

    for name, out in items:
        summarize_output(str(name).replace("/", "_"), out, args.save_prefix)


if __name__ == "__main__":
    main()
