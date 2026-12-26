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


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_reid(img_bgr, height, width, layout):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    x = resized.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    if layout == "nchw":
        x = np.transpose(x, (2, 0, 1))[None, ...]
    elif layout == "nhwc":
        x = x[None, ...]
    else:
        raise ValueError(f"Unsupported layout: {layout}")
    return np.ascontiguousarray(x, dtype=np.float32).reshape(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", default="/home/orangepi/nfs/deepx/models/repvgg_a0_person_reid_2048.dxnn")
    parser.add_argument("-i", "--image", required=True, help="person crop image is recommended")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--layout", choices=["nchw", "nhwc"], default="nchw")
    parser.add_argument("--loops", type=int, default=1)
    parser.add_argument("--output", default="reid_embedding.npy")
    args = parser.parse_args()

    print(f"[INFO] model : {args.model}")
    print(f"[INFO] image : {args.image}")
    print(f"[INFO] size  : {args.height}x{args.width}")
    print(f"[INFO] layout: {args.layout}")

    if not os.path.exists(args.model):
        print(f"[ERROR] model not found: {args.model}")
        sys.exit(1)

    img = cv2.imread(args.image)
    if img is None:
        print(f"[ERROR] failed to read image: {args.image}")
        sys.exit(1)

    input_buf = preprocess_reid(img, args.height, args.width, args.layout)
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
            print("[WARN] If run() fails, adjust --height/--width or --layout according to the printed tensor size.")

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
        out = list(outputs.values())[0]
    elif isinstance(outputs, (list, tuple)):
        out = outputs[0]
    else:
        out = outputs

    arr = np.asarray(out)
    flat = arr.astype(np.float32).reshape(-1)
    norm = float(np.linalg.norm(flat))
    emb = flat / norm if norm > 0 else flat
    print(f"[OUT] shape={arr.shape}, dtype={arr.dtype}, min={arr.min()}, max={arr.max()}, mean={arr.mean()}")
    print(f"[OUT] elements={flat.size}, l2_norm={norm:.6f}")
    print("[OUT] first16:", np.array2string(emb[:16], precision=6, separator=", "))
    np.save(args.output, emb)
    print(f"[OK] saved: {args.output}")


if __name__ == "__main__":
    main()
