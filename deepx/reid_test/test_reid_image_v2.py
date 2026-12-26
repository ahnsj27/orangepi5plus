#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_reid_image_v2.py

RepVGG A0 Person ReID 2048 DXNN inference test script for OrangePi / DXRT.

v2 changes:
- Fix misleading input-size warning.
  DXRT get_input_tensor_sizes() may report element count, not byte count.
- Print both input element count and byte count.
- Print output element/byte size check.
- Make preprocessing configurable:
  --height / --width / --layout / --color / --dtype / --normalize
- Save normalized or raw embedding explicitly.
- Print cosine-ready L2 norm information.
"""

import os
import sys
import time
import argparse
import traceback
from pathlib import Path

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


IMAGENET_MEAN_RGB = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD_RGB = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def parse_hw_from_engine_size(engine_size, dtype, layout, default_h, default_w):
    """
    Best-effort helper only for logging.
    For RepVGG ReID, expected input elements are usually 1*3*256*128 = 98304.
    """
    dtype_bytes = np.dtype(dtype).itemsize

    candidates = []

    # engine_size may be element count or byte count.
    possible_element_counts = [int(engine_size)]
    if int(engine_size) % dtype_bytes == 0:
        possible_element_counts.append(int(engine_size) // dtype_bytes)

    for elem_count in possible_element_counts:
        # Assume N=1, C=3
        if elem_count % 3 != 0:
            continue
        hw = elem_count // 3
        candidates.append(hw)

    default_hw = int(default_h) * int(default_w)
    if default_hw in candidates:
        return default_h, default_w

    return None, None


def make_contiguous_input(arr):
    """
    Build an explicit contiguous flat buffer.

    np.empty + assignment is used to avoid edge cases where runtime/DMA has
    trouble with special zero-page or non-contiguous views.
    """
    arr = np.ascontiguousarray(arr)
    flat_src = arr.reshape(-1)
    input_buf = np.empty(flat_src.size, dtype=flat_src.dtype)
    input_buf[:] = flat_src
    return input_buf


def preprocess_reid_image(
    image_path,
    height=256,
    width=128,
    layout="nchw",
    color="rgb",
    dtype="float32",
    normalize="imagenet",
):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise RuntimeError(f"failed to read image: {image_path}")

    # ReID model usually expects an exact resize, not letterbox.
    img = cv2.resize(img_bgr, (width, height), interpolation=cv2.INTER_LINEAR)

    if color == "rgb":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mean = IMAGENET_MEAN_RGB
        std = IMAGENET_STD_RGB
    elif color == "bgr":
        # If BGR is used with ImageNet normalization, reverse channel stats.
        mean = IMAGENET_MEAN_RGB[::-1]
        std = IMAGENET_STD_RGB[::-1]
    else:
        raise ValueError(f"unsupported color: {color}")

    if dtype == "float32":
        img = img.astype(np.float32)

        # Common ReID preprocessing: 0~255 uint8 -> 0~1 float.
        img = img / 255.0

        if normalize == "imagenet":
            img = (img - mean.reshape(1, 1, 3)) / std.reshape(1, 1, 3)
        elif normalize == "none":
            pass
        else:
            raise ValueError(f"unsupported normalize: {normalize}")

    elif dtype == "uint8":
        if normalize != "none":
            print("[WARN] dtype=uint8 ignores --normalize and uses raw uint8 pixels.")
        img = img.astype(np.uint8)
    else:
        raise ValueError(f"unsupported dtype: {dtype}")

    if layout == "nchw":
        tensor = np.transpose(img, (2, 0, 1))  # C,H,W
        tensor = np.expand_dims(tensor, axis=0)  # 1,C,H,W
    elif layout == "nhwc":
        tensor = np.expand_dims(img, axis=0)  # 1,H,W,C
    else:
        raise ValueError(f"unsupported layout: {layout}")

    input_buf = make_contiguous_input(tensor)

    return input_buf, tensor.shape, img_bgr.shape


def get_first_output(outputs):
    if isinstance(outputs, dict):
        if not outputs:
            raise RuntimeError("InferenceEngine returned empty dict output")
        return list(outputs.values())[0]

    if isinstance(outputs, (list, tuple)):
        if len(outputs) == 0:
            raise RuntimeError("InferenceEngine returned empty list/tuple output")
        return outputs[0]

    return outputs


def print_input_size_check(input_buf, engine_input_sizes):
    print(
        f"[INFO] prepared input: dtype={input_buf.dtype}, "
        f"elements={input_buf.size}, nbytes={input_buf.nbytes}"
    )

    if not engine_input_sizes:
        print("[WARN] engine returned empty input size list")
        return

    if len(engine_input_sizes) != 1:
        print(f"[WARN] this script provides one input buffer, but engine has {len(engine_input_sizes)} input sizes")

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
        print("[WARN] Adjust --height/--width/--layout/--dtype according to printed tensor size.")


def print_output_size_check(out_arr, engine_output_sizes):
    if not engine_output_sizes:
        return

    engine_size = int(engine_output_sizes[0])

    if out_arr.size == engine_size:
        print(f"[INFO] output size check: element count matches engine output size ({engine_size})")
    elif out_arr.nbytes == engine_size:
        print(f"[INFO] output size check: byte count matches engine output size ({engine_size})")
    else:
        print(
            "[WARN] output size mismatch: "
            f"output elements={out_arr.size}, "
            f"output nbytes={out_arr.nbytes}, "
            f"engine output size={engine_size}"
        )


def l2_normalize(x):
    x = x.astype(np.float32).reshape(-1)
    norm = float(np.linalg.norm(x))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise RuntimeError(f"invalid embedding norm: {norm}")
    return x / norm, norm


def save_embedding(path, raw_embedding, normalized_embedding, save_mode):
    path = Path(path)

    if save_mode == "normalized":
        np.save(str(path), normalized_embedding.astype(np.float32))
        print(f"[OK] saved normalized embedding: {path}")
    elif save_mode == "raw":
        np.save(str(path), raw_embedding.astype(np.float32))
        print(f"[OK] saved raw embedding: {path}")
    elif save_mode == "both":
        stem = path.with_suffix("")
        raw_path = Path(str(stem) + "_raw.npy")
        norm_path = Path(str(stem) + "_normalized.npy")
        np.save(str(raw_path), raw_embedding.astype(np.float32))
        np.save(str(norm_path), normalized_embedding.astype(np.float32))
        print(f"[OK] saved raw embedding       : {raw_path}")
        print(f"[OK] saved normalized embedding: {norm_path}")
    else:
        raise ValueError(f"unsupported save_mode: {save_mode}")


def main():
    parser = argparse.ArgumentParser(
        description="Run RepVGG A0 Person ReID 2048 DXNN inference on one image."
    )

    parser.add_argument(
        "-m",
        "--model",
        default="./repvgg_a0_person_reid_2048.dxnn",
        help="DXNN model path",
    )
    parser.add_argument(
        "-i",
        "--image",
        required=True,
        help="person crop image path",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="reid_embedding.npy",
        help="output .npy path. With --save-mode both, suffixes are added automatically.",
    )

    parser.add_argument("--height", type=int, default=256, help="input height")
    parser.add_argument("--width", type=int, default=128, help="input width")
    parser.add_argument(
        "--layout",
        choices=["nchw", "nhwc"],
        default="nchw",
        help="input tensor layout",
    )
    parser.add_argument(
        "--color",
        choices=["rgb", "bgr"],
        default="rgb",
        help="input channel order after cv2 read",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "uint8"],
        default="float32",
        help="input dtype",
    )
    parser.add_argument(
        "--normalize",
        choices=["imagenet", "none"],
        default="imagenet",
        help="float32 normalization mode",
    )
    parser.add_argument(
        "--save-mode",
        choices=["normalized", "raw", "both"],
        default="normalized",
        help="which embedding to save. ReID cosine comparison usually uses normalized.",
    )

    parser.add_argument("--warmup", type=int, default=1, help="warmup iterations")
    parser.add_argument("--loops", type=int, default=1, help="timed iterations")
    parser.add_argument("--print-first", type=int, default=16, help="number of first embedding values to print")

    args = parser.parse_args()

    print(f"[INFO] model     : {args.model}")
    print(f"[INFO] image     : {args.image}")
    print(f"[INFO] input HxW : {args.height}x{args.width}")
    print(f"[INFO] layout    : {args.layout}")
    print(f"[INFO] color     : {args.color}")
    print(f"[INFO] dtype     : {args.dtype}")
    print(f"[INFO] normalize : {args.normalize}")
    print(f"[INFO] save mode : {args.save_mode}")
    print(f"[INFO] output    : {args.output}")

    if not os.path.exists(args.model):
        print(f"[ERROR] model not found: {args.model}")
        sys.exit(1)

    if not os.path.exists(args.image):
        print(f"[ERROR] image not found: {args.image}")
        sys.exit(1)

    try:
        input_buf, tensor_shape, original_shape = preprocess_reid_image(
            image_path=args.image,
            height=args.height,
            width=args.width,
            layout=args.layout,
            color=args.color,
            dtype=args.dtype,
            normalize=args.normalize,
        )
    except Exception:
        print("[ERROR] preprocessing failed")
        traceback.print_exc()
        sys.exit(1)

    print(f"[INFO] original image shape: {original_shape}")
    print(f"[INFO] prepared tensor shape: {tensor_shape}")

    print("[INFO] loading model...")

    outputs = None

    with InferenceEngine(args.model) as ie:
        print("[INFO] model loaded")

        input_names = ie.get_input_tensor_names()
        input_sizes = ie.get_input_tensor_sizes()
        output_names = ie.get_output_tensor_names()
        output_sizes = ie.get_output_tensor_sizes()

        print("[INFO] input names :", input_names)
        print("[INFO] input sizes :", input_sizes)
        print("[INFO] output names:", output_names)
        print("[INFO] output sizes:", output_sizes)

        print_input_size_check(input_buf, input_sizes)

        if args.warmup > 0:
            print(f"[INFO] warmup: {args.warmup}")
            for _ in range(args.warmup):
                outputs = ie.run([input_buf])

        times = []
        print(f"[INFO] timed loops: {args.loops}")

        for n in range(args.loops):
            t0 = time.perf_counter()
            outputs = ie.run([input_buf])
            t1 = time.perf_counter()

            ms = (t1 - t0) * 1000.0
            times.append(ms)
            print(f"[{n:03d}] latency = {ms:.3f} ms")

        if times:
            print(f"[INFO] avg latency = {np.mean(times):.3f} ms")
            print(f"[INFO] min latency = {np.min(times):.3f} ms")
            print(f"[INFO] max latency = {np.max(times):.3f} ms")

        try:
            print(f"[INFO] dxrt latency mean  = {ie.get_latency_mean()} us")
            print(f"[INFO] dxrt npu time mean = {ie.get_npu_inference_time_mean()} us")
        except Exception:
            pass

    if outputs is None:
        print("[ERROR] no output returned. Check --loops/--warmup settings.")
        sys.exit(1)

    output = get_first_output(outputs)
    out_arr = np.asarray(output)

    print_output_size_check(out_arr, output_sizes)

    if out_arr.size == 0:
        print("[ERROR] empty output tensor")
        sys.exit(1)

    if not np.all(np.isfinite(out_arr)):
        print("[ERROR] output contains NaN or Inf")
        sys.exit(1)

    raw_embedding = out_arr.astype(np.float32).reshape(-1)
    normalized_embedding, raw_l2_norm = l2_normalize(raw_embedding)

    print(
        f"[OUT] shape={out_arr.shape}, dtype={out_arr.dtype}, "
        f"min={float(np.min(out_arr))}, max={float(np.max(out_arr))}, "
        f"mean={float(np.mean(out_arr))}"
    )
    print(f"[OUT] elements={raw_embedding.size}")
    print(f"[OUT] raw l2_norm={raw_l2_norm:.6f}")
    print(f"[OUT] normalized l2_norm={np.linalg.norm(normalized_embedding):.6f}")

    n = max(0, int(args.print_first))
    if n > 0:
        first = raw_embedding[:n]
        print(f"[OUT] raw first{n}: {np.array2string(first, precision=6, separator=', ')}")
        first_norm = normalized_embedding[:n]
        print(f"[OUT] norm first{n}: {np.array2string(first_norm, precision=6, separator=', ')}")

    save_embedding(
        path=args.output,
        raw_embedding=raw_embedding,
        normalized_embedding=normalized_embedding,
        save_mode=args.save_mode,
    )


if __name__ == "__main__":
    main()
