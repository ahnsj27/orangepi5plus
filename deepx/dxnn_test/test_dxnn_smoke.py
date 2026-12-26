#!/usr/bin/env python3
"""Generic DXNN smoke test.

Purpose:
  - Verify that dx_engine can load a .dxnn file on the target board.
  - Print tensor names/sizes and run synthetic input once or multiple times.
  - This does not validate task-specific post-processing accuracy.
"""
import os
import sys
import time
import argparse
import traceback
import numpy as np

try:
    from dx_engine import InferenceEngine
except Exception:
    print("[ERROR] Failed to import dx_engine.InferenceEngine")
    traceback.print_exc()
    sys.exit(1)


def make_input(size_bytes, dtype, fill):
    dtype_np = np.dtype(dtype)
    if size_bytes % dtype_np.itemsize != 0:
        raise ValueError(f"input size {size_bytes} is not divisible by dtype itemsize {dtype_np.itemsize}")
    n = size_bytes // dtype_np.itemsize
    # Use np.empty + assignment to avoid DMA zero-page issues observed with some DXRT paths.
    x = np.empty(n, dtype=dtype_np)
    if fill == "ramp":
        if dtype_np == np.uint8:
            x[:] = np.arange(n, dtype=np.uint32) % 255
        else:
            x[:] = (np.arange(n, dtype=np.float32) % 1024) / 1024.0
    elif fill == "one":
        x[:] = 1
    elif fill == "random":
        rng = np.random.default_rng(0)
        if dtype_np == np.uint8:
            x[:] = rng.integers(0, 255, size=n, dtype=np.uint8)
        else:
            x[:] = rng.standard_normal(n).astype(dtype_np)
    else:
        raise ValueError(f"Unsupported fill: {fill}")
    return x


def describe_output(outputs):
    if isinstance(outputs, dict):
        items = list(outputs.items())
    elif isinstance(outputs, (list, tuple)):
        items = [(f"output{i}", x) for i, x in enumerate(outputs)]
    else:
        items = [("output0", outputs)]
    for name, out in items:
        arr = np.asarray(out)
        print(f"[OUT] {name}: shape={arr.shape}, dtype={arr.dtype}, min={arr.min()}, max={arr.max()}, mean={arr.mean()}")
        flat = arr.reshape(-1)
        if flat.size:
            print("[OUT] first16:", np.array2string(flat[:16], precision=6, separator=", "))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", required=True)
    parser.add_argument("--dtype", choices=["uint8", "float32"], default="uint8")
    parser.add_argument("--fill", choices=["ramp", "one", "random"], default="ramp")
    parser.add_argument("--loops", type=int, default=1)
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"[ERROR] model not found: {args.model}")
        sys.exit(1)

    with InferenceEngine(args.model) as ie:
        print("[INFO] model loaded")
        print("[INFO] input names :", ie.get_input_tensor_names())
        print("[INFO] input sizes :", ie.get_input_tensor_sizes())
        print("[INFO] output names:", ie.get_output_tensor_names())
        print("[INFO] output sizes:", ie.get_output_tensor_sizes())

        input_sizes = [int(x) for x in ie.get_input_tensor_sizes()]
        inputs = [make_input(sz, args.dtype, args.fill) for sz in input_sizes]
        for i, x in enumerate(inputs):
            print(f"[INFO] input{i}: dtype={x.dtype}, elements={x.size}, nbytes={x.nbytes}")

        print("[INFO] warmup...")
        outputs = ie.run(inputs)
        times = []
        for n in range(args.loops):
            t0 = time.perf_counter()
            outputs = ie.run(inputs)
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

    describe_output(outputs)


if __name__ == "__main__":
    main()
