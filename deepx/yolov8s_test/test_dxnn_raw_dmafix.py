#!/usr/bin/env python3
import os
import sys
import time
import traceback
import numpy as np

MODEL = os.environ.get("MODEL", "/home/orangepi/nfs/deepx/models/yolov8s.dxnn")
LOOPS = int(os.environ.get("LOOPS", "20"))

print(f"[INFO] MODEL = {MODEL}")
print(f"[INFO] LOOPS = {LOOPS}")

if not os.path.exists(MODEL):
    print(f"[ERROR] Model file not found: {MODEL}")
    sys.exit(1)

try:
    from dx_engine import InferenceEngine
except Exception:
    print("[ERROR] Failed to import dx_engine.InferenceEngine")
    traceback.print_exc()
    sys.exit(1)


def summarize_outputs(outputs):
    if isinstance(outputs, dict):
        items = list(outputs.items())
    elif isinstance(outputs, (list, tuple)):
        items = [(f"output[{i}]", v) for i, v in enumerate(outputs)]
    else:
        items = [("output", outputs)]

    for name, value in items:
        arr = np.asarray(value)
        print(
            f"  {name}: shape={arr.shape}, dtype={arr.dtype}, "
            f"bytes={arr.nbytes}, "
            f"min={arr.min() if arr.size else 'NA'}, "
            f"max={arr.max() if arr.size else 'NA'}, "
            f"mean={arr.mean() if arr.size else 'NA'}"
        )


print("[INFO] Loading model...")

try:
    with InferenceEngine(MODEL) as ie:
        print("[INFO] Model loaded")

        print("")
        print("[INFO] Model API info")
        print("  is_multi_input_model:", ie.is_multi_input_model())
        print("  get_input_size:", ie.get_input_size())
        print("  get_output_size:", ie.get_output_size())
        print("  get_input_tensor_names:", ie.get_input_tensor_names())
        print("  get_input_tensor_sizes:", ie.get_input_tensor_sizes())
        print("  get_output_tensor_names:", ie.get_output_tensor_names())
        print("  get_output_tensor_sizes:", ie.get_output_tensor_sizes())

        input_size = ie.get_input_size()

        print("")
        print(f"[INFO] Allocating DMA-safe input buffer: {input_size} bytes")

        # 중요:
        # np.zeros() 사용 금지.
        # np.zeros()는 COW zero page 때문에 PCIe DMA write에서 실패할 수 있음.
        # DEEPX 공식 Python example도 np.empty() + fill() 방식을 사용함.
        input_buf = np.empty(input_size, dtype=np.uint8)
        input_buf.fill(0)
        input_buf = np.ascontiguousarray(input_buf)

        print(
            f"[INFO] Input buffer: shape={input_buf.shape}, "
            f"dtype={input_buf.dtype}, bytes={input_buf.nbytes}, "
            f"C_CONTIGUOUS={input_buf.flags['C_CONTIGUOUS']}"
        )

        print("")
        print("[INFO] Warmup...")
        last_out = ie.run([input_buf])
        print("[INFO] Warmup OK")

        times = []

        for i in range(LOOPS):
            t0 = time.perf_counter()
            last_out = ie.run([input_buf])
            t1 = time.perf_counter()

            ms = (t1 - t0) * 1000.0
            times.append(ms)
            print(f"[{i:03d}] latency = {ms:.3f} ms")

        print("")
        print("[RESULT]")
        print(f"  avg latency = {np.mean(times):.3f} ms")
        print(f"  min latency = {np.min(times):.3f} ms")
        print(f"  max latency = {np.max(times):.3f} ms")
        print(f"  fps approx  = {1000.0 / np.mean(times):.2f}")

        print("")
        print("[DXRT LATENCY API]")
        try:
            print(f"  get_latency: {ie.get_latency()} us")
            print(f"  get_npu_inference_time: {ie.get_npu_inference_time()} us")
            print(f"  get_latency_mean: {ie.get_latency_mean()} us")
            print(f"  get_npu_inference_time_mean: {ie.get_npu_inference_time_mean()} us")
        except Exception as e:
            print(f"  latency API unavailable: {e}")

        print("")
        print("[OUTPUTS]")
        summarize_outputs(last_out)

        print("")
        print("[OK] DXNN DMA-safe Python test finished")

except Exception:
    print("[ERROR] Test failed")
    traceback.print_exc()
    sys.exit(1)
