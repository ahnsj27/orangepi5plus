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


def call_method(obj, names):
    for name in names:
        if hasattr(obj, name):
            try:
                return getattr(obj, name)()
            except Exception as e:
                print(f"[WARN] {name}() failed: {e}")
    return None


def get_int_size(value, fallback=None):
    if isinstance(value, int):
        return value
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (list, tuple)) and len(value) > 0:
        if isinstance(value[0], (int, np.integer)):
            return int(value[0])
    if fallback is not None:
        return fallback
    raise RuntimeError(f"Cannot parse size: {value!r}")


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
ie = InferenceEngine(MODEL)
print("[INFO] Model loaded")

print("")
print("[INFO] Model API info")
for method in [
    "is_multi_input_model",
    "get_input_size",
    "GetInputSize",
    "get_output_size",
    "GetOutputSize",
    "get_input_tensor_names",
    "get_input_tensor_sizes",
    "get_output_tensor_names",
    "get_output_tensor_sizes",
]:
    if hasattr(ie, method):
        try:
            print(f"  {method}: {getattr(ie, method)()}")
        except Exception as e:
            print(f"  {method}: ERROR: {e}")

input_size_raw = call_method(ie, ["GetInputSize", "get_input_size"])
input_size = get_int_size(input_size_raw, fallback=1228800)

print("")
print(f"[INFO] Using flat input buffer size = {input_size} bytes")

# 중요:
# DX-RT Python 예제 방식대로 1D uint8 flat buffer를 사용한다.
input_buf = np.zeros(input_size, dtype=np.uint8)
input_buf = np.ascontiguousarray(input_buf)

print(
    f"[INFO] Input buffer: shape={input_buf.shape}, "
    f"dtype={input_buf.dtype}, bytes={input_buf.nbytes}, "
    f"C_CONTIGUOUS={input_buf.flags['C_CONTIGUOUS']}"
)

print("")
print("[INFO] Warmup...")
try:
    last_out = ie.run([input_buf])
except Exception:
    print("[ERROR] Warmup failed with ie.run([input_buf])")
    traceback.print_exc()
    sys.exit(1)

print("[INFO] Warmup OK")

times = []

for i in range(LOOPS):
    t0 = time.perf_counter()
    try:
        last_out = ie.run([input_buf])
    except Exception:
        print(f"[ERROR] Inference failed at loop {i}")
        traceback.print_exc()
        sys.exit(1)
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
print("[OUTPUTS]")
summarize_outputs(last_out)

print("")
print("[OK] DXNN flat-buffer Python test finished")
