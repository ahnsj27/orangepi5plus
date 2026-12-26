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
    print("        Run ./install_dx_engine_python.sh first.")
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
        if arr.size:
            min_v = arr.min()
            max_v = arr.max()
            mean_v = arr.mean()
        else:
            min_v = max_v = mean_v = "NA"

        print(
            f"  {name}: shape={arr.shape}, dtype={arr.dtype}, "
            f"min={min_v}, max={max_v}, mean={mean_v}"
        )


print("[INFO] Loading model...")
ie = InferenceEngine(MODEL)
print("[INFO] Model loaded")

# parse_model confirmed:
# images {shape: [1, 640, 640, 3], dtype: uint8, size: 1,228,800 bytes}
input_buf = np.zeros((1, 640, 640, 3), dtype=np.uint8)

print(
    f"[INFO] Input buffer: shape={input_buf.shape}, "
    f"dtype={input_buf.dtype}, bytes={input_buf.nbytes}"
)

print("[INFO] Warmup...")
try:
    last_out = ie.run([input_buf])
except Exception:
    print("[WARN] ie.run([input_buf]) failed. Trying ie.run(input_buf).")
    try:
        last_out = ie.run(input_buf)
    except Exception:
        print("[ERROR] Warmup failed")
        traceback.print_exc()
        sys.exit(1)

print("[INFO] Warmup OK")

times = []

for i in range(LOOPS):
    t0 = time.perf_counter()

    try:
        last_out = ie.run([input_buf])
    except Exception:
        last_out = ie.run(input_buf)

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
print("[OK] DXNN raw Python test finished")
