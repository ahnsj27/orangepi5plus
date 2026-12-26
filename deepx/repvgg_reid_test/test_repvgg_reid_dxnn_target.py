#!/usr/bin/env python3
"""
Target-board test script for repvgg_a0_person_reid_2048_input.dxnn

Run this on the DEEPX target board, not on the build server.

Example:

  python3 test_repvgg_reid_dxnn_target.py \
    --dxnn ./repvgg_a0_person_reid_2048_input.dxnn \
    --image ./person_a_1.jpg

  python3 test_repvgg_reid_dxnn_target.py \
    --dxnn ./repvgg_a0_person_reid_2048_input.dxnn \
    --image ./person_a_1.jpg \
    --image2 ./person_a_2.jpg

Assumed model input:
  name  : input
  shape : [1, 3, 256, 128]
  dtype : float32
  layout: NCHW
  color : RGB
"""

import argparse
import importlib
import os
import sys
from pathlib import Path

import numpy as np


INPUT_NAME = "input"
INPUT_H = 256
INPUT_W = 128

# Common ReID/ImageNet normalization.
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def check_target_environment() -> None:
    print("[CHECK] Target-board runtime environment")

    candidates = [
        "/dev/dxrt",
        "/dev/dxrt0",
        "/dev/dxnp",
        "/dev/dxnp0",
        "/dev/deepx",
        "/dev/deepx0",
    ]

    found = [p for p in candidates if os.path.exists(p)]
    if found:
        print("[INFO] Found possible DEEPX device node(s):", ", ".join(found))
    else:
        print("[WARN] No common DEEPX device node found under /dev.")
        print("[WARN] This may be okay if your BSP exposes the device differently.")
        print("[WARN] Check with: ls -l /dev | grep -Ei 'dx|deepx|npu'")

    print("[INFO] Python:", sys.version.split()[0])
    print("[INFO] NumPy :", np.__version__)


def load_image_rgb(image_path: str) -> np.ndarray:
    """
    Load image as RGB ndarray using cv2 if available, otherwise PIL.
    """
    try:
        import cv2

        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {image_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR)
        return img
    except ImportError:
        try:
            from PIL import Image
        except ImportError as e:
            raise ImportError(
                "Neither OpenCV nor Pillow is installed. Install one of them on the target board."
            ) from e

        img = Image.open(image_path).convert("RGB")
        img = img.resize((INPUT_W, INPUT_H))
        return np.asarray(img)


def preprocess(image_path: str) -> np.ndarray:
    img = load_image_rgb(image_path)
    img = img.astype(np.float32)
    img = (img - MEAN) / STD
    img = np.transpose(img, (2, 0, 1))      # HWC -> CHW
    img = np.expand_dims(img, axis=0)       # CHW -> NCHW
    return np.ascontiguousarray(img, dtype=np.float32)


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    return x / max(float(np.linalg.norm(x)), eps)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = l2_normalize(a)
    b = l2_normalize(b)
    return float(np.dot(a, b))


def import_runtime_engine():
    """
    Try common DEEPX Python runtime module names.

    Most environments use one of these patterns:
      import dx_engine
      engine = dx_engine.InferenceEngine("model.dxnn")

    or:
      import dxrt
      engine = dxrt.InferenceEngine("model.dxnn")
    """
    candidates = [
        ("dx_engine", "InferenceEngine"),
        ("dxrt", "InferenceEngine"),
        ("dxruntime", "InferenceEngine"),
    ]

    errors = []
    for module_name, class_name in candidates:
        try:
            module = importlib.import_module(module_name)
            engine_cls = getattr(module, class_name)
            print(f"[INFO] Runtime API: {module_name}.{class_name}")
            return engine_cls
        except Exception as e:
            errors.append(f"{module_name}.{class_name}: {repr(e)}")

    print("[ERROR] Could not import DEEPX runtime Python API.")
    print("[ERROR] Tried:")
    for err in errors:
        print("  -", err)
    print()
    print("On the target board, check runtime installation:")
    print("  python3 -m pip list | grep -Ei 'dx|deepx|rt|engine'")
    print("  find /usr /opt /mnt -iname '*.py' 2>/dev/null | grep -Ei 'dxrt|dx_engine|InferenceEngine|dxnn' | head -50")
    sys.exit(1)


def create_engine(dxnn_path: str):
    Engine = import_runtime_engine()
    try:
        return Engine(dxnn_path)
    except Exception as e:
        print(f"[ERROR] Failed to create InferenceEngine with: {dxnn_path}")
        print("[ERROR]", repr(e))
        sys.exit(1)


def print_engine_metadata(engine) -> None:
    print("[INFO] Engine type:", type(engine))

    # Best-effort metadata print. Different DXRT versions expose different methods.
    for attr in [
        "get_inputs",
        "get_input_info",
        "get_outputs",
        "get_output_info",
        "input_names",
        "output_names",
    ]:
        if not hasattr(engine, attr):
            continue

        try:
            value = getattr(engine, attr)
            value = value() if callable(value) else value
            print(f"[INFO] {attr}: {value}")
        except Exception as e:
            print(f"[WARN] {attr} failed: {repr(e)}")


def normalize_output(out):
    if isinstance(out, dict):
        print("[INFO] Output keys:", list(out.keys()))
        if not out:
            raise RuntimeError("Runtime returned empty output dict.")
        out = next(iter(out.values()))

    if isinstance(out, (list, tuple)):
        print("[INFO] Output count:", len(out))
        if not out:
            raise RuntimeError("Runtime returned empty output list.")
        out = out[0]

    return np.asarray(out)


def run_engine(engine, tensor: np.ndarray) -> np.ndarray:
    """
    Try common invocation styles used by DEEPX runtime examples.
    """
    attempts = []

    if hasattr(engine, "run"):
        attempts += [
            ("engine.run({input: tensor})", lambda: engine.run({INPUT_NAME: tensor})),
            ("engine.run([tensor])", lambda: engine.run([tensor])),
            ("engine.run(tensor)", lambda: engine.run(tensor)),
        ]

    if hasattr(engine, "inference"):
        attempts += [
            ("engine.inference({input: tensor})", lambda: engine.inference({INPUT_NAME: tensor})),
            ("engine.inference([tensor])", lambda: engine.inference([tensor])),
            ("engine.inference(tensor)", lambda: engine.inference(tensor)),
        ]

    if hasattr(engine, "forward"):
        attempts += [
            ("engine.forward({input: tensor})", lambda: engine.forward({INPUT_NAME: tensor})),
            ("engine.forward([tensor])", lambda: engine.forward([tensor])),
            ("engine.forward(tensor)", lambda: engine.forward(tensor)),
        ]

    if callable(engine):
        attempts += [
            ("engine({input: tensor})", lambda: engine({INPUT_NAME: tensor})),
            ("engine([tensor])", lambda: engine([tensor])),
            ("engine(tensor)", lambda: engine(tensor)),
        ]

    errors = []
    for name, fn in attempts:
        try:
            print("[TRY]", name)
            out = fn()
            out = normalize_output(out)
            print("[OK] ", name)
            return out
        except Exception as e:
            errors.append((name, repr(e)))

    print("[ERROR] All runtime invocation attempts failed.")
    for name, err in errors:
        print(f"  - {name}: {err}")

    print()
    print("Find the exact runtime example on the target board:")
    print("  find /usr /opt /mnt -iname '*.py' 2>/dev/null | grep -Ei 'dxrt|dx_engine|InferenceEngine|dxnn' | head -50")
    sys.exit(1)


def infer_one(engine, image_path: str) -> np.ndarray:
    x = preprocess(image_path)
    print(f"[INFO] Input image : {image_path}")
    print(f"[INFO] Input tensor: shape={x.shape}, dtype={x.dtype}, min={x.min():.4f}, max={x.max():.4f}")

    y = run_engine(engine, x)
    print(f"[INFO] Raw output  : shape={y.shape}, dtype={y.dtype}")

    emb = l2_normalize(y)
    print(f"[INFO] Embedding  : dim={emb.size}, l2_norm={np.linalg.norm(emb):.6f}")
    print(f"[INFO] First 10   : {emb[:10]}")
    return emb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dxnn", required=True, help="Path to repvgg_a0_person_reid_2048_input.dxnn on target board")
    parser.add_argument("--image", required=True, help="First person crop image")
    parser.add_argument("--image2", default=None, help="Second person crop image for ReID similarity test")
    args = parser.parse_args()

    dxnn = Path(args.dxnn)
    if not dxnn.exists():
        raise FileNotFoundError(f"DXNN file not found: {dxnn}")

    check_target_environment()

    print()
    print("[LOAD] DXNN:", dxnn)
    engine = create_engine(str(dxnn))
    print_engine_metadata(engine)

    print()
    print("[INFER] image #1")
    emb1 = infer_one(engine, args.image)

    if args.image2:
        print()
        print("[INFER] image #2")
        emb2 = infer_one(engine, args.image2)

        sim = cosine_similarity(emb1, emb2)
        print()
        print("[RESULT]")
        print(f"cosine_similarity = {sim:.6f}")
        print(f"cosine_distance   = {1.0 - sim:.6f}")
        print()
        print("Same-person pairs should generally have higher similarity than different-person pairs.")
        print("Choose the threshold using your own validation images.")


if __name__ == "__main__":
    main()
