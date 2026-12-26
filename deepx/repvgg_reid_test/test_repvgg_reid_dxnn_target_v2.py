#!/usr/bin/env python3
"""
Target-board ReID tester for repvgg_a0_person_reid_2048_input.dxnn

Run on the DEEPX target board.

Features:
  - Uses Pillow by default, so it avoids OpenCV/NumPy 2.x ABI issues.
  - Uses the runtime invocation that worked on your target:
      dx_engine.InferenceEngine(...)
      engine.run([input_tensor])
  - Supports one image, two-image comparison, or N-image similarity matrix.

Examples:

  python3 test_repvgg_reid_dxnn_target_v2.py \
    --dxnn ./repvgg_a0_person_reid_2048_input.dxnn \
    --images ./person_a_1.jpg ./person_a_2.jpg ./person_a_3.jpg ./person_a_4.jpg

  python3 test_repvgg_reid_dxnn_target_v2.py \
    --dxnn ./repvgg_a0_person_reid_2048_input.dxnn \
    --images ./person_a_1.jpg ./person_a_2.jpg \
    --save_csv similarity.csv \
    --save_embeddings embeddings.npy

Assumed model input:
  name   : input
  shape  : [1, 3, 256, 128]
  dtype  : float32
  layout : NCHW
  color  : RGB
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np


INPUT_H = 256
INPUT_W = 128

# Current preprocessing used during your test.
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def check_target_environment():
    print("[CHECK] Target-board runtime environment")

    device_candidates = [
        "/dev/dxrt0",
        "/dev/dxrt",
        "/dev/dxnp0",
        "/dev/dxnp",
        "/dev/deepx0",
        "/dev/deepx",
    ]

    found = [p for p in device_candidates if os.path.exists(p)]
    if found:
        print("[INFO] Found possible DEEPX device node(s):", ", ".join(found))
    else:
        print("[WARN] No common DEEPX device node found.")
        print("[WARN] Check: ls -l /dev | grep -Ei 'dx|deepx|npu'")

    print("[INFO] Python:", sys.version.split()[0])
    print("[INFO] NumPy :", np.__version__)


def load_image_rgb_pil(image_path):
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    img = img.resize((INPUT_W, INPUT_H))
    return np.asarray(img)


def preprocess(image_path):
    img = load_image_rgb_pil(image_path)

    img = img.astype(np.float32)
    img = (img - MEAN) / STD

    img = np.transpose(img, (2, 0, 1))   # HWC -> CHW
    img = np.expand_dims(img, axis=0)    # CHW -> NCHW
    img = np.ascontiguousarray(img, dtype=np.float32)

    return img


def l2_normalize(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(x))
    return x / max(norm, eps)


def cosine_similarity_matrix(embeddings):
    embs = np.stack([l2_normalize(e) for e in embeddings], axis=0)
    return embs @ embs.T


def create_engine(dxnn_path):
    try:
        import dx_engine
    except Exception as e:
        print("[ERROR] Failed to import dx_engine.")
        print("[ERROR]", repr(e))
        print()
        print("Check target board runtime:")
        print("  python3 -m pip list | grep -Ei 'dx|deepx|rt|engine'")
        raise

    print("[INFO] Runtime API: dx_engine.InferenceEngine")
    return dx_engine.InferenceEngine(str(dxnn_path))


def run_inference(engine, input_tensor):
    # This is the style confirmed to work on your board.
    out = engine.run([input_tensor])

    if isinstance(out, dict):
        if not out:
            raise RuntimeError("engine.run returned empty dict")
        out = next(iter(out.values()))

    if isinstance(out, (list, tuple)):
        if not out:
            raise RuntimeError("engine.run returned empty list")
        out = out[0]

    out = np.asarray(out)
    return out


def infer_embedding(engine, image_path):
    x = preprocess(image_path)
    print(f"[INFER] {image_path}")
    print(f"        input : shape={x.shape}, dtype={x.dtype}, min={x.min():.4f}, max={x.max():.4f}")

    y = run_inference(engine, x)
    print(f"        output: shape={y.shape}, dtype={y.dtype}")

    emb = l2_normalize(y)
    print(f"        emb   : dim={emb.size}, norm={np.linalg.norm(emb):.6f}, first5={emb[:5]}")
    return emb


def print_similarity_matrix(image_paths, sim):
    names = [Path(p).name for p in image_paths]

    print()
    print("[COSINE SIMILARITY MATRIX]")
    header = ["image"] + names
    widths = [max(10, len(h)) for h in header]

    rows = []
    for i, name in enumerate(names):
        row = [name] + [f"{sim[i, j]:.6f}" for j in range(len(names))]
        rows.append(row)
        for k, cell in enumerate(row):
            widths[k] = max(widths[k], len(cell))

    print("  ".join(h.ljust(widths[i]) for i, h in enumerate(header)))
    for row in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))


def save_csv(path, image_paths, sim):
    names = [Path(p).name for p in image_paths]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image"] + names)
        for i, name in enumerate(names):
            writer.writerow([name] + [f"{sim[i, j]:.8f}" for j in range(len(names))])
    print("[SAVE] CSV:", path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dxnn", required=True, help="Path to .dxnn on target board")
    parser.add_argument("--images", nargs="+", required=True, help="One or more person crop images")
    parser.add_argument("--save_csv", default=None, help="Optional output CSV path for similarity matrix")
    parser.add_argument("--save_embeddings", default=None, help="Optional .npy path to save embeddings")
    args = parser.parse_args()

    dxnn_path = Path(args.dxnn)
    if not dxnn_path.exists():
        raise FileNotFoundError(f"DXNN not found: {dxnn_path}")

    for p in args.images:
        if not Path(p).exists():
            raise FileNotFoundError(f"Image not found: {p}")

    check_target_environment()

    print()
    print("[LOAD] DXNN:", dxnn_path)
    engine = create_engine(dxnn_path)

    embeddings = []
    print()
    for image_path in args.images:
        embeddings.append(infer_embedding(engine, image_path))

    if args.save_embeddings:
        np.save(args.save_embeddings, np.stack(embeddings, axis=0))
        print("[SAVE] embeddings:", args.save_embeddings)

    if len(embeddings) >= 2:
        sim = cosine_similarity_matrix(embeddings)
        print_similarity_matrix(args.images, sim)

        if args.save_csv:
            save_csv(args.save_csv, args.images, sim)

        print()
        print("[NOTE]")
        print("Same-person pairs should generally score higher than different-person pairs.")
        print("If different-person pairs also score near 1.0, check preprocessing and calibration.")


if __name__ == "__main__":
    main()
