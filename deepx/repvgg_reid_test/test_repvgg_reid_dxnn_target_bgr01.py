#!/usr/bin/env python3
"""
Target-board ReID tester for repvgg_a0_person_reid_2048_input.dxnn.

Default preprocessing is selected from the sweep result:
  BGR + resize(128,256) + divide by 255.0 + NCHW float32

Run on DEEPX target board.

Example:
  python3 test_repvgg_reid_dxnn_target_bgr01.py \
    --dxnn ./repvgg_a0_person_reid_2048_input.dxnn \
    --images ./person_a_5.jpg ./person_a_2.jpg ./person_a_3.jpg ./person_a_4.jpg \
    --threshold 0.95
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image


INPUT_H = 256
INPUT_W = 128


def check_env():
    print("[CHECK] Target-board runtime environment")
    found = [p for p in ["/dev/dxrt0", "/dev/dxrt", "/dev/dxnp0", "/dev/dxnp", "/dev/deepx0", "/dev/deepx"] if os.path.exists(p)]
    print("[INFO] Device nodes:", ", ".join(found) if found else "not found")
    print("[INFO] Python:", sys.version.split()[0])
    print("[INFO] NumPy :", np.__version__)


def preprocess_bgr_zero_one(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((INPUT_W, INPUT_H))

    # PIL gives RGB. Convert to BGR, then scale to 0~1.
    arr = np.asarray(img).astype(np.float32)
    arr = arr[:, :, ::-1] / 255.0

    # HWC -> CHW -> NCHW
    arr = np.transpose(arr, (2, 0, 1))
    arr = np.expand_dims(arr, axis=0)

    return np.ascontiguousarray(arr, dtype=np.float32)


def l2_normalize(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    return x / max(float(np.linalg.norm(x)), eps)


def create_engine(dxnn_path):
    import dx_engine
    print("[INFO] Runtime API: dx_engine.InferenceEngine")
    return dx_engine.InferenceEngine(str(dxnn_path))


def run_inference(engine, x):
    # Confirmed working call style on Orange Pi target.
    y = engine.run([x])

    if isinstance(y, dict):
        y = next(iter(y.values()))
    if isinstance(y, (list, tuple)):
        y = y[0]

    return np.asarray(y)


def infer_embedding(engine, image_path):
    x = preprocess_bgr_zero_one(image_path)
    print(f"[INFER] {image_path}")
    print(f"        input : shape={x.shape}, dtype={x.dtype}, min={x.min():.4f}, max={x.max():.4f}")

    y = run_inference(engine, x)
    print(f"        output: shape={y.shape}, dtype={y.dtype}")

    emb = l2_normalize(y)
    print(f"        emb   : dim={emb.size}, norm={np.linalg.norm(emb):.6f}, first5={emb[:5]}")
    return emb


def similarity_matrix(embeddings):
    embs = np.stack([l2_normalize(e) for e in embeddings], axis=0)
    return embs @ embs.T


def print_matrix(image_paths, sim, threshold=None):
    names = [Path(p).name for p in image_paths]
    header = ["image"] + names
    widths = [max(12, len(h)) for h in header]

    rows = []
    for i, name in enumerate(names):
        row = [name] + [f"{sim[i, j]:.6f}" for j in range(len(names))]
        rows.append(row)
        for k, cell in enumerate(row):
            widths[k] = max(widths[k], len(cell))

    print()
    print("[COSINE SIMILARITY MATRIX]")
    print("  ".join(h.ljust(widths[i]) for i, h in enumerate(header)))
    for row in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))

    if threshold is not None and len(names) >= 2:
        print()
        print(f"[PAIR DECISION] threshold={threshold:.6f}")
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                decision = "SAME" if sim[i, j] >= threshold else "DIFF"
                print(f"{names[i]} vs {names[j]}: {sim[i, j]:.6f} -> {decision}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dxnn", required=True)
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--save_embeddings", default=None)
    args = parser.parse_args()

    dxnn = Path(args.dxnn)
    if not dxnn.exists():
        raise FileNotFoundError(dxnn)

    for image_path in args.images:
        if not Path(image_path).exists():
            raise FileNotFoundError(image_path)

    check_env()

    print()
    print("[PREPROCESS] BGR + resize(width=128,height=256) + /255.0 + NCHW float32")

    print()
    print("[LOAD] DXNN:", dxnn)
    engine = create_engine(dxnn)

    embeddings = []
    print()
    for image_path in args.images:
        embeddings.append(infer_embedding(engine, image_path))

    if args.save_embeddings:
        np.save(args.save_embeddings, np.stack(embeddings, axis=0))
        print("[SAVE] embeddings:", args.save_embeddings)

    if len(embeddings) >= 2:
        sim = similarity_matrix(embeddings)
        print_matrix(args.images, sim, args.threshold)

        print()
        print("[NOTE]")
        print("The threshold must be calibrated with your own validation set.")
        print("The 0.95 value is only a temporary sanity-test candidate from the small sample.")


if __name__ == "__main__":
    main()
