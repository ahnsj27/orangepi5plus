#!/usr/bin/env python3
"""
Preprocessing sweep tester for repvgg_a0_person_reid_2048_input.dxnn.

Run on the DEEPX target board.

Purpose:
  If different-person pairs score too high, test whether the model expects
  a different preprocessing convention: RGB/BGR, ImageNet norm, 0~1, -1~1, etc.

Example:

  python3 sweep_repvgg_reid_dxnn_preprocess.py \
    --dxnn ./repvgg_a0_person_reid_2048_input.dxnn \
    --images ./person_a_1.jpg ./person_a_2.jpg ./person_a_3.jpg ./person_a_4.jpg \
    --save_csv sweep_similarity.csv

This script uses:
  dx_engine.InferenceEngine(...)
  engine.run([input_tensor])
"""

import argparse
import csv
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


def load_rgb(path):
    img = Image.open(path).convert("RGB")
    img = img.resize((INPUT_W, INPUT_H))
    return np.asarray(img)


def make_input(path, mode):
    img = load_rgb(path).astype(np.float32)

    if mode.startswith("bgr_"):
        img = img[:, :, ::-1]

    base = mode[4:] if mode.startswith("bgr_") else mode[4:] if mode.startswith("rgb_") else mode

    if base == "imagenet":
        # Equivalent to img/255, then mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        img = (img - mean) / std
    elif base == "zero_one":
        img = img / 255.0
    elif base == "minus_one_one":
        img = img / 127.5 - 1.0
    elif base == "raw_255":
        pass
    elif base == "half_center":
        img = (img - 127.5) / 128.0
    else:
        raise ValueError(f"unknown mode: {mode}")

    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return np.ascontiguousarray(img, dtype=np.float32)


def l2(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    return x / max(float(np.linalg.norm(x)), eps)


def sim_matrix(embs):
    embs = np.stack([l2(e) for e in embs], axis=0)
    return embs @ embs.T


def create_engine(dxnn):
    import dx_engine
    print("[INFO] Runtime API: dx_engine.InferenceEngine")
    return dx_engine.InferenceEngine(str(dxnn))


def run(engine, x):
    y = engine.run([x])
    if isinstance(y, dict):
        y = next(iter(y.values()))
    if isinstance(y, (list, tuple)):
        y = y[0]
    return np.asarray(y)


def infer_all(engine, images, mode):
    embs = []
    for p in images:
        x = make_input(p, mode)
        y = run(engine, x)
        emb = l2(y)
        embs.append(emb)
        print(f"  {Path(p).name}: input_min={x.min():.4f}, input_max={x.max():.4f}, out_shape={np.asarray(y).shape}, emb_norm={np.linalg.norm(emb):.6f}")
    return embs


def print_matrix(images, sim):
    names = [Path(p).name for p in images]
    header = ["image"] + names
    widths = [max(12, len(h)) for h in header]

    rows = []
    for i, name in enumerate(names):
        row = [name] + [f"{sim[i, j]:.6f}" for j in range(len(names))]
        rows.append(row)
        for k, cell in enumerate(row):
            widths[k] = max(widths[k], len(cell))

    print("  ".join(h.ljust(widths[i]) for i, h in enumerate(header)))
    for row in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))


def score_gap(sim):
    """
    For the current four-image test set:
      1-2 are expected different people
      3-4 are expected same person
    Return same(3,4) - diff(1,2). Larger positive is better.
    """
    if sim.shape[0] >= 4:
        return float(sim[2, 3] - sim[0, 1])
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dxnn", required=True)
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--modes", nargs="*", default=[
        "rgb_imagenet",
        "bgr_imagenet",
        "rgb_zero_one",
        "bgr_zero_one",
        "rgb_minus_one_one",
        "bgr_minus_one_one",
        "rgb_half_center",
        "bgr_half_center",
        "rgb_raw_255",
        "bgr_raw_255",
    ])
    parser.add_argument("--save_csv", default=None)
    args = parser.parse_args()

    dxnn = Path(args.dxnn)
    if not dxnn.exists():
        raise FileNotFoundError(dxnn)

    for p in args.images:
        if not Path(p).exists():
            raise FileNotFoundError(p)

    check_env()
    engine = create_engine(dxnn)

    csv_rows = []

    for mode in args.modes:
        print()
        print("=" * 100)
        print("[MODE]", mode)
        embs = infer_all(engine, args.images, mode)
        sim = sim_matrix(embs)
        print_matrix(args.images, sim)

        gap = score_gap(sim)
        if gap is not None:
            print(f"[GAP] same_pair(person_a_3, person_a_4) - diff_pair(person_a_1, person_a_2) = {gap:.6f}")
            if gap > 0:
                print("[JUDGE] Better than current ordering for this 4-image sanity test.")
            else:
                print("[JUDGE] Bad for this 4-image sanity test: different pair is still >= same pair.")

        names = [Path(p).name for p in args.images]
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                csv_rows.append({
                    "mode": mode,
                    "image_a": a,
                    "image_b": b,
                    "cosine_similarity": f"{sim[i, j]:.8f}",
                    "gap_same34_minus_diff12": "" if gap is None else f"{gap:.8f}",
                })

    if args.save_csv:
        with open(args.save_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["mode", "image_a", "image_b", "cosine_similarity", "gap_same34_minus_diff12"])
            writer.writeheader()
            writer.writerows(csv_rows)
        print()
        print("[SAVE] CSV:", args.save_csv)


if __name__ == "__main__":
    main()
