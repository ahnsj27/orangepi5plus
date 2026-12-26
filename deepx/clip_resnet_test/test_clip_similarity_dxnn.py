#!/usr/bin/env python3
"""
CLIP ResNet-50x4 visual embedding similarity test for DEEPX DX-RT .dxnn.

Purpose:
  This model outputs a visual embedding, not a class label.
  A good sanity test checks whether visually/semantically similar images have
  higher cosine similarity than unrelated images.

Usage:
  python3 test_clip_similarity_dxnn.py \
    --model /home/orangepi/nfs/deepx/models/clip-resnet-50x4-visual-float32.dxnn \
    --download-samples \
    --sample-dir ./clip_samples

  python3 test_clip_similarity_dxnn.py \
    --model /home/orangepi/nfs/deepx/models/clip-resnet-50x4-visual-float32.dxnn \
    --image-dir ./my_images
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from PIL import Image, ImageEnhance
except Exception as e:
    print("[ERROR] Pillow import failed. Install it with: python3 -m pip install pillow", file=sys.stderr)
    print(f"Original error: {e}", file=sys.stderr)
    raise


SAMPLE_URLS = {
    # Pinned scikit-image v0.20.0 sample-image URLs.
    # The previous "main/skimage/data/..." URLs can return 404 because the
    # repository layout changes over time.
    "astronaut.png": "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.20.0/skimage/data/astronaut.png",
    "cat.png": "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.20.0/skimage/data/chelsea.png",
    "coffee.png": "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.20.0/skimage/data/coffee.png",
    "rocket.jpg": "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.20.0/skimage/data/rocket.jpg",
}


def die(msg: str) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)
    raise SystemExit(1)


def create_engine(model_path: str) -> Any:
    try:
        from dx_engine import InferenceEngine
    except Exception as e:
        die(f"dx_engine import failed. Activate/install DX-RT Python package. Original error: {e}")
    try:
        return InferenceEngine(model_path)
    except Exception as e:
        die(f"Failed to load model: {model_path}\nOriginal error: {e}")


def call_first(obj: Any, names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        fn = getattr(obj, name, None)
        if callable(fn):
            try:
                return fn()
            except Exception:
                pass
    return default


def dtype_from_info(info: Dict[str, Any]) -> np.dtype:
    dt = info.get("dtype") or info.get("data_type") or info.get("type")
    if dt is None:
        return np.dtype(np.uint8)
    try:
        return np.dtype(dt)
    except Exception:
        pass
    s = str(dt).lower()
    if "uint8" in s:
        return np.dtype(np.uint8)
    if "int8" in s:
        return np.dtype(np.int8)
    if "float16" in s:
        return np.dtype(np.float16)
    if "float32" in s or "float" in s:
        return np.dtype(np.float32)
    return np.dtype(np.uint8)


def infer_input_spec(input_infos: list, fallback_size: int = 288) -> Tuple[Tuple[int, ...], np.dtype, str, int]:
    if not input_infos:
        return (1, fallback_size, fallback_size, 3), np.dtype(np.uint8), "NHWC", fallback_size
    info = input_infos[0]
    shape = tuple(int(x) for x in (info.get("shape") or info.get("Shape")))
    dtype = dtype_from_info(info)
    if len(shape) != 4:
        return shape, dtype, "NHWC", fallback_size
    if shape[-1] == 3:
        return shape, dtype, "NHWC", int(shape[1])
    if shape[1] == 3:
        return shape, dtype, "NCHW", int(shape[2])
    return shape, dtype, "NHWC", fallback_size


def resize_shorter_side(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    if w < h:
        new_w, new_h = size, int(round(h * size / w))
    else:
        new_w, new_h = int(round(w * size / h)), size
    return img.resize((new_w, new_h), Image.BICUBIC)


def center_crop(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    left = max(0, int(round((w - size) / 2)))
    top = max(0, int(round((h - size) / 2)))
    return img.crop((left, top, left + size, top + size))


def preprocess_image(image_path: Path, image_size: int, layout: str, dtype: np.dtype, color_order: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    img = resize_shorter_side(img, image_size)
    img = center_crop(img, image_size)
    arr = np.asarray(img, dtype=np.uint8)  # RGB HWC

    if color_order.upper() == "BGR":
        arr = arr[:, :, ::-1]
    elif color_order.upper() != "RGB":
        die(f"Unsupported color order: {color_order}")

    if layout.upper() == "NHWC":
        x = arr[None, ...]
    elif layout.upper() == "NCHW":
        x = np.transpose(arr, (2, 0, 1))[None, ...]
    else:
        die(f"Unsupported layout: {layout}")

    if dtype == np.dtype(np.uint8):
        x = x.astype(np.uint8)
    elif dtype == np.dtype(np.int8):
        x = (x.astype(np.int16) - 128).astype(np.int8)
    elif dtype in (np.dtype(np.float32), np.dtype(np.float16)):
        x = (x.astype(np.float32) / 255.0).astype(dtype)
    else:
        x = x.astype(np.uint8)

    return np.ascontiguousarray(x)


def run_engine(engine: Any, x: np.ndarray) -> Any:
    try:
        return engine.run([x])
    except Exception as e1:
        try:
            return engine.run(x)
        except Exception as e2:
            raise RuntimeError(f"engine.run([x]) failed: {e1}\nengine.run(x) failed: {e2}")


def flatten_outputs(outputs: Any) -> List[np.ndarray]:
    if outputs is None:
        return []
    if isinstance(outputs, np.ndarray):
        return [outputs]
    if isinstance(outputs, (list, tuple)):
        ret: List[np.ndarray] = []
        for o in outputs:
            ret.extend(flatten_outputs(o))
        return ret
    return [np.asarray(outputs)]


def l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v).reshape(-1).astype(np.float32)
    n = float(np.linalg.norm(v))
    return v if n < eps else v / n


def download_file(url: str, dst: Path, timeout: int = 60) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return
    print(f"Downloading {dst.name} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "clip-dxnn-test/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        dst.write_bytes(r.read())


def make_variants(sample_dir: Path) -> None:
    base_files = [
        p for p in sample_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"] and "_crop" not in p.stem and "_dark" not in p.stem
    ]
    for p in sorted(base_files):
        img = Image.open(p).convert("RGB")
        stem = p.stem
        w, h = img.size

        crop_w = int(w * 0.8)
        crop_h = int(h * 0.8)
        left = (w - crop_w) // 2
        top = (h - crop_h) // 2
        crop = img.crop((left, top, left + crop_w, top + crop_h)).resize((w, h), Image.BICUBIC)
        crop.save(sample_dir / f"{stem}_crop.jpg", quality=95)

        dark = ImageEnhance.Brightness(img).enhance(0.65)
        dark = ImageEnhance.Contrast(dark).enhance(1.10)
        dark.save(sample_dir / f"{stem}_dark.jpg", quality=95)


def download_samples(sample_dir: Path) -> None:
    sample_dir.mkdir(parents=True, exist_ok=True)
    for name, url in SAMPLE_URLS.items():
        download_file(url, sample_dir / name)
    make_variants(sample_dir)


def find_images(paths: Sequence[str], image_dir: Optional[str]) -> List[Path]:
    out: List[Path] = []
    for p in paths:
        path = Path(p)
        if path.is_file():
            out.append(path)
        elif path.is_dir():
            out.extend(sorted(path.glob("*.jpg")))
            out.extend(sorted(path.glob("*.jpeg")))
            out.extend(sorted(path.glob("*.png")))
    if image_dir:
        d = Path(image_dir)
        out.extend(sorted(d.glob("*.jpg")))
        out.extend(sorted(d.glob("*.jpeg")))
        out.extend(sorted(d.glob("*.png")))

    seen = set()
    unique = []
    for p in out:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(rp)
    return unique


def save_matrix_csv(path: Path, names: List[str], sim: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image"] + names)
        for name, row in zip(names, sim):
            writer.writerow([name] + [f"{float(x):.6f}" for x in row])


def save_nearest_csv(path: Path, names: List[str], sim: np.ndarray, topk: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["query", "rank", "neighbor", "cosine_similarity"])
        for i, name in enumerate(names):
            order = np.argsort(-sim[i])
            order = [j for j in order if j != i]
            for rank, j in enumerate(order[:topk], start=1):
                writer.writerow([name, rank, names[j], f"{float(sim[i, j]):.6f}"])


def print_matrix(names: List[str], sim: np.ndarray, width: int = 12) -> None:
    short = [n[:width] for n in names]
    print("\n=== Cosine similarity matrix ===")
    print("".ljust(width + 1) + " ".join(s.rjust(width) for s in short))
    for i, n in enumerate(short):
        vals = " ".join(f"{sim[i, j]:{width}.3f}" for j in range(len(short)))
        print(n.ljust(width + 1) + vals)


def print_nearest(names: List[str], sim: np.ndarray, topk: int) -> None:
    print("\n=== Nearest neighbors ===")
    for i, name in enumerate(names):
        order = np.argsort(-sim[i])
        order = [j for j in order if j != i]
        parts = [f"{names[j]}:{sim[i, j]:.4f}" for j in order[:topk]]
        print(f"{name} -> " + ", ".join(parts))


def family_name(name: str) -> str:
    stem = Path(name).stem
    for suffix in ["_crop", "_dark"]:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def evaluate_augmented_pairs(names: List[str], sim: np.ndarray) -> None:
    print("\n=== Sanity check: augmented image should retrieve same family ===")
    ok = 0
    total = 0
    for i, name in enumerate(names):
        fam = family_name(name)
        same = [j for j, n in enumerate(names) if j != i and family_name(n) == fam]
        if not same:
            continue
        order = np.argsort(-sim[i])
        order = [j for j in order if j != i]
        top1 = order[0] if order else None
        passed = top1 in same
        ok += int(passed)
        total += 1
        status = "PASS" if passed else "FAIL"
        top_name = names[top1] if top1 is not None else "N/A"
        top_score = sim[i, top1] if top1 is not None else float("nan")
        best_same = max(sim[i, j] for j in same)
        print(f"{status} {name}: top1={top_name} ({top_score:.4f}), best_same_family={best_same:.4f}")
    if total:
        print(f"family_top1_accuracy={ok}/{total} = {ok / total:.3f}")
    else:
        print("No augmented pairs found. Use --download-samples to create them.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to clip-resnet-50x4 visual .dxnn")
    ap.add_argument("--image", nargs="*", default=[], help="Image file or directory. Can be repeated.")
    ap.add_argument("--image-dir", default=None, help="Directory containing test images.")
    ap.add_argument("--download-samples", action="store_true", help="Download built-in sample images.")
    ap.add_argument("--sample-dir", default="./clip_samples", help="Where to download sample images.")
    ap.add_argument("--out-dir", default="./clip_test_out", help="Output directory for CSV/NPZ report.")
    ap.add_argument("--color-order", choices=["RGB", "BGR"], default="RGB")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--loops", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=0)
    args = ap.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        die(f"model not found: {model_path}")

    sample_dir = Path(args.sample_dir)
    if args.download_samples:
        download_samples(sample_dir)

    images = find_images(args.image, args.image_dir)
    if args.download_samples:
        images = find_images([str(sample_dir)], None)
    if len(images) < 2:
        die("Need at least 2 images. Use --download-samples or provide --image-dir.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = create_engine(str(model_path))
    input_size = call_first(engine, ["get_input_size", "GetInputSize"], default=None)
    input_infos = call_first(engine, ["get_input_tensors_info", "GetInputTensorsInfo"], default=[])
    output_infos = call_first(engine, ["get_output_tensors_info", "GetOutputTensorsInfo"], default=[])
    shape, dtype, layout, image_size = infer_input_spec(input_infos, fallback_size=288)

    print("=== DX-RT model ===")
    print(f"model: {model_path}")
    print(f"input_size: {input_size}")
    print(f"input_infos: {input_infos}")
    print(f"output_infos: {output_infos}")
    print(f"auto input: shape={shape}, dtype={dtype}, layout={layout}, image_size={image_size}, color={args.color_order}")

    print("\n=== Images ===")
    for p in images:
        print(p)

    if args.warmup > 0:
        x0 = preprocess_image(images[0], image_size, layout, dtype, args.color_order)
        for _ in range(args.warmup):
            _ = run_engine(engine, x0)

    names: List[str] = []
    embeddings: List[np.ndarray] = []
    latencies_ms: List[float] = []

    print("\n=== Inference ===")
    for p in images:
        x = preprocess_image(p, image_size, layout, dtype, args.color_order)
        t0 = time.perf_counter()
        outputs = None
        for _ in range(max(1, args.loops)):
            outputs = run_engine(engine, x)
        t1 = time.perf_counter()

        out_list = flatten_outputs(outputs)
        if not out_list:
            print(f"WARNING: no output for {p}", file=sys.stderr)
            continue

        emb = l2_normalize(np.asarray(out_list[0]))
        names.append(p.name)
        embeddings.append(emb)
        lat_ms = ((t1 - t0) / max(1, args.loops)) * 1000.0
        latencies_ms.append(lat_ms)
        print(f"{p.name}: emb_dim={emb.size}, norm={np.linalg.norm(emb):.6f}, latency_ms={lat_ms:.3f}")

    if len(embeddings) < 2:
        die("Fewer than 2 valid embeddings were produced.")

    E = np.stack(embeddings, axis=0).astype(np.float32)
    sim = E @ E.T

    print_matrix(names, sim)
    print_nearest(names, sim, args.topk)
    evaluate_augmented_pairs(names, sim)

    matrix_csv = out_dir / "similarity_matrix.csv"
    nearest_csv = out_dir / "nearest_neighbors.csv"
    embeddings_npz = out_dir / "embeddings.npz"

    save_matrix_csv(matrix_csv, names, sim)
    save_nearest_csv(nearest_csv, names, sim, args.topk)
    np.savez(embeddings_npz, names=np.asarray(names), embeddings=E, similarity=sim, latency_ms=np.asarray(latencies_ms, dtype=np.float32))

    print("\n=== Saved ===")
    print(f"similarity_matrix: {matrix_csv}")
    print(f"nearest_neighbors: {nearest_csv}")
    print(f"embeddings: {embeddings_npz}")

    print("\n=== Expected result interpretation ===")
    print("PASS criteria:")
    print("  - diagonal self-similarity is close to 1.0")
    print("  - *_crop and *_dark variants retrieve the same original family at top-1/top-k")
    print("  - unrelated categories such as astronaut/cat/coffee/rocket are lower")
    print("Note:")
    print("  - This is a visual encoder, not a classifier.")
    print("  - Judge it by cosine similarity of normalized embeddings.")


if __name__ == "__main__":
    main()
