#!/usr/bin/env python3
"""
Test runner for clip-resnet-50x4-visual-float32.dxnn on DEEPX DX-RT.

Examples
--------
# 1) Image inference, auto feed mode
python3 test_clip_resnet50x4_dxnn.py \
  --model output/clip-resnet-50x4-visual-float32/clip-resnet-50x4-visual-float32.dxnn \
  --image calibration_dataset/0.jpeg

# 2) If image/tensor input fails, do a pure runtime smoke test with bytes
python3 test_clip_resnet50x4_dxnn.py \
  --model output/clip-resnet-50x4-visual-float32/clip-resnet-50x4-visual-float32.dxnn \
  --input-mode zeros \
  --feed-mode bytes

# 3) Compare against ONNX Runtime output, if onnxruntime is installed
python3 test_clip_resnet50x4_dxnn.py \
  --model output/clip-resnet-50x4-visual-float32/clip-resnet-50x4-visual-float32.dxnn \
  --onnx sample_models/onnx/clip-resnet-50x4-visual-float32.onnx \
  --image calibration_dataset/0.jpeg
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import numpy as np


CLIP_MEAN = np.array([0.48145466, 0.45782750, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def die(msg: str, code: int = 1) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    raise SystemExit(code)


def call_first(obj: Any, names: Sequence[str], *args: Any, default: Any = None) -> Any:
    for name in names:
        fn = getattr(obj, name, None)
        if callable(fn):
            try:
                return fn(*args)
            except TypeError:
                continue
            except Exception as e:
                print(f"WARNING: {name}() failed: {e}", file=sys.stderr)
                continue
    return default


def normalize_dtype(dtype_obj: Any) -> Optional[np.dtype]:
    if dtype_obj is None:
        return None
    try:
        return np.dtype(dtype_obj)
    except Exception:
        pass

    s = str(dtype_obj).lower()
    candidates = [
        ("float32", np.float32),
        ("float16", np.float16),
        ("uint8", np.uint8),
        ("int8", np.int8),
        ("int16", np.int16),
        ("uint16", np.uint16),
        ("int32", np.int32),
        ("uint32", np.uint32),
    ]
    for key, dtype in candidates:
        if key in s:
            return np.dtype(dtype)
    return None


def to_jsonable(x: Any) -> Any:
    if isinstance(x, np.dtype):
        return str(x)
    if isinstance(x, type) and issubclass(x, np.generic):
        return str(np.dtype(x))
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    try:
        json.dumps(x)
        return x
    except TypeError:
        return str(x)


def find_model(default_name: str) -> Path:
    candidates = [
        Path(default_name),
        Path("output/clip-resnet-50x4-visual-float32/clip-resnet-50x4-visual-float32.dxnn"),
        Path("output/clip-resnet-50x4-visual-float32.dxnn"),
        Path("../dx_com/output/clip-resnet-50x4-visual-float32/clip-resnet-50x4-visual-float32.dxnn"),
        Path("../dx_com/output/clip-resnet-50x4-visual-float32.dxnn"),
    ]

    for p in candidates:
        if p.is_file():
            return p.resolve()

    search_roots = [Path("."), Path("../dx_com")]
    for root in search_roots:
        if root.exists():
            hits = sorted(root.glob("**/clip-resnet-50x4-visual-float32*.dxnn"))
            if hits:
                return hits[0].resolve()

    return Path(default_name)


def find_image(default_name: str) -> Optional[Path]:
    candidates = [
        Path(default_name),
        Path("calibration_dataset/0.jpeg"),
        Path("calibration_dataset/0.jpg"),
        Path("../dx_com/calibration_dataset/0.jpeg"),
        Path("../dx_com/calibration_dataset/0.jpg"),
    ]
    for p in candidates:
        if p.is_file():
            return p.resolve()
    return None


def resize_shorter_side_pil(img: Any, size: int) -> Any:
    """torchvision-like Resize(size): shorter side becomes size, aspect ratio preserved."""
    from PIL import Image

    w, h = img.size
    if w == 0 or h == 0:
        raise ValueError("Invalid image size")

    if w < h:
        new_w = size
        new_h = int(round(h * size / w))
    else:
        new_h = size
        new_w = int(round(w * size / h))

    return img.resize((new_w, new_h), Image.BICUBIC)


def center_crop_pil(img: Any, crop_w: int, crop_h: int) -> Any:
    w, h = img.size
    left = max(0, int(round((w - crop_w) / 2.0)))
    top = max(0, int(round((h - crop_h) / 2.0)))
    right = left + crop_w
    bottom = top + crop_h
    return img.crop((left, top, right, bottom))


def preprocess_clip_image(image_path: Path, image_size: int = 288) -> np.ndarray:
    """Return NCHW float32 tensor with shape [1, 3, image_size, image_size]."""
    try:
        from PIL import Image
    except ImportError:
        die("Pillow is required for image input. Install it with: pip install pillow")

    img = Image.open(image_path).convert("RGB")
    img = resize_shorter_side_pil(img, image_size)
    img = center_crop_pil(img, image_size, image_size)

    arr = np.asarray(img, dtype=np.float32) / 255.0  # HWC RGB
    arr = (arr - CLIP_MEAN) / CLIP_STD
    arr = np.transpose(arr, (2, 0, 1))  # CHW
    arr = arr[np.newaxis, ...]          # NCHW
    return np.ascontiguousarray(arr, dtype=np.float32)


def flatten_outputs(outputs: Any) -> List[np.ndarray]:
    if outputs is None:
        return []
    if isinstance(outputs, np.ndarray):
        return [outputs]
    if isinstance(outputs, (list, tuple)):
        out: List[np.ndarray] = []
        for x in outputs:
            out.extend(flatten_outputs(x))
        return out
    return [np.asarray(outputs)]


def summarize_array(name: str, arr: np.ndarray, max_values: int = 12) -> None:
    arr_np = np.asarray(arr)
    flat = arr_np.reshape(-1) if arr_np.size else arr_np
    print(f"{name}:")
    print(f"  shape={arr_np.shape}, dtype={arr_np.dtype}, nbytes={arr_np.nbytes}")

    if arr_np.size:
        flat_f = flat.astype(np.float64, copy=False)
        print(
            "  stats="
            f"min={np.nanmin(flat_f):.6g}, "
            f"max={np.nanmax(flat_f):.6g}, "
            f"mean={np.nanmean(flat_f):.6g}, "
            f"std={np.nanstd(flat_f):.6g}"
        )
        print(f"  first_{min(max_values, flat.size)}={flat[:max_values]}")
    else:
        print("  empty output")


def get_engine_info(engine: Any) -> Tuple[Optional[int], List[dict], List[dict]]:
    input_size = call_first(engine, ["get_input_size", "GetInputSize"], default=None)
    input_infos = call_first(engine, ["get_input_tensors_info", "GetInputTensorsInfo"], default=[])
    output_infos = call_first(engine, ["get_output_tensors_info", "GetOutputTensorsInfo"], default=[])

    if input_infos is None:
        input_infos = []
    if output_infos is None:
        output_infos = []

    return input_size, list(input_infos), list(output_infos)


def expected_tensor_from_info(info: dict, fallback_shape: Sequence[int]) -> Tuple[Tuple[int, ...], np.dtype]:
    shape = info.get("shape") or info.get("Shape") or fallback_shape
    dtype = normalize_dtype(info.get("dtype") or info.get("data_type") or info.get("type"))
    if dtype is None:
        dtype = np.dtype(np.float32)
    shape_tuple = tuple(int(x) for x in shape)
    return shape_tuple, dtype


def make_input_data(
    engine: Any,
    args: argparse.Namespace,
    input_size: Optional[int],
    input_infos: Sequence[dict],
) -> Tuple[Any, np.ndarray]:
    """Build input object for dx_engine.run(). Returns (feed_input, logical_float_tensor)."""
    image_tensor: Optional[np.ndarray] = None

    if args.input_mode == "image":
        if args.image is None:
            die("image input mode needs --image, or use --input-mode zeros")
        image_tensor = preprocess_clip_image(Path(args.image), args.image_size)
        logical_tensor = image_tensor
    elif args.input_mode == "zeros":
        logical_tensor = np.zeros((1, 3, args.image_size, args.image_size), dtype=np.float32)
    elif args.input_mode == "random":
        rng = np.random.default_rng(args.seed)
        logical_tensor = rng.standard_normal((1, 3, args.image_size, args.image_size), dtype=np.float32)
    else:
        die(f"Unsupported input mode: {args.input_mode}")

    feed_mode = args.feed_mode

    if feed_mode == "auto":
        # Prefer shaped tensor if runtime exposes a compatible tensor interface.
        if input_infos:
            shape, dtype = expected_tensor_from_info(input_infos[0], logical_tensor.shape)
            tensor = logical_tensor.astype(dtype, copy=False)
            if tuple(tensor.shape) != shape:
                try:
                    tensor = tensor.reshape(shape)
                except Exception:
                    pass

            # If expected byte size matches, shaped tensor is the most readable path.
            if input_size is None or tensor.nbytes == int(input_size):
                return [np.ascontiguousarray(tensor)], logical_tensor

        # Fallback: raw byte buffer smoke-test path.
        feed_mode = "bytes"

    if feed_mode == "tensor":
        if input_infos:
            shape, dtype = expected_tensor_from_info(input_infos[0], logical_tensor.shape)
        else:
            shape, dtype = logical_tensor.shape, np.dtype(np.float32)
        tensor = logical_tensor.astype(dtype, copy=False)
        if tuple(tensor.shape) != tuple(shape):
            tensor = tensor.reshape(shape)
        return [np.ascontiguousarray(tensor)], logical_tensor

    if feed_mode == "bytes":
        if input_size is None:
            # Last-resort raw bytes of float32 tensor.
            byte_input = np.ascontiguousarray(logical_tensor).view(np.uint8).reshape(-1)
        else:
            if args.input_mode == "random":
                rng = np.random.default_rng(args.seed)
                byte_input = rng.integers(0, 256, size=int(input_size), dtype=np.uint8)
            else:
                byte_input = np.zeros(int(input_size), dtype=np.uint8)
        return [byte_input], logical_tensor

    die(f"Unsupported feed mode: {args.feed_mode}")


def run_engine(engine: Any, feed_input: Any) -> Any:
    try:
        return engine.run(feed_input)
    except Exception as e1:
        # Some versions accept a single ndarray rather than [ndarray] for single-input models.
        if isinstance(feed_input, list) and len(feed_input) == 1:
            print(f"WARNING: engine.run([input]) failed, retrying engine.run(input): {e1}", file=sys.stderr)
            return engine.run(feed_input[0])
        raise


def maybe_set_use_ort(option: Any, value: bool) -> None:
    if hasattr(option, "use_ort"):
        try:
            option.use_ort = bool(value)
            return
        except Exception:
            pass
    setter = getattr(option, "set_use_ort", None)
    if callable(setter):
        setter(bool(value))


def create_engine(model_path: Path, use_ort: bool, device: Optional[int]) -> Any:
    try:
        from dx_engine import InferenceEngine, InferenceOption
    except ImportError as e:
        die(
            "dx_engine import failed. Install/activate DX-RT Python env first. "
            "Example: source <dx-runtime-venv>/bin/activate or pip install dx_rt/python_package\n"
            f"Original error: {e}"
        )

    option = None
    try:
        option = InferenceOption()
        maybe_set_use_ort(option, use_ort)
        if device is not None:
            if hasattr(option, "devices"):
                option.devices = [int(device)]
            elif hasattr(option, "set_devices"):
                option.set_devices([int(device)])
    except Exception as e:
        print(f"WARNING: Could not create/set InferenceOption: {e}", file=sys.stderr)
        option = None

    if option is not None:
        try:
            return InferenceEngine(str(model_path), option)
        except TypeError:
            print("WARNING: InferenceEngine(model, option) not supported; retrying without option.", file=sys.stderr)
        except Exception as e:
            print(f"WARNING: InferenceEngine with option failed: {e}", file=sys.stderr)
            print("WARNING: Retrying without option.", file=sys.stderr)

    return InferenceEngine(str(model_path))


def maybe_parse_model(model_path: Path) -> None:
    try:
        import dx_engine
        parse_model = getattr(dx_engine, "parse_model", None)
        if callable(parse_model):
            print("\n=== dx_engine.parse_model ===")
            print(parse_model(str(model_path)))
    except Exception as e:
        print(f"WARNING: parse_model failed: {e}", file=sys.stderr)


def compare_onnx(onnx_path: Path, input_tensor: np.ndarray, dx_outputs: List[np.ndarray]) -> None:
    try:
        import onnxruntime as ort
    except ImportError:
        print("\nONNX compare skipped: onnxruntime is not installed.")
        print("Install if needed: pip install onnxruntime")
        return

    print("\n=== ONNX Runtime compare ===")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    ort_outputs = sess.run(None, {input_name: input_tensor.astype(np.float32)})

    if not ort_outputs or not dx_outputs:
        print("Compare skipped: missing output.")
        return

    a = np.asarray(dx_outputs[0]).reshape(-1).astype(np.float32)
    b = np.asarray(ort_outputs[0]).reshape(-1).astype(np.float32)
    n = min(a.size, b.size)

    print(f"DX output[0] shape={np.asarray(dx_outputs[0]).shape}")
    print(f"ONNX output[0] shape={np.asarray(ort_outputs[0]).shape}")

    if n == 0:
        print("Compare skipped: empty output.")
        return

    a = a[:n]
    b = b[:n]

    mae = float(np.mean(np.abs(a - b)))
    rmse = float(np.sqrt(np.mean((a - b) ** 2)))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cosine = float(np.dot(a, b) / denom) if denom > 0 else float("nan")

    print(f"compared_elements={n}")
    print(f"mae={mae:.8g}")
    print(f"rmse={rmse:.8g}")
    print(f"cosine_similarity={cosine:.8g}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="output/clip-resnet-50x4-visual-float32/clip-resnet-50x4-visual-float32.dxnn",
        help="Path to clip-resnet-50x4-visual-float32.dxnn",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Image path. If omitted, calibration_dataset/0.jpeg is used when present.",
    )
    parser.add_argument(
        "--onnx",
        default=None,
        help="Optional ONNX path for CPU reference comparison.",
    )
    parser.add_argument(
        "--input-mode",
        choices=["image", "zeros", "random"],
        default="image",
        help="Input source. Use zeros + bytes for runtime smoke test.",
    )
    parser.add_argument(
        "--feed-mode",
        choices=["auto", "tensor", "bytes"],
        default="auto",
        help="How to feed input to dx_engine.run().",
    )
    parser.add_argument("--image-size", type=int, default=288)
    parser.add_argument("--loops", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=int, default=None)
    parser.add_argument("--no-ort", action="store_true", help="Do not request ORT for CPU tasks.")
    parser.add_argument("--parse-model", action="store_true", help="Print dx_engine.parse_model() output when available.")
    args = parser.parse_args()

    model_path = find_model(args.model)
    if not model_path.is_file():
        die(f"DXNN model not found: {model_path}")

    if args.image is None:
        img = find_image("calibration_dataset/0.jpeg")
        if img is not None:
            args.image = str(img)
        elif args.input_mode == "image":
            print("WARNING: no --image and calibration_dataset/0.jpeg not found; switching to --input-mode zeros")
            args.input_mode = "zeros"

    print("=== Test configuration ===")
    print(f"model={model_path}")
    print(f"input_mode={args.input_mode}")
    print(f"feed_mode={args.feed_mode}")
    print(f"image={args.image}")
    print(f"use_ort={not args.no_ort}")
    print(f"loops={args.loops}, warmup={args.warmup}")

    if args.parse_model:
        maybe_parse_model(model_path)

    engine = create_engine(model_path, use_ort=not args.no_ort, device=args.device)

    input_size, input_infos, output_infos = get_engine_info(engine)

    print("\n=== Engine I/O info ===")
    print(f"input_size={input_size}")
    print("input_infos=", json.dumps(to_jsonable(input_infos), indent=2))
    print("output_infos=", json.dumps(to_jsonable(output_infos), indent=2))

    feed_input, logical_tensor = make_input_data(engine, args, input_size, input_infos)

    print("\n=== Feed input ===")
    if isinstance(feed_input, list):
        for i, x in enumerate(feed_input):
            summarize_array(f"input[{i}]", np.asarray(x), max_values=8)
    else:
        summarize_array("input", np.asarray(feed_input), max_values=8)

    for i in range(max(0, args.warmup)):
        _ = run_engine(engine, feed_input)

    print("\n=== Inference ===")
    t0 = time.perf_counter()
    outputs = None
    for i in range(max(1, args.loops)):
        outputs = run_engine(engine, feed_input)
    t1 = time.perf_counter()

    elapsed = t1 - t0
    loops = max(1, args.loops)
    print(f"wall_time_total_sec={elapsed:.6f}")
    print(f"wall_time_avg_ms={(elapsed / loops) * 1000.0:.3f}")
    print(f"wall_fps={loops / elapsed:.3f}" if elapsed > 0 else "wall_fps=inf")

    latency_us = call_first(engine, ["get_latency", "GetLatency"], default=None)
    npu_us = call_first(engine, ["get_npu_inference_time", "GetNpuInferenceTime"], default=None)
    latency_mean = call_first(engine, ["get_latency_mean", "GetLatencyMean"], default=None)
    npu_mean = call_first(engine, ["get_npu_inference_time_mean", "GetNpuInferenceTimeMean"], default=None)

    if latency_us is not None:
        print(f"dxrt_latency_us={latency_us}")
    if npu_us is not None:
        print(f"dxrt_npu_inference_time_us={npu_us}")
    if latency_mean is not None:
        print(f"dxrt_latency_mean_us={latency_mean}")
    if npu_mean is not None:
        print(f"dxrt_npu_inference_time_mean_us={npu_mean}")

    out_list = flatten_outputs(outputs)

    print("\n=== Outputs ===")
    print(f"num_outputs={len(out_list)}")
    for i, out in enumerate(out_list):
        summarize_array(f"output[{i}]", out)

    if out_list:
        emb = np.asarray(out_list[0]).reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(emb))
        print("\n=== Embedding summary ===")
        print(f"embedding_dim={emb.size}")
        print(f"l2_norm={norm:.8g}")
        if norm > 0:
            emb_norm = emb / norm
            print(f"normalized_first_12={emb_norm[:12]}")

    if args.onnx:
        onnx_path = Path(args.onnx)
        if onnx_path.is_file():
            compare_onnx(onnx_path, logical_tensor, out_list)
        else:
            print(f"\nONNX compare skipped: file not found: {onnx_path}")

    dispose = getattr(engine, "dispose", None)
    if callable(dispose):
        dispose()


if __name__ == "__main__":
    main()
