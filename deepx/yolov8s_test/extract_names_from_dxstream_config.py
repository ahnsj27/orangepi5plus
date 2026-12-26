#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

COMMON = {
    "person", "bicycle", "car", "motorcycle", "bus", "truck",
    "dog", "cat", "chair", "book", "tv", "laptop", "cell phone"
}

KEY_HINTS = {
    "names", "labels", "classes", "class_names", "label_names",
    "coco_names", "object_names"
}

def score_names(names):
    if not names:
        return -1
    clean = [str(x).strip() for x in names if str(x).strip()]
    common_hit = sum(1 for x in clean if x.lower() in COMMON)
    return len(clean) + common_hit * 100

def normalize_dict(d):
    pairs = []
    for k, v in d.items():
        try:
            idx = int(k)
        except Exception:
            continue
        if isinstance(v, str):
            pairs.append((idx, v))
    if not pairs:
        return None
    return [v for _, v in sorted(pairs)]

def walk(obj, path="", candidates=None, files=None):
    if candidates is None:
        candidates = []
    if files is None:
        files = []

    if isinstance(obj, dict):
        maybe = normalize_dict(obj)
        if maybe:
            candidates.append((path, maybe))

        for k, v in obj.items():
            key = str(k).lower()
            here = f"{path}.{k}" if path else str(k)

            if isinstance(v, list) and all(isinstance(x, str) for x in v):
                if key in KEY_HINTS or len(v) >= 10:
                    candidates.append((here, v))

            if isinstance(v, str):
                low = v.lower()
                if ("label" in key or "name" in key or "class" in key) and (
                    low.endswith(".txt") or low.endswith(".json") or low.endswith(".yaml") or low.endswith(".yml")
                ):
                    files.append((here, v))

            walk(v, here, candidates, files)

    elif isinstance(obj, list):
        if obj and all(isinstance(x, str) for x in obj) and len(obj) >= 10:
            candidates.append((path, obj))
        for i, v in enumerate(obj):
            walk(v, f"{path}[{i}]", candidates, files)

    return candidates, files

def read_names_file(path):
    p = Path(path)
    if not p.exists():
        return None
    if p.suffix.lower() == ".txt":
        names = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                names.append(line)
        return names
    return None

def main():
    if len(sys.argv) != 2:
        print("Usage: extract_names_from_dxstream_config.py postprocess_config.json", file=sys.stderr)
        sys.exit(2)

    config_path = Path(sys.argv[1]).resolve()
    base_dir = config_path.parent

    data = json.loads(config_path.read_text(encoding="utf-8"))
    candidates, files = walk(data)

    for where, rel in files:
        p = Path(rel)
        if not p.is_absolute():
            p = base_dir / p
        names = read_names_file(p)
        if names:
            candidates.append((f"{where} -> {p}", names))

    if not candidates:
        print("[ERROR] no class names candidate found", file=sys.stderr)
        sys.exit(1)

    candidates.sort(key=lambda x: score_names(x[1]), reverse=True)
    where, names = candidates[0]

    print(f"# source: {config_path}", file=sys.stderr)
    print(f"# field : {where}", file=sys.stderr)
    print(f"# count : {len(names)}", file=sys.stderr)

    for name in names:
        print(str(name).strip())

if __name__ == "__main__":
    main()
