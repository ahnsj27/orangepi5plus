#!/usr/bin/env python3
"""
Patch test_clip_similarity_dxnn.py sample image URLs.

Usage:
  cd ~/nfs/deepx/clip_resnet_test
  python3 patch_clip_similarity_urls.py
"""

from pathlib import Path

target = Path("test_clip_similarity_dxnn.py")
if not target.is_file():
    raise SystemExit("ERROR: test_clip_similarity_dxnn.py not found in current directory")

text = target.read_text(encoding="utf-8")

start = text.find("SAMPLE_URLS = {")
if start < 0:
    raise SystemExit("ERROR: SAMPLE_URLS block not found")

end = text.find("\n}\n", start)
if end < 0:
    raise SystemExit("ERROR: SAMPLE_URLS closing brace not found")
end += len("\n}\n")

new_block = """SAMPLE_URLS = {
    # Pinned scikit-image v0.20.0 sample-image URLs.
    # The previous "main/skimage/data/..." URLs can return 404 because the
    # repository layout changes over time.
    "astronaut.png": "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.20.0/skimage/data/astronaut.png",
    "cat.png": "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.20.0/skimage/data/chelsea.png",
    "coffee.png": "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.20.0/skimage/data/coffee.png",
    "rocket.jpg": "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.20.0/skimage/data/rocket.jpg",
}
"""

backup = target.with_suffix(target.suffix + ".bak")
backup.write_text(target.read_text(encoding="utf-8"), encoding="utf-8")
target.write_text(text[:start] + new_block + text[end:], encoding="utf-8")

print(f"Patched: {target}")
print(f"Backup : {backup}")
