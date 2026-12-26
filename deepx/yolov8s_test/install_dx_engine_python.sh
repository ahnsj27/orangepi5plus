#!/usr/bin/env bash
set -euo pipefail

echo "== Python =="
which python3
python3 --version

echo ""
echo "== Find dx_rt python_package =="
SEARCH_ROOTS=(
  "/home/orangepi/nfs/deepx"
  "/home/orangepi"
  "/mnt/sda/deepx"
  "/usr/local"
)

PKG_DIR=""

for root in "${SEARCH_ROOTS[@]}"; do
  if [[ -d "$root" ]]; then
    echo "[INFO] Searching under: $root"
    found="$(find "$root" -maxdepth 8 -type d -path '*/dx_rt/python_package' 2>/dev/null | head -n 1 || true)"
    if [[ -n "$found" ]]; then
      PKG_DIR="$found"
      break
    fi
  fi
done

if [[ -z "$PKG_DIR" ]]; then
  echo "[WARN] dx_rt/python_package not found. Trying direct dx_engine search..."
  for root in "${SEARCH_ROOTS[@]}"; do
    if [[ -d "$root" ]]; then
      found="$(find "$root" -maxdepth 10 -type d -path '*/python_package/src/dx_engine' 2>/dev/null | head -n 1 || true)"
      if [[ -n "$found" ]]; then
        PKG_DIR="$(dirname "$(dirname "$found")")"
        break
      fi
    fi
  done
fi

if [[ -z "$PKG_DIR" ]]; then
  echo "[ERROR] Cannot find DX-RT python_package."
  echo "        DX-RT CLI is installed, but Python package source is not found."
  echo "        Please copy or clone dx_rt source tree to this target."
  exit 1
fi

echo "[INFO] Found python package dir: $PKG_DIR"

echo ""
echo "== Install dx_engine Python package =="
python3 -m pip install --user --upgrade pip
python3 -m pip install --user "$PKG_DIR"

echo ""
echo "== Verify import =="
python3 - <<'PY'
from dx_engine import InferenceEngine
import dx_engine
print("OK: dx_engine import success")
print("dx_engine file:", getattr(dx_engine, "__file__", None))
PY

echo ""
echo "[OK] dx_engine Python package installed"
