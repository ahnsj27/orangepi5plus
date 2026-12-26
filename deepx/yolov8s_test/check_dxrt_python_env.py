#!/usr/bin/env python3
import sys
import os
import site
import subprocess
import traceback

print("== Python ==")
print("executable:", sys.executable)
print("version   :", sys.version)
print("prefix    :", sys.prefix)
print("base      :", sys.base_prefix)
print("cwd       :", os.getcwd())

print("\n== site-packages ==")
try:
    for p in site.getsitepackages():
        print(p)
except Exception as e:
    print("getsitepackages failed:", repr(e))

print("\n== sys.path ==")
for p in sys.path:
    print(p)

print("\n== Environment ==")
print("PATH      :", os.environ.get("PATH", ""))
print("PYTHONPATH:", os.environ.get("PYTHONPATH", ""))
print("LD_LIBRARY_PATH:", os.environ.get("LD_LIBRARY_PATH", ""))

print("\n== CLI tools ==")
for tool in ["dxrt-cli", "parse_model", "run_model", "python3", "pip3"]:
    try:
        out = subprocess.check_output(
            ["which", tool],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
        print(f"{tool}: {out}")
    except Exception:
        print(f"{tool}: NOT FOUND")

print("\n== dx_engine import test ==")
try:
    import dx_engine
    print("dx_engine import: OK")
    print("dx_engine file  :", getattr(dx_engine, "__file__", None))

    try:
        from dx_engine import InferenceEngine
        print("InferenceEngine import: OK")
    except Exception as e:
        print("InferenceEngine import: FAIL")
        print(type(e).__name__ + ":", e)
        traceback.print_exc()

except Exception as e:
    print("dx_engine import: FAIL")
    print(type(e).__name__ + ":", e)
    traceback.print_exc()

print("\n== pip packages containing dx/deepx/rt ==")
try:
    out = subprocess.check_output(
        [sys.executable, "-m", "pip", "list"],
        text=True,
        stderr=subprocess.STDOUT,
    )
    for line in out.splitlines():
        low = line.lower()
        if "dx" in low or "deepx" in low or "rt" in low:
            print(line)
except Exception as e:
    print("pip list failed:", repr(e))
