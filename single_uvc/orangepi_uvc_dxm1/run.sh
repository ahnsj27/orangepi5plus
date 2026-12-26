#!/usr/bin/env bash
set -euo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SUITE="${DEEPX_ROOT:-$HOME/dx-all-suite}"
# --suite also controls the venv choice. Preserve all arguments for Python.
args=("$@")
DX_APP=""
for ((i=0; i<${#args[@]}; i++)); do
  if [[ "${args[$i]}" == --suite && $((i+1)) -lt ${#args[@]} ]]; then
    SUITE="${args[$((i+1))]}"
  elif [[ "${args[$i]}" == --dx-app && $((i+1)) -lt ${#args[@]} ]]; then
    DX_APP="${args[$((i+1))]}"
  elif [[ "${args[$i]}" == --dx-app=* ]]; then
    DX_APP="${args[$i]#--dx-app=}"
  elif [[ "${args[$i]}" == --suite=* ]]; then
    SUITE="${args[$i]#--suite=}"
  fi
done
# Reuse Python's validated SDK discovery before choosing the SDK virtualenv.
RESOLVED_SUITE="$(python3 - "$APP_DIR" "$SUITE" "$DX_APP" <<'PYCODE'
import sys
sys.path.insert(0,sys.argv[1])
from core import resolve_sdk
try:
    print(resolve_sdk(sys.argv[2],sys.argv[3] or None)[0])
except RuntimeError:
    pass  # Preview/help still works without an SDK.
PYCODE
)"
if [[ -n "$RESOLVED_SUITE" ]]; then SUITE="$RESOLVED_SUITE"; fi
export DEEPX_ROOT="$SUITE"
if [[ -n "${DX_PYTHON:-}" ]]; then
  PYTHON="$DX_PYTHON"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python3" ]]; then
  PYTHON="$VIRTUAL_ENV/bin/python3"
elif [[ -x "$SUITE/dx-runtime/venv-dx-runtime/bin/python3" ]]; then
  PYTHON="$SUITE/dx-runtime/venv-dx-runtime/bin/python3"
else
  PYTHON=python3
fi
# Prefer this app's NumPy compatibility install without changing the SDK venv.
if [[ -d "$APP_DIR/.compat_numpy/numpy" ]]; then
  export PYTHONPATH="$APP_DIR/.compat_numpy${PYTHONPATH:+:$PYTHONPATH}"
fi
export PYTHONUNBUFFERED=1
exec "$PYTHON" "$APP_DIR/uvc_dxm1_gui.py" "$@"
