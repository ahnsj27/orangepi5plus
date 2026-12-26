#!/usr/bin/env bash
# OrangePi 5 Plus Debian 12 / XCG11860 / DX-M1
set -euo pipefail
export PYTHONPATH="${ORANGEPI_DASH_LIB:?}:${ORANGEPI_ORIGINAL_DIR:?}${PYTHONPATH:+:${PYTHONPATH}}"
APP_DIR="${ORANGEPI_ORIGINAL_DIR:?Original application directory is required}"
APP="${ORANGEPI_DASH_APP:?}"
CALIB="${STEREO_CALIBRATION:-${APP_DIR}/stereo_calibration_xcg11860_1920x1080_baseline50mm.yml}"
# -1 searches /dev/video* for the requested stereo MJPG capture format.
DEVICE="${CAMERA_DEVICE:--1}"
CAPTURE_WIDTH="${STEREO_CAPTURE_WIDTH:-3840}"
CAPTURE_HEIGHT="${STEREO_CAPTURE_HEIGHT:-1080}"
CHECK_ONLY=0
if [[ "${1:-}" == "--check" ]]; then CHECK_ONLY=1; shift; fi
fail() { printf '[ERROR] %s\n' "$*" >&2; exit 1; }

SDK_ROOT="${DX_SDK_ROOT:-${DX_ROOT:-}}"
if [[ -z "$SDK_ROOT" ]]; then
    for candidate in "$HOME/nfs/deepx/dx-all-suite" "$HOME/nfs/dx-all-suite"; do
        if [[ -d "$candidate/dx-runtime/dx_app/src/python_example/common" ]]; then
            SDK_ROOT="$candidate"
            break
        fi
    done
fi
[[ -n "$SDK_ROOT" && -d "$SDK_ROOT" ]] || fail 'SDK not found. Set DX_SDK_ROOT=/absolute/path/dx-all-suite'
SDK_ROOT="$(readlink -f -- "$SDK_ROOT")"
EXAMPLES="$SDK_ROOT/dx-runtime/dx_app/src/python_example"
DX_CONFIG="${DX_CONFIG:-${EXAMPLES}/object_detection/yolov5s/config.json}"
# Accept explicit command-line resource overrides before checking files.
resource_args=("$@")
for ((i=0; i<${#resource_args[@]}; i++)); do
    case "${resource_args[i]}" in
        --dx-model|--dx-config|--calibration)
            (( i + 1 < ${#resource_args[@]} )) || fail "Missing value: ${resource_args[i]}"
            case "${resource_args[i]}" in
                --dx-model) export DX_MODEL="${resource_args[i+1]}" ;;
                --dx-config) DX_CONFIG="${resource_args[i+1]}" ;;
                --calibration) CALIB="${resource_args[i+1]}" ;;
            esac
            i=$((i+1)) ;;
        --dx-model=*) export DX_MODEL="${resource_args[i]#*=}" ;;
        --dx-config=*) DX_CONFIG="${resource_args[i]#*=}" ;;
        --calibration=*) CALIB="${resource_args[i]#*=}" ;;
    esac
done
# Resolve relative model overrides against the original application's directory.
cd "$APP_DIR"
DX_MODEL="$("${DASHBOARD_PYTHON:-/usr/bin/python3}" "${ORANGEPI_DASH_LIB}/stereo_resources.py" "$SDK_ROOT" "$APP_DIR")"
COMPAT_APP="${APP_DIR}/xcg11860_stereo_depth_deepx_person_v1_1.py"
for file in "$APP" "$CALIB" "$DX_CONFIG" "$DX_MODEL"; do
    [[ -f "$file" ]] || fail "Required file not found: $file"
done

[[ -d "$EXAMPLES/common" ]] || fail "Python example common directory not found: $EXAMPLES/common"
export DX_ROOT="$SDK_ROOT"
export PYTHONPATH="${EXAMPLES}:/usr/lib/python3/dist-packages${PYTHONPATH:+:${PYTHONPATH}}"
# Retain an existing library search path; add only SDK directories that exist.
for libdir in "$SDK_ROOT/dx-runtime/dx_rt/lib" "$SDK_ROOT/dx-runtime/dx_rt/build_aarch64/lib"; do
    if [[ -d "$libdir" ]]; then export LD_LIBRARY_PATH="${libdir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"; fi
done
export ORANGEPI_SDK_ROOT="$SDK_ROOT" ORANGEPI_COMPAT_APP="$COMPAT_APP" ORANGEPI_LEGACY_V1=0 ORANGEPI_CHECK_ONLY="$CHECK_ONLY"

probe='import cv2, numpy; from dx_engine import Configuration, InferenceEngine; from common.processors import YOLOv5Postprocessor'
if [[ -n "${DX_PYTHON:-}" ]]; then
    [[ -x "$DX_PYTHON" ]] || fail "DX_PYTHON is not executable: $DX_PYTHON"
    "$DX_PYTHON" -c "$probe" || fail 'DX_PYTHON cannot import required modules; inspect traceback above.'
    PYTHON="$DX_PYTHON"
else
    PYTHON=''
    for candidate in \
        "$SDK_ROOT/dx-runtime/venv-dx-runtime/bin/python" \
        "$SDK_ROOT/dx-runtime/dx_stream/venv-dx_stream/bin/python" \
        /usr/bin/python3; do
        [[ -x "$candidate" ]] || continue
        printf '[INFO] Checking Python: %s\n' "$candidate"
        if "$candidate" -c "$probe"; then PYTHON="$candidate"; break; fi
    done
    [[ -n "$PYTHON" ]] || fail 'No Python environment could import cv2/numpy/dx_engine/common.processors. Set DX_PYTHON to the DX SDK Python executable.'
fi
printf '[INFO] SDK: %s\n[INFO] Python: %s\n[INFO] App: %s\n[INFO] Calibration: %s\n[INFO] Model: %s\n' \
    "$SDK_ROOT" "$PYTHON" "$APP" "$CALIB" "$DX_MODEL"
if [[ "$DEVICE" == "-1" ]]; then
    printf '[INFO] Camera: automatic /dev/video* search (MJPG %sx%s)\n' "$CAPTURE_WIDTH" "$CAPTURE_HEIGHT"
else
    printf '[INFO] Camera override: /dev/video%s\n' "$DEVICE"
fi
cd "$APP_DIR"
# Load without running __main__, then correct the old hardcoded SDK globals.
# Original Python files are left untouched.
exec "$PYTHON" - "$APP" \
    --device "$DEVICE" --calibration "$CALIB" \
    --capture-width "$CAPTURE_WIDTH" --capture-height "$CAPTURE_HEIGHT" --capture-fps 30 \
    --process-width 640 --process-height 360 \
    --calibration-width 1920 --calibration-height 1080 \
    --num-disparities 64 --block-size 5 \
    --skip 1 --detect-skip 1 --person-score 0.30 --threads 4 --remap-mode direct \
    --dx-config "$DX_CONFIG" --dx-model "$DX_MODEL"  "$@" <<'PY'
import importlib.util
import os
import sys

def load_app(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load Python application: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    module.DEFAULT_DX_ROOT = os.environ['ORANGEPI_SDK_ROOT']
    return module

path = sys.argv[1]
sys.argv = [path] + sys.argv[2:]
app = load_app(path, '_orangepi_stereo_app')
if os.environ['ORANGEPI_LEGACY_V1'] == '1':
    # v1 expects legacy model/output JSON. The supplied v1_1 detector accepts
    # the current Python example config, and has the same constructor/API.
    compat = load_app(os.environ['ORANGEPI_COMPAT_APP'], '_orangepi_stereo_compat')
    app.DxPersonDetector = compat.DxPersonDetector
    print('[INFO] v1 inference compatibility: using the supplied v1_1 detector')
args = app.parse_args()
if os.environ['ORANGEPI_CHECK_ONLY'] == '1':
    print('[INFO] Imports, application arguments, and required file paths: OK')
    print('[INFO] --check does not open the camera, NPU, or PATLITE')
else:
    app.main()
PY
