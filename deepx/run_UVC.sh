#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR=$(dirname "$(dirname "$SCRIPT_DIR")")

PREPROCESS_CONFIG="${SRC_DIR}/configs/YoloV5S_PPU/preprocess_config.json"
INFER_CONFIG="${SRC_DIR}/configs/YoloV5S_PPU/inference_config.json"
POSTPROCESS_CONFIG_ORIG="${SRC_DIR}/configs/YoloV5S_PPU/postprocess_config.json"
POSTPROCESS_CONFIG="${POSTPROCESS_CONFIG_ORIG}"

MODEL_NAME="YoloV5S_PPU.dxnn"
MODEL_PATH="$SRC_DIR/samples/models/$MODEL_NAME"
if [ ! -f "$MODEL_PATH" ]; then
    echo "[INFO] $MODEL_NAME not found in samples/models. Downloading..."
    (cd "$SRC_DIR"/.. && ./setup.sh --model="$MODEL_NAME")
    if [ ! -f "$MODEL_PATH" ]; then
        echo "[ERROR] Failed to download $MODEL_NAME"
        exit 1
    fi
fi

# Verified base UVC input:
# gst-launch-1.0 -v v4l2src device=/dev/video41 ! \
#   video/x-raw,format=YUY2,width=1280,height=720,framerate=30/1 ! \
#   videoconvert ! autovideosink
UVC_DEVICE="/dev/video41"
UVC_FORMAT="YUY2"
UVC_WIDTH=1280
UVC_HEIGHT=720
UVC_FPS=30

# IMPORTANT:
# Do NOT default to RGB. DX-Stream sample demos commonly receive decoder output
# from decodebin, which is usually NV12 on RK3588/Mpp paths. Converting UVC YUY2
# to NV12 before dxpreprocess tends to match the sample demo input path better.
# Available values: NV12, I420, BGR, RGB, YUY2, AUTO
PREPROCESS_INPUT_FORMAT="NV12"

# Display sink:
# Empty = let GStreamer choose the same sink path as other working demos.
VIDEO_SINK_ARGS=""
DISPLAY_CONVERT="videoconvert"

# Logging:
# quiet = no GStreamer/Mpp spam on console; stderr goes to log.
QUIET=1
LOG_DIR="${SCRIPT_DIR}/logs"
LOG_FILE=""

# Quality / latency:
# Default is quality mode: no leaky queue before inference.
LOW_LATENCY=0

# Optional postprocess tuning.
CONF_THRESHOLD=""
NMS_THRESHOLD=""
PATCH_GENERIC_THRESHOLD=0

PRINT_ONLY=0

usage() {
    cat <<EOF
Usage: $0 [options]

Input:
  -d, --device PATH          UVC video device. Default: ${UVC_DEVICE}
      --width N              Input width. Default: ${UVC_WIDTH}
      --height N             Input height. Default: ${UVC_HEIGHT}
      --fps N                Input framerate. Default: ${UVC_FPS}
      --format FOURCC        Camera input format. Default: ${UVC_FORMAT}

Recognition tuning:
      --pre-format FORMAT    Format sent into dxpreprocess.
                             Default: ${PREPROCESS_INPUT_FORMAT}
                             Try in this order: NV12, I420, BGR, RGB, AUTO.
      --conf-threshold V     Lower detection threshold in a temporary copy of
                             postprocess_config.json. Try 0.25 or 0.20.
      --nms-threshold V      Patch common NMS/IoU threshold keys.
      --patch-generic-threshold
                             Also patch generic keys named exactly "threshold".

Output:
      --sink NAME            Force fpsdisplaysink video-sink.
                             Examples: glimagesink, waylandsink, ximagesink,
                             kmssink, fakesink.
      --fakesink             No screen output, useful for console debug.
      --display-format FMT   Force display format after dxosd. Example: BGRx.

Logging:
      --quiet                Suppress console debug messages. Default.
      --verbose              Show GStreamer stderr.
      --log-file PATH        Write suppressed stderr to this file.
      --low-latency          Use leaky queues. May reduce recognition stability.
      --print-only           Print generated command and exit.
  -h, --help                 Show this help.

Recommended:
  $0 --pre-format NV12 --conf-threshold 0.25
  $0 --pre-format I420 --conf-threshold 0.25
  $0 --pre-format BGR  --conf-threshold 0.25
EOF
}

cleanup() {
    if [ -n "${TMP_POSTPROCESS_CONFIG:-}" ] && [ -f "$TMP_POSTPROCESS_CONFIG" ]; then
        rm -f "$TMP_POSTPROCESS_CONFIG"
    fi
}
trap cleanup EXIT

while [[ $# -gt 0 ]]; do
    case "$1" in
        -d|--device) UVC_DEVICE="$2"; shift 2 ;;
        --device=*) UVC_DEVICE="${1#*=}"; shift ;;
        --width) UVC_WIDTH="$2"; shift 2 ;;
        --width=*) UVC_WIDTH="${1#*=}"; shift ;;
        --height) UVC_HEIGHT="$2"; shift 2 ;;
        --height=*) UVC_HEIGHT="${1#*=}"; shift ;;
        --fps) UVC_FPS="$2"; shift 2 ;;
        --fps=*) UVC_FPS="${1#*=}"; shift ;;
        --format) UVC_FORMAT="$2"; shift 2 ;;
        --format=*) UVC_FORMAT="${1#*=}"; shift ;;
        --pre-format) PREPROCESS_INPUT_FORMAT="${2^^}"; shift 2 ;;
        --pre-format=*) PREPROCESS_INPUT_FORMAT="${1#*=}"; PREPROCESS_INPUT_FORMAT="${PREPROCESS_INPUT_FORMAT^^}"; shift ;;
        --conf-threshold) CONF_THRESHOLD="$2"; shift 2 ;;
        --conf-threshold=*) CONF_THRESHOLD="${1#*=}"; shift ;;
        --nms-threshold) NMS_THRESHOLD="$2"; shift 2 ;;
        --nms-threshold=*) NMS_THRESHOLD="${1#*=}"; shift ;;
        --patch-generic-threshold) PATCH_GENERIC_THRESHOLD=1; shift ;;
        --sink) VIDEO_SINK_ARGS="video-sink=$2 text-overlay=false"; shift 2 ;;
        --sink=*) VIDEO_SINK_ARGS="video-sink=${1#*=} text-overlay=false"; shift ;;
        --fakesink) VIDEO_SINK_ARGS="video-sink=fakesink text-overlay=false"; shift ;;
        --display-format) DISPLAY_CONVERT="videoconvert ! video/x-raw,format=$2"; shift 2 ;;
        --display-format=*) DISPLAY_CONVERT="videoconvert ! video/x-raw,format=${1#*=}"; shift ;;
        --quiet) QUIET=1; shift ;;
        --verbose) QUIET=0; shift ;;
        --log-file) LOG_FILE="$2"; shift 2 ;;
        --log-file=*) LOG_FILE="${1#*=}"; shift ;;
        --low-latency) LOW_LATENCY=1; shift ;;
        --print-only) PRINT_ONLY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[ERROR] Unknown option: $1"; usage; exit 1 ;;
    esac
done

if [ ! -e "$UVC_DEVICE" ]; then
    echo "[ERROR] UVC device not found: $UVC_DEVICE"
    echo "[INFO] Available video devices:"
    ls -al /dev/video* 2>/dev/null || true
    exit 1
fi

if [ "$(lsb_release -rs)" = "18.04" ] && [ -z "$VIDEO_SINK_ARGS" ]; then
    VIDEO_SINK_ARGS="video-sink=ximagesink"
fi

patch_postprocess_config() {
    local src="$1"
    local conf="$2"
    local nms="$3"
    local patch_generic="$4"

    TMP_POSTPROCESS_CONFIG="$(mktemp /tmp/dxstream_uvc_postprocess.XXXXXX.json)"
    cp "$src" "$TMP_POSTPROCESS_CONFIG"

    python3 - "$TMP_POSTPROCESS_CONFIG" "$conf" "$nms" "$patch_generic" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
conf_arg = sys.argv[2]
nms_arg = sys.argv[3]
patch_generic = sys.argv[4] == "1"

conf_value = None if conf_arg == "" else float(conf_arg)
nms_value = None if nms_arg == "" else float(nms_arg)

conf_keys = {
    "score_threshold", "score_thresh", "conf_threshold", "confidence_threshold",
    "object_threshold", "objectness_threshold", "prob_threshold",
    "class_threshold", "box_threshold", "detection_threshold",
}
nms_keys = {
    "nms_threshold", "nms_thresh", "iou_threshold", "nms_iou_threshold",
}

changed = []

def walk(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = str(k).lower()
            here = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (int, float)):
                if conf_value is not None and (key in conf_keys or (patch_generic and key == "threshold")):
                    obj[k] = conf_value
                    changed.append((here, v, conf_value))
                    continue
                if nms_value is not None and key in nms_keys:
                    obj[k] = nms_value
                    changed.append((here, v, nms_value))
                    continue
            walk(v, here)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            walk(v, f"{prefix}[{i}]")

data = json.loads(path.read_text())
walk(data)
path.write_text(json.dumps(data, indent=2))

if changed:
    print("[INFO] temporary postprocess threshold patch:")
    for key, old, new in changed:
        print(f"  {key}: {old} -> {new}")
else:
    print("[WARNING] no known threshold keys patched; inspect postprocess_config.json manually")
PY

    POSTPROCESS_CONFIG="$TMP_POSTPROCESS_CONFIG"
}

if [ -n "$CONF_THRESHOLD" ] || [ -n "$NMS_THRESHOLD" ]; then
    patch_postprocess_config "$POSTPROCESS_CONFIG_ORIG" "$CONF_THRESHOLD" "$NMS_THRESHOLD" "$PATCH_GENERIC_THRESHOLD"
fi

if [ "$LOW_LATENCY" -eq 1 ]; then
    QUEUE_IN="queue max-size-buffers=1 leaky=downstream"
    QUEUE_MID="queue max-size-buffers=1 leaky=downstream"
else
    # Quality mode: avoid dropping frames before/around inference.
    QUEUE_IN="queue max-size-buffers=4"
    QUEUE_MID="queue max-size-buffers=4"
fi

case "$PREPROCESS_INPUT_FORMAT" in
    AUTO)
        PRE_CONVERT_PIPE="videoconvert"
        ;;
    YUY2)
        PRE_CONVERT_PIPE="videoconvert ! video/x-raw,format=YUY2"
        ;;
    NV12|I420|BGR|RGB|BGRX|RGBX)
        PRE_CONVERT_PIPE="videoconvert ! video/x-raw,format=${PREPROCESS_INPUT_FORMAT}"
        ;;
    *)
        echo "[ERROR] Unsupported --pre-format: ${PREPROCESS_INPUT_FORMAT}"
        echo "[INFO] Use one of: NV12, I420, BGR, RGB, YUY2, AUTO"
        exit 1
        ;;
esac

mkdir -p "$LOG_DIR"
if [ -z "$LOG_FILE" ]; then
    LOG_FILE="${LOG_DIR}/run_UVC_$(date +%Y%m%d_%H%M%S).log"
fi

src_pipe="v4l2src device=${UVC_DEVICE} do-timestamp=true ! \
          video/x-raw,format=${UVC_FORMAT},width=${UVC_WIDTH},height=${UVC_HEIGHT},framerate=${UVC_FPS}/1 ! \
          ${QUEUE_IN} ! \
          ${PRE_CONVERT_PIPE} ! \
          ${QUEUE_IN}"

inference_pipe="dxpreprocess config-file-path=${PREPROCESS_CONFIG} ! ${QUEUE_MID} ! \
                dxinfer config-file-path=${INFER_CONFIG} ! ${QUEUE_MID} ! \
                dxpostprocess config-file-path=${POSTPROCESS_CONFIG} ! ${QUEUE_MID} ! \
                dxosd"

if [ "$QUIET" -eq 1 ]; then
    export GST_DEBUG=0
    export GST_DEBUG_NO_COLOR=1
    GST_LAUNCH="gst-launch-1.0 -q -e"
else
    GST_LAUNCH="gst-launch-1.0 -e"
fi

launch_cmd="${GST_LAUNCH} ${src_pipe} ! ${inference_pipe} ! ${DISPLAY_CONVERT} ! fpsdisplaysink silent=true sync=false ${VIDEO_SINK_ARGS}"

echo "[run_UVC] device=${UVC_DEVICE}, input=${UVC_FORMAT}/${UVC_WIDTH}x${UVC_HEIGHT}@${UVC_FPS}, pre-format=${PREPROCESS_INPUT_FORMAT}, conf=${CONF_THRESHOLD:-config-default}"
echo "[run_UVC] sink=${VIDEO_SINK_ARGS:-auto}, quiet=$([ "$QUIET" -eq 1 ] && echo on || echo off), log=${LOG_FILE}"

if [ "$PRINT_ONLY" -eq 1 ]; then
    echo "--------------------------------------------------"
    echo "${launch_cmd}"
    echo "--------------------------------------------------"
    exit 0
fi

if [ "$QUIET" -eq 1 ]; then
    set +e
    eval "${launch_cmd}" >/dev/null 2>"${LOG_FILE}"
    rc=$?
    set -e
    if [ "$rc" -ne 0 ]; then
        echo "[ERROR] pipeline failed: exit code ${rc}"
        echo "[INFO] log: ${LOG_FILE}"
        tail -n 60 "${LOG_FILE}" || true
        exit "$rc"
    fi
else
    eval "${launch_cmd}"
fi

exit 0
