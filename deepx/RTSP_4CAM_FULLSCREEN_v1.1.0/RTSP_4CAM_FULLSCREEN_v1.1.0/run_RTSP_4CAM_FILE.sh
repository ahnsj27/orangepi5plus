#!/bin/bash
set -euo pipefail

# OrangePi 5 Plus / DEEPX DX-M1
# Four IP cameras from a text file -> one DX-M1 inference chain -> 2x2 display

SCRIPT_VERSION="1.1.0"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${DX_STREAM_SRC_DIR:-$(dirname "$(dirname "$SCRIPT_DIR")")}" 
CAMERA_FILE="${CAMERA_FILE:-${SCRIPT_DIR}/ip_camera_4ch.txt}"

OUTPUT_WIDTH="${OUTPUT_WIDTH:-1280}"
OUTPUT_HEIGHT="${OUTPUT_HEIGHT:-720}"
TILE_WIDTH="${TILE_WIDTH:-640}"
TILE_HEIGHT="${TILE_HEIGHT:-360}"

RTSP_USER="${RTSP_USER:-root}"
RTSP_PASSWORD="${RTSP_PASSWORD:-root}"
RTSP_PATH="${RTSP_PATH:-cam0_1}"
RTSP_TRANSPORT="${RTSP_TRANSPORT:-tcp}"
RTSP_LATENCY="${RTSP_LATENCY:-150}"
CODEC="${CODEC:-h264}"
VIDEO_SINK="${VIDEO_SINK:-auto}"
KEEP_ASPECT_RATIO=0

MODEL_NAME="${MODEL_NAME:-YoloV5S_PPU.dxnn}"
QUIET=0
PRINT_ONLY=0
USE_I420=0

usage() {
    cat <<USAGE
Usage:
  $0 [options]

Input:
  --camera-file FILE      Four IP addresses or four full RTSP URLs.
                          Default: ${CAMERA_FILE}
  --user USER             RTSP user for IP-only entries. Default: ${RTSP_USER}
  --password PASSWORD     RTSP password for IP-only entries. Default: ${RTSP_PASSWORD}
  --path PATH             RTSP path for IP-only entries. Default: ${RTSP_PATH}
  --codec h264|h265       RTSP video codec. Default: ${CODEC}
  --transport tcp|udp     RTSP transport. Default: ${RTSP_TRANSPORT}
  --latency MS            RTSP latency. Default: ${RTSP_LATENCY}

Display:
  --sink NAME             auto, xvimagesink, glimagesink, ximagesink, ...
                          Default: ${VIDEO_SINK}
  --keep-aspect-ratio     Preserve 16:9 ratio when the window is resized.
                          Default: fill the entire maximized window
  --tile-width N          Width of one tile. Default: ${TILE_WIDTH}
  --tile-height N         Height of one tile. Default: ${TILE_HEIGHT}
  --output-width N        Final output width. Default: ${OUTPUT_WIDTH}
  --output-height N       Final output height. Default: ${OUTPUT_HEIGHT}
  --i420                  Force final output to I420

Debug:
  --src-dir PATH          DX-Stream inner source directory. Default: ${SRC_DIR}
  --print-only            Print the generated pipeline and exit
  --quiet                 Run gst-launch-1.0 with -q
  --version               Print script version
  -h, --help              Show this help

Camera file examples:
  192.168.0.88
  rtsp://root:root@192.168.0.88/cam0_1
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --camera-file) CAMERA_FILE="$2"; shift 2 ;;
        --camera-file=*) CAMERA_FILE="${1#*=}"; shift ;;
        --user) RTSP_USER="$2"; shift 2 ;;
        --user=*) RTSP_USER="${1#*=}"; shift ;;
        --password) RTSP_PASSWORD="$2"; shift 2 ;;
        --password=*) RTSP_PASSWORD="${1#*=}"; shift ;;
        --path) RTSP_PATH="$2"; shift 2 ;;
        --path=*) RTSP_PATH="${1#*=}"; shift ;;
        --codec) CODEC="${2,,}"; shift 2 ;;
        --codec=*) CODEC="${1#*=}"; CODEC="${CODEC,,}"; shift ;;
        --transport) RTSP_TRANSPORT="${2,,}"; shift 2 ;;
        --transport=*) RTSP_TRANSPORT="${1#*=}"; RTSP_TRANSPORT="${RTSP_TRANSPORT,,}"; shift ;;
        --latency) RTSP_LATENCY="$2"; shift 2 ;;
        --latency=*) RTSP_LATENCY="${1#*=}"; shift ;;
        --sink) VIDEO_SINK="$2"; shift 2 ;;
        --sink=*) VIDEO_SINK="${1#*=}"; shift ;;
        --keep-aspect-ratio) KEEP_ASPECT_RATIO=1; shift ;;
        --tile-width) TILE_WIDTH="$2"; shift 2 ;;
        --tile-width=*) TILE_WIDTH="${1#*=}"; shift ;;
        --tile-height) TILE_HEIGHT="$2"; shift 2 ;;
        --tile-height=*) TILE_HEIGHT="${1#*=}"; shift ;;
        --output-width) OUTPUT_WIDTH="$2"; shift 2 ;;
        --output-width=*) OUTPUT_WIDTH="${1#*=}"; shift ;;
        --output-height) OUTPUT_HEIGHT="$2"; shift 2 ;;
        --output-height=*) OUTPUT_HEIGHT="${1#*=}"; shift ;;
        --src-dir) SRC_DIR="$2"; shift 2 ;;
        --src-dir=*) SRC_DIR="${1#*=}"; shift ;;
        --i420) USE_I420=1; shift ;;
        --print-only) PRINT_ONLY=1; shift ;;
        --quiet) QUIET=1; shift ;;
        --version) echo "$SCRIPT_VERSION"; exit 0 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[ERROR] Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

for value_name in RTSP_LATENCY TILE_WIDTH TILE_HEIGHT OUTPUT_WIDTH OUTPUT_HEIGHT; do
    value="${!value_name}"
    [[ "$value" =~ ^[0-9]+$ ]] || {
        echo "[ERROR] ${value_name} must be an integer: ${value}" >&2
        exit 1
    }
done

case "$RTSP_TRANSPORT" in
    tcp|udp) ;;
    *) echo "[ERROR] Unsupported transport: ${RTSP_TRANSPORT}" >&2; exit 1 ;;
esac

case "$CODEC" in
    h264)
        RTP_CAPS="application/x-rtp,media=video,encoding-name=H264"
        DEPAY="rtph264depay"
        PARSER="h264parse"
        ;;
    h265)
        RTP_CAPS="application/x-rtp,media=video,encoding-name=H265"
        DEPAY="rtph265depay"
        PARSER="h265parse"
        ;;
    *) echo "[ERROR] Unsupported codec: ${CODEC}" >&2; exit 1 ;;
esac

SRC_DIR="$(cd "$SRC_DIR" 2>/dev/null && pwd || true)"
[[ -n "$SRC_DIR" && -d "$SRC_DIR" ]] || {
    echo "[ERROR] Invalid DX-Stream source directory: ${SRC_DIR}" >&2
    exit 1
}
[[ -f "$CAMERA_FILE" ]] || {
    echo "[ERROR] Camera file not found: ${CAMERA_FILE}" >&2
    exit 1
}

mapfile -t CAMERA_LINES < <(
    sed -e 's/\r$//' -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' "$CAMERA_FILE" |
    awk 'NF && $1 !~ /^#/'
)

if [[ ${#CAMERA_LINES[@]} -ne 4 ]]; then
    echo "[ERROR] Camera file must contain exactly four active lines." >&2
    echo "[INFO] Found ${#CAMERA_LINES[@]} line(s): ${CAMERA_FILE}" >&2
    exit 1
fi

normalize_rtsp_url() {
    local entry="$1"
    local clean_path="${RTSP_PATH#/}"

    if [[ "$entry" == rtsp://* || "$entry" == rtsps://* ]]; then
        printf '%s' "$entry"
    elif [[ "$entry" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]]; then
        printf 'rtsp://%s:%s@%s/%s' \
            "$RTSP_USER" "$RTSP_PASSWORD" "$entry" "$clean_path"
    else
        echo "[ERROR] Invalid camera entry: ${entry}" >&2
        echo "        Use an IPv4 address or a full RTSP URL." >&2
        return 1
    fi
}

redact_url() {
    printf '%s' "$1" | sed -E 's#(rtsp[s]?://[^:/@]+):[^@/]+@#\1:******@#'
}

URLS=()
for entry in "${CAMERA_LINES[@]}"; do
    URLS+=("$(normalize_rtsp_url "$entry")")
done

# Select a video sink that scales when its window is resized.
# xvimagesink is preferred on the OrangePi X11 desktop. glimagesink is the
# second choice. ximagesink remains as a compatibility fallback.
REQUESTED_VIDEO_SINK="$VIDEO_SINK"
select_video_sink() {
    local requested="$1"

    if [[ "$requested" != "auto" && "$requested" != "ximagesink" ]]; then
        printf '%s' "$requested"
        return
    fi

    if command -v gst-inspect-1.0 >/dev/null 2>&1; then
        if gst-inspect-1.0 xvimagesink >/dev/null 2>&1; then
            printf '%s' 'xvimagesink'
            return
        fi
        if gst-inspect-1.0 glimagesink >/dev/null 2>&1; then
            printf '%s' 'glimagesink'
            return
        fi
    fi

    # Use xvimagesink for --print-only output when plugin discovery is not
    # available. Normal execution checks the selected plugin before launch.
    if [[ "$requested" == "auto" ]]; then
        printf '%s' 'xvimagesink'
    else
        printf '%s' 'ximagesink'
    fi
}

EFFECTIVE_VIDEO_SINK="$(select_video_sink "$VIDEO_SINK")"
VIDEO_SINK_SPEC="$EFFECTIVE_VIDEO_SINK"

case "$EFFECTIVE_VIDEO_SINK" in
    xvimagesink|glimagesink|ximagesink)
        if [[ "$KEEP_ASPECT_RATIO" -eq 1 ]]; then
            VIDEO_SINK_SPEC="${EFFECTIVE_VIDEO_SINK} force-aspect-ratio=true"
        else
            VIDEO_SINK_SPEC="${EFFECTIVE_VIDEO_SINK} force-aspect-ratio=false"
        fi
        ;;
esac

PREPROCESS_CONFIG="${SRC_DIR}/configs/YoloV5S_PPU/preprocess_config.json"
INFER_CONFIG="${SRC_DIR}/configs/YoloV5S_PPU/inference_config.json"
POSTPROCESS_CONFIG="${SRC_DIR}/configs/YoloV5S_PPU/postprocess_config.json"
MODEL_PATH="${SRC_DIR}/samples/models/${MODEL_NAME}"

if [[ "$PRINT_ONLY" -eq 0 ]]; then
    command -v gst-launch-1.0 >/dev/null 2>&1 || {
        echo "[ERROR] gst-launch-1.0 not found" >&2
        exit 1
    }

    required_plugins=(
        rtspsrc "$DEPAY" "$PARSER" decodebin queue
        dxinputselector dxpreprocess dxinfer dxpostprocess dxosd
        dxoutputselector dxscale compositor videoconvert fpsdisplaysink
        "$EFFECTIVE_VIDEO_SINK"
    )
    for plugin in "${required_plugins[@]}"; do
        gst-inspect-1.0 "$plugin" >/dev/null 2>&1 || {
            echo "[ERROR] Missing GStreamer element: ${plugin}" >&2
            exit 1
        }
    done

    for cfg in "$PREPROCESS_CONFIG" "$INFER_CONFIG" "$POSTPROCESS_CONFIG"; do
        [[ -f "$cfg" ]] || {
            echo "[ERROR] Config not found: ${cfg}" >&2
            exit 1
        }
    done

    if [[ ! -f "$MODEL_PATH" ]]; then
        echo "[INFO] ${MODEL_NAME} not found. Downloading..."
        if [[ -x "${SRC_DIR}/../setup.sh" ]]; then
            (cd "${SRC_DIR}/.." && ./setup.sh --model="${MODEL_NAME}")
        else
            echo "[ERROR] setup.sh not found: ${SRC_DIR}/../setup.sh" >&2
            exit 1
        fi
        [[ -f "$MODEL_PATH" ]] || {
            echo "[ERROR] Failed to prepare model: ${MODEL_PATH}" >&2
            exit 1
        }
    fi
fi

GST_ARGS=(-e)
[[ "$QUIET" -eq 1 ]] && GST_ARGS=(-q -e)

# Four RTSP branches. The RTP caps restrict rtspsrc to the video stream and
# prevent an ONVIF metadata RTP stream from being linked as video.
for i in 0 1 2 3; do
    GST_ARGS+=(
        rtspsrc "name=src${i}" "location=${URLS[$i]}"
        "protocols=${RTSP_TRANSPORT}" "latency=${RTSP_LATENCY}"
        drop-on-latency=true
        "src${i}." ! "$RTP_CAPS" !
        queue leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
        "$DEPAY" ! "$PARSER" ! decodebin !
        queue leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
        "in.sink_${i}"
    )
done

GST_ARGS+=(
    dxinputselector name=in !
    dxpreprocess "config-file-path=${PREPROCESS_CONFIG}" !
    queue max-size-buffers=2 !
    dxinfer "config-file-path=${INFER_CONFIG}" !
    queue max-size-buffers=2 !
    dxpostprocess "config-file-path=${POSTPROCESS_CONFIG}" !
    queue max-size-buffers=2 !
    dxosd ! dxoutputselector name=out
)

for i in 0 1 2 3; do
    GST_ARGS+=(
        "out.src_${i}" !
        queue leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
        dxscale "width=${TILE_WIDTH}" "height=${TILE_HEIGHT}" !
        queue leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0 !
        "comp.sink_${i}"
    )
done

GST_ARGS+=(
    compositor name=comp background=black
    sink_0::xpos=0 sink_0::ypos=0
    "sink_1::xpos=${TILE_WIDTH}" sink_1::ypos=0
    sink_2::xpos=0 "sink_2::ypos=${TILE_HEIGHT}"
    "sink_3::xpos=${TILE_WIDTH}" "sink_3::ypos=${TILE_HEIGHT}" !
    videoconvert
)

if [[ "$USE_I420" -eq 1 ]]; then
    GST_ARGS+=( ! "video/x-raw,format=I420,width=${OUTPUT_WIDTH},height=${OUTPUT_HEIGHT}" )
else
    GST_ARGS+=( ! "video/x-raw,width=${OUTPUT_WIDTH},height=${OUTPUT_HEIGHT}" )
fi

GST_ARGS+=(
    ! fpsdisplaysink text-overlay=true silent=false
    fps-update-interval=1000 sync=false "video-sink=${VIDEO_SINK_SPEC}"
)

echo "[INFO] Script version   : ${SCRIPT_VERSION}"
echo "[INFO] DX-Stream source : ${SRC_DIR}"
echo "[INFO] Camera file      : ${CAMERA_FILE}"
echo "[INFO] Layout           : 2x2, tile=${TILE_WIDTH}x${TILE_HEIGHT}, output=${OUTPUT_WIDTH}x${OUTPUT_HEIGHT}"
echo "[INFO] RTSP             : codec=${CODEC}, transport=${RTSP_TRANSPORT}, latency=${RTSP_LATENCY}ms"
echo "[INFO] Sink requested   : ${REQUESTED_VIDEO_SINK}"
echo "[INFO] Sink effective   : ${VIDEO_SINK_SPEC}"
if [[ "$KEEP_ASPECT_RATIO" -eq 1 ]]; then
    echo "[INFO] Window scaling   : keep 16:9 aspect ratio"
else
    echo "[INFO] Window scaling   : fill the entire resized/maximized window"
fi
for i in 0 1 2 3; do
    echo "[INFO] CAM$((i + 1))             : $(redact_url "${URLS[$i]}")"
done

echo "--------------------------------------------------"
printf 'gst-launch-1.0'
for arg in "${GST_ARGS[@]}"; do
    printf ' %q' "$(redact_url "$arg")"
done
printf '\n'
echo "--------------------------------------------------"

if [[ "$PRINT_ONLY" -eq 1 ]]; then
    exit 0
fi

exec gst-launch-1.0 "${GST_ARGS[@]}"
