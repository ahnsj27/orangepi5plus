#!/bin/bash
set -euo pipefail

# run_RTSP_FW1193_4CH_DX.sh
# OrangePi 5 Plus / DEEPX DX-M1 / DX-Stream
# Four FW1193-PEF RTSP streams -> one DX-M1 inference chain -> 2x2 display

SCRIPT_VERSION="2.4.0"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${DX_STREAM_SRC_DIR:-$(dirname "$(dirname "$SCRIPT_DIR")")}"  # inner dx_stream directory
CAMERA_FILE="${CAMERA_FILE:-${SCRIPT_DIR}/fw1193_4cam_urls.txt}"

RTSP_USER="${RTSP_USER:-root}"
RTSP_PASSWORD="${RTSP_PASSWORD:-root}"
RTSP_PATH="${RTSP_PATH:-cam0_1}"
RTSP_TRANSPORT="${RTSP_TRANSPORT:-tcp}"
RTSP_LATENCY="${RTSP_LATENCY:-150}"
CODEC="${CODEC:-h264}"

TILE_WIDTH="${TILE_WIDTH:-640}"
TILE_HEIGHT="${TILE_HEIGHT:-360}"
OUTPUT_WIDTH="${OUTPUT_WIDTH:-1280}"
OUTPUT_HEIGHT="${OUTPUT_HEIGHT:-720}"
VIDEO_SINK="${VIDEO_SINK:-xvimagesink}"
REQUESTED_VIDEO_SINK="$VIDEO_SINK"

MODEL_NAME="${MODEL_NAME:-YoloV5S_PPU.dxnn}"
QUIET=0
PRINT_ONLY=0
BYPASS_INFER=0
USE_I420=0
LOW_LATENCY=0
SHOW_LABELS=0
SHOW_RESOLUTION=0
SHOW_FPS_STATS=1
FPS_UPDATE_INTERVAL=1000
FIT_WINDOW=1

usage() {
    cat <<USAGE
Usage:
  $0 [options]

Version:
  ${SCRIPT_VERSION}

Input:
  --camera-file FILE      Four RTSP URLs or four IP addresses.
                          Default: ${CAMERA_FILE}
  --user USER             Used when camera file contains IP only. Default: ${RTSP_USER}
  --password PASSWORD     Used when camera file contains IP only. Default: ${RTSP_PASSWORD}
  --path PATH             RTSP path used for IP-only lines. Default: ${RTSP_PATH}
  --codec h264|h265       Default: ${CODEC}
  --transport tcp|udp     Default: ${RTSP_TRANSPORT}
  --latency MS            rtspsrc latency. Default: ${RTSP_LATENCY}
  --low-latency           Set latency=80 and use small leaky queues
  --src-dir PATH          DX-Stream inner source directory. Default: ${SRC_DIR}

Display:
  --sink NAME             xvimagesink, ximagesink, glimagesink, waylandsink, ...
                          Default: ${VIDEO_SINK}
  --fit-window            Scale video to fill a resized/maximized window. Default
  --keep-aspect-ratio     Keep the 16:9 aspect ratio and allow black borders
  --tile-width N          Width of each camera tile. Default: ${TILE_WIDTH}
  --tile-height N         Height of each camera tile. Default: ${TILE_HEIGHT}
  --output-width N        Mosaic processing width. Default: ${OUTPUT_WIDTH}
  --output-height N       Mosaic processing height. Default: ${OUTPUT_HEIGHT}
  --show-labels           Overlay CAM number and IP/host on each tile
  --show-resolution       Append tile resolution to each tile label
  --show-fps-stats        Show rendered/dropped/current/average. Default
  --hide-fps-stats        Hide rendered/dropped/current/average
  --fps-update-interval N FPS statistics update interval in ms. Default: ${FPS_UPDATE_INTERVAL}
  --i420                  Force final output format to I420

Debug:
  --view-only             Build the 2x2 view without DEEPX inference
  --print-only            Print the generated gst-launch command and exit
  --quiet                 Run gst-launch-1.0 with -q
  --verbose               Normal GStreamer messages
  --version               Print script version
  -h, --help              Show this help

Examples:
  $0 --sink xvimagesink --low-latency --show-labels --show-resolution
  $0 --view-only --show-labels --show-resolution
  $0 --keep-aspect-ratio --show-labels --show-resolution
  $0 --print-only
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
        --transport|--protocols) RTSP_TRANSPORT="${2,,}"; shift 2 ;;
        --transport=*|--protocols=*) RTSP_TRANSPORT="${1#*=}"; RTSP_TRANSPORT="${RTSP_TRANSPORT,,}"; shift ;;
        --latency) RTSP_LATENCY="$2"; shift 2 ;;
        --latency=*) RTSP_LATENCY="${1#*=}"; shift ;;
        --low-latency) LOW_LATENCY=1; RTSP_LATENCY=80; shift ;;
        --src-dir) SRC_DIR="$2"; shift 2 ;;
        --src-dir=*) SRC_DIR="${1#*=}"; shift ;;
        --sink) VIDEO_SINK="$2"; REQUESTED_VIDEO_SINK="$2"; shift 2 ;;
        --sink=*) VIDEO_SINK="${1#*=}"; REQUESTED_VIDEO_SINK="$VIDEO_SINK"; shift ;;
        --fakesink) VIDEO_SINK="fakesink"; REQUESTED_VIDEO_SINK="fakesink"; shift ;;
        --fit-window|--stretch) FIT_WINDOW=1; shift ;;
        --keep-aspect-ratio|--no-fit-window) FIT_WINDOW=0; shift ;;
        --tile-width) TILE_WIDTH="$2"; shift 2 ;;
        --tile-width=*) TILE_WIDTH="${1#*=}"; shift ;;
        --tile-height) TILE_HEIGHT="$2"; shift 2 ;;
        --tile-height=*) TILE_HEIGHT="${1#*=}"; shift ;;
        --output-width) OUTPUT_WIDTH="$2"; shift 2 ;;
        --output-width=*) OUTPUT_WIDTH="${1#*=}"; shift ;;
        --output-height) OUTPUT_HEIGHT="$2"; shift 2 ;;
        --output-height=*) OUTPUT_HEIGHT="${1#*=}"; shift ;;
        --show-labels) SHOW_LABELS=1; shift ;;
        --hide-labels) SHOW_LABELS=0; shift ;;
        --show-resolution) SHOW_RESOLUTION=1; shift ;;
        --hide-resolution) SHOW_RESOLUTION=0; shift ;;
        --show-fps|--show-fps-stats) SHOW_FPS_STATS=1; shift ;;
        --hide-fps|--hide-fps-stats) SHOW_FPS_STATS=0; shift ;;
        --fps-update-interval) FPS_UPDATE_INTERVAL="$2"; shift 2 ;;
        --fps-update-interval=*) FPS_UPDATE_INTERVAL="${1#*=}"; shift ;;
        --i420) USE_I420=1; shift ;;
        --view-only|--bypass-infer) BYPASS_INFER=1; shift ;;
        --print-only) PRINT_ONLY=1; shift ;;
        --quiet) QUIET=1; shift ;;
        --verbose) QUIET=0; shift ;;
        --version) echo "$SCRIPT_VERSION"; exit 0 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[ERROR] Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

for value_name in RTSP_LATENCY TILE_WIDTH TILE_HEIGHT OUTPUT_WIDTH OUTPUT_HEIGHT FPS_UPDATE_INTERVAL; do
    value="${!value_name}"
    [[ "$value" =~ ^[0-9]+$ ]] || { echo "[ERROR] ${value_name} must be an integer: ${value}" >&2; exit 1; }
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
    *) echo "[ERROR] Unsupported codec: ${CODEC}. Use h264 or h265." >&2; exit 1 ;;
esac

SRC_DIR="$(cd "$SRC_DIR" 2>/dev/null && pwd || true)"
[[ -n "$SRC_DIR" && -d "$SRC_DIR" ]] || { echo "[ERROR] Invalid --src-dir: ${SRC_DIR}" >&2; exit 1; }
[[ -f "$CAMERA_FILE" ]] || { echo "[ERROR] Camera file not found: ${CAMERA_FILE}" >&2; exit 1; }

PREPROCESS_CONFIG="${SRC_DIR}/configs/YoloV5S_PPU/preprocess_config.json"
INFER_CONFIG="${SRC_DIR}/configs/YoloV5S_PPU/inference_config.json"
POSTPROCESS_CONFIG="${SRC_DIR}/configs/YoloV5S_PPU/postprocess_config.json"
MODEL_PATH="${SRC_DIR}/samples/models/${MODEL_NAME}"

mapfile -t CAMERA_LINES < <(
    sed -e 's/\r$//' -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' "$CAMERA_FILE" |
    awk 'NF && $1 !~ /^#/'
)

if [[ ${#CAMERA_LINES[@]} -ne 4 ]]; then
    echo "[ERROR] Camera file must contain exactly four active lines." >&2
    echo "[INFO] Found ${#CAMERA_LINES[@]} active line(s): ${CAMERA_FILE}" >&2
    exit 1
fi

normalize_rtsp_url() {
    local entry="$1"
    local clean_path="${RTSP_PATH#/}"
    if [[ "$entry" == rtsp://* || "$entry" == rtsps://* ]]; then
        printf '%s' "$entry"
    elif [[ "$entry" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]]; then
        printf 'rtsp://%s:%s@%s/%s' "$RTSP_USER" "$RTSP_PASSWORD" "$entry" "$clean_path"
    else
        echo "[ERROR] Invalid camera entry: ${entry}" >&2
        echo "        Use a full RTSP URL or an IPv4 address." >&2
        return 1
    fi
}

extract_host() {
    local url="$1"
    printf '%s' "$url" | sed -E 's#^[a-zA-Z]+://([^@/]+@)?([^/:]+).*#\2#'
}

redact_url() {
    local url="$1"
    printf '%s' "$url" | sed -E 's#(rtsp[s]?://[^:/@]+):[^@/]+@#\1:******@#'
}

URLS=()
LABELS=()
for entry in "${CAMERA_LINES[@]}"; do
    url="$(normalize_rtsp_url "$entry")"
    URLS+=("$url")
    LABELS+=("$(extract_host "$url")")
done

# ximagesink cannot scale a fixed 1280x720 caps stream reliably when its window is resized.
# For an existing launcher that still requests ximagesink, automatically select a scalable sink.
if [[ "$FIT_WINDOW" -eq 1 && "$VIDEO_SINK" == "ximagesink" ]] && command -v gst-inspect-1.0 >/dev/null 2>&1; then
    if gst-inspect-1.0 xvimagesink >/dev/null 2>&1; then
        VIDEO_SINK="xvimagesink"
    elif gst-inspect-1.0 glimagesink >/dev/null 2>&1; then
        VIDEO_SINK="glimagesink"
    fi
fi

# Build the child sink description used by fpsdisplaysink.
VIDEO_SINK_DESC="$VIDEO_SINK"
if [[ "$FIT_WINDOW" -eq 1 ]]; then
    case "$VIDEO_SINK" in
        xvimagesink|ximagesink|glimagesink)
            VIDEO_SINK_DESC="${VIDEO_SINK} force-aspect-ratio=false"
            ;;
    esac
else
    case "$VIDEO_SINK" in
        xvimagesink|ximagesink|glimagesink)
            VIDEO_SINK_DESC="${VIDEO_SINK} force-aspect-ratio=true"
            ;;
    esac
fi

if [[ "$PRINT_ONLY" -eq 0 ]]; then
    command -v gst-launch-1.0 >/dev/null 2>&1 || { echo "[ERROR] gst-launch-1.0 not found" >&2; exit 1; }

    required_plugins=(rtspsrc "$DEPAY" "$PARSER" decodebin queue compositor videoconvert "$VIDEO_SINK")
    if [[ "$SHOW_FPS_STATS" -eq 1 ]]; then
        required_plugins+=(fpsdisplaysink)
    fi
    if [[ "$BYPASS_INFER" -eq 0 ]]; then
        required_plugins+=(dxinputselector dxpreprocess dxinfer dxpostprocess dxosd dxoutputselector dxscale)
    else
        required_plugins+=(videoscale)
    fi
    if [[ "$SHOW_LABELS" -eq 1 || "$SHOW_RESOLUTION" -eq 1 ]]; then
        required_plugins+=(textoverlay)
    fi

    missing=()
    for plugin in "${required_plugins[@]}"; do
        gst-inspect-1.0 "$plugin" >/dev/null 2>&1 || missing+=("$plugin")
    done
    if [[ ${#missing[@]} -gt 0 ]]; then
        echo "[ERROR] Missing GStreamer element(s): ${missing[*]}" >&2
        echo "[INFO] For fit-to-window output install/check xvimagesink:" >&2
        echo "       sudo apt install -y gstreamer1.0-x" >&2
        exit 1
    fi

    if [[ "$BYPASS_INFER" -eq 0 ]]; then
        for cfg in "$PREPROCESS_CONFIG" "$INFER_CONFIG" "$POSTPROCESS_CONFIG"; do
            [[ -f "$cfg" ]] || { echo "[ERROR] Config not found: $cfg" >&2; exit 1; }
        done

        if [[ ! -f "$MODEL_PATH" ]]; then
            echo "[INFO] ${MODEL_NAME} not found. Running setup.sh..."
            if [[ -x "${SRC_DIR}/../setup.sh" ]]; then
                (cd "${SRC_DIR}/.." && ./setup.sh --model="${MODEL_NAME}")
            else
                echo "[ERROR] setup.sh not found: ${SRC_DIR}/../setup.sh" >&2
                exit 1
            fi
            [[ -f "$MODEL_PATH" ]] || { echo "[ERROR] Failed to prepare model: ${MODEL_PATH}" >&2; exit 1; }
        fi
    fi
fi

QUEUE_ARGS=(queue leaky=downstream max-size-buffers=2 max-size-bytes=0 max-size-time=0)
if [[ "$LOW_LATENCY" -eq 0 ]]; then
    QUEUE_ARGS=(queue max-size-buffers=3 max-size-bytes=0 max-size-time=0)
fi

GST_ARGS=(-e)
[[ "$QUIET" -eq 1 ]] && GST_ARGS=(-q -e)

build_tile_text() {
    local index="$1"
    local text=""

    if [[ "$SHOW_LABELS" -eq 1 ]]; then
        text="CAM$((index + 1)) ${LABELS[$index]}"
    fi
    if [[ "$SHOW_RESOLUTION" -eq 1 ]]; then
        if [[ -n "$text" ]]; then
            text+=" | ${TILE_WIDTH}x${TILE_HEIGHT}"
        else
            text="${TILE_WIDTH}x${TILE_HEIGHT}"
        fi
    fi
    printf '%s' "$text"
}

# Four RTSP input branches.
for i in 0 1 2 3; do
    GST_ARGS+=(
        rtspsrc "name=src${i}" "location=${URLS[$i]}" "protocols=${RTSP_TRANSPORT}"
        "latency=${RTSP_LATENCY}" drop-on-latency=true
        "src${i}." ! "$RTP_CAPS" ! "${QUEUE_ARGS[@]}" ! "$DEPAY" ! "$PARSER" !
        decodebin ! "${QUEUE_ARGS[@]}"
    )

    if [[ "$BYPASS_INFER" -eq 0 ]]; then
        GST_ARGS+=( ! "in.sink_${i}" )
    else
        GST_ARGS+=( ! videoscale ! "video/x-raw,width=${TILE_WIDTH},height=${TILE_HEIGHT}" )
        tile_text="$(build_tile_text "$i")"
        if [[ -n "$tile_text" ]]; then
            GST_ARGS+=( ! videoconvert ! textoverlay "text=${tile_text}" valignment=top halignment=left shaded-background=true )
        fi
        GST_ARGS+=( ! "comp.sink_${i}" )
    fi
done

if [[ "$BYPASS_INFER" -eq 0 ]]; then
    GST_ARGS+=(
        dxinputselector name=in !
        dxpreprocess "config-file-path=${PREPROCESS_CONFIG}" ! "${QUEUE_ARGS[@]}" !
        dxinfer "config-file-path=${INFER_CONFIG}" ! "${QUEUE_ARGS[@]}" !
        dxpostprocess "config-file-path=${POSTPROCESS_CONFIG}" ! "${QUEUE_ARGS[@]}" !
        dxosd ! dxoutputselector name=out
    )

    for i in 0 1 2 3; do
        GST_ARGS+=(
            "out.src_${i}" ! "${QUEUE_ARGS[@]}" !
            dxscale "width=${TILE_WIDTH}" "height=${TILE_HEIGHT}" ! "${QUEUE_ARGS[@]}"
        )
        tile_text="$(build_tile_text "$i")"
        if [[ -n "$tile_text" ]]; then
            GST_ARGS+=( ! videoconvert ! textoverlay "text=${tile_text}" valignment=top halignment=left shaded-background=true )
        fi
        GST_ARGS+=( ! "comp.sink_${i}" )
    done
fi

GST_ARGS+=(
    compositor name=comp background=black
    sink_0::xpos=0 sink_0::ypos=0
    "sink_1::xpos=${TILE_WIDTH}" sink_1::ypos=0
    "sink_2::xpos=0" "sink_2::ypos=${TILE_HEIGHT}"
    "sink_3::xpos=${TILE_WIDTH}" "sink_3::ypos=${TILE_HEIGHT}" !
    videoconvert
)

if [[ "$USE_I420" -eq 1 ]]; then
    GST_ARGS+=( ! "video/x-raw,format=I420,width=${OUTPUT_WIDTH},height=${OUTPUT_HEIGHT}" )
else
    GST_ARGS+=( ! "video/x-raw,width=${OUTPUT_WIDTH},height=${OUTPUT_HEIGHT}" )
fi

if [[ "$SHOW_FPS_STATS" -eq 1 ]]; then
    GST_ARGS+=(
        ! fpsdisplaysink
        text-overlay=true
        silent=false
        "fps-update-interval=${FPS_UPDATE_INTERVAL}"
        sync=false
        "video-sink=${VIDEO_SINK_DESC}"
    )
else
    GST_ARGS+=( ! "$VIDEO_SINK" )
    if [[ "$FIT_WINDOW" -eq 1 ]]; then
        case "$VIDEO_SINK" in
            xvimagesink|ximagesink|glimagesink)
                GST_ARGS+=( force-aspect-ratio=false )
                ;;
        esac
    fi
    GST_ARGS+=( sync=false )
fi

printf '[INFO] Script version   : %s\n' "$SCRIPT_VERSION"
printf '[INFO] DX-Stream source : %s\n' "$SRC_DIR"
printf '[INFO] Camera file      : %s\n' "$CAMERA_FILE"
printf '[INFO] Mode             : %s\n' "$([[ "$BYPASS_INFER" -eq 1 ]] && echo '2x2 view only' || echo 'DX-M1 object detection')"
printf '[INFO] Layout           : 2x2, each %sx%s, processing output %sx%s\n' "$TILE_WIDTH" "$TILE_HEIGHT" "$OUTPUT_WIDTH" "$OUTPUT_HEIGHT"
printf '[INFO] Overlay          : labels=%s resolution=%s fps-stats=%s\n' \
    "$([[ "$SHOW_LABELS" -eq 1 ]] && echo on || echo off)" \
    "$([[ "$SHOW_RESOLUTION" -eq 1 ]] && echo on || echo off)" \
    "$([[ "$SHOW_FPS_STATS" -eq 1 ]] && echo on || echo off)"
printf '[INFO] Window scaling   : %s\n' "$([[ "$FIT_WINDOW" -eq 1 ]] && echo 'fill maximized window' || echo 'keep aspect ratio')"
printf '[INFO] Sink requested   : %s\n' "$REQUESTED_VIDEO_SINK"
printf '[INFO] Sink effective   : %s\n' "$VIDEO_SINK_DESC"
printf '[INFO] RTSP             : codec=%s transport=%s latency=%sms\n' "$CODEC" "$RTSP_TRANSPORT" "$RTSP_LATENCY"
for i in 0 1 2 3; do
    printf '[INFO] CAM%d             : %s\n' "$((i + 1))" "$(redact_url "${URLS[$i]}")"
done

printf '%s\n' '--------------------------------------------------'
printf 'gst-launch-1.0'
for arg in "${GST_ARGS[@]}"; do
    redacted_arg="$(redact_url "$arg")"
    printf ' %q' "$redacted_arg"
done
printf '\n'
printf '%s\n' '--------------------------------------------------'

if [[ "$PRINT_ONLY" -eq 1 ]]; then
    exit 0
fi

exec gst-launch-1.0 "${GST_ARGS[@]}"
