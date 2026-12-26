FW1193 4CH DX-M1 Viewer v2.4.0
================================

Main change
-----------
When the video window is resized or maximized, the 2x2 mosaic is scaled to fill
the whole window. The script uses xvimagesink with force-aspect-ratio=false.
If an existing desktop launcher requests ximagesink, the script automatically
switches to xvimagesink when available, or glimagesink as a fallback.

Preserved features
------------------
- CAM number, IP address and 640x360 at the top-left of each tile
- rendered / dropped / current / average FPS statistics
- DX-M1 YOLOv5S_PPU object detection
- 2x2 1280x720 processing mosaic

Install
-------
cd ~/nfs/deepx/dx-all-suite/dx-runtime/dx_stream
cp ~/Downloads/run_RTSP_FW1193_4CH_DX.sh ./dx_stream/pipelines/rtsp/
chmod +x ./dx_stream/pipelines/rtsp/run_RTSP_FW1193_4CH_DX.sh

Check
-----
./dx_stream/pipelines/rtsp/run_RTSP_FW1193_4CH_DX.sh --version
# Expected: 2.4.0

gst-inspect-1.0 xvimagesink

If xvimagesink is missing:
sudo apt update
sudo apt install -y gstreamer1.0-x

Run
---
./dx_stream/pipelines/rtsp/run_RTSP_FW1193_4CH_DX.sh \
  --sink ximagesink \
  --low-latency \
  --show-labels \
  --show-resolution

The existing desktop launcher can be used without modification.
Maximize the generated video window; the image will fill the window.

Keep the original 16:9 aspect ratio instead of filling the entire window:
./dx_stream/pipelines/rtsp/run_RTSP_FW1193_4CH_DX.sh \
  --low-latency \
  --show-labels \
  --show-resolution \
  --keep-aspect-ratio
