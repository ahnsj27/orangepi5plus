FW1193 MPP X11 2x2 viewer v6 low-load
========================================

Problem addressed
-----------------
The previous version counted decoder output buffers, so it could display
30 FPS even when software composition/display was falling behind.

This version:
- limits the composition/display path with videorate
- counts FPS after videorate
- uses smaller default output
- keeps Rockchip MPP hardware decoding
- uses one-frame leaky queues to minimize accumulated delay

Default mode
------------
Input stream     : normally 720x480 @ 30 FPS
Tile             : 360x240
Four-tile output : 720x480
Display FPS      : 15 FPS

Run
---
chmod +x fw1193_mpp_x11_2x2_v6_lowload.py
export DISPLAY=:0

python3 fw1193_mpp_x11_2x2_v6_lowload.py \
  --config cameras.txt \
  --tile-width 360 \
  --tile-height 240 \
  --display-fps 15 \
  --latency 150 \
  --font-size 12

More aggressive low-load mode
-----------------------------
python3 fw1193_mpp_x11_2x2_v6_lowload.py \
  --config cameras.txt \
  --tile-width 320 \
  --tile-height 180 \
  --display-fps 10 \
  --latency 100 \
  --font-size 11

Measure overlay cost
--------------------
python3 fw1193_mpp_x11_2x2_v6_lowload.py \
  --config cameras.txt \
  --tile-width 360 \
  --tile-height 240 \
  --display-fps 15 \
  --no-overlay

Overlay example
---------------
CAM3 | 192.168.0.172 | 15 FPS | 720x480 -> 360x240

Important
---------
videorate reduces the frames sent to compositor and xvimagesink, but the
camera and MPP decoder may still produce/decode 30 FPS.

For the lowest total load, configure the camera secondary/sub stream itself
to a lower resolution and frame rate, then set --path to that stream path.

No OpenCV, FFmpeg, avdec_h264, or decodebin fallback is used.


Runtime status
--------------
[DISPLAY] OUT:15fps | CAM1:15fps/... | CAM2:15fps/... | ...

OUT is counted after compositor and immediately before xvimagesink.
Per-camera FPS is counted after videorate and before compositor.


v6.1 fix
--------
Replaced unsupported Gst.PadProbeType.CAPS with EVENT_DOWNSTREAM and CAPS event parsing.
