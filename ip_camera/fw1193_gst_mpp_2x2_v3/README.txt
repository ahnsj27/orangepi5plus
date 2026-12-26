FW1193-PEF strict MPP 2x2 viewer v3
======================================

Fix in v3
---------
Removed the incompatible output capsfilter after glvideomixer.
The output path is now:

    glvideomixer ! glimagesink

The 1280x720 canvas is determined by the four mixer sink pads:
- CAM1: xpos=0,   ypos=0,   width=640, height=360
- CAM2: xpos=640, ypos=0,   width=640, height=360
- CAM3: xpos=0,   ypos=360, width=640, height=360
- CAM4: xpos=640, ypos=360, width=640, height=360

No OpenCV, FFmpeg, avdec, or decodebin is used.

Run
---
python3 fw1193_gst_mpp_2x2_v3.py \
  --config cameras.txt \
  --tile-width 640 \
  --tile-height 360 \
  --latency 150

Debug run
---------
GST_DEBUG=2 python3 fw1193_gst_mpp_2x2_v3.py \
  --config cameras.txt \
  --tile-width 640 \
  --tile-height 360 \
  --latency 150 \
  --restart-sec 0 \
  --gst-debug-messages
