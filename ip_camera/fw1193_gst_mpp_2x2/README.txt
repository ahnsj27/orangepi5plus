FW1193-PEF strict MPP 2x2 viewer
===================================

This version does not use OpenCV or FFmpeg.

Pipeline
--------
RTSP
 -> rtph264depay / rtph265depay
 -> parser
 -> mppvideodec
 -> NV12
 -> glupload
 -> glcolorconvert
 -> glvideomixer
 -> glimagesink

Install
-------
sudo apt update
sudo apt install -y \
  python3-gi \
  gir1.2-gstreamer-1.0 \
  gir1.2-gst-plugins-base-1.0 \
  gstreamer1.0-tools \
  gstreamer1.0-plugins-base \
  gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad \
  gstreamer1.0-gl

Verify
------
gst-inspect-1.0 mppvideodec
gst-inspect-1.0 glvideomixer
gst-inspect-1.0 glupload
gst-inspect-1.0 glimagesink

Run
---
chmod +x fw1193_gst_mpp_2x2.py

python3 fw1193_gst_mpp_2x2.py \
  --config cameras.txt \
  --codec h264 \
  --tile-width 640 \
  --tile-height 360 \
  --latency 150

Stop with Ctrl+C.

H.265
-----
Change the third field in cameras.txt to h265:

CAM1,192.168.0.88,h265

or use a global default when the config only contains IP addresses:

python3 fw1193_gst_mpp_2x2.py \
  --config cameras.txt \
  --codec h265

Strict operation
----------------
If mppvideodec or the OpenGL pipeline fails, the program reports an
error and restarts the same hardware pipeline. It never switches to
avdec_h264, avdec_h265, decodebin, OpenCV FFmpeg, or CAP_FFMPEG.
