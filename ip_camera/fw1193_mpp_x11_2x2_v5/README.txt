FW1193-PEF 4-channel MPP X11 viewer v5
=========================================

Features
--------
- Four RTSP H.264 streams
- Four mppvideodec hardware decoder instances
- 2x2 output using GStreamer compositor
- X11 output using xvimagesink
- Per-camera overlay:
    CAMERA NAME | IP ADDRESS | FPS | INPUT RESOLUTION
- No OpenCV
- No FFmpeg
- No avdec_h264 or decodebin fallback

Install/check
-------------
gst-inspect-1.0 mppvideodec
gst-inspect-1.0 textoverlay
gst-inspect-1.0 compositor
gst-inspect-1.0 xvimagesink

Run
---
chmod +x fw1193_mpp_x11_2x2_v5.py
export DISPLAY=:0

python3 fw1193_mpp_x11_2x2_v5.py     --config cameras.txt     --tile-width 640     --tile-height 360     --fps 30     --latency 150     --font-size 18

Example overlay
---------------
CAM3 | 192.168.0.172 | 30 FPS | 720x480

Verification
------------
PID=$(pgrep -n -f fw1193_mpp_x11_2x2_v5.py)

grep -Ei 'gstmpp|rockchip.*mpp|libmpp' /proc/$PID/maps     | awk '{print $NF}' | sort -u

grep -Ei 'gstlibav|libavcodec|avdec' /proc/$PID/maps     | awk '{print $NF}' | sort -u

The first command should show Rockchip MPP libraries.
The second command should print nothing.
