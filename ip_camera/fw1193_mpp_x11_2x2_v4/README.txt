FW1193-PEF 4-channel MPP X11 viewer v4

1. Direct GStreamer test
   chmod +x test_4ch_gst.sh
   ./test_4ch_gst.sh

2. Python viewer
   chmod +x fw1193_mpp_x11_2x2_v4.py

   python3 fw1193_mpp_x11_2x2_v4.py \
       --config cameras.txt \
       --tile-width 640 \
       --tile-height 360 \
       --fps 30 \
       --latency 150

Pipeline:
RTSP H264 x4 -> mppvideodec x4 -> NV12 -> compositor -> xvimagesink

No OpenCV, FFmpeg, avdec_h264, or decodebin fallback is used.
