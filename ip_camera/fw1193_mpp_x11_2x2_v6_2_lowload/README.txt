FW1193 MPP X11 2x2 viewer v6.2 low-load
==========================================

New option
----------
Select the camera RTSP stream using:

    --stream cam0_1
    --stream cam0_2

cam0_1 example
--------------
python3 fw1193_mpp_x11_2x2_v6_2_lowload.py \
  --config cameras.txt \
  --stream cam0_1 \
  --tile-width 360 \
  --tile-height 240 \
  --display-fps 15 \
  --latency 150 \
  --font-size 12

cam0_2 example
--------------
python3 fw1193_mpp_x11_2x2_v6_2_lowload.py \
  --config cameras.txt \
  --stream cam0_2 \
  --tile-width 360 \
  --tile-height 240 \
  --display-fps 15 \
  --latency 150 \
  --font-size 12

Custom path override
--------------------
The --path option overrides --stream:

python3 fw1193_mpp_x11_2x2_v6_2_lowload.py \
  --config cameras.txt \
  --path /custom_stream_path

Pipeline
--------
RTSP H.264 x4
  -> mppvideodec x4
  -> videorate
  -> optional textoverlay
  -> compositor
  -> xvimagesink

No OpenCV, FFmpeg, avdec_h264, or decodebin fallback is used.
