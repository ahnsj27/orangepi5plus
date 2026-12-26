FW1193-PEF RTSP 2x2 Viewer
============================

Files
-----
- fw1193_rtsp_2x2.py
- cameras.txt

Default RTSP URL
----------------
rtsp://root:root@<IP>:554/cam0_1

Install/check
-------------
sudo apt update
sudo apt install -y \
  python3-opencv python3-numpy \
  gstreamer1.0-tools \
  gstreamer1.0-plugins-base \
  gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad \
  gstreamer1.0-plugins-ugly \
  gstreamer1.0-libav

Check OpenCV GStreamer support:
python3 -c "import cv2; print(cv2.getBuildInformation())" | grep -i gstreamer

Check RK3588 MPP decoder:
gst-inspect-1.0 mppvideodec

Run
---
chmod +x fw1193_rtsp_2x2.py

./fw1193_rtsp_2x2.py \
  --config cameras.txt \
  --backend auto \
  --decoder auto \
  --tile-width 640 \
  --tile-height 360 \
  --latency 120

Fullscreen:
./fw1193_rtsp_2x2.py --config cameras.txt --fullscreen

Force GStreamer + MPP:
./fw1193_rtsp_2x2.py \
  --config cameras.txt \
  --backend gstreamer \
  --decoder mpp

Different credentials/path:
./fw1193_rtsp_2x2.py \
  --config cameras.txt \
  --username root \
  --password root \
  --path /cam0_1

Controls
--------
q or ESC : quit
f        : toggle fullscreen
