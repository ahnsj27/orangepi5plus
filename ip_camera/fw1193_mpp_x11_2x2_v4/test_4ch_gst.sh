#!/bin/bash
set -e
export DISPLAY="${DISPLAY:-:0}"

gst-launch-1.0 -v \
  compositor name=mix background=black \
    sink_0::xpos=0 sink_0::ypos=0 sink_0::width=640 sink_0::height=360 \
    sink_1::xpos=640 sink_1::ypos=0 sink_1::width=640 sink_1::height=360 \
    sink_2::xpos=0 sink_2::ypos=360 sink_2::width=640 sink_2::height=360 \
    sink_3::xpos=640 sink_3::ypos=360 sink_3::width=640 sink_3::height=360 \
  ! video/x-raw,format=NV12,width=1280,height=720,framerate=30/1 \
  ! queue max-size-buffers=2 max-size-bytes=0 max-size-time=0 leaky=downstream \
  ! xvimagesink sync=false qos=false \
  rtspsrc location="rtsp://root:root@192.168.0.88:554/cam0_1" protocols=tcp latency=150 drop-on-latency=true \
  ! application/x-rtp,media=video,encoding-name=H264 ! rtph264depay ! h264parse config-interval=-1 \
  ! mppvideodec ! video/x-raw,format=NV12,framerate=30/1 \
  ! queue max-size-buffers=2 max-size-bytes=0 max-size-time=0 leaky=downstream ! mix.sink_0 \
  rtspsrc location="rtsp://root:root@192.168.0.204:554/cam0_1" protocols=tcp latency=150 drop-on-latency=true \
  ! application/x-rtp,media=video,encoding-name=H264 ! rtph264depay ! h264parse config-interval=-1 \
  ! mppvideodec ! video/x-raw,format=NV12,framerate=30/1 \
  ! queue max-size-buffers=2 max-size-bytes=0 max-size-time=0 leaky=downstream ! mix.sink_1 \
  rtspsrc location="rtsp://root:root@192.168.0.172:554/cam0_1" protocols=tcp latency=150 drop-on-latency=true \
  ! application/x-rtp,media=video,encoding-name=H264 ! rtph264depay ! h264parse config-interval=-1 \
  ! mppvideodec ! video/x-raw,format=NV12,framerate=30/1 \
  ! queue max-size-buffers=2 max-size-bytes=0 max-size-time=0 leaky=downstream ! mix.sink_2 \
  rtspsrc location="rtsp://root:root@192.168.0.173:554/cam0_1" protocols=tcp latency=150 drop-on-latency=true \
  ! application/x-rtp,media=video,encoding-name=H264 ! rtph264depay ! h264parse config-interval=-1 \
  ! mppvideodec ! video/x-raw,format=NV12,framerate=30/1 \
  ! queue max-size-buffers=2 max-size-bytes=0 max-size-time=0 leaky=downstream ! mix.sink_3
