DEEPX DX-M1 + OrangePi 5 Plus + FW1193-PEF 4CH Demo
====================================================

Files
-----
1. run_RTSP_FW1193_4CH_DX.sh
   Four RTSP inputs -> one DX-M1 inference chain -> 2x2 mosaic.

2. fw1193_4cam_urls.txt
   Camera address file. One full RTSP URL or one IPv4 address per line.

3. run_demo_gui_4cam.py
   Copy of run_demo_gui.py with menu item "e" added for this demo.

Recommended locations
---------------------
Assuming the GUI/root directory is:
  ~/nfs/deepx/dx-all-suite/dx-runtime/dx_stream

Copy the files as follows:

  cd ~/nfs/deepx/dx-all-suite/dx-runtime/dx_stream

  cp run_RTSP_FW1193_4CH_DX.sh \
     dx_stream/pipelines/rtsp/run_RTSP_FW1193_4CH_DX.sh

  cp fw1193_4cam_urls.txt \
     dx_stream/pipelines/rtsp/fw1193_4cam_urls.txt

  chmod +x dx_stream/pipelines/rtsp/run_RTSP_FW1193_4CH_DX.sh

Camera file
-----------
Default IP-only example:
  192.168.0.88
  192.168.0.89
  192.168.0.172
  192.168.0.173

The default account/path used for IP-only entries is:
  user     : root
  password : root
  path     : cam0_1

A full RTSP URL can also be used:
  rtsp://root:root@192.168.0.88/cam0_1

Run sequence
------------
1. First verify only the four RTSP streams:

  cd ~/nfs/deepx/dx-all-suite/dx-runtime/dx_stream
  ./dx_stream/pipelines/rtsp/run_RTSP_FW1193_4CH_DX.sh \
    --view-only \
    --sink ximagesink \
    --low-latency \
    --show-labels

2. Run DX-M1 object detection:

  ./dx_stream/pipelines/rtsp/run_RTSP_FW1193_4CH_DX.sh \
    --sink ximagesink \
    --low-latency \
    --tile-width 640 \
    --tile-height 360 \
    --show-labels

3. Print the generated GStreamer pipeline without running it:

  ./dx_stream/pipelines/rtsp/run_RTSP_FW1193_4CH_DX.sh --print-only

GUI integration
---------------
The supplied run_demo_gui_4cam.py already includes this entry:

  e: FW1193-PEF 4CH 2x2 Object Detection

To replace the original GUI while keeping a backup:

  cd ~/nfs/deepx/dx-all-suite/dx-runtime/dx_stream
  cp -a run_demo_gui.py run_demo_gui.py.bak
  cp run_demo_gui_4cam.py run_demo_gui.py
  chmod +x run_demo_gui.py
  python3 ./run_demo_gui.py

Useful checks
-------------
  gst-inspect-1.0 dxinputselector
  gst-inspect-1.0 dxoutputselector
  gst-inspect-1.0 dxpreprocess
  gst-inspect-1.0 dxinfer
  gst-inspect-1.0 dxpostprocess
  gst-inspect-1.0 dxosd
  gst-inspect-1.0 dxscale

If display does not appear with ximagesink, try:
  --sink autovideosink

If RTSP is unstable, first remove --low-latency or set:
  --latency 200

Notes
-----
- The script intentionally does not force an MPP decoder. It uses decodebin,
  matching the supplied working single-camera script.
- The H.264/H.265 RTP caps filter prevents the FW1193 ONVIF metadata RTP stream
  from being linked as video.
- fpsdisplaysink shows the combined output FPS. --show-labels adds camera/IP text.
