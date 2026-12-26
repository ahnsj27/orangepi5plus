FW1193 4CH DX-M1 viewer v2.3.0

Changes:
- CAM/IP and tile resolution overlay moved to top-left of each tile.
- Final output resolution overlay moved to top-right.
- FPS overlay and FPS-related options removed.

Run:
./run_RTSP_FW1193_4CH_DX.sh \
  --sink ximagesink \
  --low-latency \
  --show-labels \
  --show-resolution
