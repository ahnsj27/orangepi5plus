RTSP 4-Camera 2x2 Full-Window Example v1.1.0

1. Copy run_RTSP_4CAM_FILE.sh and ip_camera_4ch.txt to:
   <dx_stream_root>/dx_stream/pipelines/rtsp/

2. Run:
   ./dx_stream/pipelines/rtsp/run_RTSP_4CAM_FILE.sh

The script automatically prefers xvimagesink, then glimagesink, and fills the
entire resized/maximized window using force-aspect-ratio=false.

To preserve the original 16:9 aspect ratio instead:
   ./dx_stream/pipelines/rtsp/run_RTSP_4CAM_FILE.sh --keep-aspect-ratio

To explicitly select a sink:
   ./dx_stream/pipelines/rtsp/run_RTSP_4CAM_FILE.sh --sink xvimagesink
