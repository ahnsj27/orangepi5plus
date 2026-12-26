import pyrealsense2 as rs
import numpy as np
import cv2

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

pipeline.start(config)
align = rs.align(rs.stream.color)

try:
    while True:
        frames = pipeline.wait_for_frames()
        aligned = align.process(frames)

        depth_frame = aligned.get_depth_frame()
        color_frame = aligned.get_color_frame()

        if not depth_frame or not color_frame:
            continue

        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())

        depth_vis = cv2.convertScaleAbs(depth_image, alpha=0.03)
        depth_colormap = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)

        h, w = depth_image.shape
        cx, cy = w // 2, h // 2
        distance_m = depth_frame.get_distance(cx, cy)

        cv2.circle(color_image, (cx, cy), 5, (0, 255, 0), -1)
        cv2.putText(
            color_image,
            f"{distance_m:.2f} m",
            (cx + 10, cy - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        view = np.hstack((color_image, depth_colormap))
        cv2.imshow("OrangePi 5 Plus + RealSense D435", view)

        key = cv2.waitKey(1)
        if key == 27 or key == ord("q"):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()

