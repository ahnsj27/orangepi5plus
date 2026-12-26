import time
import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

pipeline.start(config)

try:
    while True:
        frames = pipeline.wait_for_frames()
        depth = frames.get_depth_frame()
        if not depth:
            continue

        w = depth.get_width()
        h = depth.get_height()

        points = {
            "left": (w // 4, h // 2),
            "center": (w // 2, h // 2),
            "right": (w * 3 // 4, h // 2),
        }

        values = []
        for name, (x, y) in points.items():
            d = depth.get_distance(x, y)
            values.append(f"{name}: {d:.3f} m")

        print(" | ".join(values))
        time.sleep(0.2)

finally:
    pipeline.stop()

