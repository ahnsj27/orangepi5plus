import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

pipeline.start(config)

try:
    for _ in range(100):
        frames = pipeline.wait_for_frames()
        depth = frames.get_depth_frame()
        if not depth:
            continue

        w = depth.get_width()
        h = depth.get_height()
        d = depth.get_distance(w // 2, h // 2)

        print(f"center depth: {d:.3f} m")

finally:
    pipeline.stop()

