#!/usr/bin/env python3
import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

from dx_engine import InferenceEngine, InferenceOption


WINDOW_NAME = "DEPTH AXIS | DX-M1 PERSON DISTANCE"
DEFAULT_DXAPP_PYTHONPATH = (
    str(Path.home() / "nfs/deepx/dx-all-suite/dx-runtime/dx_app/src/python_example")
)

UI_STATE = {
    "quit": False,
    "quit_rect": None,  # x1, y1, x2, y2
}


def on_mouse(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    rect = UI_STATE.get("quit_rect")
    if rect is None:
        return

    x1, y1, x2, y2 = rect
    if x1 <= x <= x2 and y1 <= y <= y2:
        UI_STATE["quit"] = True


def draw_quit_button(image):
    h, w = image.shape[:2]

    btn_w = 110
    btn_h = 40
    margin = 12

    x1 = w - btn_w - margin
    y1 = margin
    x2 = w - margin
    y2 = y1 + btn_h

    UI_STATE["quit_rect"] = (x1, y1, x2, y2)

    cv2.rectangle(image, (x1, y1), (x2, y2), (40, 40, 40), -1)
    cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), 2)

    label = "QUIT"
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    tx = x1 + (btn_w - tw) // 2
    ty = y1 + (btn_h + th) // 2 - 3

    cv2.putText(
        image,
        label,
        (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def add_dxapp_python_path(path_arg=None):
    candidates = []

    if path_arg:
        candidates.append(path_arg)

    if os.environ.get("DXAPP_PYTHONPATH"):
        candidates.append(os.environ["DXAPP_PYTHONPATH"])

    candidates.append(DEFAULT_DXAPP_PYTHONPATH)

    for c in candidates:
        p = Path(c).expanduser().resolve()

        if (p / "common" / "processors").is_dir():
            sys.path.insert(0, str(p))
            return str(p)

        if (p / "src" / "python_example" / "common" / "processors").is_dir():
            p = p / "src" / "python_example"
            sys.path.insert(0, str(p))
            return str(p)

    raise RuntimeError(
        "DX-APP python_example 경로를 찾지 못했습니다.\n"
        "예:\n"
        "  export DXAPP_PYTHONPATH=$HOME/nfs/deepx/dx-all-suite/dx-runtime/dx_app/src/python_example\n"
        "  또는 --dxapp 경로를 지정하세요."
    )


def import_processors():
    from common.processors import (
        LetterboxPreprocessor,
        YOLOv5Postprocessor,
        YOLOv8Postprocessor,
        YOLOXPostprocessor,
    )
    return LetterboxPreprocessor, YOLOv5Postprocessor, YOLOv8Postprocessor, YOLOXPostprocessor


def dtype_from_info(dtype_value):
    try:
        return np.dtype(dtype_value)
    except Exception:
        return np.dtype(np.uint8)


def resolve_input_spec(engine):
    info = engine.get_input_tensors_info()
    if not info:
        raise RuntimeError("DXNN 입력 tensor 정보를 읽지 못했습니다.")

    shape = list(info[0]["shape"])
    dtype = dtype_from_info(info[0].get("dtype", np.uint8))

    if len(shape) == 4:
        if shape[-1] in (1, 3, 4):
            h, w = int(shape[1]), int(shape[2])
            nchw = False
        else:
            h, w = int(shape[2]), int(shape[3])
            nchw = True
    elif len(shape) == 3:
        if shape[0] in (1, 3, 4):
            h, w = int(shape[1]), int(shape[2])
            nchw = True
        else:
            h, w = int(shape[0]), int(shape[1])
            nchw = False
    else:
        raise RuntimeError(f"지원하지 않는 입력 shape입니다: {shape}")

    return w, h, nchw, dtype, shape


def make_preprocessed_input(image_bgr, preprocessor, nchw, target_dtype):
    tensor, ctx = preprocessor.process(image_bgr)

    if nchw and tensor.ndim == 3 and tensor.shape[-1] in (1, 3, 4):
        tensor = np.transpose(tensor, (2, 0, 1))

    if target_dtype == np.dtype(np.float32):
        if tensor.dtype != np.float32:
            tensor = tensor.astype(np.float32) / 255.0
    else:
        tensor = tensor.astype(target_dtype, copy=False)

    return np.ascontiguousarray(tensor), ctx


def run_inference(engine, input_tensor):
    try:
        outputs = engine.run([input_tensor])
    except Exception:
        outputs = engine.run(input_tensor)

    if isinstance(outputs, np.ndarray):
        outputs = [outputs]

    if isinstance(outputs, list) and len(outputs) == 1 and isinstance(outputs[0], list):
        outputs = outputs[0]

    return outputs


def create_postprocessor(post_type, input_w, input_h, config, classes):
    _, YOLOv5Postprocessor, YOLOv8Postprocessor, YOLOXPostprocessor = classes

    if post_type == "yolo8":
        return YOLOv8Postprocessor(input_w, input_h, config)
    if post_type == "yolo5":
        return YOLOv5Postprocessor(input_w, input_h, config)
    if post_type == "yolox":
        return YOLOXPostprocessor(input_w, input_h, config)

    raise ValueError(f"지원하지 않는 postprocessor: {post_type}")


def estimate_distance_from_bbox(depth_z16, depth_scale, box, min_depth, max_depth):
    h, w = depth_z16.shape[:2]

    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h - 1, y2))

    if x2 <= x1 or y2 <= y1:
        return None

    bw = x2 - x1
    bh = y2 - y1

    # 사람 bbox 전체를 쓰면 배경 depth가 섞이므로 중앙부만 사용
    rx1 = int(x1 + bw * 0.25)
    rx2 = int(x2 - bw * 0.25)
    ry1 = int(y1 + bh * 0.20)
    ry2 = int(y2 - bh * 0.20)

    if rx2 <= rx1 or ry2 <= ry1:
        return None

    roi = depth_z16[ry1:ry2, rx1:rx2].astype(np.float32) * float(depth_scale)
    valid = roi[(roi > min_depth) & (roi < max_depth)]

    if valid.size < 20:
        return None

    return float(np.median(valid))


def draw_person(image, det, distance_m):
    x1, y1, x2, y2 = [int(round(v)) for v in det.box]
    conf = float(det.confidence)

    if distance_m is None:
        label = f"person {conf:.2f} dist:N/A"
    else:
        label = f"person {conf:.2f} {distance_m:.2f}m"

    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    ty = max(0, y1 - th - base - 6)

    cv2.rectangle(image, (x1, ty), (x1 + tw + 6, ty + th + base + 6), (0, 255, 0), -1)
    cv2.putText(
        image,
        label,
        (x1 + 3, ty + th + 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )


def draw_depth_axis_origin(depth_view, depth_frame, intrinsics):
    h, w = depth_view.shape[:2]

    ox = int(round(intrinsics.ppx))
    oy = int(round(intrinsics.ppy))

    ox = max(0, min(w - 1, ox))
    oy = max(0, min(h - 1, oy))

    axis_len = min(90, max(45, min(w, h) // 5))

    # RealSense 카메라 좌표계 기준:
    # X+: 오른쪽, Y+: 아래쪽, Z+: 카메라 전방, 즉 depth 증가 방향
    x_end = (min(w - 1, ox + axis_len), oy)
    y_end = (ox, min(h - 1, oy + axis_len))

    # 원점 표시: 영상 평면에 투영된 optical axis / principal point
    cv2.circle(depth_view, (ox, oy), 7, (255, 255, 255), -1)
    cv2.circle(depth_view, (ox, oy), 10, (0, 0, 0), 2)

    # X axis: red
    cv2.arrowedLine(depth_view, (ox, oy), x_end, (0, 0, 255), 3, tipLength=0.25)
    cv2.putText(
        depth_view,
        "X+",
        (x_end[0] + 6, max(18, x_end[1] - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )

    # Y axis: green
    cv2.arrowedLine(depth_view, (ox, oy), y_end, (0, 255, 0), 3, tipLength=0.25)
    cv2.putText(
        depth_view,
        "Y+",
        (min(w - 50, y_end[0] + 8), y_end[1] + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    # Z axis: blue, 화면 밖 카메라 전방 방향을 동심원/점으로 표현
    cv2.circle(depth_view, (ox, oy), 24, (255, 0, 0), 2)
    cv2.circle(depth_view, (ox, oy), 3, (255, 0, 0), -1)
    cv2.putText(
        depth_view,
        "Z+ forward",
        (min(w - 150, ox + 28), max(20, oy - 28)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 0, 0),
        2,
        cv2.LINE_AA,
    )

    d = depth_frame.get_distance(ox, oy)
    if d > 0:
        origin_label = f"O pixel=({ox},{oy}) depth={d:.2f}m"
    else:
        origin_label = f"O pixel=({ox},{oy}) depth=N/A"

    cv2.putText(
        depth_view,
        origin_label,
        (10, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        depth_view,
        "O = optical axis projection",
        (10, h - 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def has_display():
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def parse_args():
    p = argparse.ArgumentParser(
        description="OrangePi 5 Plus + RealSense D435 + DX-M1 DXNN person distance demo"
    )

    p.add_argument("--model", required=True, help="DXNN model path")
    p.add_argument("--dxapp", default=None, help="dx_app/src/python_example path")

    p.add_argument(
        "--post",
        default="yolo8",
        choices=["yolo8", "yolo5", "yolox"],
        help="YOLO postprocessor. YOLOv8/v10/v11/v26 계열은 yolo8 권장.",
    )

    p.add_argument("--score", type=float, default=0.30)
    p.add_argument("--nms", type=float, default=0.45)
    p.add_argument("--num-classes", type=int, default=80)
    p.add_argument("--person-class", type=int, default=0, help="COCO person class id = 0")

    p.add_argument("--rs-width", type=int, default=640)
    p.add_argument("--rs-height", type=int, default=480)
    p.add_argument("--rs-fps", type=int, default=30)

    p.add_argument("--min-depth", type=float, default=0.20)
    p.add_argument("--max-depth", type=float, default=10.0)

    p.add_argument("--device-id", type=int, default=-1)
    p.add_argument("--no-display", action="store_true")
    p.add_argument("--force-display", action="store_true")
    p.add_argument("--save-video", default=None, help="예: ~/realsense_demo/person_distance_axis.mp4")
    p.add_argument("--print-every", type=int, default=10)

    return p.parse_args()


def main():
    args = parse_args()

    dxapp_path = add_dxapp_python_path(args.dxapp)
    processor_classes = import_processors()
    LetterboxPreprocessor = processor_classes[0]

    print(f"[INFO] DX-APP python path: {dxapp_path}")
    print(f"[INFO] DXNN model: {args.model}")

    opt = InferenceOption()
    if args.device_id >= 0:
        try:
            opt.set_devices([args.device_id])
        except Exception:
            opt.devices = [args.device_id]

    engine = InferenceEngine(args.model, opt)

    input_w, input_h, nchw, target_dtype, input_shape = resolve_input_spec(engine)

    print(f"[INFO] model input shape: {input_shape}")
    print(f"[INFO] model input size: {input_w}x{input_h}")
    print(f"[INFO] model input layout: {'NCHW/CHW' if nchw else 'NHWC/HWC'}")
    print(f"[INFO] model input dtype: {target_dtype}")

    config = {
        "conf_threshold": args.score,
        "score_threshold": args.score,
        "obj_threshold": args.score,
        "nms_threshold": args.nms,
        "num_classes": args.num_classes,
    }

    preprocessor = LetterboxPreprocessor(input_w, input_h)
    postprocessor = create_postprocessor(args.post, input_w, input_h, config, processor_classes)

    pipeline = rs.pipeline()
    rs_cfg = rs.config()

    rs_cfg.enable_stream(rs.stream.depth, args.rs_width, args.rs_height, rs.format.z16, args.rs_fps)
    rs_cfg.enable_stream(rs.stream.color, args.rs_width, args.rs_height, rs.format.bgr8, args.rs_fps)

    profile = pipeline.start(rs_cfg)

    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()
    print(f"[INFO] RealSense depth scale: {depth_scale}")

    align = rs.align(rs.stream.color)

    display = (not args.no_display) and (args.force_display or has_display())

    if display:
        print("[INFO] display: ON")
        print("[INFO] 종료 방법: 화면 우측 상단 QUIT 버튼 클릭, q, ESC")
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW_NAME, on_mouse)
    else:
        print("[INFO] display: OFF")
        print("[INFO] 종료 방법: Ctrl+C")

    writer = None
    frame_idx = 0
    t_start = time.time()

    try:
        while True:
            frames = pipeline.wait_for_frames()
            aligned = align.process(frames)

            depth_frame = aligned.get_depth_frame()
            color_frame = aligned.get_color_frame()

            if not depth_frame or not color_frame:
                continue

            color_bgr = np.asanyarray(color_frame.get_data())
            depth_z16 = np.asanyarray(depth_frame.get_data())

            # aligned depth는 color 좌표계와 맞춰져 있으므로 color intrinsics의 principal point를 사용
            color_intr = color_frame.profile.as_video_stream_profile().intrinsics

            t0 = time.perf_counter()

            input_tensor, ctx = make_preprocessed_input(
                color_bgr,
                preprocessor,
                nchw,
                target_dtype,
            )

            outputs = run_inference(engine, input_tensor)
            detections = postprocessor.process(outputs, ctx)

            infer_total_ms = (time.perf_counter() - t0) * 1000.0

            persons = []
            for d in detections:
                cls_id = int(getattr(d, "class_id", -1))
                conf = float(getattr(d, "confidence", 0.0))
                if cls_id == args.person_class and conf >= args.score:
                    persons.append(d)

            # 왼쪽 Depth view
            depth_vis = cv2.convertScaleAbs(depth_z16, alpha=0.03)
            depth_view = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)

            cv2.putText(
                depth_view,
                "DEPTH + CAMERA AXIS",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            draw_depth_axis_origin(depth_view, depth_frame, color_intr)

            # 오른쪽 Detection view
            result_view = color_bgr.copy()
            distances = []

            for det in persons:
                dist_m = estimate_distance_from_bbox(
                    depth_z16,
                    depth_scale,
                    det.box,
                    args.min_depth,
                    args.max_depth,
                )
                distances.append(dist_m)
                draw_person(result_view, det, dist_m)

            elapsed = max(time.time() - t_start, 1e-6)
            fps = (frame_idx + 1) / elapsed

            try:
                npu_ms = engine.get_npu_inference_time() / 1000.0
                status = f"persons:{len(persons)} total:{infer_total_ms:.1f}ms npu:{npu_ms:.1f}ms fps:{fps:.1f}"
            except Exception:
                status = f"persons:{len(persons)} total:{infer_total_ms:.1f}ms fps:{fps:.1f}"

            cv2.putText(
                result_view,
                "DX-M1 Person Distance",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                result_view,
                status,
                (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            display_view = np.hstack((depth_view, result_view))

            if display:
                draw_quit_button(display_view)

            if args.save_video:
                save_path = os.path.expanduser(args.save_video)
                if writer is None:
                    h, w = display_view.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(save_path, fourcc, args.rs_fps, (w, h))
                    if not writer.isOpened():
                        raise RuntimeError(f"VideoWriter open failed: {save_path}")
                    print(f"[INFO] saving video: {save_path}")
                writer.write(display_view)

            if args.print_every > 0 and frame_idx % args.print_every == 0:
                dist_text = ["N/A" if d is None else f"{d:.2f}m" for d in distances]
                print(
                    f"[FRAME {frame_idx}] persons={len(persons)} "
                    f"distances={dist_text} infer_total={infer_total_ms:.1f}ms"
                )

            if display:
                cv2.imshow(WINDOW_NAME, display_view)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q") or key == 27 or UI_STATE["quit"]:
                    print("[INFO] quit requested")
                    break

            frame_idx += 1

    except KeyboardInterrupt:
        print("\n[INFO] stopped by user")

    finally:
        if writer is not None:
            writer.release()

        pipeline.stop()

        try:
            engine.dispose()
        except Exception:
            pass

        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    main()
