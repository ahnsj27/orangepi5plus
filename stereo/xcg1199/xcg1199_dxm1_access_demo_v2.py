#!/usr/bin/env python3
"""
XCG1199 RGB+IR + DEEPX DX-M1 access-control AI demonstration.

Pipeline
--------
RGB/IR UVC capture -> ambient-light selection -> LED/IR control ->
person detection -> face detection -> optional ArcFace recognition.

Recommended DX Model Zoo models:
  person : Ultralytics YOLOv5-n, COCO, 640x640
  face   : YOLOv5-n-face, WiderFace, 640x640
  recog  : ArcFace MobileFaceNet, LFW, 112x112 (optional)

This is an integration example, not a certified biometric access controller.
Production use requires camera synchronization, face alignment, liveness
detection, encrypted templates, audit logging, and privacy/security review.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

try:
    from dx_engine import InferenceEngine
except ImportError as exc:
    raise SystemExit(
        "dx_engine import failed. Activate venv-dx-runtime before running.\n"
        f"Original error: {exc}"
    )


COCO_PERSON_CLASS = 0


@dataclass
class Transform:
    scale: float
    pad_x: float
    pad_y: float
    src_w: int
    src_h: int


@dataclass
class Detection:
    box: tuple[int, int, int, int]
    score: float
    label: str
    landmarks: Optional[np.ndarray] = None
    identity: str = ""
    similarity: float = 0.0


class LedController:
    """Controls the XCG1199 LEDs through its working UVC control mapping."""

    def __init__(self, rgb_device: str, ir_device: str) -> None:
        self.rgb_device = rgb_device
        self.ir_device = ir_device
        self.white = False
        self.ir = False

    @staticmethod
    def _set(device: str, enabled: bool) -> bool:
        cmd = [
            "v4l2-ctl",
            "-d",
            device,
            f"--set-ctrl=backlight_compensation={int(enabled)}",
        ]
        result = subprocess.run(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
        )
        if result.returncode:
            print(f"[WARN] LED control failed: {' '.join(cmd)}")
            if result.stderr.strip():
                print(f"       {result.stderr.strip()}")
            return False
        return True

    def set(self, white: bool, ir: bool) -> None:
        if white != self.white and self._set(self.rgb_device, white):
            self.white = white
        if ir != self.ir and self._set(self.ir_device, ir):
            self.ir = ir

    def off(self) -> None:
        # Send OFF unconditionally during cleanup.
        self._set(self.rgb_device, False)
        self._set(self.ir_device, False)
        self.white = self.ir = False


class DxModel:
    """
    Small DXRT adapter.

    Model Zoo DXNN packages can differ in input layout/type. Defaults match the
    common image DXNN interface: batched uint8 NHWC RGB. Use CLI options if
    the downloaded model's sample JSON specifies something different.
    """

    def __init__(
        self,
        path: str,
        width: int,
        height: int,
        layout: str,
        dtype: str,
        color: str,
        resize_mode: str = "letterbox",
    ) -> None:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        self.path = path
        self.width = width
        self.height = height
        self.layout = layout
        self.dtype = dtype
        self.color = color
        self.resize_mode = resize_mode
        print(f"[INFO] Loading DXNN: {path}")
        self.engine = InferenceEngine(path)

    def preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, Transform]:
        src_h, src_w = frame.shape[:2]
        if self.resize_mode == "simple":
            canvas = cv2.resize(
                frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR
            )
            scale = min(self.width / src_w, self.height / src_h)
            pad_x = pad_y = 0
        else:
            scale = min(self.width / src_w, self.height / src_h)
            dst_w, dst_h = int(round(src_w * scale)), int(round(src_h * scale))
            resized = cv2.resize(
                frame, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR
            )
            canvas = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
            pad_x = (self.width - dst_w) // 2
            pad_y = (self.height - dst_h) // 2
            canvas[pad_y : pad_y + dst_h, pad_x : pad_x + dst_w] = resized

        if self.color == "rgb":
            canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        if self.dtype == "float32":
            tensor = canvas.astype(np.float32) / 255.0
        else:
            tensor = canvas
        if self.layout == "nchw":
            tensor = np.transpose(tensor, (2, 0, 1))
        return np.ascontiguousarray(tensor[None]), Transform(
            scale, float(pad_x), float(pad_y), src_w, src_h
        )

    def run(self, frame: np.ndarray) -> tuple[list[np.ndarray], Transform]:
        tensor, transform = self.preprocess(frame)
        # DXRT Python 3.x uses run(list_of_inputs) on common releases.
        outputs = self.engine.run([tensor])
        if isinstance(outputs, dict):
            arrays = [np.asarray(value) for value in outputs.values()]
        elif isinstance(outputs, (list, tuple)):
            arrays = [np.asarray(value) for value in outputs]
        else:
            arrays = [np.asarray(outputs)]
        return arrays, transform


def nms(detections: list[Detection], threshold: float) -> list[Detection]:
    if not detections:
        return []
    boxes = []
    scores = []
    for det in detections:
        x1, y1, x2, y2 = det.box
        boxes.append([x1, y1, max(1, x2 - x1), max(1, y2 - y1)])
        scores.append(float(det.score))
    indices = cv2.dnn.NMSBoxes(boxes, scores, 0.0, threshold)
    if len(indices) == 0:
        return []
    return [detections[int(i)] for i in np.asarray(indices).reshape(-1)]


def map_box(
    xywh: np.ndarray, transform: Transform
) -> tuple[int, int, int, int]:
    cx, cy, width, height = map(float, xywh[:4])
    x1 = (cx - width / 2 - transform.pad_x) / transform.scale
    y1 = (cy - height / 2 - transform.pad_y) / transform.scale
    x2 = (cx + width / 2 - transform.pad_x) / transform.scale
    y2 = (cy + height / 2 - transform.pad_y) / transform.scale
    return (
        int(np.clip(x1, 0, transform.src_w - 1)),
        int(np.clip(y1, 0, transform.src_h - 1)),
        int(np.clip(x2, 0, transform.src_w - 1)),
        int(np.clip(y2, 0, transform.src_h - 1)),
    )


def largest_prediction(outputs: list[np.ndarray]) -> np.ndarray:
    candidates: list[np.ndarray] = []
    for output in outputs:
        array = np.asarray(output)
        if array.ndim == 3 and array.shape[0] == 1:
            array = array[0]
        if array.ndim == 2 and array.shape[1] >= 6:
            candidates.append(array)
    if not candidates:
        shapes = [tuple(item.shape) for item in outputs]
        raise RuntimeError(f"Unsupported detector output shapes: {shapes}")
    return max(candidates, key=lambda item: item.shape[0])


def decode_person(
    outputs: list[np.ndarray],
    transform: Transform,
    score_threshold: float,
    iou_threshold: float,
) -> list[Detection]:
    prediction = largest_prediction(outputs)
    detections: list[Detection] = []

    if prediction.shape[1] >= 85:  # YOLOv5 COCO: xywh, objectness, 80 classes
        scores = prediction[:, 4] * prediction[:, 5 + COCO_PERSON_CLASS]
        for row, score in zip(prediction, scores):
            if score >= score_threshold:
                detections.append(
                    Detection(map_box(row[:4], transform), float(score), "person")
                )
    elif prediction.shape[1] == 6:  # pre-decoded xyxy, score, class
        for row in prediction:
            if float(row[4]) < score_threshold or int(row[5]) != COCO_PERSON_CLASS:
                continue
            x1 = int(np.clip((row[0] - transform.pad_x) / transform.scale, 0, transform.src_w - 1))
            y1 = int(np.clip((row[1] - transform.pad_y) / transform.scale, 0, transform.src_h - 1))
            x2 = int(np.clip((row[2] - transform.pad_x) / transform.scale, 0, transform.src_w - 1))
            y2 = int(np.clip((row[3] - transform.pad_y) / transform.scale, 0, transform.src_h - 1))
            detections.append(Detection((x1, y1, x2, y2), float(row[4]), "person"))
    else:
        raise RuntimeError(f"Unsupported person output: {prediction.shape}")
    return nms(detections, iou_threshold)


def decode_faces(
    outputs: list[np.ndarray],
    transform: Transform,
    score_threshold: float,
    iou_threshold: float,
) -> list[Detection]:
    prediction = largest_prediction(outputs)
    detections: list[Detection] = []
    columns = prediction.shape[1]

    if columns >= 15:  # YOLOv5-face: xywh, obj, five (x,y) landmarks, [class]
        for row in prediction:
            score = float(row[4])
            if columns >= 16:
                score *= float(row[15])
            if score < score_threshold:
                continue
            points = np.asarray(row[5:15], dtype=np.float32).reshape(5, 2)
            points[:, 0] = (points[:, 0] - transform.pad_x) / transform.scale
            points[:, 1] = (points[:, 1] - transform.pad_y) / transform.scale
            detections.append(
                Detection(
                    map_box(row[:4], transform),
                    score,
                    "face",
                    landmarks=points,
                )
            )
    elif columns == 6:
        for row in prediction:
            if float(row[4]) < score_threshold:
                continue
            x1 = int(np.clip((row[0] - transform.pad_x) / transform.scale, 0, transform.src_w - 1))
            y1 = int(np.clip((row[1] - transform.pad_y) / transform.scale, 0, transform.src_h - 1))
            x2 = int(np.clip((row[2] - transform.pad_x) / transform.scale, 0, transform.src_w - 1))
            y2 = int(np.clip((row[3] - transform.pad_y) / transform.scale, 0, transform.src_h - 1))
            detections.append(Detection((x1, y1, x2, y2), float(row[4]), "face"))
    else:
        raise RuntimeError(f"Unsupported face output: {prediction.shape}")
    return nms(detections, iou_threshold)


def crop_face(frame: np.ndarray, box: tuple[int, int, int, int]) -> Optional[np.ndarray]:
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    margin_x, margin_y = int(width * 0.15), int(height * 0.15)
    x1, y1 = max(0, x1 - margin_x), max(0, y1 - margin_y)
    x2, y2 = min(frame.shape[1], x2 + margin_x), min(frame.shape[0], y2 + margin_y)
    if x2 - x1 < 32 or y2 - y1 < 32:
        return None
    return frame[y1:y2, x1:x2]


def align_face(
    frame: np.ndarray,
    detection: Detection,
    output_size: tuple[int, int] = (112, 112),
) -> Optional[np.ndarray]:
    """
    Align a face from YOLOv5-face five landmarks for ArcFace-style registration.
    Falls back to a resized bounding-box crop if landmarks are unavailable.
    """
    if detection.landmarks is not None and detection.landmarks.shape == (5, 2):
        # Common ArcFace 112x112 landmark template:
        # left eye, right eye, nose, left mouth corner, right mouth corner.
        destination = np.asarray(
            [
                [38.2946, 51.6963],
                [73.5318, 51.5014],
                [56.0252, 71.7366],
                [41.5493, 92.3655],
                [70.7299, 92.2041],
            ],
            dtype=np.float32,
        )
        matrix, _ = cv2.estimateAffinePartial2D(
            detection.landmarks.astype(np.float32),
            destination,
            method=cv2.LMEDS,
        )
        if matrix is not None:
            return cv2.warpAffine(
                frame,
                matrix,
                output_size,
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
    crop = crop_face(frame, detection.box)
    if crop is None:
        return None
    return cv2.resize(crop, output_size, interpolation=cv2.INTER_LINEAR)


def embedding_from_output(outputs: list[np.ndarray]) -> np.ndarray:
    vector = max((np.asarray(item).reshape(-1) for item in outputs), key=len)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        raise RuntimeError("ArcFace returned a zero embedding")
    return (vector / norm).astype(np.float32)


class FaceDatabase:
    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.names: list[str] = []
        self.embeddings = np.empty((0, 0), dtype=np.float32)
        if self.path.exists():
            data = np.load(self.path, allow_pickle=False)
            self.names = [str(name) for name in data["names"]]
            self.embeddings = np.asarray(data["embeddings"], dtype=np.float32)
            print(f"[INFO] Loaded {len(self.names)} registered face(s)")

    def add(self, name: str, embedding: np.ndarray) -> None:
        if self.embeddings.size == 0:
            self.embeddings = embedding[None]
        elif self.embeddings.shape[1] != embedding.size:
            raise RuntimeError("Face embedding dimension does not match database")
        else:
            self.embeddings = np.vstack((self.embeddings, embedding))
        self.names.append(name)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.path,
            names=np.asarray(self.names),
            embeddings=self.embeddings,
        )
        print(f"[INFO] Registered: {name}")

    def match(self, embedding: np.ndarray, threshold: float) -> tuple[str, float]:
        if not self.names:
            return "UNREGISTERED", 0.0
        similarities = self.embeddings @ embedding
        index = int(np.argmax(similarities))
        similarity = float(similarities[index])
        if similarity < threshold:
            return "UNKNOWN", similarity
        return self.names[index], similarity


class FaceRegistrationStore:
    """
    Image-based face registration independent of an ArcFace model.

    Each registration creates:
      registered_faces/<safe_name>/<timestamp>_<source>.jpg
      registered_faces/registrations.json

    If ArcFace is configured, its normalized embedding is also stored in the
    separate NPZ recognition database by the caller.
    """

    def __init__(self, directory: str) -> None:
        self.directory = Path(directory)
        self.index_path = self.directory / "registrations.json"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []
        if self.index_path.exists():
            try:
                loaded = json.loads(self.index_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    self.records = loaded
            except (OSError, json.JSONDecodeError) as exc:
                print(f"[WARN] Registration index read failed: {exc}")

    @staticmethod
    def safe_name(name: str) -> str:
        name = name.strip()
        # Allow Korean/Unicode letters in JSON, while filenames remain portable.
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._")
        return safe or f"person_{time.strftime('%Y%m%d_%H%M%S')}"

    def save(
        self,
        name: str,
        face_image: np.ndarray,
        source: str,
        score: float,
        box: tuple[int, int, int, int],
    ) -> Path:
        display_name = name.strip() or f"person_{len(self.records) + 1:04d}"
        safe = self.safe_name(display_name)
        person_dir = self.directory / safe
        person_dir.mkdir(parents=True, exist_ok=True)
        stamp = (
            time.strftime("%Y%m%d_%H%M%S")
            + f"_{int(time.time() * 1000) % 1000:03d}"
        )
        image_path = person_dir / f"{stamp}_{source.lower()}.jpg"
        if not cv2.imwrite(str(image_path), face_image):
            raise RuntimeError(f"Failed to save registered face: {image_path}")
        record = {
            "name": display_name,
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source": source,
            "score": round(float(score), 6),
            "box": [int(value) for value in box],
            "image": str(image_path),
        }
        self.records.append(record)
        temporary = self.index_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self.records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.index_path)
        return image_path


class RegisterButton:
    """Portable mouse button drawn inside the OpenCV image."""

    def __init__(self) -> None:
        self.rect = (0, 0, 0, 0)
        self.requested = False

    def set_rect(self, x1: int, y1: int, x2: int, y2: int) -> None:
        self.rect = (x1, y1, x2, y2)

    def callback(self, event: int, x: int, y: int, flags: int, param: Any) -> None:
        del flags, param
        if event != cv2.EVENT_LBUTTONUP:
            return
        x1, y1, x2, y2 = self.rect
        if x1 <= x <= x2 and y1 <= y <= y2:
            self.requested = True

    def consume(self) -> bool:
        requested = self.requested
        self.requested = False
        return requested

    def draw(self, image: np.ndarray, enabled: bool) -> None:
        x1, y1, x2, y2 = self.rect
        fill = (45, 150, 45) if enabled else (75, 75, 75)
        border = (80, 255, 80) if enabled else (130, 130, 130)
        cv2.rectangle(image, (x1, y1), (x2, y2), fill, -1)
        cv2.rectangle(image, (x1, y1), (x2, y2), border, 2)
        label = "REGISTER FACE"
        (text_w, text_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        tx = x1 + max(5, (x2 - x1 - text_w) // 2)
        ty = y1 + max(text_h + 3, (y2 - y1 + text_h) // 2)
        cv2.putText(
            image, label, (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
        )


def open_camera(device: str, width: int, height: int, fps: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {device}")
    for _ in range(20):
        ok, _ = cap.read()
        if ok:
            return cap
        time.sleep(0.03)
    cap.release()
    raise RuntimeError(f"No frames from {device}")


def light_level(frame: np.ndarray) -> float:
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    return float(np.mean(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)))


def draw_detection(frame: np.ndarray, detection: Detection) -> None:
    x1, y1, x2, y2 = detection.box
    color = (0, 255, 0) if detection.label == "person" else (0, 255, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    text = f"{detection.label} {detection.score:.2f}"
    if detection.identity:
        text += f"  {detection.identity} {detection.similarity:.2f}"
    cv2.putText(
        frame, text, (x1, max(20, y1 - 7)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
    )
    if detection.landmarks is not None:
        for point in detection.landmarks:
            cv2.circle(frame, tuple(np.int32(point)), 2, (255, 0, 255), -1)


def register_largest_face(
    faces: list[Detection],
    frame: np.ndarray,
    source: str,
    store: FaceRegistrationStore,
    recognition_model: Optional[DxModel],
    database: Optional[FaceDatabase],
) -> None:
    """Prompt for an ID, save the face crop, and optionally save its embedding."""
    if not faces:
        print("[WARN] No detected face to register")
        return
    face = max(
        faces,
        key=lambda item: (item.box[2] - item.box[0])
        * (item.box[3] - item.box[1]),
    )
    crop = align_face(frame, face)
    if crop is None:
        print("[WARN] Detected face is too small to register")
        return

    print("\n" + "=" * 54)
    print(" FACE REGISTRATION")
    print(" Enter employee/user ID, then press Enter.")
    print(" Leave empty to assign an automatic person number.")
    name = input(" Name/ID: ").strip()
    image_path = store.save(name, crop, source, face.score, face.box)
    registered_name = name or store.records[-1]["name"]
    print(f"[INFO] Face image saved: {image_path}")
    print(f"[INFO] Registration index: {store.index_path}")

    if recognition_model is not None and database is not None:
        outputs, _ = recognition_model.run(crop)
        database.add(registered_name, embedding_from_output(outputs))
        print("[INFO] ArcFace embedding saved")
    else:
        print("[INFO] Image registration completed (ArcFace model not configured)")
    print("=" * 54)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="XCG1199 RGB+IR + DX-M1 person/face/access demo"
    )
    parser.add_argument("--rgb-device", default="/dev/video3")
    parser.add_argument("--ir-device", default="/dev/video1")
    parser.add_argument("--camera-width", type=int, default=1920)
    parser.add_argument("--camera-height", type=int, default=1080)
    parser.add_argument("--camera-fps", type=int, default=30)

    parser.add_argument("--person-model", required=True, help="COCO YOLOv5 DXNN")
    parser.add_argument("--face-model", required=True, help="YOLOv5-face DXNN")
    parser.add_argument("--recognition-model", help="ArcFace MobileFaceNet DXNN")
    parser.add_argument("--face-db", default="xcg1199_face_db.npz")
    parser.add_argument(
        "--registration-dir",
        default="registered_faces",
        help="directory for registered face images and registrations.json",
    )
    parser.add_argument("--match-threshold", type=float, default=0.55)
    parser.add_argument("--person-score", type=float, default=0.35)
    parser.add_argument("--face-score", type=float, default=0.45)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--detect-skip", type=int, default=1)

    parser.add_argument("--det-width", type=int, default=640)
    parser.add_argument("--det-height", type=int, default=640)
    parser.add_argument("--input-layout", choices=("nhwc", "nchw"), default="nhwc")
    parser.add_argument("--input-dtype", choices=("uint8", "float32"), default="uint8")
    parser.add_argument("--input-color", choices=("rgb", "bgr"), default="rgb")

    parser.add_argument(
        "--camera-mode",
        choices=("auto", "rgb", "ir", "both"),
        default="auto",
        help="auto switches inference source using RGB ambient brightness",
    )
    parser.add_argument("--dark-on", type=float, default=55.0)
    parser.add_argument("--bright-off", type=float, default=75.0)
    parser.add_argument(
        "--white-led",
        action="store_true",
        help="turn on white LED in RGB mode (normally left off)",
    )
    parser.add_argument("--no-led-control", action="store_true")
    parser.add_argument("--display-width", type=int, default=800)
    parser.add_argument("--display-height", type=int, default=450)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dark_on >= args.bright_off:
        raise SystemExit("--dark-on must be lower than --bright-off")

    rgb_cap = ir_cap = None
    led = LedController(args.rgb_device, args.ir_device)
    try:
        person_model = DxModel(
            args.person_model, args.det_width, args.det_height,
            args.input_layout, args.input_dtype, args.input_color
        )
        face_model = DxModel(
            args.face_model, args.det_width, args.det_height,
            args.input_layout, args.input_dtype, args.input_color
        )
        recognition_model = None
        database = None
        if args.recognition_model:
            recognition_model = DxModel(
                args.recognition_model, 112, 112,
                args.input_layout, args.input_dtype, args.input_color,
                resize_mode="simple",
            )
            database = FaceDatabase(args.face_db)
        registration_store = FaceRegistrationStore(args.registration_dir)

        rgb_cap = open_camera(
            args.rgb_device, args.camera_width, args.camera_height, args.camera_fps
        )
        ir_cap = open_camera(
            args.ir_device, args.camera_width, args.camera_height, args.camera_fps
        )
        window_name = "XCG1199 RGB+IR DX-M1 Access Demo"
        register_button = RegisterButton()
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, register_button.callback)
        print(
            "[INFO] Controls: click REGISTER FACE or press e; "
            "q/ESC quit, 1 RGB, 2 IR, 3 AUTO"
        )

        source_mode = args.camera_mode
        dark = False
        frame_number = 0
        last_persons: list[Detection] = []
        last_faces: list[Detection] = []
        last_time = time.monotonic()
        shown_frames = 0
        display_fps = 0.0

        while True:
            ok_rgb, rgb_frame = rgb_cap.read()
            ok_ir, ir_frame = ir_cap.read()
            if not ok_rgb or not ok_ir:
                print("[WARN] Camera frame read failed")
                continue
            ir_frame = cv2.cvtColor(
                cv2.cvtColor(ir_frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR
            )
            luminance = light_level(rgb_frame)

            if source_mode == "auto":
                if not dark and luminance < args.dark_on:
                    dark = True
                elif dark and luminance > args.bright_off:
                    dark = False
                active_name = "IR" if dark else "RGB"
            elif source_mode == "ir":
                active_name = "IR"
            elif source_mode == "both":
                # Detection alternates sources to avoid doubling inference load.
                active_name = "RGB" if frame_number % 2 == 0 else "IR"
            else:
                active_name = "RGB"

            active_frame = ir_frame if active_name == "IR" else rgb_frame
            want_ir = source_mode == "both" or active_name == "IR"
            want_white = args.white_led and active_name == "RGB"
            if not args.no_led_control:
                led.set(want_white, want_ir)

            if frame_number % max(1, args.detect_skip) == 0:
                person_outputs, person_tf = person_model.run(active_frame)
                face_outputs, face_tf = face_model.run(active_frame)
                last_persons = decode_person(
                    person_outputs, person_tf, args.person_score, args.iou
                )
                last_faces = decode_faces(
                    face_outputs, face_tf, args.face_score, args.iou
                )
                if recognition_model and database:
                    for face in last_faces:
                        # Registration and recognition must use the identical
                        # five-landmark alignment. A plain bounding-box crop
                        # produces a substantially different ArcFace embedding.
                        crop = align_face(active_frame, face)
                        if crop is None:
                            continue
                        outputs, _ = recognition_model.run(crop)
                        embedding = embedding_from_output(outputs)
                        face.identity, face.similarity = database.match(
                            embedding, args.match_threshold
                        )

            view_rgb = cv2.resize(
                rgb_frame, (args.display_width, args.display_height),
                interpolation=cv2.INTER_AREA
            )
            view_ir = cv2.resize(
                ir_frame, (args.display_width, args.display_height),
                interpolation=cv2.INTER_AREA
            )
            sx = args.display_width / active_frame.shape[1]
            sy = args.display_height / active_frame.shape[0]
            target_view = view_ir if active_name == "IR" else view_rgb
            for det in last_persons + last_faces:
                x1, y1, x2, y2 = det.box
                scaled = Detection(
                    (int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)),
                    det.score, det.label,
                    None if det.landmarks is None else det.landmarks * [sx, sy],
                    det.identity, det.similarity,
                )
                draw_detection(target_view, scaled)

            shown_frames += 1
            now = time.monotonic()
            if now - last_time >= 1.0:
                display_fps = shown_frames / (now - last_time)
                shown_frames = 0
                last_time = now

            status = (
                f"MODE:{source_mode.upper()} ACTIVE:{active_name} "
                f"LUMA:{luminance:.1f} FPS:{display_fps:.1f} "
                f"PERSON:{len(last_persons)} FACE:{len(last_faces)}"
            )
            cv2.rectangle(view_rgb, (0, 0), (view_rgb.shape[1], 36), (0, 0, 0), -1)
            cv2.putText(
                view_rgb, status, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2
            )
            cv2.putText(view_rgb, "RGB", (10, args.display_height - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(view_ir, "IR", (10, args.display_height - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            combined = np.hstack((view_rgb, view_ir))
            button_width, button_height = 190, 38
            button_x2 = combined.shape[1] - 12
            button_x1 = button_x2 - button_width
            register_button.set_rect(button_x1, 5, button_x2, 5 + button_height)
            register_button.draw(combined, enabled=bool(last_faces))
            cv2.imshow(window_name, combined)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("1"):
                source_mode = "rgb"
            elif key == ord("2"):
                source_mode = "ir"
            elif key == ord("3"):
                source_mode = "auto"
            if key == ord("e") or register_button.consume():
                register_largest_face(
                    last_faces,
                    active_frame,
                    active_name,
                    registration_store,
                    recognition_model,
                    database,
                )
            frame_number += 1

    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        if not args.no_led_control:
            led.off()
        if rgb_cap is not None:
            rgb_cap.release()
        if ir_cap is not None:
            ir_cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
