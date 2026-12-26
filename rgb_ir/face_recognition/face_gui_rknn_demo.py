#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os

# PyQt5 + OpenCV Qt plugin conflict 방지
os.environ.pop("QT_PLUGIN_PATH", None)
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
os.environ.setdefault("QT_XCB_GL_INTEGRATION", "none")

import sys
import time
import argparse
import threading
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from rknnlite.api import RKNNLite
from xcg1200_camera import (add_camera_args, resolve_args, validate_node,
                            set_led as set_camera_led)


# ============================================================
# Common utilities
# ============================================================

def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = x.astype(np.float32).reshape(-1)
    norm = np.linalg.norm(x)
    if norm < eps:
        return x
    return x / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(l2_normalize(a), l2_normalize(b)))


def get_rknn_core_mask(core: str):
    core = str(core).lower()

    if core == "0":
        return RKNNLite.NPU_CORE_0
    if core == "1":
        return RKNNLite.NPU_CORE_1
    if core == "2":
        return RKNNLite.NPU_CORE_2
    if core == "012":
        return RKNNLite.NPU_CORE_0_1_2

    return RKNNLite.NPU_CORE_AUTO


class RKNNRunner:
    def __init__(self, model_path: str, core: str = "012", verbose: bool = False):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"RKNN model not found: {model_path}")

        self.model_path = model_path
        self.rknn = RKNNLite(verbose=verbose)

        ret = self.rknn.load_rknn(model_path)
        if ret != 0:
            raise RuntimeError(f"load_rknn failed: {model_path}, ret={ret}")

        ret = self.rknn.init_runtime(core_mask=get_rknn_core_mask(core))
        if ret != 0:
            self.rknn.release()
            raise RuntimeError(f"init_runtime failed: {model_path}, ret={ret}")

    def infer(self, img: np.ndarray, data_format: str = "nhwc") -> List[np.ndarray]:
        outputs = self.rknn.inference(inputs=[img], data_format=[data_format])
        if outputs is None:
            raise RuntimeError(f"RKNN inference returned None: {self.model_path}")
        return outputs

    def release(self):
        if self.rknn is not None:
            self.rknn.release()
            self.rknn = None


# ============================================================
# RetinaFace-style detector
# ============================================================

@dataclass
class Face:
    box: Tuple[int, int, int, int]
    score: float
    landmarks: np.ndarray


class PriorBox:
    def __init__(self, min_sizes, steps, image_size_hw: Tuple[int, int]):
        self.min_sizes = min_sizes
        self.steps = steps
        self.image_h, self.image_w = image_size_hw

    def forward(self) -> np.ndarray:
        priors = []

        for min_sizes, step in zip(self.min_sizes, self.steps):
            fm_h = int(np.ceil(self.image_h / step))
            fm_w = int(np.ceil(self.image_w / step))

            for y in range(fm_h):
                for x in range(fm_w):
                    for ms in min_sizes:
                        cx = (x + 0.5) * step / self.image_w
                        cy = (y + 0.5) * step / self.image_h
                        w = ms / self.image_w
                        h = ms / self.image_h
                        priors.append([cx, cy, w, h])

        return np.asarray(priors, dtype=np.float32)


class RetinaFaceDetector:
    CONFIGS: Dict[str, Dict] = {
        "retinaface": {
            "min_sizes": [[10, 20], [32, 64], [128, 256]],
            "steps": [8, 16, 32],
            "variance": [0.1, 0.2],
        },
        "slim": {
            "min_sizes": [[10, 16, 24], [32, 48], [64, 96], [128, 192, 256]],
            "steps": [8, 16, 32, 64],
            "variance": [0.1, 0.2],
        },
        "rfb": {
            "min_sizes": [[10, 16, 24], [32, 48], [64, 96], [128, 192, 256]],
            "steps": [8, 16, 32, 64],
            "variance": [0.1, 0.2],
        },
    }

    def __init__(
        self,
        model_path: str,
        input_hw: Tuple[int, int] = (480, 640),
        model_name: str = "retinaface",
        core: str = "012",
        data_format: str = "nhwc",
        color_format: str = "bgr",
    ):
        if model_name not in self.CONFIGS:
            raise ValueError(f"Unsupported detector name: {model_name}")

        self.runner = RKNNRunner(model_path, core=core)
        self.input_h, self.input_w = input_hw
        self.data_format = data_format.lower()
        self.color_format = color_format.lower()

        cfg = self.CONFIGS[model_name]
        self.variance = cfg["variance"]
        self.priors = PriorBox(
            cfg["min_sizes"],
            cfg["steps"],
            image_size_hw=input_hw,
        ).forward()

    def release(self):
        self.runner.release()

    def preprocess(self, bgr: np.ndarray):
        orig_h, orig_w = bgr.shape[:2]

        scale = min(self.input_w / orig_w, self.input_h / orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))

        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_left = (self.input_w - new_w) // 2
        pad_top = (self.input_h - new_h) // 2
        pad_right = self.input_w - new_w - pad_left
        pad_bottom = self.input_h - new_h - pad_top

        padded = cv2.copyMakeBorder(
            resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )

        if self.color_format == "rgb":
            padded = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        elif self.color_format == "bgr":
            pass
        else:
            raise ValueError(f"Unknown detector color format: {self.color_format}")

        inp = padded.astype(np.float32)

        if self.data_format == "nchw":
            inp = np.transpose(inp, (2, 0, 1))
        elif self.data_format == "nhwc":
            pass
        else:
            raise ValueError(f"Unknown detector data format: {self.data_format}")

        inp = np.expand_dims(inp, axis=0).astype(np.float32)

        meta = {
            "orig_hw": (orig_h, orig_w),
            "scale": scale,
            "pad": (pad_left, pad_top),
        }
        return inp, meta

    @staticmethod
    def _normalize_output_shape(x: np.ndarray, last_dim: int) -> Optional[np.ndarray]:
        x = np.asarray(x)
        x = np.squeeze(x)

        if x.ndim == 1:
            return None

        if x.shape[-1] == last_dim:
            return x.astype(np.float32)

        if x.shape[0] == last_dim:
            return x.T.astype(np.float32)

        return None

    def _split_outputs(self, outputs: List[np.ndarray]):
        loc = None
        conf = None
        landm = None

        for out in outputs:
            a4 = self._normalize_output_shape(out, 4)
            a2 = self._normalize_output_shape(out, 2)
            a1 = self._normalize_output_shape(out, 1)
            a10 = self._normalize_output_shape(out, 10)

            if a4 is not None:
                loc = a4
            elif a10 is not None:
                landm = a10
            elif a2 is not None:
                conf = a2
            elif a1 is not None:
                conf = a1

        if loc is None or conf is None or landm is None:
            shapes = [tuple(np.asarray(o).shape) for o in outputs]
            raise RuntimeError(f"Cannot map detector outputs. output_shapes={shapes}")

        n = min(len(loc), len(conf), len(landm), len(self.priors))
        return loc[:n], conf[:n], landm[:n], self.priors[:n]

    def _decode_boxes(self, loc: np.ndarray, priors: np.ndarray) -> np.ndarray:
        v0, v1 = self.variance

        boxes = np.empty_like(loc, dtype=np.float32)

        boxes[:, 0] = priors[:, 0] + loc[:, 0] * v0 * priors[:, 2]
        boxes[:, 1] = priors[:, 1] + loc[:, 1] * v0 * priors[:, 3]
        boxes[:, 2] = priors[:, 2] * np.exp(loc[:, 2] * v1)
        boxes[:, 3] = priors[:, 3] * np.exp(loc[:, 3] * v1)

        out = np.empty_like(boxes, dtype=np.float32)
        out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
        out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
        out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
        out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2

        return out

    def _decode_landmarks(self, landm: np.ndarray, priors: np.ndarray) -> np.ndarray:
        v0 = self.variance[0]

        out = np.empty_like(landm, dtype=np.float32)

        for i in range(5):
            out[:, 2 * i] = priors[:, 0] + landm[:, 2 * i] * v0 * priors[:, 2]
            out[:, 2 * i + 1] = priors[:, 1] + landm[:, 2 * i + 1] * v0 * priors[:, 3]

        return out

    def detect(
        self,
        bgr: np.ndarray,
        conf_thresh: float = 0.65,
        nms_thresh: float = 0.35,
        top_k: int = 10,
    ) -> List[Face]:
        inp, meta = self.preprocess(bgr)
        outputs = self.runner.infer(inp, data_format=self.data_format)

        loc, conf, landm, priors = self._split_outputs(outputs)

        if conf.shape[1] >= 2:
            scores = conf[:, 1]
        else:
            scores = conf[:, 0]

        keep = np.where(scores >= conf_thresh)[0]
        if keep.size == 0:
            return []

        loc = loc[keep]
        scores = scores[keep]
        landm = landm[keep]
        priors = priors[keep]

        boxes = self._decode_boxes(loc, priors)
        landmarks = self._decode_landmarks(landm, priors)

        boxes[:, [0, 2]] *= self.input_w
        boxes[:, [1, 3]] *= self.input_h
        landmarks[:, 0::2] *= self.input_w
        landmarks[:, 1::2] *= self.input_h

        pad_left, pad_top = meta["pad"]
        scale = meta["scale"]
        orig_h, orig_w = meta["orig_hw"]

        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_left) / scale
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_top) / scale
        landmarks[:, 0::2] = (landmarks[:, 0::2] - pad_left) / scale
        landmarks[:, 1::2] = (landmarks[:, 1::2] - pad_top) / scale

        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, orig_w - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, orig_h - 1)
        landmarks[:, 0::2] = np.clip(landmarks[:, 0::2], 0, orig_w - 1)
        landmarks[:, 1::2] = np.clip(landmarks[:, 1::2], 0, orig_h - 1)

        nms_boxes = []
        for b in boxes:
            x1, y1, x2, y2 = b
            nms_boxes.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])

        idxs = cv2.dnn.NMSBoxes(
            bboxes=nms_boxes,
            scores=scores.astype(float).tolist(),
            score_threshold=conf_thresh,
            nms_threshold=nms_thresh,
        )

        if idxs is None or len(idxs) == 0:
            return []

        idxs = np.asarray(idxs).reshape(-1)[:top_k]

        faces: List[Face] = []

        for i in idxs:
            x1, y1, x2, y2 = boxes[i]
            lm = landmarks[i].reshape(5, 2)

            faces.append(
                Face(
                    box=(int(x1), int(y1), int(x2), int(y2)),
                    score=float(scores[i]),
                    landmarks=lm.astype(np.float32),
                )
            )

        faces.sort(
            key=lambda f: max(0, f.box[2] - f.box[0]) * max(0, f.box[3] - f.box[1]),
            reverse=True,
        )

        return faces


# ============================================================
# Face alignment and recognition
# ============================================================

ARC_FACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def align_face_112(bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    transform, _ = cv2.estimateAffinePartial2D(
        landmarks.astype(np.float32),
        ARC_FACE_DST,
        method=cv2.LMEDS,
    )

    if transform is None:
        raise RuntimeError("Face alignment failed")

    aligned = cv2.warpAffine(
        bgr,
        transform,
        (112, 112),
        flags=cv2.INTER_LINEAR,
        borderValue=0,
    )

    return aligned


class FaceRecognizer:
    def __init__(
        self,
        model_path: str,
        core: str = "012",
        data_format: str = "nhwc",
        preprocess_mode: str = "arcface",
        color_format: str = "rgb",
    ):
        self.runner = RKNNRunner(model_path, core=core)
        self.data_format = data_format.lower()
        self.preprocess_mode = preprocess_mode.lower()
        self.color_format = color_format.lower()

    def release(self):
        self.runner.release()

    def _preprocess(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        if self.color_format == "rgb":
            x = cv2.cvtColor(aligned_bgr_112, cv2.COLOR_BGR2RGB)
        elif self.color_format == "bgr":
            x = aligned_bgr_112.copy()
        else:
            raise ValueError(f"Unknown recognizer color format: {self.color_format}")

        x = x.astype(np.float32)

        if self.preprocess_mode == "arcface":
            x = (x - 127.5) / 128.0
        elif self.preprocess_mode == "zero_one":
            x = x / 255.0
        elif self.preprocess_mode == "none":
            pass
        else:
            raise ValueError(f"Unknown recognizer preprocess mode: {self.preprocess_mode}")

        if self.data_format == "nchw":
            x = np.transpose(x, (2, 0, 1))
        elif self.data_format == "nhwc":
            pass
        else:
            raise ValueError(f"Unknown recognizer data format: {self.data_format}")

        x = np.expand_dims(x, axis=0).astype(np.float32)
        return x

    def embed(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        inp = self._preprocess(aligned_bgr_112)
        outputs = self.runner.infer(inp, data_format=self.data_format)

        emb = np.asarray(outputs[0]).reshape(-1).astype(np.float32)
        return l2_normalize(emb)


# ============================================================
# Face database
# ============================================================

class FaceDB:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.names: List[str] = []
        self.embeddings: List[np.ndarray] = []
        self.load()

    def load(self):
        if not os.path.exists(self.db_path):
            return

        try:
            data = np.load(self.db_path, allow_pickle=False)
            self.names = [str(x) for x in data["names"].tolist()]
            self.embeddings = [
                l2_normalize(e) for e in data["embeddings"].astype(np.float32)
            ]
        except Exception as e:
            print(f"[WARN] Failed to load DB {self.db_path}: {e}")
            self.names = []
            self.embeddings = []

    def save(self):
        names = np.asarray(self.names)

        if len(self.embeddings) == 0:
            embeddings = np.empty((0, 0), dtype=np.float32)
        else:
            embeddings = np.stack(self.embeddings).astype(np.float32)

        np.savez_compressed(
            self.db_path,
            names=names,
            embeddings=embeddings,
        )

    @property
    def unique_names(self) -> List[str]:
        # 등록 순서를 유지하면서 사람 이름의 중복만 제거합니다.
        return list(dict.fromkeys(self.names))

    def sample_count(self, name: str) -> int:
        return sum(1 for registered_name in self.names if registered_name == name)

    def add_or_update(self, name: str, emb: np.ndarray):
        """같은 이름도 덮어쓰지 않고 새 얼굴 샘플로 추가합니다."""
        emb = l2_normalize(emb)
        self.names.append(name)
        self.embeddings.append(emb)
        self.save()

    def delete(self, name: str):
        new_names = []
        new_embeddings = []

        for n, e in zip(self.names, self.embeddings):
            if n != name:
                new_names.append(n)
                new_embeddings.append(e)

        self.names = new_names
        self.embeddings = new_embeddings
        self.save()

    def search(self, emb: np.ndarray, threshold: float) -> Tuple[str, float]:
        if len(self.embeddings) == 0:
            return "unknown", 0.0

        sims = [cosine_similarity(emb, ref) for ref in self.embeddings]
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])

        if best_score >= threshold:
            return self.names[best_idx], best_score

        return "unknown", best_score


# ============================================================
# Drawing and Qt image conversion
# ============================================================

def draw_face(frame: np.ndarray, face: Face, label: str, known: bool):
    x1, y1, x2, y2 = face.box
    color = (0, 255, 0) if known else (0, 0, 255)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    for x, y in face.landmarks.astype(int):
        cv2.circle(frame, (int(x), int(y)), 2, (255, 255, 0), -1)

    cv2.putText(
        frame,
        label,
        (x1, max(25, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA,
    )


def bgr_to_qimage(bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    bytes_per_line = ch * w

    qimg = QImage(
        rgb.data,
        w,
        h,
        bytes_per_line,
        QImage.Format_RGB888,
    )

    return qimg.copy()


# ============================================================
# Worker thread
# ============================================================

class VideoWorker(QThread):
    frame_ready = pyqtSignal(QImage)
    status_ready = pyqtSignal(str)
    db_ready = pyqtSignal(list)
    camera_changed = pyqtSignal(str, int)
    led_changed = pyqtSignal(bool)
    led_failed = pyqtSignal(str)

    def __init__(self, args):
        super().__init__()

        self.args = args
        self.running = True

        self.lock = threading.Lock()
        self.pending_enroll_name: Optional[str] = None
        self.pending_delete_name: Optional[str] = None
        self.threshold = args.threshold
        self.current_camera = args.camera
        self.pending_camera: Optional[int] = None
        self.pending_led: Optional[bool] = None

    def emit_status(self, text: str):
        print("[STATUS]", text)
        self.status_ready.emit(text)

    def stop(self):
        self.running = False

    def request_enroll(self, name: str):
        with self.lock:
            self.pending_enroll_name = name

    def request_delete(self, name: str):
        with self.lock:
            self.pending_delete_name = name

    def set_threshold(self, value: float):
        with self.lock:
            self.threshold = float(value)

    def request_camera(self, index: int):
        with self.lock:
            self.pending_camera = int(index)

    def set_led(self, enabled: bool):
        # All hardware writes are serialized with camera switching in the worker.
        with self.lock:
            self.pending_led = bool(enabled)

    def apply_led(self, index: int, enabled: bool):
        node = self.args.camera_nodes.get(index)
        if node is None:
            raise RuntimeError(f"Unvalidated camera: /dev/video{index}")
        set_camera_led(node, enabled, self.args.led_off_value, self.args.led_on_value)

    def all_leds_off(self):
        errors = []
        for index in self.args.camera_nodes:
            try:
                self.apply_led(index, False)
            except Exception as exc:
                errors.append(str(exc))
        if errors:
            raise RuntimeError("LED OFF 설정 확인 실패: " + "; ".join(errors))
        self.led_changed.emit(False)

    def camera_name(self, index: int) -> str:
        if index == self.args.rgb_camera:
            return "RGB"
        if index == self.args.ir_camera:
            return "IR"
        return f"CAM{index}"

    def open_camera(self, index: int):
        node = self.args.camera_nodes.get(index)
        if node is None:
            raise RuntimeError(f"Unvalidated camera: /dev/video{index}")
        validate_node(node)
        cap = cv2.VideoCapture(node.device, cv2.CAP_V4L2)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open {node.device}")
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.args.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.args.height)
            cap.set(cv2.CAP_PROP_FPS, self.args.fps)
            # Some firmware resets controls on format setup or STREAMON.
            self.apply_led(index, False)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"No MJPG frame from {node.device}")
            self.apply_led(index, False)
            self.led_changed.emit(False)
            return cap
        except Exception:
            cap.release()
            raise

    def run(self):
        detector = None
        recognizer = None
        cap = None
        fatal_error = False

        db = FaceDB(self.args.db)
        self.db_ready.emit(db.unique_names)

        try:
            self.all_leds_off()
            self.emit_status("모델 로딩 중...")

            detector = RetinaFaceDetector(
                model_path=self.args.det_model,
                input_hw=(self.args.det_input_h, self.args.det_input_w),
                model_name=self.args.det_name,
                core=self.args.core,
                data_format=self.args.det_data_format,
                color_format=self.args.det_color,
            )

            recognizer = FaceRecognizer(
                model_path=self.args.rec_model,
                core=self.args.core,
                data_format=self.args.rec_data_format,
                preprocess_mode=self.args.rec_preprocess,
                color_format=self.args.rec_color,
            )

            cap = self.open_camera(self.current_camera)
            self.camera_changed.emit(
                self.camera_name(self.current_camera), self.current_camera
            )
            self.emit_status(
                f"{self.camera_name(self.current_camera)} 카메라 시작됨. "
                "기본 상태는 판독 모드입니다."
            )

            prev_t = time.time()
            fps_smooth = 0.0

            while self.running:
                with self.lock:
                    next_camera = self.pending_camera
                    self.pending_camera = None

                if next_camera is not None and next_camera != self.current_camera:
                    old_camera = self.current_camera
                    self.all_leds_off()
                    cap.release()
                    cap = None
                    time.sleep(0.15)
                    try:
                        cap = self.open_camera(next_camera)
                        self.current_camera = next_camera
                        self.camera_changed.emit(
                            self.camera_name(next_camera), next_camera
                        )
                        self.emit_status(
                            f"{self.camera_name(next_camera)} 카메라로 전환 완료"
                        )
                    except Exception as e:
                        self.emit_status(
                            f"카메라 전환 실패: {e}. 이전 카메라를 다시 엽니다."
                        )
                        cap = self.open_camera(old_camera)
                        self.current_camera = old_camera
                        self.camera_changed.emit(
                            self.camera_name(old_camera), old_camera
                        )

                with self.lock:
                    led_request = self.pending_led
                    self.pending_led = None
                if led_request is not None:
                    try:
                        self.apply_led(self.current_camera, led_request)
                        self.led_changed.emit(led_request)
                        self.emit_status(
                            f"{self.camera_name(self.current_camera)} LED "
                            f"{'ON' if led_request else 'OFF'} 설정값 확인 완료"
                        )
                    except Exception as exc:
                        self.led_failed.emit(str(exc))
                        self.emit_status(f"LED 제어 실패: {exc}")

                ok, frame = cap.read()

                if not ok or frame is None:
                    self.emit_status("카메라 프레임 읽기 실패")
                    time.sleep(0.03)
                    continue

                with self.lock:
                    enroll_name = self.pending_enroll_name
                    self.pending_enroll_name = None

                    delete_name = self.pending_delete_name
                    self.pending_delete_name = None

                    threshold = self.threshold

                if delete_name:
                    db.delete(delete_name)
                    self.db_ready.emit(db.unique_names)
                    self.emit_status(f"'{delete_name}' 삭제 완료")

                try:
                    faces = detector.detect(
                        frame,
                        conf_thresh=self.args.det_thresh,
                        nms_thresh=self.args.nms_thresh,
                        top_k=10,
                    )
                except Exception as e:
                    faces = []
                    self.emit_status(f"얼굴 검출 오류: {e}")

                # 등록 버튼이 눌린 프레임: 가장 큰 얼굴 1개 저장
                if enroll_name:
                    if len(faces) == 0:
                        self.emit_status("등록 실패: 얼굴이 검출되지 않았습니다.")
                    else:
                        face = faces[0]

                        try:
                            aligned = align_face_112(frame, face.landmarks)
                            emb = recognizer.embed(aligned)

                            db.add_or_update(enroll_name, emb)
                            self.db_ready.emit(db.unique_names)

                            registered_count = db.sample_count(enroll_name)

                            draw_face(
                                frame,
                                face,
                                f"REGISTERED: {enroll_name} #{registered_count}",
                                known=True,
                            )

                            self.emit_status(
                                f"'{enroll_name}' 얼굴 사진 추가 완료 "
                                f"(총 {registered_count}장)"
                            )
                        except Exception as e:
                            self.emit_status(f"등록 실패: {e}")

                # 기본 상태: 판독 모드
                else:
                    for face in faces:
                        try:
                            aligned = align_face_112(frame, face.landmarks)
                            emb = recognizer.embed(aligned)

                            name, sim = db.search(emb, threshold=threshold)
                            known = name != "unknown"

                            label = f"{name} {sim:.2f}"
                            draw_face(frame, face, label, known)

                        except Exception as e:
                            x1, y1, x2, y2 = face.box
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                            cv2.putText(
                                frame,
                                "recognition error",
                                (x1, max(25, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 0, 255),
                                2,
                                cv2.LINE_AA,
                            )
                            print(f"[WARN] recognition error: {e}")

                now = time.time()
                dt = now - prev_t
                prev_t = now

                if dt > 0:
                    fps_now = 1.0 / dt
                    fps_smooth = fps_now if fps_smooth == 0 else fps_smooth * 0.9 + fps_now * 0.1

                cv2.putText(
                    frame,
                    f"FPS {fps_smooth:.1f} | faces {len(faces)} | "
                    f"people {len(db.unique_names)} | samples {len(db.names)} | "
                    f"TH {threshold:.2f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                self.frame_ready.emit(bgr_to_qimage(frame))

        except Exception as e:
            fatal_error = True
            self.emit_status(f"치명적 오류: {e}")
            self.led_failed.emit(str(e))

        finally:
            if cap is not None:
                cap.release()
            try:
                self.all_leds_off()
            except Exception as exc:
                self.led_failed.emit(str(exc))
                print(f"[WARN] 종료 시 LED OFF 확인 실패: {exc}", flush=True)

            if detector is not None:
                detector.release()

            if recognizer is not None:
                recognizer.release()

            if not fatal_error:
                self.emit_status("종료됨")


# ============================================================
# GUI
# ============================================================

class MainWindow(QMainWindow):
    def __init__(self, args):
        super().__init__()

        self.args = args
        self.worker = VideoWorker(args)

        self.setWindowTitle("RK3588 NPU Face Recognition GUI Demo")
        self.resize(1200, 800)

        self.video_label = QLabel()
        # RGB_IR_COMPACT_LAYOUT_V1
        self.video_label.setMinimumSize(1, 1)
        self.video_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: black; color: white;")
        self.video_label.setText("Camera loading...")

        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("등록할 이름 입력")

        self.register_button = QPushButton("등록")
        self.register_button.clicked.connect(self.on_register_clicked)

        self.delete_button = QPushButton("선택 삭제")
        self.delete_button.clicked.connect(self.on_delete_clicked)

        self.camera_button = QPushButton()
        self.camera_button.clicked.connect(self.on_camera_clicked)
        self.current_camera = args.camera
        self.update_camera_button(
            "RGB" if args.camera == args.rgb_camera else "IR", args.camera
        )

        self.led_button = QPushButton("LED 초기화 중...")
        self.led_button.setEnabled(False)
        self.led_button.setCheckable(True)
        self.led_button.toggled.connect(self.on_led_toggled)

        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.1, 0.9)
        self.threshold_spin.setSingleStep(0.01)
        self.threshold_spin.setDecimals(2)
        self.threshold_spin.setValue(args.threshold)
        self.threshold_spin.valueChanged.connect(self.on_threshold_changed)

        self.db_list = QListWidget()
        self.db_list.setMinimumHeight(60)
        self.db_list.setMaximumHeight(110)

        self.status_label = QLabel("준비 중...")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("font-weight: bold;")

        right_panel = QVBoxLayout()
        right_panel.setContentsMargins(6, 6, 6, 6)
        right_panel.setSpacing(3)
        right_panel.addWidget(QLabel("카메라 / LED"))
        right_panel.addWidget(self.camera_button)
        right_panel.addWidget(self.led_button)
        right_panel.addSpacing(5)

        right_panel.addWidget(QLabel("등록 이름"))
        right_panel.addWidget(self.name_input)
        right_panel.addWidget(self.register_button)
        right_panel.addSpacing(5)

        right_panel.addWidget(QLabel("판독 Threshold"))
        right_panel.addWidget(self.threshold_spin)
        right_panel.addSpacing(5)

        right_panel.addWidget(QLabel("등록된 사람"))
        right_panel.addWidget(self.db_list)
        right_panel.addWidget(self.delete_button)
        right_panel.addSpacing(5)

        right_panel.addWidget(QLabel("상태"))
        right_panel.addWidget(self.status_label)
        right_panel.addStretch()

        settings_widget = QWidget()
        settings_widget.setLayout(right_panel)
        settings_font = settings_widget.font()
        settings_font.setPointSize(9)
        settings_widget.setFont(settings_font)
        for control in (self.camera_button, self.led_button, self.name_input,
                        self.register_button, self.threshold_spin, self.delete_button):
            control.setMinimumHeight(24)
        self.settings_scroll = QScrollArea()
        self.settings_scroll.setWidgetResizable(True)
        self.settings_scroll.setFixedWidth(240)
        self.settings_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.settings_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.settings_scroll.setWidget(settings_widget)
        main_layout = QHBoxLayout()
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(6)
        main_layout.addWidget(self.video_label, stretch=1)
        main_layout.addWidget(self.settings_scroll)

        root = QWidget()
        root.setLayout(main_layout)
        self.setCentralWidget(root)

        self.worker.frame_ready.connect(self.update_frame)
        self.worker.status_ready.connect(self.update_status)
        self.worker.db_ready.connect(self.update_db_list)
        self.worker.camera_changed.connect(self.update_camera_button)
        self.worker.led_changed.connect(self.update_led_button)
        self.worker.led_failed.connect(self.on_led_failed)

        self.worker.start()

    def update_frame(self, qimg: QImage):
        pixmap = QPixmap.fromImage(qimg)
        scaled = pixmap.scaled(
            self.video_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.video_label.setPixmap(scaled)

    def update_status(self, text: str):
        self.status_label.setText(text)

    def update_db_list(self, names: List[str]):
        self.db_list.clear()
        for name in names:
            self.db_list.addItem(name)

    def on_register_clicked(self):
        name = self.name_input.text().strip()

        if not name:
            QMessageBox.warning(self, "등록 실패", "등록할 이름을 입력하세요.")
            return

        self.worker.request_enroll(name)
        self.status_label.setText(f"등록 요청됨: {name}")

    def on_delete_clicked(self):
        item = self.db_list.currentItem()

        if item is None:
            QMessageBox.warning(self, "삭제 실패", "삭제할 사람을 선택하세요.")
            return

        name = item.text().strip()

        ret = QMessageBox.question(
            self,
            "삭제 확인",
            f"'{name}' 등록 정보를 삭제할까요?",
            QMessageBox.Yes | QMessageBox.No,
        )

        if ret == QMessageBox.Yes:
            self.worker.request_delete(name)

    def on_threshold_changed(self, value: float):
        self.worker.set_threshold(value)

    def update_camera_button(self, name: str, index: int):
        self.current_camera = index
        target = "IR" if index == self.args.rgb_camera else "RGB"
        self.camera_button.setText(
            f"현재: {name} (/dev/video{index})  →  {target} 전환"
        )

    def on_camera_clicked(self):
        if self.current_camera == self.args.rgb_camera:
            target = self.args.ir_camera
        else:
            target = self.args.rgb_camera
        self.camera_button.setEnabled(False)
        self.status_label.setText(f"/dev/video{target} 전환 중...")
        self.worker.request_camera(target)
        # camera_changed 신호가 오면 버튼 문구와 상태가 갱신됩니다.
        self.camera_button.setEnabled(True)

    def on_led_toggled(self, checked: bool):
        self.led_button.setText("LED 처리 중...")
        self.led_button.setEnabled(False)
        self.worker.set_led(checked)

    def update_led_button(self, enabled: bool):
        self.led_button.blockSignals(True)
        self.led_button.setChecked(enabled)
        self.led_button.setText("현재 ON → OFF" if enabled else "현재 OFF → ON")
        self.led_button.setEnabled(True)
        self.led_button.blockSignals(False)

    def on_led_failed(self, error: str):
        self.led_button.blockSignals(True)
        self.led_button.setChecked(False)
        self.led_button.setText("LED 상태 미확인 → ON 요청")
        self.led_button.setEnabled(self.worker.isRunning())
        self.led_button.blockSignals(False)
        self.status_label.setText(f"LED 제어 확인 필요: {error}")

    def closeEvent(self, event):
        self.worker.stop()
        self.worker.wait()
        event.accept()


# ============================================================
# Main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    add_camera_args(parser)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)

    parser.add_argument("--det-model")
    parser.add_argument("--det-input-h", type=int, default=480)
    parser.add_argument("--det-input-w", type=int, default=640)
    parser.add_argument(
        "--det-name",
        default="retinaface",
        choices=["retinaface", "slim", "rfb"],
    )
    parser.add_argument("--det-thresh", type=float, default=0.65)
    parser.add_argument("--nms-thresh", type=float, default=0.35)
    parser.add_argument(
        "--det-data-format",
        default="nhwc",
        choices=["nhwc", "nchw"],
    )
    parser.add_argument(
        "--det-color",
        default="bgr",
        choices=["bgr", "rgb"],
    )

    parser.add_argument("--rec-model")
    parser.add_argument(
        "--rec-preprocess",
        default="arcface",
        choices=["arcface", "zero_one", "none"],
    )
    parser.add_argument(
        "--rec-data-format",
        default="nhwc",
        choices=["nhwc", "nchw"],
    )
    parser.add_argument(
        "--rec-color",
        default="rgb",
        choices=["rgb", "bgr"],
    )

    parser.add_argument(
        "--core",
        default="012",
        choices=["auto", "0", "1", "2", "012"],
    )

    parser.add_argument("--db", default="faces_db.npz")
    parser.add_argument("--threshold", type=float, default=0.45)

    args = parser.parse_args()
    if not args.list_cameras and (not args.det_model or not args.rec_model):
        parser.error("--det-model and --rec-model are required for GUI")
    return args


def main():
    args = parse_args()
    try:
        resolve_args(args)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        return 1
    if args.list_cameras:
        return 0

    print("========== RK3588 Face Recognition GUI ==========")
    print("camera:", args.camera)
    print("det_model:", args.det_model)
    print("rec_model:", args.rec_model)
    print("det_data_format:", args.det_data_format)
    print("det_color:", args.det_color)
    print("rec_data_format:", args.rec_data_format)
    print("rec_color:", args.rec_color)
    print("rec_preprocess:", args.rec_preprocess)
    print("threshold:", args.threshold)
    print("=================================================")

    app = QApplication(sys.argv)
    win = MainWindow(args)
    win.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    sys.exit(main())
