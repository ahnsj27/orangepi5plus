#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Orange Pi 5 Plus / RK3588 NPU face recognition demo

Pipeline:
  USB camera -> RetinaFace RKNN detector -> 5-point align
  -> ArcFace/MobileFaceNet RKNN embedding -> cosine matching

Assumptions:
  1. Detector RKNN output is RetinaFace-style:
     loc:   [1, N, 4] or [N, 4]
     conf:  [1, N, 2] or [N, 2] or [N, 1]
     landm: [1, N, 10] or [N, 10]
  2. Recognizer RKNN input is 112x112 face image.
  3. Recognizer output is embedding vector, commonly 128/512-dim.

If your detector is SCRFD/YoloFace instead of RetinaFace, replace only
RetinaFaceDetector.postprocess().
"""

import argparse
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from rknnlite.api import RKNNLite


# -----------------------------
# Utility
# -----------------------------

def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = x.astype(np.float32).reshape(-1)
    return x / max(np.linalg.norm(x), eps)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(l2_normalize(a), l2_normalize(b)))


def get_rknn_core_mask(core: str):
    """
    core:
      auto, 0, 1, 2, 012
    """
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
            raise FileNotFoundError(model_path)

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
            raise RuntimeError("RKNN inference returned None")
        return outputs

    def release(self):
        if self.rknn is not None:
            self.rknn.release()
            self.rknn = None


# -----------------------------
# RetinaFace detector
# -----------------------------

@dataclass
class Face:
    box: Tuple[int, int, int, int]
    score: float
    landmarks: np.ndarray  # shape [5, 2]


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
    ):
        if model_name not in self.CONFIGS:
            raise ValueError(f"Unsupported detector model_name: {model_name}")

        self.runner = RKNNRunner(model_path, core=core)
        self.input_h, self.input_w = input_hw
        self.data_format = data_format.lower()

        cfg = self.CONFIGS[model_name]
        self.variance = cfg["variance"]
        self.priors = PriorBox(
            cfg["min_sizes"],
            cfg["steps"],
            image_size_hw=input_hw,
        ).forward()

    def release(self):
        self.runner.release()

    def preprocess(self, bgr: np.ndarray) -> Tuple[np.ndarray, Dict]:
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
            borderType=cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )

        # Most RetinaFace RKNN examples use NHWC float32.
        inp = padded.astype(np.float32)
        inp = np.expand_dims(inp, axis=0)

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
        loc = conf = landm = None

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
        top_k: int = 20,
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
        conf_scores = scores[keep]
        landm = landm[keep]
        priors = priors[keep]

        boxes = self._decode_boxes(loc, priors)
        landmarks = self._decode_landmarks(landm, priors)

        # normalized -> detector input pixel
        boxes[:, [0, 2]] *= self.input_w
        boxes[:, [1, 3]] *= self.input_h
        landmarks[:, 0::2] *= self.input_w
        landmarks[:, 1::2] *= self.input_h

        # detector input pixel -> original frame pixel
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

        # OpenCV NMSBoxes wants [x, y, w, h]
        xywh = []
        for b in boxes:
            x1, y1, x2, y2 = b
            xywh.append([float(x1), float(y1), float(x2 - x1), float(y2 - y1)])

        idxs = cv2.dnn.NMSBoxes(
            bboxes=xywh,
            scores=conf_scores.astype(float).tolist(),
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
                    score=float(conf_scores[i]),
                    landmarks=lm.astype(np.float32),
                )
            )

        faces.sort(
            key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]),
            reverse=True,
        )
        return faces


# -----------------------------
# Face alignment + recognition
# -----------------------------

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
    """
    landmarks order:
      left_eye, right_eye, nose, left_mouth, right_mouth
    """
    src = landmarks.astype(np.float32)
    dst = ARC_FACE_DST.copy()

    transform, _ = cv2.estimateAffinePartial2D(
        src,
        dst,
        method=cv2.LMEDS,
    )

    if transform is None:
        raise RuntimeError("Failed to estimate face alignment transform")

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
    ):
        self.runner = RKNNRunner(model_path, core=core)
        self.data_format = data_format.lower()
        self.preprocess_mode = preprocess_mode.lower()

    def release(self):
        self.runner.release()

    def _preprocess(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(aligned_bgr_112, cv2.COLOR_BGR2RGB)
        x = rgb.astype(np.float32)

        # Many ArcFace/MobileFaceNet models expect [-1, 1].
        # If your RKNN conversion already has mean/std baked in,
        # run with --rec-preprocess none.
        if self.preprocess_mode == "arcface":
            x = (x - 127.5) / 128.0
        elif self.preprocess_mode == "zero_one":
            x = x / 255.0
        elif self.preprocess_mode == "none":
            pass
        else:
            raise ValueError(f"Unknown rec preprocess: {self.preprocess_mode}")

        if self.data_format == "nchw":
            x = np.transpose(x, (2, 0, 1))

        x = np.expand_dims(x, axis=0).astype(np.float32)
        return x

    def embed(self, aligned_bgr_112: np.ndarray) -> np.ndarray:
        inp = self._preprocess(aligned_bgr_112)
        outputs = self.runner.infer(inp, data_format=self.data_format)

        # Use first output as embedding.
        emb = np.asarray(outputs[0]).reshape(-1).astype(np.float32)
        return l2_normalize(emb)


# -----------------------------
# Face DB
# -----------------------------

class FaceDB:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.names: List[str] = []
        self.embeddings: List[np.ndarray] = []
        self.load()

    def load(self):
        if not os.path.exists(self.db_path):
            return

        data = np.load(self.db_path, allow_pickle=False)
        self.names = [str(x) for x in data["names"].tolist()]
        self.embeddings = [
            l2_normalize(e) for e in data["embeddings"].astype(np.float32)
        ]

    def save(self):
        if not self.embeddings:
            return

        names = np.asarray(self.names)
        embeddings = np.stack(self.embeddings).astype(np.float32)
        np.savez_compressed(self.db_path, names=names, embeddings=embeddings)

    def add(self, name: str, emb: np.ndarray):
        emb = l2_normalize(emb)

        # 같은 이름이 있으면 갱신
        for i, n in enumerate(self.names):
            if n == name:
                self.embeddings[i] = emb
                self.save()
                return

        self.names.append(name)
        self.embeddings.append(emb)
        self.save()

    def search(self, emb: np.ndarray, threshold: float) -> Tuple[str, float]:
        if not self.embeddings:
            return "unknown", 0.0

        sims = [cosine_similarity(emb, ref) for ref in self.embeddings]
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])

        if best_score >= threshold:
            return self.names[best_idx], best_score

        return "unknown", best_score


# -----------------------------
# Camera + demo loop
# -----------------------------

def open_camera(index: int, width: int, height: int, fps: int):
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {index}")

    # USB 카메라에서 MJPG가 CPU 사용량/대역폭 면에서 유리한 경우가 많음.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    return cap


def draw_face(frame: np.ndarray, face: Face, name: str, sim: float):
    x1, y1, x2, y2 = face.box

    color = (0, 255, 0) if name != "unknown" else (0, 0, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    for x, y in face.landmarks.astype(int):
        cv2.circle(frame, (int(x), int(y)), 2, (255, 255, 0), -1)

    label = f"{name} {sim:.2f}" if name != "unknown" else f"unknown {sim:.2f}"
    cv2.putText(
        frame,
        label,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
        cv2.LINE_AA,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)

    parser.add_argument("--det-model", required=True)
    parser.add_argument("--det-input-h", type=int, default=480)
    parser.add_argument("--det-input-w", type=int, default=640)
    parser.add_argument("--det-name", default="retinaface", choices=["retinaface", "slim", "rfb"])
    parser.add_argument("--det-thresh", type=float, default=0.65)
    parser.add_argument("--nms-thresh", type=float, default=0.35)

    parser.add_argument("--rec-model", required=True)
    parser.add_argument("--rec-preprocess", default="arcface", choices=["arcface", "zero_one", "none"])

    parser.add_argument("--core", default="012", choices=["auto", "0", "1", "2", "012"])
    parser.add_argument("--db", default="faces_db.npz")
    parser.add_argument("--threshold", type=float, default=0.42)

    parser.add_argument("--enroll-name", default=None)
    parser.add_argument("--enroll-samples", type=int, default=20)

    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    detector = RetinaFaceDetector(
        model_path=args.det_model,
        input_hw=(args.det_input_h, args.det_input_w),
        model_name=args.det_name,
        core=args.core,
        data_format="nhwc",
    )

    recognizer = FaceRecognizer(
        model_path=args.rec_model,
        core=args.core,
        data_format="nhwc",
        preprocess_mode=args.rec_preprocess,
    )

    db = FaceDB(args.db)
    cap = open_camera(args.camera, args.width, args.height, args.fps)

    enroll_embeddings: List[np.ndarray] = []
    prev_t = time.time()
    fps_smooth = 0.0

    print("[INFO] Press q to quit.")
    if args.enroll_name:
        print(f"[INFO] Enroll mode: {args.enroll_name}")
        print("[INFO] Look at the camera. Largest detected face will be registered.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[WARN] Camera frame read failed")
                continue

            faces = detector.detect(
                frame,
                conf_thresh=args.det_thresh,
                nms_thresh=args.nms_thresh,
                top_k=10,
            )

            for idx, face in enumerate(faces):
                try:
                    aligned = align_face_112(frame, face.landmarks)
                    emb = recognizer.embed(aligned)
                except Exception as e:
                    print(f"[WARN] Recognition failed: {e}")
                    continue

                if args.enroll_name:
                    # 등록은 가장 큰 얼굴 1개만 사용
                    if idx == 0:
                        enroll_embeddings.append(emb)
                        draw_face(
                            frame,
                            face,
                            f"enrolling {len(enroll_embeddings)}/{args.enroll_samples}",
                            1.0,
                        )

                        if len(enroll_embeddings) >= args.enroll_samples:
                            mean_emb = l2_normalize(np.mean(np.stack(enroll_embeddings), axis=0))
                            db.add(args.enroll_name, mean_emb)
                            print(f"[OK] Enrolled '{args.enroll_name}' into {args.db}")
                            return
                else:
                    name, sim = db.search(emb, threshold=args.threshold)
                    draw_face(frame, face, name, sim)

            now = time.time()
            dt = now - prev_t
            prev_t = now
            if dt > 0:
                fps_now = 1.0 / dt
                fps_smooth = fps_now if fps_smooth == 0 else fps_smooth * 0.9 + fps_now * 0.1

            cv2.putText(
                frame,
                f"FPS {fps_smooth:.1f} | faces {len(faces)} | db {len(db.names)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if not args.headless:
                cv2.imshow("RK3588 NPU Face Recognition Demo", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

    finally:
        cap.release()
        detector.release()
        recognizer.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

