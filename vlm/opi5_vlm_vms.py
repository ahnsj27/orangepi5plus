#!/usr/bin/env python3
"""
Orange Pi 5 Plus (RK3588) Dual-USB Camera DX-M1 NPU + RK3588 NPU(RKNN/RKLLM) VLM + VMS
======================================================================================

아키텍처:
1. Dual USB Camera Capture (V4L2 + MJPG):
   - 연결된 USB 카메라 2대(/dev/video0, /dev/video2 또는 자동 탐색) 병렬 캡처
   - Side-by-Side 통합 스트림(/video_feed/side_by_side) 및 개별 채널(/video_feed/0, /video_feed/1)

2. Fast AI Stage — DEEPX DX-M1 NPU + PPE 안전장비 탐지:
   - DEEPX DX-M1 NPU (libdxrt.so + yolov8s.dxnn): 실시간 사람/사물 80종 고속 탐지
   - PPE 안전장비 모델 (ppe_yolov8.onnx 또는 --dx-ppe-model .dxnn):
     안전모(Hardhat/NO-Hardhat), 안전조끼(Safety Vest/NO-Safety Vest), 마스크, 중장비, 차량 인식
   - DX-M1 NPU가 사람/객체를 고속 탐지하고, 사람이 감지될 때 PPE 모델로 안전모/안전조끼 착용 여부를 정밀 판별

3. Deep AI Stage — RK3588 내장 NPU VLM (RKNN + RKLLM):
   - Vision Encoder: Qwen2-VL-2B-Instruct.rknn (RK3588 NPU Core 0/1/2, rknnlite)
   - Multimodal LLM: Qwen2-VL-2B-Instruct.rkllm (RK3588 NPU, librkllmrt.so)
   - PPE 위반 이벤트 비동기 정밀 검증 + 웹 대시보드 실시간 카메라 VLM 질의 지원

4. VMS (Video Management System):
   - 웹 대시보드 (기본 포트 8080), SQLite 이벤트 DB, 스냅샷(.jpg) 및 전후 클립(.mp4) 저장
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import logging
import os
import queue
import re
import signal
import socket
import sqlite3
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Logging Safety Patch (rknnlite 임포트 후 logging._nameToLevel 손상 복구)
# ---------------------------------------------------------------------------
def _ensure_standard_logging_levels() -> None:
    std_levels = {
        "CRITICAL": logging.CRITICAL,
        "FATAL": logging.FATAL,
        "ERROR": logging.ERROR,
        "WARN": logging.WARNING,
        "WARNING": logging.WARNING,
        "INFO": logging.INFO,
        "DEBUG": logging.DEBUG,
        "NOTSET": logging.NOTSET,
    }
    name_to_level = getattr(logging, "_nameToLevel", None)
    if isinstance(name_to_level, dict):
        for k, v in std_levels.items():
            name_to_level.setdefault(k, v)


try:
    from rknnlite.api import RKNNLite  # type: ignore

    HAS_RKNN = True
except Exception:
    RKNNLite = None
    HAS_RKNN = False

try:
    import onnxruntime as ort  # type: ignore

    HAS_ORT = True
except Exception:
    ort = None
    HAS_ORT = False

_ensure_standard_logging_levels()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(threadName)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("opi5_dx_vlm_vms")


# ---------------------------------------------------------------------------
# Labels & Default Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_DXRT_LIB = "/usr/local/lib/libdxrt.so"
DEFAULT_DX_YOLO_MODEL = "/home/orangepi/nfs/deepx/models/yolov8s.dxnn"
DEFAULT_DX_YOLO_NAMES = "/home/orangepi/nfs/deepx/yolov8s_test/names.txt"
DEFAULT_PPE_ONNX_MODEL = "/home/orangepi/nfs/rkllm/models/ppe/ppe_yolov8.onnx"
DEFAULT_PPE_NAMES = "/home/orangepi/nfs/rkllm/models/ppe/ppe_classes.names"
DEFAULT_RKLLM_LIB = "/home/orangepi/nfs/rkllm/rknn-llm/rkllm-runtime/Linux/librkllm_api/aarch64/librkllmrt.so"
DEFAULT_RKLLM_MODEL = "/home/orangepi/nfs/rkllm/models/qwen2-vl-2b/Qwen2-VL-2B-Instruct.rkllm"
DEFAULT_VISION_RKNN = "/home/orangepi/nfs/rkllm/models/qwen2-vl-2b/Qwen2-VL-2B-Instruct.rknn"

LABEL_ALIASES: Dict[str, str] = {
    "person": "person",
    "worker": "person",
    "human": "person",
    "hardhat": "helmet",
    "helmet": "helmet",
    "safety_helmet": "helmet",
    "hard-hat": "helmet",
    "no-hardhat": "no_helmet",
    "no_hardhat": "no_helmet",
    "no-helmet": "no_helmet",
    "no_helmet": "no_helmet",
    "safety_vest": "vest",
    "safety-vest": "vest",
    "vest": "vest",
    "no-safety_vest": "no_vest",
    "no-safety-vest": "no_vest",
    "no_safety_vest": "no_vest",
    "no-vest": "no_vest",
    "no_vest": "no_vest",
    "mask": "mask",
    "no-mask": "no_mask",
    "no_mask": "no_mask",
    "safety_cone": "safety_cone",
    "machinery": "machinery",
    "excavator": "machinery",
    "forklift": "machinery",
    "vehicle": "vehicle",
    "truck": "vehicle",
    "car": "vehicle",
    "bus": "vehicle",
    "fire": "fire",
    "smoke": "smoke",
}

COLOR_MAP: Dict[str, Tuple[int, int, int]] = {
    "person": (255, 200, 0),
    "helmet": (34, 197, 94),
    "vest": (0, 220, 220),
    "mask": (34, 197, 94),
    "no_helmet": (0, 0, 255),
    "no_vest": (0, 80, 255),
    "no_mask": (0, 140, 255),
    "fire": (0, 0, 255),
    "smoke": (128, 128, 255),
    "machinery": (255, 140, 0),
    "vehicle": (255, 140, 0),
    "safety_cone": (0, 165, 255),
}


@dataclass
class AppConfig:
    cam0_source: str = "auto"
    cam1_source: str = "auto"
    cam0_name: str = "CAM-01 (Left)"
    cam1_name: str = "CAM-02 (Right)"
    width: int = 640
    height: int = 480
    fps: int = 20
    sbs_pane_width: int = 640
    sbs_pane_height: int = 480

    # DX-M1 NPU + PPE Safety Detector
    dxrt_lib: str = DEFAULT_DXRT_LIB
    dx_yolo_model: str = DEFAULT_DX_YOLO_MODEL
    dx_yolo_names: str = DEFAULT_DX_YOLO_NAMES
    dx_ppe_model: str = ""  # 추후 PPE .dxnn 컴파일 시 지정 가능
    ppe_onnx_model: str = DEFAULT_PPE_ONNX_MODEL
    ppe_names: str = DEFAULT_PPE_NAMES
    conf_threshold: float = 0.35
    ppe_conf_threshold: float = 0.30
    iou_threshold: float = 0.45
    infer_every_n_frames: int = 2
    ppe_always: bool = False  # False: DX-M1에서 사람 감지 시에만 PPE ONNX 실행

    enable_spatial_ppe_check: bool = True
    violation_streak_frames: int = 3
    event_cooldown_sec: float = 20.0

    # RK3588 NPU VLM (RKNN + RKLLM)
    vlm_enabled: bool = True
    rkllm_lib: str = DEFAULT_RKLLM_LIB
    rkllm_model: str = DEFAULT_RKLLM_MODEL
    vision_rknn: str = DEFAULT_VISION_RKNN
    vlm_max_new_tokens: int = 320
    vlm_max_context_len: int = 2048

    # VMS Storage
    storage_dir: Path = field(default_factory=lambda: SCRIPT_DIR / "vms_data")
    pre_roll_sec: float = 4.0
    post_roll_sec: float = 6.0
    max_storage_mb: int = 2048

    host: str = "0.0.0.0"
    port: int = 8080


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------
@dataclass
class Detection:
    class_id: int
    raw_label: str
    canonical_label: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    source: str = "dx-m1"


@dataclass
class SafetyAssessment:
    person_count: int = 0
    object_counts: Dict[str, int] = field(default_factory=dict)
    violations: List[str] = field(default_factory=list)
    violation_boxes: List[Tuple[Tuple[int, int, int, int], str]] = field(default_factory=list)
    ppe_checked: bool = False

    @property
    def has_violation(self) -> bool:
        return len(self.violations) > 0


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------
def discover_usb_cameras() -> List[str]:
    devs: List[str] = []
    for link in sorted(glob.glob("/dev/v4l/by-path/*-video-index0")):
        real = os.path.realpath(link)
        if real.startswith("/dev/video") and real not in devs:
            devs.append(real)
    if not devs:
        for candidate in ("/dev/video0", "/dev/video2"):
            if os.path.exists(candidate):
                devs.append(candidate)
    return devs


def parse_camera_source(src: str) -> Any:
    src = src.strip()
    return int(src) if src.isdigit() else src


def normalize_label(raw: str) -> str:
    key = raw.strip().lower().replace(" ", "_")
    return LABEL_ALIASES.get(key, key)


def load_names_file(path: str, fallback: List[str]) -> List[str]:
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            loaded = [line.strip() for line in f if line.strip() and not line.startswith("#")]
            if loaded:
                return loaded
    return list(fallback)


def letterbox_bgr(im: np.ndarray, new_shape: int = 640, color: Tuple[int, int, int] = (114, 114, 114)):
    h, w = im.shape[:2]
    r = min(new_shape / h, new_shape / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw = (new_shape - nw) / 2.0
    dh = (new_shape - nh) / 2.0
    if (w, h) != (nw, nh):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, r, left, top


def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_thres: float = 0.45) -> List[int]:
    if boxes.size == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[np.where(iou <= iou_thres)[0] + 1]
    return keep


def box_overlap_ratio(inner: Tuple[int, int, int, int], region: Tuple[int, int, int, int]) -> float:
    ix1 = max(inner[0], region[0])
    iy1 = max(inner[1], region[1])
    ix2 = min(inner[2], region[2])
    iy2 = min(inner[3], region[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    inner_area = max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / float(inner_area)


def expand2square(rgb: np.ndarray, bg_val: int = 128) -> np.ndarray:
    h, w = rgb.shape[:2]
    if h == w:
        return rgb
    size = max(h, w)
    out = np.full((size, size, 3), bg_val, dtype=np.uint8)
    y0 = (size - h) // 2
    x0 = (size - w) // 2
    out[y0 : y0 + h, x0 : x0 + w] = rgb
    return out


def get_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def list_video_devices() -> List[str]:
    return sorted(glob.glob("/dev/video*"))


def make_placeholder_frame(text: str, width: int = 640, height: int = 480) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = (18, 24, 34)
    cv2.putText(
        img, text, (24, height // 2),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 120, 255), 2, cv2.LINE_AA,
    )
    return img


def compose_side_by_side(
    left: Optional[np.ndarray],
    right: Optional[np.ndarray],
    pane_w: int,
    pane_h: int,
    left_label: str,
    right_label: str,
) -> np.ndarray:
    l_img = (
        cv2.resize(left, (pane_w, pane_h), interpolation=cv2.INTER_AREA)
        if left is not None
        else make_placeholder_frame(f"{left_label} - WAITING...", pane_w, pane_h)
    )
    r_img = (
        cv2.resize(right, (pane_w, pane_h), interpolation=cv2.INTER_AREA)
        if right is not None
        else make_placeholder_frame(f"{right_label} - WAITING...", pane_w, pane_h)
    )
    divider = np.full((pane_h, 4, 3), (56, 189, 248), dtype=np.uint8)
    return np.hstack([l_img, divider, r_img])


# ---------------------------------------------------------------------------
# Stage 1A: DEEPX DX-M1 NPU YOLOv8 Detector (libdxrt.so)
# ---------------------------------------------------------------------------
class DXM1YoloDetector:
    def __init__(self, dxrt_lib: str, model_path: str, names_path: str, conf: float = 0.35, iou: float = 0.45):
        self.model_path = model_path
        self.model_name = os.path.basename(model_path)
        self.conf = conf
        self.iou = iou
        self.names = load_names_file(names_path, [])
        self.lock = threading.Lock()
        self.lib = None
        self.engine = None
        self.out_buf = None
        self.num_attrs = 0

        if not (dxrt_lib and os.path.exists(dxrt_lib) and model_path and os.path.exists(model_path)):
            raise FileNotFoundError(f"DX-M1 library or model not found: {dxrt_lib}, {model_path}")

        self.lib = ctypes.CDLL(dxrt_lib)
        self.lib.dxrt_engine_create.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        self.lib.dxrt_engine_create.restype = ctypes.c_int
        self.lib.dxrt_engine_get_input_size.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        self.lib.dxrt_engine_get_input_size.restype = ctypes.c_int
        self.lib.dxrt_engine_get_output_size.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        self.lib.dxrt_engine_get_output_size.restype = ctypes.c_int
        self.lib.dxrt_engine_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        self.lib.dxrt_engine_run.restype = ctypes.c_int
        self.lib.dxrt_engine_destroy.argtypes = [ctypes.c_void_p]

        self.engine = ctypes.c_void_p()
        rc = self.lib.dxrt_engine_create(model_path.encode("utf-8"), None, ctypes.byref(self.engine))
        if rc != 0:
            raise RuntimeError(f"dxrt_engine_create failed (rc={rc})")

        in_sz, out_sz = ctypes.c_uint64(), ctypes.c_uint64()
        self.lib.dxrt_engine_get_input_size(self.engine, ctypes.byref(in_sz))
        self.lib.dxrt_engine_get_output_size(self.engine, ctypes.byref(out_sz))
        out_floats = out_sz.value // 4
        self.num_attrs = out_floats // 8400
        self.out_buf = np.empty(out_floats, dtype=np.float32)
        logger.info(
            "[DX-M1 NPU] 모델 로드 완료: %s (in=%dB, out=%dB, classes=%d)",
            self.model_name, in_sz.value, out_sz.value, max(0, self.num_attrs - 4),
        )

    def detect(self, frame: np.ndarray, source_tag: str = "dx-m1") -> Tuple[List[Detection], float]:
        orig_h, orig_w = frame.shape[:2]
        im640, ratio, pad_x, pad_y = letterbox_bgr(frame, 640)
        in_buf = np.ascontiguousarray(im640, dtype=np.uint8)

        with self.lock:
            t0 = time.perf_counter()
            rc = self.lib.dxrt_engine_run(self.engine, in_buf.ctypes.data, self.out_buf.ctypes.data)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            if rc != 0:
                return [], infer_ms
            pred = self.out_buf.reshape(self.num_attrs, 8400).T.copy()

        cls_scores = pred[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(cls_scores)), cls_ids]
        mask = confs >= self.conf
        if not np.any(mask):
            return [], infer_ms

        b_xywh = pred[mask, :4]
        b_xyxy = np.empty_like(b_xywh)
        b_xyxy[:, 0] = b_xywh[:, 0] - b_xywh[:, 2] * 0.5
        b_xyxy[:, 1] = b_xywh[:, 1] - b_xywh[:, 3] * 0.5
        b_xyxy[:, 2] = b_xywh[:, 0] + b_xywh[:, 2] * 0.5
        b_xyxy[:, 3] = b_xywh[:, 1] + b_xywh[:, 3] * 0.5
        m_scores = confs[mask]
        m_cls = cls_ids[mask]
        keep = nms_numpy(b_xyxy, m_scores, self.iou)

        dets: List[Detection] = []
        for k in keep:
            bx = b_xyxy[k].copy()
            bx[[0, 2]] = np.clip((bx[[0, 2]] - pad_x) / ratio, 0, orig_w - 1)
            bx[[1, 3]] = np.clip((bx[[1, 3]] - pad_y) / ratio, 0, orig_h - 1)
            cid = int(m_cls[k])
            raw_lbl = self.names[cid] if cid < len(self.names) else f"class_{cid}"
            dets.append(
                Detection(
                    class_id=cid,
                    raw_label=raw_lbl,
                    canonical_label=normalize_label(raw_lbl),
                    confidence=float(m_scores[k]),
                    bbox=(int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3])),
                    source=source_tag,
                )
            )
        return dets, infer_ms

    def close(self) -> None:
        with self.lock:
            if self.engine and self.lib:
                try:
                    self.lib.dxrt_engine_destroy(self.engine)
                except Exception:
                    pass
                self.engine = None


# ---------------------------------------------------------------------------
# Stage 1B: PPE Safety Detector (ONNX Runtime: Hardhat / Safety Vest / Mask)
# ---------------------------------------------------------------------------
class PPEONNXDetector:
    DEFAULT_NAMES = [
        "Hardhat", "Mask", "NO-Hardhat", "NO-Mask", "NO-Safety Vest",
        "Person", "Safety Cone", "Safety Vest", "machinery", "vehicle",
    ]

    def __init__(self, onnx_path: str, names_path: str, conf: float = 0.30, iou: float = 0.45):
        if not HAS_ORT:
            raise RuntimeError("onnxruntime is not installed")
        if not (onnx_path and os.path.exists(onnx_path)):
            raise FileNotFoundError(f"PPE ONNX model not found: {onnx_path}")

        self.model_name = os.path.basename(onnx_path)
        self.conf = conf
        self.iou = iou
        self.names = load_names_file(names_path, self.DEFAULT_NAMES)
        self.lock = threading.Lock()

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name
        logger.info("[PPE ONNX] 모델 로드 완료: %s (%d classes)", self.model_name, len(self.names))

    def detect(self, frame: np.ndarray) -> Tuple[List[Detection], float]:
        orig_h, orig_w = frame.shape[:2]
        im640, ratio, pad_x, pad_y = letterbox_bgr(frame, 640)
        rgb = cv2.cvtColor(im640, cv2.COLOR_BGR2RGB)
        inp = np.transpose(rgb, (2, 0, 1)).astype(np.float32) * (1.0 / 255.0)
        inp = np.expand_dims(inp, axis=0)

        with self.lock:
            t0 = time.perf_counter()
            out = self.sess.run(None, {self.input_name: inp})[0]
            infer_ms = (time.perf_counter() - t0) * 1000.0

        pred = out[0].T
        cls_scores = pred[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(cls_scores)), cls_ids]
        mask = confs >= self.conf
        if not np.any(mask):
            return [], infer_ms

        b_xywh = pred[mask, :4]
        b_xyxy = np.empty_like(b_xywh)
        b_xyxy[:, 0] = b_xywh[:, 0] - b_xywh[:, 2] * 0.5
        b_xyxy[:, 1] = b_xywh[:, 1] - b_xywh[:, 3] * 0.5
        b_xyxy[:, 2] = b_xywh[:, 0] + b_xywh[:, 2] * 0.5
        b_xyxy[:, 3] = b_xywh[:, 1] + b_xywh[:, 3] * 0.5
        m_scores = confs[mask]
        m_cls = cls_ids[mask]
        keep = nms_numpy(b_xyxy, m_scores, self.iou)

        dets: List[Detection] = []
        for k in keep:
            bx = b_xyxy[k].copy()
            bx[[0, 2]] = np.clip((bx[[0, 2]] - pad_x) / ratio, 0, orig_w - 1)
            bx[[1, 3]] = np.clip((bx[[1, 3]] - pad_y) / ratio, 0, orig_h - 1)
            cid = int(m_cls[k])
            raw_lbl = self.names[cid] if cid < len(self.names) else f"class_{cid}"
            dets.append(
                Detection(
                    class_id=cid,
                    raw_label=raw_lbl,
                    canonical_label=normalize_label(raw_lbl),
                    confidence=float(m_scores[k]),
                    bbox=(int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3])),
                    source="ppe-onnx",
                )
            )
        return dets, infer_ms


# ---------------------------------------------------------------------------
# Stage 1 Combined: DX-M1 NPU (사람/사물) + PPE 안전장비 (안전모/안전조끼)
# ---------------------------------------------------------------------------
class HybridDXM1PPEDetector:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.dx_yolo: Optional[DXM1YoloDetector] = None
        self.dx_ppe: Optional[DXM1YoloDetector] = None
        self.ppe_onnx: Optional[PPEONNXDetector] = None

        # 1) DEEPX DX-M1 NPU 사람/사물 탐지 (yolov8s.dxnn)
        try:
            self.dx_yolo = DXM1YoloDetector(
                cfg.dxrt_lib, cfg.dx_yolo_model, cfg.dx_yolo_names,
                conf=cfg.conf_threshold, iou=cfg.iou_threshold,
            )
        except Exception as exc:
            logger.warning("DX-M1 YOLOv8s 초기화 실패: %s", exc)

        # 2) PPE 전용 .dxnn이 별도 지정된 경우 DX-M1에서 직접 실행
        if cfg.dx_ppe_model and os.path.exists(cfg.dx_ppe_model):
            try:
                self.dx_ppe = DXM1YoloDetector(
                    cfg.dxrt_lib, cfg.dx_ppe_model, cfg.ppe_names,
                    conf=cfg.ppe_conf_threshold, iou=cfg.iou_threshold,
                )
            except Exception as exc:
                logger.warning("DX-M1 PPE 모델 초기화 실패: %s", exc)

        # 3) PPE ONNX 모델 (안전모/안전조끼 미착용 인식)
        if self.dx_ppe is None and cfg.ppe_onnx_model and os.path.exists(cfg.ppe_onnx_model):
            try:
                self.ppe_onnx = PPEONNXDetector(
                    cfg.ppe_onnx_model, cfg.ppe_names,
                    conf=cfg.ppe_conf_threshold, iou=cfg.iou_threshold,
                )
            except Exception as exc:
                logger.warning("PPE ONNX 초기화 실패: %s", exc)

        parts = []
        if self.dx_yolo is not None:
            parts.append(f"DX-M1({self.dx_yolo.model_name})")
        if self.dx_ppe is not None:
            parts.append(f"DX-M1-PPE({self.dx_ppe.model_name})")
        elif self.ppe_onnx is not None:
            parts.append(f"PPE({self.ppe_onnx.model_name})")
        self.backend = " + ".join(parts) if parts else "passthrough"
        self.has_ppe_model = (self.dx_ppe is not None) or (self.ppe_onnx is not None)
        logger.info("[Fast AI] 활성 백엔드: %s", self.backend)

    def detect(self, frame: np.ndarray) -> Tuple[List[Detection], float, bool]:
        """Returns (merged_detections, total_infer_ms, ppe_checked)."""
        total_ms = 0.0
        dx_dets: List[Detection] = []
        ppe_dets: List[Detection] = []
        ppe_checked = False

        if self.dx_yolo is not None:
            dx_dets, ms = self.dx_yolo.detect(frame, source_tag="dx-m1")
            total_ms += ms

        has_person = any(d.canonical_label == "person" for d in dx_dets)
        should_run_ppe = self.cfg.ppe_always or has_person or (self.dx_yolo is None)

        if should_run_ppe:
            if self.dx_ppe is not None:
                ppe_dets, ms = self.dx_ppe.detect(frame, source_tag="dx-m1-ppe")
                total_ms += ms
                ppe_checked = True
            elif self.ppe_onnx is not None:
                ppe_dets, ms = self.ppe_onnx.detect(frame)
                total_ms += ms
                ppe_checked = True

        # 병합: DX-M1의 사람/사물 결과 + PPE 모델의 안전장비(helmet/vest/mask 등) 결과
        # person 중복 방지를 위해 DX-M1이 있으면 PPE의 person은 보조로만 사용
        merged: List[Detection] = []
        if self.dx_yolo is not None:
            merged.extend(dx_dets)
            for d in ppe_dets:
                if d.canonical_label == "person" and has_person:
                    continue
                merged.append(d)
        else:
            merged.extend(ppe_dets)

        return merged, total_ms, ppe_checked

    def close(self) -> None:
        if self.dx_yolo is not None:
            self.dx_yolo.close()
        if self.dx_ppe is not None:
            self.dx_ppe.close()


# ---------------------------------------------------------------------------
# Safety / PPE Rule Evaluator
# ---------------------------------------------------------------------------
def evaluate_safety_violations(
    detections: List[Detection],
    enable_spatial_check: bool = True,
    ppe_checked: bool = True,
) -> SafetyAssessment:
    assessment = SafetyAssessment(ppe_checked=ppe_checked)
    persons: List[Detection] = []
    helmets: List[Detection] = []
    vests: List[Detection] = []

    for det in detections:
        lbl = det.canonical_label
        assessment.object_counts[lbl] = assessment.object_counts.get(lbl, 0) + 1
        if lbl == "person":
            persons.append(det)
        elif lbl == "helmet":
            helmets.append(det)
        elif lbl == "vest":
            vests.append(det)
        elif lbl == "no_helmet":
            if "NO_HELMET" not in assessment.violations:
                assessment.violations.append("NO_HELMET")
            assessment.violation_boxes.append((det.bbox, "NO_HELMET"))
        elif lbl == "no_vest":
            if "NO_VEST" not in assessment.violations:
                assessment.violations.append("NO_VEST")
            assessment.violation_boxes.append((det.bbox, "NO_VEST"))
        elif lbl in ("fire", "smoke"):
            if "FIRE_SMOKE" not in assessment.violations:
                assessment.violations.append("FIRE_SMOKE")
            assessment.violation_boxes.append((det.bbox, "FIRE_SMOKE"))

    assessment.person_count = len(persons)

    # PPE 모델이 실제 실행된 경우에만 공간 기반 미착용 보완 판별 수행 (COCO 단독 오탐 방지)
    if enable_spatial_check and ppe_checked and persons:
        for p in persons:
            px1, py1, px2, py2 = p.bbox
            pw = max(1, px2 - px1)
            ph = max(1, py2 - py1)
            head_region = (
                max(0, px1 - int(pw * 0.10)),
                max(0, py1 - int(ph * 0.18)),
                px2 + int(pw * 0.10),
                py1 + int(ph * 0.40),
            )
            torso_region = (px1, py1 + int(ph * 0.18), px2, py1 + int(ph * 0.82))

            has_helmet = any(box_overlap_ratio(h.bbox, head_region) > 0.25 for h in helmets)
            has_vest = any(box_overlap_ratio(v.bbox, torso_region) > 0.25 for v in vests)

            missing = []
            if not has_helmet:
                if "NO_HELMET" not in assessment.violations:
                    assessment.violations.append("NO_HELMET")
                missing.append("NO_HELMET")
            if not has_vest:
                if "NO_VEST" not in assessment.violations:
                    assessment.violations.append("NO_VEST")
                missing.append("NO_VEST")
            if missing:
                assessment.violation_boxes.append((p.bbox, " + ".join(missing)))

    return assessment


def draw_overlay(
    frame: np.ndarray,
    cam_name: str,
    fps: float,
    infer_ms: float,
    backend: str,
    detections: List[Detection],
    assessment: SafetyAssessment,
) -> np.ndarray:
    vis = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        color = COLOR_MAP.get(det.canonical_label, (200, 200, 200))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        tag = f"{det.canonical_label} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        cv2.rectangle(vis, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(
            vis, tag, (x1 + 3, max(12, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 1, cv2.LINE_AA,
        )

    for (x1, y1, x2, y2), msg in assessment.violation_boxes:
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(
            vis, f"ALERT: {msg}", (x1, min(vis.shape[0] - 10, y2 + 16)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 255), 2, cv2.LINE_AA,
        )

    bar_color = (0, 0, 180) if assessment.has_violation else (25, 30, 38)
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 30), bar_color, -1)
    now_str = datetime.now().strftime("%H:%M:%S")
    status_txt = f"{cam_name} | {now_str} | {fps:.1f}FPS | {infer_ms:.0f}ms | P:{assessment.person_count}"
    if assessment.has_violation:
        status_txt += f" | {', '.join(assessment.violations)}"
    cv2.putText(
        vis, status_txt, (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA,
    )
    return vis


# ---------------------------------------------------------------------------
# Stage 2: RK3588 NPU VLM Engine (RKNN Vision Encoder + RKLLM Decoder)
# ---------------------------------------------------------------------------
RKLLM_Handle_t = ctypes.c_void_p

RKLLM_RUN_NORMAL = 0
RKLLM_RUN_WAITING = 1
RKLLM_RUN_FINISH = 2
RKLLM_RUN_ERROR = 3

RKLLM_INPUT_PROMPT = 0
RKLLM_INPUT_MULTIMODAL = 3
RKLLM_INFER_GENERATE = 0


class RKLLMExtendParam(ctypes.Structure):
    _fields_ = [
        ("base_domain_id", ctypes.c_int32),
        ("embed_flash", ctypes.c_int8),
        ("enabled_cpus_num", ctypes.c_int8),
        ("enabled_cpus_mask", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint8),
        ("use_cross_attn", ctypes.c_int8),
        ("reserved", ctypes.c_uint8 * 104),
    ]


class RKLLMParam(ctypes.Structure):
    _fields_ = [
        ("model_path", ctypes.c_char_p),
        ("max_context_len", ctypes.c_int32),
        ("max_new_tokens", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("n_keep", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("repeat_penalty", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("mirostat", ctypes.c_int32),
        ("mirostat_tau", ctypes.c_float),
        ("mirostat_eta", ctypes.c_float),
        ("skip_special_token", ctypes.c_bool),
        ("is_async", ctypes.c_bool),
        ("img_start", ctypes.c_char_p),
        ("img_end", ctypes.c_char_p),
        ("img_content", ctypes.c_char_p),
        ("extend_param", RKLLMExtendParam),
    ]


class RKLLMEmbedInput(ctypes.Structure):
    _fields_ = [
        ("embed", ctypes.POINTER(ctypes.c_float)),
        ("n_tokens", ctypes.c_size_t),
    ]


class RKLLMTokenInput(ctypes.Structure):
    _fields_ = [
        ("input_ids", ctypes.POINTER(ctypes.c_int32)),
        ("n_tokens", ctypes.c_size_t),
    ]


class RKLLMMultiModalInput(ctypes.Structure):
    _fields_ = [
        ("prompt", ctypes.c_char_p),
        ("image_embed", ctypes.POINTER(ctypes.c_float)),
        ("n_image_tokens", ctypes.c_size_t),
        ("n_image", ctypes.c_size_t),
        ("image_width", ctypes.c_size_t),
        ("image_height", ctypes.c_size_t),
    ]


class RKLLMInputUnion(ctypes.Union):
    _fields_ = [
        ("prompt_input", ctypes.c_char_p),
        ("embed_input", RKLLMEmbedInput),
        ("token_input", RKLLMTokenInput),
        ("multimodal_input", RKLLMMultiModalInput),
    ]


class RKLLMInput(ctypes.Structure):
    _fields_ = [
        ("role", ctypes.c_char_p),
        ("enable_thinking", ctypes.c_bool),
        ("input_type", ctypes.c_int),
        ("input_data", RKLLMInputUnion),
    ]


class RKLLMLoraParam(ctypes.Structure):
    _fields_ = [("lora_adapter_name", ctypes.c_char_p)]


class RKLLMPromptCacheParam(ctypes.Structure):
    _fields_ = [
        ("save_prompt_cache", ctypes.c_int),
        ("prompt_cache_path", ctypes.c_char_p),
    ]


class RKLLMInferParam(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("lora_params", ctypes.POINTER(RKLLMLoraParam)),
        ("prompt_cache_params", ctypes.POINTER(RKLLMPromptCacheParam)),
        ("keep_history", ctypes.c_int),
    ]


class RKLLMResultLastHiddenLayer(ctypes.Structure):
    _fields_ = [
        ("hidden_states", ctypes.POINTER(ctypes.c_float)),
        ("embd_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
    ]


class RKLLMResultLogits(ctypes.Structure):
    _fields_ = [
        ("logits", ctypes.POINTER(ctypes.c_float)),
        ("vocab_size", ctypes.c_int),
        ("num_tokens", ctypes.c_int),
    ]


class RKLLMPerfStat(ctypes.Structure):
    _fields_ = [
        ("prefill_time_ms", ctypes.c_float),
        ("prefill_tokens", ctypes.c_int),
        ("generate_time_ms", ctypes.c_float),
        ("generate_tokens", ctypes.c_int),
        ("memory_usage_mb", ctypes.c_float),
    ]


class RKLLMResult(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("token_id", ctypes.c_int32),
        ("last_hidden_layer", RKLLMResultLastHiddenLayer),
        ("logits", RKLLMResultLogits),
        ("perf", RKLLMPerfStat),
    ]


CALLBACK_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.POINTER(RKLLMResult), ctypes.c_void_p, ctypes.c_int
)


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    cleaned = text.strip()
    if "```" in cleaned:
        parts = cleaned.split("```")
        if len(parts) >= 2:
            block = parts[1].strip()
            if block.lower().startswith("json"):
                block = block[4:].strip()
            cleaned = block
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


class RK3588VLMEngine:
    """RK3588 내장 NPU에서 Qwen2-VL Vision Encoder(RKNN) + LLM(RKLLM)을 직접 실행."""

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.ready = False
        self.busy = False
        self.error = ""
        self.model_name = os.path.basename(cfg.rkllm_model)
        self.vision_name = os.path.basename(cfg.vision_rknn)
        self.image_width = 392
        self.image_height = 392
        self.lock = threading.Lock()
        self._tokens: List[str] = []
        self._perf: Dict[str, Any] = {}
        self._run_error: Optional[str] = None

        self.lib = None
        self.handle = None
        self.rknn = None
        self._callback_ref = None

        if not cfg.vlm_enabled:
            logger.info("[RK3588 VLM] 비활성화 상태로 시작합니다 (--no-vlm).")
            return

        if not HAS_RKNN:
            self.error = "rknnlite 미설치"
            logger.error("[RK3588 VLM] rknnlite를 임포트할 수 없습니다.")
            return

        for label, p in (
            ("librkllmrt.so", cfg.rkllm_lib),
            ("RKLLM 모델", cfg.rkllm_model),
            ("Vision RKNN", cfg.vision_rknn),
        ):
            if not os.path.exists(p):
                self.error = f"{label} 없음: {p}"
                logger.error("[RK3588 VLM] %s", self.error)
                return

        try:
            self.lib = ctypes.CDLL(cfg.rkllm_lib)
            self.lib.rkllm_createDefaultParam.restype = RKLLMParam
            self.lib.rkllm_init.argtypes = [ctypes.POINTER(RKLLM_Handle_t), ctypes.POINTER(RKLLMParam), CALLBACK_TYPE]
            self.lib.rkllm_init.restype = ctypes.c_int
            self.lib.rkllm_run.argtypes = [RKLLM_Handle_t, ctypes.POINTER(RKLLMInput), ctypes.POINTER(RKLLMInferParam), ctypes.c_void_p]
            self.lib.rkllm_run.restype = ctypes.c_int
            self.lib.rkllm_abort.argtypes = [RKLLM_Handle_t]
            self.lib.rkllm_abort.restype = ctypes.c_int
            self.lib.rkllm_destroy.argtypes = [RKLLM_Handle_t]
            self.lib.rkllm_destroy.restype = ctypes.c_int

            self._callback_ref = CALLBACK_TYPE(self._on_result)
            self.handle = RKLLM_Handle_t()

            param = self.lib.rkllm_createDefaultParam()
            param.model_path = cfg.rkllm_model.encode("utf-8")
            param.max_context_len = cfg.vlm_max_context_len
            param.max_new_tokens = cfg.vlm_max_new_tokens
            param.top_k = 1
            param.top_p = 0.9
            param.temperature = 0.2
            param.repeat_penalty = 1.1
            param.skip_special_token = True
            param.is_async = False
            param.extend_param.base_domain_id = 1
            param.extend_param.embed_flash = 1
            param.extend_param.enabled_cpus_num = 4
            param.extend_param.enabled_cpus_mask = (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7)
            param.img_start = b"<|vision_start|>"
            param.img_end = b"<|vision_end|>"
            param.img_content = b"<|image_pad|>"

            t0 = time.monotonic()
            ret = self.lib.rkllm_init(ctypes.byref(self.handle), ctypes.byref(param), self._callback_ref)
            if ret != 0:
                raise RuntimeError(f"rkllm_init failed (code={ret})")
            llm_ms = (time.monotonic() - t0) * 1000.0

            t1 = time.monotonic()
            self.rknn = RKNNLite(verbose=False)
            if self.rknn.load_rknn(cfg.vision_rknn) != 0:
                raise RuntimeError(f"load_rknn failed: {cfg.vision_rknn}")
            if self.rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2) != 0:
                raise RuntimeError("RKNNLite init_runtime failed")
            vis_ms = (time.monotonic() - t1) * 1000.0

            self.ready = True
            logger.info(
                "[RK3588 VLM] NPU 로드 완료 — LLM=%s (%.0fms), Vision=%s (%.0fms)",
                self.model_name, llm_ms, self.vision_name, vis_ms,
            )
        except Exception as exc:
            self.error = str(exc)
            logger.exception("[RK3588 VLM] 초기화 실패: %s", exc)
            self.close()

    def _on_result(self, result_ptr, userdata, state):
        if state == RKLLM_RUN_NORMAL:
            if result_ptr and result_ptr.contents.text:
                text = result_ptr.contents.text.decode("utf-8", errors="replace")
                if text:
                    self._tokens.append(text)
        elif state == RKLLM_RUN_FINISH:
            if result_ptr:
                p = result_ptr.contents.perf
                gen_tps = (p.generate_tokens / (p.generate_time_ms / 1000.0)) if p.generate_time_ms > 0 else 0.0
                self._perf = {
                    "prefill_ms": round(p.prefill_time_ms, 1),
                    "generate_ms": round(p.generate_time_ms, 1),
                    "generate_tokens": p.generate_tokens,
                    "generate_tps": round(gen_tps, 2),
                    "memory_mb": round(p.memory_usage_mb, 1),
                }
        elif state == RKLLM_RUN_ERROR:
            self._run_error = "RKLLM inference error"
        return 0

    def _encode_frame(self, bgr: np.ndarray) -> Tuple[np.ndarray, int, float]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        sq = expand2square(rgb, 128)
        resized = cv2.resize(sq, (self.image_width, self.image_height), interpolation=cv2.INTER_LINEAR)
        inp = np.expand_dims(resized, axis=0).astype(np.uint8)
        t0 = time.perf_counter()
        outs = self.rknn.inference(inputs=[inp])
        enc_ms = (time.perf_counter() - t0) * 1000.0
        embed = np.ascontiguousarray(outs[0], dtype=np.float32)
        n_tokens = embed.shape[0] if embed.ndim == 2 else embed.shape[1]
        return embed, n_tokens, round(enc_ms, 1)

    def _infer_multimodal(self, frame: np.ndarray, prompt: str) -> Tuple[str, Dict[str, Any]]:
        with self.lock:
            self.busy = True
            self._tokens = []
            self._perf = {}
            self._run_error = None
            try:
                embed, n_tokens, enc_ms = self._encode_frame(frame)
                full_prompt = prompt if "<image>" in prompt else f"<image>{prompt}"
                prompt_bytes = full_prompt.encode("utf-8")

                inp = RKLLMInput()
                inp.role = b"user"
                inp.enable_thinking = False
                inp.input_type = RKLLM_INPUT_MULTIMODAL
                inp.input_data.multimodal_input.prompt = prompt_bytes
                inp.input_data.multimodal_input.image_embed = embed.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                inp.input_data.multimodal_input.n_image_tokens = n_tokens
                inp.input_data.multimodal_input.n_image = 1
                inp.input_data.multimodal_input.image_width = self.image_width
                inp.input_data.multimodal_input.image_height = self.image_height

                infer_param = RKLLMInferParam()
                infer_param.mode = RKLLM_INFER_GENERATE
                infer_param.keep_history = 0

                ret = self.lib.rkllm_run(self.handle, ctypes.byref(inp), ctypes.byref(infer_param), None)
                if ret != 0:
                    raise RuntimeError(f"rkllm_run failed (code={ret})")
                if self._run_error:
                    raise RuntimeError(self._run_error)

                perf = {"encode_ms": enc_ms, **self._perf}
                return "".join(self._tokens).strip(), perf
            finally:
                self.busy = False

    def analyze_frame(
        self,
        frame: np.ndarray,
        cam_name: str,
        detections: List[Detection],
        violations: List[str],
        custom_question: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not self.cfg.vlm_enabled or not self.ready:
            msg = f"RK3588 VLM 비활성화/미준비 ({self.error or 'disabled'})"
            if custom_question:
                return {"ok": False, "answer": msg}
            return {
                "ok": False,
                "confirmed": True,
                "severity": "MEDIUM",
                "summary": msg,
                "recommended_action": "현장 안전관리자 확인 필요",
            }

        det_summary = ", ".join(
            f"{d.canonical_label}({d.confidence:.2f})" for d in detections[:12]
        ) or "탐지된 객체 없음"

        if custom_question:
            prompt = (
                f"<image>Look carefully at this camera image and directly describe what you see to answer in Korean.\n"
                f"Camera: {cam_name}. Detected objects: {det_summary}.\n"
                f"Question: {custom_question}\n"
                "Answer concisely in Korean based on the actual image (mention people, hardhat/safety vest status, and surroundings)."
            )
        else:
            prompt = (
                f"<image>Look carefully at this camera image and verify PPE safety status.\n"
                f"Camera: {cam_name}. 1st-stage detections: {det_summary}. "
                f"Suspected violations: {', '.join(violations) if violations else 'none'}.\n"
                "Based on what you actually see in the image, respond ONLY with valid JSON (Korean values):\n"
                '{"confirmed": true, "severity": "LOW|MEDIUM|HIGH|CRITICAL", '
                '"summary": "이미지에 보이는 사람, 안전모/안전조끼 착용 여부 및 주변 위험요소 한국어 요약", '
                '"recommended_action": "즉시 필요한 안전 조치"}'
            )

        try:
            text, perf = self._infer_multimodal(frame, prompt)
            if custom_question:
                return {"ok": True, "answer": text, "perf": perf}

            parsed = _extract_json_object(text)
            if parsed is not None:
                sev = str(parsed.get("severity", "HIGH")).upper()
                if sev not in ("LOW", "MEDIUM", "HIGH", "CRITICAL"):
                    sev = "HIGH"
                return {
                    "ok": True,
                    "confirmed": bool(parsed.get("confirmed", True)),
                    "severity": sev,
                    "summary": str(parsed.get("summary", text)),
                    "recommended_action": str(parsed.get("recommended_action", "현장 안전 확인 필요")),
                    "perf": perf,
                }

            # 2B 모델이 JSON 대신 자연어 한국어로 답한 경우에도 분석 내용 보존
            return {
                "ok": True,
                "confirmed": True,
                "severity": "HIGH" if violations else "LOW",
                "summary": text or f"1차 탐지 결과 유지 ({', '.join(violations)})",
                "recommended_action": "현장 작업자 안전장비 착용 여부 확인",
                "perf": perf,
            }
        except Exception as exc:
            logger.warning("[RK3588 VLM] 추론 오류: %s", exc)
            if custom_question:
                return {"ok": False, "answer": f"RK3588 VLM 추론 오류: {exc}"}
            return {
                "ok": False,
                "confirmed": True,
                "severity": "HIGH",
                "summary": f"RK3588 VLM 추론 오류로 1차 탐지 유지 ({', '.join(violations)})",
                "recommended_action": "VLM 엔진 상태 점검 및 현장 확인",
            }

    def close(self) -> None:
        self.ready = False
        if self.rknn is not None:
            try:
                self.rknn.release()
            except Exception:
                pass
            self.rknn = None
        if self.handle and self.lib is not None:
            try:
                self.lib.rkllm_destroy(self.handle)
            except Exception:
                pass
            self.handle = None


# ---------------------------------------------------------------------------
# VMS Storage & SQLite Event Database
# ---------------------------------------------------------------------------
class EventStore:
    def __init__(self, storage_dir: Path, max_storage_mb: int):
        self.storage_dir = storage_dir
        self.snapshots_dir = storage_dir / "snapshots"
        self.clips_dir = storage_dir / "clips"
        self.db_path = storage_dir / "vms_events.db"
        self.max_storage_bytes = max_storage_mb * 1024 * 1024
        self._lock = threading.Lock()

        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self.recover_pending_events()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    cam_id INTEGER NOT NULL,
                    cam_name TEXT NOT NULL,
                    violations TEXT NOT NULL,
                    person_count INTEGER NOT NULL,
                    object_counts TEXT NOT NULL,
                    vlm_confirmed INTEGER NOT NULL,
                    severity TEXT NOT NULL,
                    vlm_summary TEXT NOT NULL,
                    recommended_action TEXT NOT NULL,
                    snapshot_rel TEXT NOT NULL,
                    clip_rel TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def recover_pending_events(self) -> None:
        """이전 실행에서 완료되지 못한 PENDING 이벤트를 정리."""
        with self._lock, sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """
                UPDATE events
                SET severity = 'INTERRUPTED',
                    vlm_summary = '이전 세션 종료로 VLM 분석 미완료',
                    recommended_action = '스냅샷 직접 확인 필요'
                WHERE severity = 'PENDING'
                """
            )
            conn.commit()
            if cur.rowcount > 0:
                logger.info("[VMS DB] 이전 미완료 PENDING 이벤트 %d건을 INTERRUPTED로 정리", cur.rowcount)

    def insert_event(
        self,
        cam_id: int,
        cam_name: str,
        violations: List[str],
        person_count: int,
        object_counts: Dict[str, int],
        vlm_result: Dict[str, Any],
        snapshot_rel: str,
        clip_rel: str,
    ) -> int:
        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO events (
                    created_at, cam_id, cam_name, violations, person_count,
                    object_counts, vlm_confirmed, severity, vlm_summary,
                    recommended_action, snapshot_rel, clip_rel
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    cam_id,
                    cam_name,
                    ",".join(violations),
                    person_count,
                    json.dumps(object_counts, ensure_ascii=False),
                    1 if vlm_result.get("confirmed", True) else 0,
                    vlm_result.get("severity", "HIGH"),
                    vlm_result.get("summary", ""),
                    vlm_result.get("recommended_action", ""),
                    snapshot_rel,
                    clip_rel,
                ),
            )
            conn.commit()
            event_id = int(cur.lastrowid)

        self.enforce_retention()
        return event_id

    def update_vlm_result(self, event_id: int, vlm_result: Dict[str, Any]) -> None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                UPDATE events
                SET vlm_confirmed = ?, severity = ?, vlm_summary = ?, recommended_action = ?
                WHERE id = ?
                """,
                (
                    1 if vlm_result.get("confirmed", True) else 0,
                    vlm_result.get("severity", "HIGH"),
                    vlm_result.get("summary", ""),
                    vlm_result.get("recommended_action", ""),
                    event_id,
                ),
            )
            conn.commit()

    def list_events(self, limit: int = 50, cam_id: Optional[int] = None) -> List[Dict[str, Any]]:
        query = "SELECT * FROM events"
        params: List[Any] = []
        if cam_id is not None:
            query += " WHERE cam_id = ?"
            params.append(cam_id)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def enforce_retention(self) -> None:
        files = []
        total_size = 0
        for folder in (self.clips_dir, self.snapshots_dir):
            for p in folder.iterdir():
                if p.is_file():
                    st = p.stat()
                    total_size += st.st_size
                    files.append((st.st_mtime, st.st_size, p))
        if total_size <= self.max_storage_bytes:
            return
        files.sort(key=lambda x: x[0])
        for _, size, path in files:
            try:
                path.unlink()
                total_size -= size
            except OSError:
                pass
            if total_size <= self.max_storage_bytes * 0.85:
                break


# ---------------------------------------------------------------------------
# Event Clip Recorder
# ---------------------------------------------------------------------------
class ClipRecorder:
    def __init__(self, out_path: Path, fps: float, frame_size: Tuple[int, int]):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(out_path), fourcc, max(5.0, fps), frame_size)
        self.frames_remaining = 0
        self.active = self.writer.isOpened()

    def start(self, pre_frames: List[np.ndarray], post_frames_count: int) -> None:
        if not self.active:
            return
        for f in pre_frames:
            self.writer.write(f)
        self.frames_remaining = post_frames_count

    def feed(self, frame: np.ndarray) -> bool:
        if not self.active:
            return True
        self.writer.write(frame)
        self.frames_remaining -= 1
        if self.frames_remaining <= 0:
            self.close()
            return True
        return False

    def close(self) -> None:
        if self.active:
            self.writer.release()
            self.active = False


# ---------------------------------------------------------------------------
# Camera Pipeline Worker
# ---------------------------------------------------------------------------
class CameraWorker:
    def __init__(
        self,
        cam_id: int,
        cam_name: str,
        source: str,
        cfg: AppConfig,
        detector: HybridDXM1PPEDetector,
        store: EventStore,
        vlm_queue: "queue.Queue[Dict[str, Any]]",
    ):
        self.cam_id = cam_id
        self.cam_name = cam_name
        self.source = source
        self.cfg = cfg
        self.detector = detector
        self.store = store
        self.vlm_queue = vlm_queue

        self._stop_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._latest_raw: Optional[np.ndarray] = None
        self._latest_vis: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._latest_detections: List[Detection] = []
        self._latest_assessment = SafetyAssessment()

        self.fps: float = 0.0
        self.infer_ms: float = 0.0
        self.connected: bool = False
        self._violation_streak = 0
        self._last_event_ts = 0.0

        ring_maxlen = max(10, int(cfg.fps * cfg.pre_roll_sec))
        self._ring_buffer: Deque[np.ndarray] = deque(maxlen=ring_maxlen)
        self._active_recorder: Optional[ClipRecorder] = None
        self._thread = threading.Thread(target=self._run, name=f"CamWorker-{cam_id}", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)
        if self._active_recorder is not None:
            self._active_recorder.close()

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._frame_lock:
            return self._latest_jpeg

    def get_latest_vis(self) -> Optional[np.ndarray]:
        with self._frame_lock:
            return None if self._latest_vis is None else self._latest_vis.copy()

    def get_snapshot_state(self) -> Tuple[Optional[np.ndarray], List[Detection], SafetyAssessment]:
        with self._frame_lock:
            frame = None if self._latest_raw is None else self._latest_raw.copy()
            return frame, list(self._latest_detections), self._latest_assessment

    def _open_camera(self) -> Optional[cv2.VideoCapture]:
        src = parse_camera_source(self.source)
        cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if sys.platform.startswith("linux") else cv2.VideoCapture(src)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            return None

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.height)
        cap.set(cv2.CAP_PROP_FPS, self.cfg.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self) -> None:
        frame_idx = 0
        fps_counter = 0
        fps_t0 = time.monotonic()

        while not self._stop_event.is_set():
            cap = self._open_camera()
            if cap is None:
                self.connected = False
                self._publish_offline_frame()
                avail = ", ".join(list_video_devices()) or "없음"
                logger.warning(
                    "[%s] 카메라 연결 실패 (%s). 감지된 장치: [%s]. 3초 후 재시도...",
                    self.cam_name, self.source, avail,
                )
                time.sleep(3.0)
                continue

            self.connected = True
            logger.info("[%s] 카메라 연결 성공 (%s)", self.cam_name, self.source)

            try:
                while not self._stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        logger.warning("[%s] 프레임 수신 실패, 재연결 시도", self.cam_name)
                        break

                    frame_idx += 1
                    fps_counter += 1
                    now_m = time.monotonic()
                    if now_m - fps_t0 >= 1.0:
                        self.fps = fps_counter / (now_m - fps_t0)
                        fps_counter = 0
                        fps_t0 = now_m

                    if frame_idx % max(1, self.cfg.infer_every_n_frames) == 0:
                        detections, infer_ms, ppe_checked = self.detector.detect(frame)
                        self.infer_ms = infer_ms
                        assessment = evaluate_safety_violations(
                            detections,
                            enable_spatial_check=self.cfg.enable_spatial_ppe_check,
                            ppe_checked=ppe_checked,
                        )
                        self._handle_safety_event(frame, detections, assessment)
                    else:
                        detections = self._latest_detections
                        assessment = self._latest_assessment

                    vis = draw_overlay(
                        frame, self.cam_name, self.fps, self.infer_ms,
                        self.detector.backend, detections, assessment,
                    )

                    self._ring_buffer.append(vis)
                    if self._active_recorder is not None:
                        if self._active_recorder.feed(vis):
                            self._active_recorder = None

                    ok_enc, jpeg_buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok_enc:
                        with self._frame_lock:
                            self._latest_raw = frame
                            self._latest_vis = vis
                            self._latest_jpeg = jpeg_buf.tobytes()
                            self._latest_detections = detections
                            self._latest_assessment = assessment
            finally:
                cap.release()
                self.connected = False

    def _handle_safety_event(
        self, frame: np.ndarray, detections: List[Detection], assessment: SafetyAssessment
    ) -> None:
        if assessment.has_violation:
            self._violation_streak += 1
        else:
            self._violation_streak = 0
            return

        if self._violation_streak < self.cfg.violation_streak_frames:
            return

        now = time.monotonic()
        if (now - self._last_event_ts) < self.cfg.event_cooldown_sec:
            return

        self._last_event_ts = now
        self._violation_streak = 0

        ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        snap_name = f"cam{self.cam_id}_{ts_tag}.jpg"
        clip_name = f"cam{self.cam_id}_{ts_tag}.mp4"
        snap_path = self.store.snapshots_dir / snap_name
        clip_path = self.store.clips_dir / clip_name

        annotated = draw_overlay(
            frame, self.cam_name, self.fps, self.infer_ms,
            self.detector.backend, detections, assessment,
        )
        cv2.imwrite(str(snap_path), annotated)

        h, w = annotated.shape[:2]
        rec_fps = self.fps if self.fps > 5.0 else float(self.cfg.fps)
        recorder = ClipRecorder(clip_path, rec_fps, (w, h))
        recorder.start(list(self._ring_buffer), int(rec_fps * self.cfg.post_roll_sec))
        self._active_recorder = recorder

        event_id = self.store.insert_event(
            cam_id=self.cam_id,
            cam_name=self.cam_name,
            violations=assessment.violations,
            person_count=assessment.person_count,
            object_counts=assessment.object_counts,
            vlm_result={
                "confirmed": True,
                "severity": "PENDING",
                "summary": "RK3588 NPU VLM 정밀 분석 대기 중...",
                "recommended_action": "분석 완료 대기",
            },
            snapshot_rel=f"snapshots/{snap_name}",
            clip_rel=f"clips/{clip_name}",
        )
        logger.warning("[%s] 안전 위반 이벤트 #%d 발생: %s", self.cam_name, event_id, assessment.violations)

        try:
            self.vlm_queue.put_nowait(
                {
                    "event_id": event_id,
                    "cam_name": self.cam_name,
                    "frame": frame.copy(),
                    "detections": list(detections),
                    "violations": list(assessment.violations),
                }
            )
        except queue.Full:
            logger.warning("VLM 큐 포화로 이벤트 #%d VLM 분석 생략", event_id)
            self.store.update_vlm_result(
                event_id,
                {
                    "confirmed": True,
                    "severity": "HIGH",
                    "summary": f"VLM 큐 포화로 1차 탐지 결과 유지 ({', '.join(assessment.violations)})",
                    "recommended_action": "스냅샷 직접 확인 필요",
                },
            )

    def _publish_offline_frame(self) -> None:
        img = make_placeholder_frame(f"{self.cam_name} - OFFLINE ({self.source})", 640, 480)
        ok, buf = cv2.imencode(".jpg", img)
        if ok:
            with self._frame_lock:
                self._latest_vis = img
                self._latest_jpeg = buf.tobytes()


# ---------------------------------------------------------------------------
# Asynchronous RK3588 NPU VLM Worker Thread
# ---------------------------------------------------------------------------
class VLMWorker:
    def __init__(self, vlm_engine: RK3588VLMEngine, store: EventStore, vlm_queue: "queue.Queue[Dict[str, Any]]"):
        self.vlm_engine = vlm_engine
        self.store = store
        self.vlm_queue = vlm_queue
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="RK3588-VLMWorker", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self.vlm_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                res = self.vlm_engine.analyze_frame(
                    frame=job["frame"],
                    cam_name=job["cam_name"],
                    detections=job["detections"],
                    violations=job["violations"],
                )
                self.store.update_vlm_result(job["event_id"], res)
                logger.info(
                    "[RK3588 VLM] 분석 완료 (Event #%d): confirmed=%s severity=%s perf=%s",
                    job["event_id"],
                    res.get("confirmed"),
                    res.get("severity"),
                    res.get("perf", {}),
                )
            except Exception as exc:
                logger.exception("[RK3588 VLM] 워커 처리 오류: %s", exc)
            finally:
                self.vlm_queue.task_done()


# ---------------------------------------------------------------------------
# FastAPI Web VMS Dashboard
# ---------------------------------------------------------------------------
DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Orange Pi 5 Plus — DX-M1 NPU + RK3588 NPU VLM VMS</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8;
    --ok: #22c55e; --warn: #f59e0b; --danger: #ef4444; --accent: #38bdf8;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); }
  header { padding: 14px 20px; background: var(--panel); border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
  header h1 { margin: 0; font-size: 17px; }
  .header-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .badge { padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #0ea5e922; color: var(--accent); border: 1px solid #0ea5e955; }
  .mode-btn { padding: 6px 12px; border-radius: 6px; border: 1px solid var(--border); background: #0f172a; color: var(--text); font-size: 12px; font-weight: 600; cursor: pointer; }
  .mode-btn.active { background: var(--accent); color: #0f172a; border-color: var(--accent); }
  main { padding: 16px 20px; max-width: 1600px; margin: 0 auto; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; margin-bottom: 18px; }
  .card-head { padding: 10px 14px; display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border); font-size: 14px; font-weight: 600; gap: 8px; flex-wrap: wrap; }
  .sbs-stream { width: 100%; display: block; background: #000; aspect-ratio: 8/3; object-fit: contain; }
  .split-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; padding: 12px; }
  .split-stream { width: 100%; display: block; background: #000; aspect-ratio: 4/3; object-fit: contain; border-radius: 6px; border: 1px solid var(--border); }
  .vlm-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; padding: 12px 14px; border-top: 1px solid var(--border); }
  .vlm-box { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 10px; }
  .vlm-title { font-size: 12px; color: var(--muted); margin-bottom: 6px; display: flex; justify-content: space-between; gap: 8px; }
  .vlm-bar { display: flex; gap: 8px; }
  .vlm-bar input { flex: 1; padding: 7px 10px; border-radius: 6px; border: 1px solid var(--border); background: var(--panel); color: var(--text); font-size: 13px; }
  .vlm-bar button { padding: 7px 12px; border-radius: 6px; border: none; background: var(--accent); color: #0f172a; font-weight: 700; cursor: pointer; font-size: 12px; white-space: nowrap; }
  .vlm-bar button:disabled { opacity: 0.5; cursor: wait; }
  .vlm-answer { margin-top: 8px; font-size: 13px; color: #cbd5e1; white-space: pre-wrap; display: none; line-height: 1.5; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: middle; }
  th { color: var(--muted); font-weight: 600; background: #0f172a66; }
  .sev { padding: 2px 8px; border-radius: 4px; font-weight: 700; font-size: 11px; }
  .sev-CRITICAL, .sev-HIGH { background: #ef444433; color: #fca5a5; }
  .sev-MEDIUM { background: #f59e0b33; color: #fcd34d; }
  .sev-LOW, .sev-PENDING, .sev-INTERRUPTED { background: #38bdf822; color: #7dd3fc; }
  .thumb { width: 96px; border-radius: 4px; border: 1px solid var(--border); }
  a.link { color: var(--accent); text-decoration: none; font-weight: 600; }
  .hidden { display: none; }
</style>
</head>
<body>
<header>
  <h1>Orange Pi 5 Plus — DX-M1 NPU + RK3588 NPU(RKNN/RKLLM) VLM VMS</h1>
  <div class="header-right">
    <button id="btn-sbs" class="mode-btn active" onclick="setMode('sbs')">Side-by-Side 통합</button>
    <button id="btn-split" class="mode-btn" onclick="setMode('split')">개별 2분할</button>
    <div id="sys-status" class="badge">시스템 상태 로딩 중...</div>
  </div>
</header>
<main>
  <section class="card">
    <div class="card-head">
      <span>실시간 듀얼 USB 카메라 관제 (DX-M1 NPU 사람/사물 + PPE 안전장비)</span>
      <span id="cams-meta" class="badge">연결 확인 중...</span>
    </div>

    <div id="view-sbs">
      <img id="img-sbs" class="sbs-stream" src="/video_feed/side_by_side" alt="Side-by-Side Stream" />
    </div>

    <div id="view-split" class="split-grid hidden">
      <img id="img-cam0" class="split-stream" alt="CAM-01" />
      <img id="img-cam1" class="split-stream" alt="CAM-02" />
    </div>

    <div class="vlm-grid">
      <div class="vlm-box">
        <div class="vlm-title"><span id="cam0-title">CAM-01 (Left)</span><span id="cam0-meta">-</span></div>
        <div class="vlm-bar">
          <input id="q0" type="text" value="작업자의 안전모·안전조끼 착용 상태와 주변 위험 요소를 분석해줘." />
          <button id="btn0" onclick="askVLM(0)">RK3588 VLM 분석</button>
        </div>
        <div id="ans0" class="vlm-answer"></div>
      </div>
      <div class="vlm-box">
        <div class="vlm-title"><span id="cam1-title">CAM-02 (Right)</span><span id="cam1-meta">-</span></div>
        <div class="vlm-bar">
          <input id="q1" type="text" value="작업자의 안전모·안전조끼 착용 상태와 주변 위험 요소를 분석해줘." />
          <button id="btn1" onclick="askVLM(1)">RK3588 VLM 분석</button>
        </div>
        <div id="ans1" class="vlm-answer"></div>
      </div>
    </div>
  </section>

  <section class="card">
    <div class="card-head">
      <span>최근 안전 위반 및 RK3588 VLM 분석 이력</span>
      <button onclick="loadEvents()" class="mode-btn">새로고침</button>
    </div>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>ID</th><th>시각</th><th>카메라</th><th>위반 항목</th><th>위험도</th>
            <th>RK3588 VLM 상황 요약 및 권고 조치</th><th>스냅샷</th><th>녹화 클립</th>
          </tr>
        </thead>
        <tbody id="events-body">
          <tr><td colspan="8" style="color:var(--muted);text-align:center;">이벤트 로딩 중...</td></tr>
        </tbody>
      </table>
    </div>
  </section>
</main>
<script>
function escapeHtml(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function setMode(mode) {
  const isSbs = mode === 'sbs';
  document.getElementById('btn-sbs').classList.toggle('active', isSbs);
  document.getElementById('btn-split').classList.toggle('active', !isSbs);
  document.getElementById('view-sbs').classList.toggle('hidden', !isSbs);
  document.getElementById('view-split').classList.toggle('hidden', isSbs);

  const sbsImg = document.getElementById('img-sbs');
  const c0 = document.getElementById('img-cam0');
  const c1 = document.getElementById('img-cam1');
  if (isSbs) {
    c0.removeAttribute('src');
    c1.removeAttribute('src');
    sbsImg.src = '/video_feed/side_by_side';
  } else {
    sbsImg.removeAttribute('src');
    c0.src = '/video_feed/0';
    c1.src = '/video_feed/1';
  }
}

async function loadStatus() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    const vlmTxt = d.vlm_ready ? `${d.vlm_model} (${d.vlm_busy ? 'BUSY' : 'READY'})` : 'OFF';
    document.getElementById('sys-status').textContent =
      `RK3588 VLM: ${vlmTxt} | Queue: ${d.vlm_queue_size}`;
    const summary = d.cameras.map(c => `${c.name}: ${c.connected ? 'ON' : 'OFF'} (${c.fps.toFixed(1)} FPS, ${c.infer_ms.toFixed(0)}ms)`).join('  |  ');
    document.getElementById('cams-meta').textContent = summary;
    d.cameras.forEach((c, i) => {
      document.getElementById(`cam${i}-title`).textContent = `${c.name} [${c.source}]`;
      document.getElementById(`cam${i}-meta`).textContent =
        `${c.connected ? 'ONLINE' : 'OFFLINE'} · ${c.fps.toFixed(1)} FPS · ${c.backend}`;
    });
  } catch (e) {}
}

async function loadEvents() {
  try {
    const r = await fetch('/api/events?limit=30');
    const events = await r.json();
    const tbody = document.getElementById('events-body');
    if (!events.length) {
      tbody.innerHTML = '<tr><td colspan="8" style="color:var(--muted);text-align:center;">감지된 안전 위반 이벤트가 없습니다.</td></tr>';
      return;
    }
    tbody.innerHTML = events.map(ev => `
      <tr>
        <td>#${escapeHtml(ev.id)}</td>
        <td>${escapeHtml(ev.created_at)}</td>
        <td>${escapeHtml(ev.cam_name)}</td>
        <td><strong>${escapeHtml(ev.violations)}</strong><br><span style="color:var(--muted)">인원 ${escapeHtml(ev.person_count)}명</span></td>
        <td><span class="sev sev-${escapeHtml(ev.severity)}">${escapeHtml(ev.severity)}</span>${ev.vlm_confirmed ? '' : '<br><span style="color:var(--ok);font-size:11px;">VLM 오탐 판정</span>'}</td>
        <td><div>${escapeHtml(ev.vlm_summary)}</div><div style="color:var(--muted);margin-top:4px;">조치: ${escapeHtml(ev.recommended_action)}</div></td>
        <td><a href="/media/${encodeURI(ev.snapshot_rel)}" target="_blank"><img class="thumb" src="/media/${encodeURI(ev.snapshot_rel)}" /></a></td>
        <td><a class="link" href="/media/${encodeURI(ev.clip_rel)}" target="_blank">MP4 보기</a></td>
      </tr>
    `).join('');
  } catch (e) {}
}

async function askVLM(camId) {
  const q = document.getElementById(`q${camId}`).value;
  const btn = document.getElementById(`btn${camId}`);
  const ans = document.getElementById(`ans${camId}`);
  btn.disabled = true;
  ans.style.display = 'block';
  ans.textContent = 'RK3588 NPU VLM 분석 중...';
  try {
    const r = await fetch(`/api/vlm/analyze/${camId}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: q })
    });
    const d = await r.json();
    let out = d.answer || JSON.stringify(d);
    if (d.perf && d.perf.encode_ms !== undefined) {
      out += `\n[RK3588 NPU: Vision ${d.perf.encode_ms}ms, LLM ${d.perf.generate_tps || 0} tok/s]`;
    }
    ans.textContent = out;
  } catch (e) {
    ans.textContent = '요청 오류: ' + e;
  } finally {
    btn.disabled = false;
  }
}

loadStatus();
loadEvents();
setInterval(loadStatus, 3000);
setInterval(loadEvents, 5000);
</script>
</body>
</html>
"""


class VLMQuestionRequest(BaseModel):
    question: str = "현재 화면의 작업자 안전모 및 안전조끼 착용 상태와 위험 요소를 설명해줘."


def create_app(cfg: AppConfig) -> Tuple[FastAPI, List[CameraWorker], VLMWorker, HybridDXM1PPEDetector, RK3588VLMEngine]:
    detected_cams = discover_usb_cameras()
    cam0_src = cfg.cam0_source if cfg.cam0_source != "auto" else (detected_cams[0] if len(detected_cams) >= 1 else "/dev/video0")
    cam1_src = cfg.cam1_source if cfg.cam1_source != "auto" else (detected_cams[1] if len(detected_cams) >= 2 else "/dev/video2")
    logger.info("[Cameras] 자동 탐색=%s -> CAM0=%s, CAM1=%s", detected_cams, cam0_src, cam1_src)

    store = EventStore(cfg.storage_dir, cfg.max_storage_mb)
    detector = HybridDXM1PPEDetector(cfg)
    vlm_engine = RK3588VLMEngine(cfg)
    vlm_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=8)

    workers = [
        CameraWorker(0, cfg.cam0_name, cam0_src, cfg, detector, store, vlm_queue),
        CameraWorker(1, cfg.cam1_name, cam1_src, cfg, detector, store, vlm_queue),
    ]
    vlm_worker = VLMWorker(vlm_engine, store, vlm_queue)

    app = FastAPI(title="Orange Pi 5 Plus DX-M1 + RK3588 NPU VLM VMS")
    app.mount("/media", StaticFiles(directory=str(cfg.storage_dir)), name="media")

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return DASHBOARD_HTML

    @app.get("/video_feed/side_by_side")
    def video_feed_side_by_side() -> StreamingResponse:
        def gen():
            while True:
                left = workers[0].get_latest_vis()
                right = workers[1].get_latest_vis()
                combined = compose_side_by_side(
                    left, right,
                    cfg.sbs_pane_width, cfg.sbs_pane_height,
                    workers[0].cam_name, workers[1].cam_name,
                )
                ok, buf = cv2.imencode(".jpg", combined, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
                time.sleep(0.04)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/video_feed/{cam_id}")
    def video_feed(cam_id: int) -> StreamingResponse:
        if cam_id not in (0, 1):
            raise HTTPException(status_code=404, detail="Invalid camera ID")
        worker = workers[cam_id]

        def gen():
            while True:
                jpeg = worker.get_latest_jpeg()
                if jpeg is not None:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                time.sleep(0.04)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/status")
    def api_status() -> JSONResponse:
        return JSONResponse(
            {
                "fast_ai_backend": detector.backend,
                "vlm_enabled": cfg.vlm_enabled,
                "vlm_ready": vlm_engine.ready,
                "vlm_busy": vlm_engine.busy,
                "vlm_model": f"{vlm_engine.model_name} + {vlm_engine.vision_name}",
                "vlm_queue_size": vlm_queue.qsize(),
                "cameras": [
                    {
                        "id": w.cam_id,
                        "name": w.cam_name,
                        "source": w.source,
                        "connected": w.connected,
                        "fps": w.fps,
                        "infer_ms": w.infer_ms,
                        "backend": detector.backend,
                    }
                    for w in workers
                ],
            }
        )

    @app.get("/api/events")
    def api_events(
        limit: int = Query(default=30, ge=1, le=200),
        cam_id: Optional[int] = Query(default=None),
    ) -> JSONResponse:
        return JSONResponse(store.list_events(limit=limit, cam_id=cam_id))

    @app.post("/api/vlm/analyze/{cam_id}")
    def api_vlm_analyze(cam_id: int, req: VLMQuestionRequest) -> JSONResponse:
        if cam_id not in (0, 1):
            raise HTTPException(status_code=404, detail="Invalid camera ID")
        worker = workers[cam_id]
        frame, detections, assessment = worker.get_snapshot_state()
        if frame is None:
            raise HTTPException(status_code=503, detail="카메라 프레임을 아직 수신하지 못했습니다.")
        res = vlm_engine.analyze_frame(
            frame=frame,
            cam_name=worker.cam_name,
            detections=detections,
            violations=assessment.violations,
            custom_question=req.question,
        )
        return JSONResponse(res)

    return app, workers, vlm_worker, detector, vlm_engine


def parse_args() -> AppConfig:
    p = argparse.ArgumentParser(description="Orange Pi 5 Plus Dual USB Camera DX-M1 + RK3588 NPU VLM VMS")
    p.add_argument("--cam0", default=os.getenv("CAM0_SOURCE", "auto"), help="좌측 카메라 경로 또는 auto")
    p.add_argument("--cam1", default=os.getenv("CAM1_SOURCE", "auto"), help="우측 카메라 경로 또는 auto")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--dxrt-lib", default=os.getenv("DXRT_LIB", DEFAULT_DXRT_LIB))
    p.add_argument("--dx-yolo-model", default=os.getenv("DX_YOLO_MODEL", DEFAULT_DX_YOLO_MODEL))
    p.add_argument("--dx-yolo-names", default=os.getenv("DX_YOLO_NAMES", DEFAULT_DX_YOLO_NAMES))
    p.add_argument("--dx-ppe-model", default=os.getenv("DX_PPE_MODEL", ""), help="선택: DX-M1용 PPE .dxnn 모델")
    p.add_argument("--ppe-onnx", default=os.getenv("PPE_ONNX_MODEL", DEFAULT_PPE_ONNX_MODEL))
    p.add_argument("--ppe-names", default=os.getenv("PPE_NAMES", DEFAULT_PPE_NAMES))
    p.add_argument("--ppe-always", action="store_true", help="사람 미감지 프레임에도 PPE 모델 상시 실행")
    p.add_argument("--conf", type=float, default=0.35, help="DX-M1 객체 탐지 신뢰도")
    p.add_argument("--ppe-conf", type=float, default=0.30, help="PPE 안전장비 탐지 신뢰도")
    p.add_argument("--rkllm-lib", default=os.getenv("RKLLM_LIB", DEFAULT_RKLLM_LIB))
    p.add_argument("--rkllm-model", default=os.getenv("RKLLM_MODEL", DEFAULT_RKLLM_MODEL))
    p.add_argument("--vision-rknn", default=os.getenv("VISION_RKNN", DEFAULT_VISION_RKNN))
    p.add_argument("--max-new-tokens", type=int, default=320)
    p.add_argument("--no-vlm", action="store_true", help="VLM 분석 비활성화")
    p.add_argument("--storage", default=str(SCRIPT_DIR / "vms_data"), help="VMS DB 및 녹화 저장 폴더")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()

    return AppConfig(
        cam0_source=args.cam0,
        cam1_source=args.cam1,
        width=args.width,
        height=args.height,
        fps=args.fps,
        dxrt_lib=args.dxrt_lib,
        dx_yolo_model=args.dx_yolo_model,
        dx_yolo_names=args.dx_yolo_names,
        dx_ppe_model=args.dx_ppe_model,
        ppe_onnx_model=args.ppe_onnx,
        ppe_names=args.ppe_names,
        ppe_always=args.ppe_always,
        conf_threshold=args.conf,
        ppe_conf_threshold=args.ppe_conf,
        vlm_enabled=not args.no_vlm,
        rkllm_lib=args.rkllm_lib,
        rkllm_model=args.rkllm_model,
        vision_rknn=args.vision_rknn,
        vlm_max_new_tokens=args.max_new_tokens,
        storage_dir=Path(args.storage),
        port=args.port,
    )


def main() -> None:
    cfg = parse_args()
    app, workers, vlm_worker, detector, vlm_engine = create_app(cfg)

    for w in workers:
        w.start()
    vlm_worker.start()

    local_ip = get_local_ip()
    logger.info("============================================================")
    logger.info("Fast AI (DX-M1 + PPE):  %s", detector.backend)
    logger.info("Deep AI (RK3588 VLM):   %s (ready=%s)", vlm_engine.model_name, vlm_engine.ready)
    logger.info("VMS 웹 대시보드 접속:   http://%s:%d/", local_ip, cfg.port)
    logger.info("Side-by-Side 스트림:    http://%s:%d/video_feed/side_by_side", local_ip, cfg.port)
    logger.info("============================================================")

    def shutdown_handler(signum, _frame):
        logger.info("종료 시그널(%s) 수신, 리소스 정리 중...", signum)
        for w in workers:
            w.stop()
        vlm_worker.stop()
        detector.close()
        vlm_engine.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    try:
        uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")
    finally:
        for w in workers:
            w.stop()
        vlm_worker.stop()
        detector.close()
        vlm_engine.close()


if __name__ == "__main__":
    main()
