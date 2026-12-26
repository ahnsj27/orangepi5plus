#!/usr/bin/env python3
"""TMC160 + DX-M1: person detection/tracking, semantic mask, maximum temperature."""
from __future__ import annotations

import argparse
import ctypes
import importlib
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


def letterbox(im, size):
    h, w = im.shape[:2]
    tw, th = size
    r = min(tw / w, th / h)
    nw, nh = round(w * r), round(h * r)
    out = np.full((th, tw, 3), 114, np.uint8)
    left, top = (tw - nw) // 2, (th - nh) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(im, (nw, nh))
    return out, r, left, top


def model_input(bgr, size, info, layout="auto"):
    boxed, ratio, left, top = letterbox(bgr, tuple(size))
    rgb = cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB)
    dtype = np.dtype(info.get("dtype", np.uint8))
    shape = list(info.get("shape", []))
    nchw = layout == "nchw" or (layout == "auto" and len(shape) == 4 and shape[1] == 3)
    x = rgb.astype(dtype)
    if np.issubdtype(dtype, np.floating):
        x /= 255.0
    if nchw:
        x = x.transpose(2, 0, 1)
    return np.ascontiguousarray(x[None]), (ratio, left, top)


class DxEngine:
    def __init__(self, path):
        from dx_engine import InferenceEngine
        self.engine = InferenceEngine(str(path))
        self.input_info = self.engine.get_input_tensors_info()[0]

    def run(self, x):
        # 구버전 DXRT(PascalCase)도 지원한다.
        if hasattr(self.engine, "run"):
            return self.engine.run(x)
        return self.engine.Run([x])

    def close(self):
        if hasattr(self.engine, "dispose"):
            self.engine.dispose()


def nms(boxes, scores, threshold):
    if not len(boxes):
        return []
    xywh = [[float(x1), float(y1), float(x2-x1), float(y2-y1)] for x1,y1,x2,y2 in boxes]
    ids = cv2.dnn.NMSBoxes(xywh, scores.tolist(), 0.0, threshold)
    return np.asarray(ids).reshape(-1).tolist() if len(ids) else []


class YoloPersonDetector:
    """Ultralytics YOLOv8/v11 non-PPU output decoder (COCO class 0 only)."""
    def __init__(self, cfg):
        self.net = DxEngine(cfg["detector"])
        self.size = cfg["detector_size"]
        self.layout = cfg.get("detector_layout", "auto")
        self.score = cfg["score_threshold"]
        self.nms_iou = cfg["nms_threshold"]

    def __call__(self, frame):
        x, meta = model_input(frame, self.size, self.net.input_info, self.layout)
        outs = self.net.run(x)
        arrays = [np.asarray(o) for o in (outs if isinstance(outs, (list, tuple)) else [outs])]
        # detection head is the tensor with 84/85 channels; [1,C,N] -> [N,C]
        candidates = []
        for a in arrays:
            a = np.squeeze(a)
            if a.ndim != 2:
                continue
            if a.shape[0] in (84, 85):
                a = a.T
            if a.shape[1] in (84, 85):
                candidates.append(a)
        if not candidates:
            raise RuntimeError(f"YOLO output shape unsupported: {[a.shape for a in arrays]}")
        p = max(candidates, key=lambda a: a.shape[0])
        if p.shape[1] == 84:       # xywh + 80 class probabilities
            scores = p[:, 4]
        else:                       # xywh + objectness + 80 classes
            scores = p[:, 4] * p[:, 5]
        keep = scores >= self.score
        p, scores = p[keep], scores[keep]
        if not len(p):
            return np.empty((0, 4), np.float32), np.empty(0, np.float32)
        cx, cy, bw, bh = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        boxes = np.stack((cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2), axis=1)
        ratio, left, top = meta
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / ratio
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / ratio
        h, w = frame.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w-1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h-1)
        ids = nms(boxes, scores, self.nms_iou)
        return boxes[ids].astype(np.float32), scores[ids].astype(np.float32)


class SemanticPersonSegmenter:
    def __init__(self, cfg):
        self.net = DxEngine(cfg["segmentation"])
        self.size = cfg["segmentation_size"]
        self.layout = cfg.get("segmentation_layout", "auto")
        self.person_class = int(cfg["segmentation_person_class"])

    def __call__(self, frame):
        x, (ratio, left, top) = model_input(frame, self.size, self.net.input_info, self.layout)
        outs = self.net.run(x)
        a = np.asarray((outs if isinstance(outs, (list, tuple)) else [outs])[0])
        a = np.squeeze(a)
        if a.ndim == 3:             # logits: CHW or HWC
            classes = np.argmax(a, axis=0 if a.shape[0] < min(a.shape[1:]) else 2)
        elif a.ndim == 2:           # already class IDs
            classes = a
        else:
            raise RuntimeError(f"segmentation output shape unsupported: {a.shape}")
        tw, th = self.size
        valid_w, valid_h = round(frame.shape[1]*ratio), round(frame.shape[0]*ratio)
        classes = classes[top:top+valid_h, left:left+valid_w]
        return cv2.resize((classes == self.person_class).astype(np.uint8),
                          (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


class ThermoEyeCamera:
    """Official TmSDK wrapper. TmCore directory must be installed from ThermoEye/TmSDK."""
    def __init__(self, cfg):
        base = Path(os.path.expandvars(str(cfg["tm_sdk_python"]))).expanduser().resolve()
        candidates = [
            base,
            base / "TmCore",
            base / "Modules/Shared/Managed/Python",
            base / "Modules/Shared/Managed/Python/TmCore",
        ]
        existing = [str(p) for p in candidates if p.is_dir()]
        for path in reversed(existing):
            sys.path.insert(0, path)
        try:
            core = importlib.import_module("TmCore")
            types = importlib.import_module("TmCore.TmTypes")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "TmCore import failed. Activate /home/orangepi/nfs/thermoeye/.venv-tmsdk "
                f"and check camera.tm_sdk_python. searched={existing}"
            ) from exc
        self.cam = core.TmCamera()
        cams = self.cam.get_local_camera_list()
        if not cams:
            raise RuntimeError("TMC camera not found (permissions/cable/TmSDK check)")
        info = cams[int(cfg.get("index", 0))]
        formats = info.media_info_list
        wanted = cfg.get("format", "Y16")
        media = next((m for m in formats if m.format == wanted), formats[0])
        if not self.cam.open_local_camera(info.name, info.com_port, info.index, media.format):
            raise RuntimeError(f"cannot open {info.name} as {media.format}")
        self.cam.set_temp_unit(types.TempUnit.CELSIUS)
        self.color_rgb = types.ColorOrder.COLOR_RGB
        self.width, self.height = int(cfg["width"]), int(cfg["height"])

    def read(self):
        f = self.cam.query_frame(self.width, self.height)
        if f is None:
            return None
        # AI 입력용 pseudo-color RGB
        width, height = int(f.width()), int(f.height())
        bitmap = f.to_bitmap(self.color_rgb)
        if bitmap is None:
            raise RuntimeError("TmFrame.to_bitmap() returned None")
        byte_count = width * height * 3
        # TmSDK 릴리스에 따라 ctypes pointer, integer address, bytes 중 하나를 반환한다.
        if isinstance(bitmap, (bytes, bytearray, memoryview)):
            data = bytes(bitmap)
        elif isinstance(bitmap, np.ndarray):
            data = np.ascontiguousarray(bitmap).view(np.uint8).tobytes()
        else:
            try:
                data = ctypes.string_at(bitmap, byte_count)
            except (TypeError, ValueError) as exc:
                address = getattr(bitmap, "value", bitmap)
                data = ctypes.string_at(int(address), byte_count)
        if len(data) < byte_count:
            raise RuntimeError(f"short RGB bitmap: {len(data)} < {byte_count}")
        rgb = np.frombuffer(data, dtype=np.uint8, count=byte_count).reshape(height, width, 3)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return f, bgr

    def max_temperature(self, frame, mask, percentile=100.0):
        """Mask를 행 구간 ROI로 측정해 semantic 모양 내부만 정확히 집계한다."""
        ys, xs = np.nonzero(mask)
        if not len(xs):
            return None, None
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        width, height = x1 - x0 + 1, y1 - y0 + 1

        # TmSDK 2.1.0 get_pixel() 결과는 [width][height]이므로 HxW로 transpose한다.
        region = frame.get_pixel(x0, y0, width, height)
        if region is None:
            raise RuntimeError(f"TmFrame.get_pixel({x0}, {y0}, {width}, {height}) failed")
        raw = np.asarray(region, dtype=np.float64).T
        if raw.shape != (height, width):
            raise RuntimeError(f"unexpected get_pixel shape: {raw.shape}, expected {(height, width)}")
        local_mask = mask[y0:y1 + 1, x0:x1 + 1]
        vals = raw[local_mask]
        if not len(vals):
            return None, None
        # 100이면 실제 최고값, 그 미만이면 hot-pixel 노이즈를 억제한 상위 percentile.
        target = float(np.percentile(vals, float(percentile)))
        i = int(np.argmin(np.abs(vals.astype(np.float64) - target)))
        local_ys, local_xs = np.nonzero(local_mask)
        return float(self.cam.get_temperature(float(vals[i]))), (
            int(x0 + local_xs[i]), int(y0 + local_ys[i])
        )

    def close(self):
        try:
            self.cam.close()
        except Exception:
            pass


def iou(a, b):
    x1,y1 = np.maximum(a[:2], b[:2]); x2,y2 = np.minimum(a[2:], b[2:])
    inter = max(0., x2-x1) * max(0., y2-y1)
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-6)


@dataclass
class Track:
    id: int; box: np.ndarray; score: float; hits: int = 1; missed: int = 0


class IouTracker:
    def __init__(self, iou_threshold=.25, max_missed=12, min_hits=2):
        self.threshold, self.max_missed, self.min_hits = iou_threshold, max_missed, min_hits
        self.tracks, self.next_id = [], 1

    def update(self, boxes, scores):
        pairs = sorted(((iou(t.box,b), ti, bi) for ti,t in enumerate(self.tracks)
                        for bi,b in enumerate(boxes)), reverse=True)
        used_t, used_b = set(), set()
        for ov, ti, bi in pairs:
            if ov < self.threshold or ti in used_t or bi in used_b: continue
            t = self.tracks[ti]; t.box = boxes[bi]; t.score = float(scores[bi]); t.hits += 1; t.missed = 0
            used_t.add(ti); used_b.add(bi)
        for ti,t in enumerate(self.tracks):
            if ti not in used_t: t.missed += 1
        for bi,b in enumerate(boxes):
            if bi not in used_b:
                self.tracks.append(Track(self.next_id, b, float(scores[bi]))); self.next_id += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return [t for t in self.tracks if t.missed == 0 and t.hits >= self.min_hits]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    camera = ThermoEyeCamera(cfg["camera"])
    detector = YoloPersonDetector(cfg["models"])
    segmenter = SemanticPersonSegmenter(cfg["models"])
    tracker = IouTracker(**cfg["tracking"])
    last = time.monotonic()
    thermal_frame = None
    try:
        while True:
            item = camera.read()
            if item is None: continue
            thermal_frame, vis = item
            boxes, scores = detector(vis)
            person_mask = segmenter(vis)
            tracks = tracker.update(boxes, scores)
            overlay = vis.copy(); overlay[person_mask] = (0, 180, 255)
            vis = cv2.addWeighted(overlay, cfg["display"]["alpha"], vis, 1-cfg["display"]["alpha"], 0)
            for t in tracks:
                x1,y1,x2,y2 = np.rint(t.box).astype(int)
                roi = np.zeros_like(person_mask); roi[y1:y2+1, x1:x2+1] = True
                fused = roi & person_mask
                if fused.sum() < cfg["fusion"]["min_person_mask_ratio"] * max(1, roi.sum()): continue
                temp, loc = camera.max_temperature(
                    thermal_frame, fused, cfg["fusion"].get("temperature_percentile", 100.0)
                )
                if temp is None: continue
                cv2.rectangle(vis, (x1,y1), (x2,y2), (0,255,0), 1)
                cv2.circle(vis, loc, 2, (0,0,255), -1)
                cv2.putText(vis, f"ID {t.id}  {temp:.1f} C", (x1,max(12,y1-4)),
                            cv2.FONT_HERSHEY_SIMPLEX, .36, (255,255,255), 1, cv2.LINE_AA)
            now=time.monotonic(); fps=1/max(now-last,1e-6); last=now
            cv2.putText(vis, f"{fps:.1f} FPS", (3,12), cv2.FONT_HERSHEY_SIMPLEX,.35,(255,255,0),1)
            # Native TmFrame 버퍼를 매 반복마다 반환해야 장치가 안정적으로 재사용된다.
            thermal_frame.release()
            thermal_frame = None
            if not args.no_display:
                s=int(cfg["display"]["scale"]); cv2.imshow("TMC160BB + DX-M1", cv2.resize(vis,None,fx=s,fy=s))
                if cv2.waitKey(1) & 0xff in (27,ord('q')): break
    finally:
        if thermal_frame is not None:
            try:
                thermal_frame.release()
            except Exception:
                pass
        camera.close(); detector.net.close(); segmenter.net.close(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
