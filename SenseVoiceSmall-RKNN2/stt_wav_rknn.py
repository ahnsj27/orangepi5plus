#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("ORT_LOGGING_LEVEL", "3")

import numpy as np
import sentencepiece as spm
import soundfile as sf
from rknnlite.api.rknn_lite import RKNNLite

from sensevoice_rknn import WavFrontend


VERSION = "v0.4.0"

SAMPLE_RATE = 16000
RKNN_INPUT_LEN = 171
SPEECH_SCALE = 1.0

LANGUAGES = {
    "auto": 0,
    "zh": 3,
    "en": 4,
    "yue": 7,
    "ja": 11,
    "ko": 12,
    "nospeech": 13,
}


def clean_sensevoice_text(text):
    if not text:
        return ""

    text = re.sub(r"<\|[^|]+\|>", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    meaningless = {
        "",
        ".",
        ",",
        "。",
        "，",
        "그.",
        "어.",
        "음.",
        "아.",
        "그",
        "어",
        "음",
        "아",
    }

    if text in meaningless:
        return ""

    text = re.sub(r"\s+(그|그요|그냐|음|어|아)[\.。]?$", "", text).strip()
    text = re.sub(r"(그|음|어|아)[\.。]$", "", text).strip()

    if text in meaningless:
        return ""

    return text


def resample_audio_linear(audio, src_sr, dst_sr):
    if src_sr == dst_sr:
        return audio.astype(np.float32)

    if len(audio) == 0:
        return audio.astype(np.float32)

    try:
        from scipy.signal import resample_poly

        g = math.gcd(int(src_sr), int(dst_sr))
        up = dst_sr // g
        down = src_sr // g
        y = resample_poly(audio, up, down)
        return y.astype(np.float32)
    except Exception:
        old_len = len(audio)
        new_len = int(round(old_len * float(dst_sr) / float(src_sr)))

        if new_len <= 0:
            return np.zeros(0, dtype=np.float32)

        old_x = np.linspace(0.0, 1.0, old_len, endpoint=False)
        new_x = np.linspace(0.0, 1.0, new_len, endpoint=False)
        y = np.interp(new_x, old_x, audio)
        return y.astype(np.float32)


def load_wav_mono_16k(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError("audio file not found: %s" % path)

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    audio = np.asarray(audio, dtype=np.float32)

    if sr != SAMPLE_RATE:
        print("[INFO] resample: %d Hz -> %d Hz" % (sr, SAMPLE_RATE))
        audio = resample_audio_linear(audio, sr, SAMPLE_RATE)

    audio = np.clip(audio, -1.0, 1.0)
    audio = np.ascontiguousarray(audio.astype(np.float32))

    return audio, SAMPLE_RATE


class SenseVoiceNPU:
    def __init__(self, model_dir, language="ko", use_itn=True, core="all"):
        self.model_dir = Path(model_dir)
        self.language_id = LANGUAGES[language]
        self.use_itn = use_itn
        self.blank_id = 0

        self._check_model_files()

        self.embedding = np.load(str(self.model_dir / "embedding.npy"))

        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(self.model_dir / "chn_jpn_yue_eng_ko_spectok.bpe.model"))

        self.encoder = RKNNLite(verbose=False)

        rknn_file = str(self.model_dir / "sense-voice-encoder.rknn")
        ret = self.encoder.load_rknn(rknn_file)
        if ret != 0:
            raise RuntimeError("RKNN model load failed: ret=%s, file=%s" % (ret, rknn_file))

        core_mask = self._get_core_mask(core)

        if core_mask is None:
            ret = self.encoder.init_runtime()
        else:
            try:
                ret = self.encoder.init_runtime(core_mask=core_mask)
            except TypeError:
                print("[WARN] core_mask is not supported. fallback to init_runtime().")
                ret = self.encoder.init_runtime()

        if ret != 0:
            raise RuntimeError("RKNN init_runtime failed: ret=%s" % ret)

        print("[OK] RKNN NPU initialized. core=%s" % core)

    def _check_model_files(self):
        required = [
            "embedding.npy",
            "sense-voice-encoder.rknn",
            "chn_jpn_yue_eng_ko_spectok.bpe.model",
            "am.mvn",
        ]

        for name in required:
            p = self.model_dir / name
            if not p.exists():
                raise FileNotFoundError("missing model file: %s" % p)

        emb = self.model_dir / "embedding.npy"
        if emb.read_bytes()[:6] != b"\x93NUMPY":
            raise RuntimeError("embedding.npy is not a real NumPy file. Re-download model files.")

        rknn = self.model_dir / "sense-voice-encoder.rknn"
        if rknn.stat().st_size < 100 * 1024 * 1024:
            raise RuntimeError("sense-voice-encoder.rknn is too small. Re-download model files.")

    @staticmethod
    def _get_core_mask(core):
        core = str(core).lower()

        if core == "auto":
            return None
        if core == "all":
            return getattr(RKNNLite, "NPU_CORE_0_1_2", None)
        if core == "0":
            return getattr(RKNNLite, "NPU_CORE_0", None)
        if core == "1":
            return getattr(RKNNLite, "NPU_CORE_1", None)
        if core == "2":
            return getattr(RKNNLite, "NPU_CORE_2", None)

        raise ValueError("core must be one of: auto, all, 0, 1, 2")

    def transcribe_features(self, speech_features):
        language_query = self.embedding[[[self.language_id]]]
        event_emo_query = self.embedding[[[1, 2]]]
        text_norm_query = self.embedding[[[14 if self.use_itn else 15]]]

        speech_features = speech_features * SPEECH_SCALE

        input_content = np.concatenate(
            [
                language_query,
                event_emo_query,
                text_norm_query,
                speech_features,
            ],
            axis=1,
        ).astype(np.float32)

        if input_content.shape[1] > RKNN_INPUT_LEN:
            raise ValueError(
                "input too long for RKNN model: %d > %d. reduce --chunk-ms."
                % (input_content.shape[1], RKNN_INPUT_LEN)
            )

        input_content = np.pad(
            input_content,
            ((0, 0), (0, RKNN_INPUT_LEN - input_content.shape[1]), (0, 0)),
        )

        t0 = time.time()
        outputs = self.encoder.inference(inputs=[input_content])
        infer_ms = (time.time() - t0) * 1000.0

        if outputs is None or len(outputs) == 0 or outputs[0] is None:
            raise RuntimeError("RKNN inference returned empty output")

        encoder_out = outputs[0]

        token_ids = encoder_out[0].argmax(axis=0)
        token_ids = self._unique_consecutive(token_ids)

        text = self.sp.DecodeIds(token_ids).strip()
        return text, infer_ms

    def _unique_consecutive(self, arr):
        if len(arr) == 0:
            return []

        mask = np.append([True], arr[1:] != arr[:-1])
        out = arr[mask]
        out = out[out != self.blank_id]
        return out.tolist()

    def release(self):
        try:
            self.encoder.release()
        except Exception:
            pass


class WavFileSTT:
    def __init__(self, model_dir, language, use_itn, core, chunk_ms, overlap_ms):
        self.model_dir = Path(model_dir)
        self.frontend = WavFrontend(str(self.model_dir / "am.mvn"))
        self.asr = SenseVoiceNPU(
            model_dir=self.model_dir,
            language=language,
            use_itn=use_itn,
            core=core,
        )
        self.chunk_ms = chunk_ms
        self.overlap_ms = overlap_ms

    def transcribe_waveform(self, waveform, show_raw=False, hide_no_speech=False, min_text_len=2):
        waveform = np.ascontiguousarray(waveform.astype(np.float32))

        if waveform.size < int(0.25 * SAMPLE_RATE):
            return ""

        chunk_samples = int(self.chunk_ms * SAMPLE_RATE / 1000)
        overlap_samples = int(self.overlap_ms * SAMPLE_RATE / 1000)

        if chunk_samples <= 0:
            raise ValueError("--chunk-ms must be positive")

        if overlap_samples >= chunk_samples:
            raise ValueError("--overlap-ms must be smaller than --chunk-ms")

        final_texts = []
        total_infer_ms = 0.0

        pos = 0
        chunk_index = 0

        while pos < len(waveform):
            chunk_index += 1
            end = min(pos + chunk_samples, len(waveform))
            chunk = waveform[pos:end]

            start_sec = pos / SAMPLE_RATE
            end_sec = end / SAMPLE_RATE

            if len(chunk) >= int(0.25 * SAMPLE_RATE):
                feats = self.frontend.get_features(chunk)

                if feats is not None and len(feats) > 0:
                    raw_text, infer_ms = self.asr.transcribe_features(feats[None, ...])
                    total_infer_ms += infer_ms

                    text = clean_sensevoice_text(raw_text)

                    if show_raw and raw_text:
                        print("[RAW %02d %.2f-%.2f] %s" % (chunk_index, start_sec, end_sec, raw_text))

                    if text and len(text) >= min_text_len:
                        final_texts.append(text)
                        print("[TEXT %02d %.2f-%.2f] %s" % (chunk_index, start_sec, end_sec, text))
                    else:
                        if not hide_no_speech:
                            print("[TEXT %02d %.2f-%.2f] <no speech>" % (chunk_index, start_sec, end_sec))

            if end >= len(waveform):
                break

            pos = max(end - overlap_samples, pos + 1)

        print("[TIME] rknn_encoder_total=%.1f ms" % total_infer_ms)

        return " ".join(final_texts).strip()

    def release(self):
        self.asr.release()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("audio_file_pos", nargs="?", help="input WAV file")
    parser.add_argument("-a", "--audio-file", default=None, help="input WAV file")
    parser.add_argument("--model-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("-l", "--language", default="ko", choices=list(LANGUAGES.keys()))
    parser.add_argument("--core", default="all", choices=["auto", "all", "0", "1", "2"])
    parser.add_argument("--no-itn", action="store_true")

    parser.add_argument("--chunk-ms", type=int, default=8000)
    parser.add_argument("--overlap-ms", type=int, default=0)

    parser.add_argument("--show-raw", action="store_true")
    parser.add_argument("--hide-no-speech", action="store_true")
    parser.add_argument("--min-text-len", type=int, default=2)

    parser.add_argument("--version", action="version", version=VERSION)

    args = parser.parse_args()

    audio_file = args.audio_file if args.audio_file else args.audio_file_pos

    if not audio_file:
        parser.error("WAV file is required. Example: python3 stt_wav_rknn_v0_4_0.py -a test.wav -l ko")

    print("[VERSION] %s" % VERSION)
    print("[INFO] audio_file=%s" % audio_file)
    print("[INFO] language=%s, core=%s, chunk_ms=%d, overlap_ms=%d" % (
        args.language,
        args.core,
        args.chunk_ms,
        args.overlap_ms,
    ))

    audio, sr = load_wav_mono_16k(audio_file)
    duration = len(audio) / float(sr) if sr > 0 else 0.0
    print("[INFO] audio loaded: %.2f sec, sr=%d, samples=%d" % (duration, sr, len(audio)))

    stt = None

    try:
        stt = WavFileSTT(
            model_dir=args.model_dir,
            language=args.language,
            use_itn=not args.no_itn,
            core=args.core,
            chunk_ms=args.chunk_ms,
            overlap_ms=args.overlap_ms,
        )

        t0 = time.time()
        final_text = stt.transcribe_waveform(
            audio,
            show_raw=args.show_raw,
            hide_no_speech=args.hide_no_speech,
            min_text_len=args.min_text_len,
        )
        total_ms = (time.time() - t0) * 1000.0

        print("")
        print("[FINAL] %s" % (final_text if final_text else "<no speech>"))
        print("[TIME] total=%.1f ms" % total_ms)

    finally:
        if stt is not None:
            stt.release()


if __name__ == "__main__":
    main()
