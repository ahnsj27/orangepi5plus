#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import collections
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("ORT_LOGGING_LEVEL", "3")

import numpy as np
import sentencepiece as spm
from rknnlite.api.rknn_lite import RKNNLite

from sensevoice_rknn import WavFrontend


VERSION = "v0.3.3"

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2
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

    # Remove common trailing filler fragments from noisy short utterances.
    text = re.sub(r"\s+(그|그요|그냐|음|어|아)[\.。]?$", "", text).strip()
    text = re.sub(r"(그|음|어|아)[\.。]$", "", text).strip()

    if text in meaningless:
        return ""

    return text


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
        encoder_out = self.encoder.inference(inputs=[input_content])[0]
        infer_ms = (time.time() - t0) * 1000.0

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


class MicSTT:
    def __init__(self, model_dir, language, use_itn, core, chunk_ms):
        self.model_dir = Path(model_dir)
        self.frontend = WavFrontend(str(self.model_dir / "am.mvn"))
        self.asr = SenseVoiceNPU(
            model_dir=self.model_dir,
            language=language,
            use_itn=use_itn,
            core=core,
        )
        self.chunk_ms = chunk_ms

    def transcribe_waveform(self, waveform):
        waveform = np.ascontiguousarray(waveform.astype(np.float32))

        if waveform.size < int(0.25 * SAMPLE_RATE):
            return "", 0.0, ""

        clean_texts = []
        raw_texts = []
        total_infer_ms = 0.0

        chunk_samples = int(self.chunk_ms * SAMPLE_RATE / 1000)
        overlap_samples = int(100 * SAMPLE_RATE / 1000)

        pos = 0
        while pos < len(waveform):
            end = min(pos + chunk_samples, len(waveform))
            chunk = waveform[pos:end]

            if len(chunk) >= int(0.25 * SAMPLE_RATE):
                feats = self.frontend.get_features(chunk)

                if feats is not None and len(feats) > 0:
                    raw_text, infer_ms = self.asr.transcribe_features(feats[None, ...])
                    total_infer_ms += infer_ms

                    if raw_text:
                        raw_texts.append(raw_text)

                    clean_text = clean_sensevoice_text(raw_text)
                    if clean_text:
                        clean_texts.append(clean_text)

            if end >= len(waveform):
                break

            pos = max(end - overlap_samples, pos + 1)

        return " ".join(clean_texts).strip(), total_infer_ms, " ".join(raw_texts).strip()

    def release(self):
        self.asr.release()


def start_arecord(device, block_ms):
    block_samples = int(SAMPLE_RATE * block_ms / 1000)

    cmd = [
        "arecord",
        "-D", device,
        "-f", "S16_LE",
        "-r", str(SAMPLE_RATE),
        "-c", "1",
        "-t", "raw",
        "-q",
    ]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=block_samples * BYTES_PER_SAMPLE * 8,
    )

    return proc, block_samples


def pcm16_to_float32(raw):
    x = np.frombuffer(raw, dtype=np.int16)
    return x.astype(np.float32) / 32768.0


def rms_int16(raw):
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x * x)))


def peak_int16(raw):
    x = np.frombuffer(raw, dtype=np.int16)
    if x.size == 0:
        return 0
    return int(np.max(np.abs(x.astype(np.int32))))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--device", default="plughw:3,0")
    parser.add_argument("--language", default="ko", choices=list(LANGUAGES.keys()))
    parser.add_argument("--core", default="all", choices=["auto", "all", "0", "1", "2"])
    parser.add_argument("--no-itn", action="store_true")

    parser.add_argument("--block-ms", type=int, default=100)
    parser.add_argument("--pre-ms", type=int, default=300)
    parser.add_argument("--silence-ms", type=int, default=900)
    parser.add_argument("--min-utterance-ms", type=int, default=500)
    parser.add_argument("--max-utterance-ms", type=int, default=12000)
    parser.add_argument("--chunk-ms", type=int, default=8000)

    parser.add_argument("--start-rms", type=float, default=220.0)
    parser.add_argument("--stop-rms", type=float, default=100.0)
    parser.add_argument("--start-blocks", type=int, default=2)
    parser.add_argument("--warmup-ms", type=int, default=2000)
    parser.add_argument("--ignore-start-peak", type=int, default=20000)

    parser.add_argument("--debug-level", action="store_true")
    parser.add_argument("--show-raw", action="store_true")
    parser.add_argument("--hide-no-speech", action="store_true")
    parser.add_argument("--min-text-len", type=int, default=2)
    parser.add_argument("--version", action="version", version=VERSION)

    args = parser.parse_args()

    stt = MicSTT(
        model_dir=args.model_dir,
        language=args.language,
        use_itn=not args.no_itn,
        core=args.core,
        chunk_ms=args.chunk_ms,
    )

    proc, block_samples = start_arecord(args.device, args.block_ms)
    block_bytes = block_samples * BYTES_PER_SAMPLE

    pre_blocks = max(1, int(args.pre_ms / args.block_ms))
    pre_buffer = collections.deque(maxlen=pre_blocks)

    in_speech = False
    utterance = []
    silence_ms = 0
    speech_ms = 0
    start_count = 0
    last_debug = time.time()
    stop_requested = False
    warmup_blocks = max(0, int(args.warmup_ms / args.block_ms))
    block_index = 0

    print("")
    print("[READY] Speak now. Ctrl+C to exit.")
    print("[VERSION] %s" % VERSION)
    print("[INFO] device=%s, language=%s, core=%s" % (args.device, args.language, args.core))
    print(
        "[INFO] start_rms=%.1f, stop_rms=%.1f, silence_ms=%d, start_blocks=%d"
        % (args.start_rms, args.stop_rms, args.silence_ms, args.start_blocks)
    )
    print("[INFO] warmup_ms=%d, ignore_start_peak=%d" % (args.warmup_ms, args.ignore_start_peak))
    print("")

    def cleanup(signum=None, frame=None):
        nonlocal stop_requested
        if not stop_requested:
            print("\n[EXIT requested] finishing current operation...")
        stop_requested = True
        try:
            proc.terminate()
        except Exception:
            pass

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    while not stop_requested:
        raw = proc.stdout.read(block_bytes)
        block_index += 1

        if not raw:
            if stop_requested:
                break
            err = proc.stderr.read().decode("utf-8", errors="ignore")
            raise RuntimeError("arecord stopped. stderr=%s" % err)

        energy = rms_int16(raw)
        peak = peak_int16(raw)
        audio = pcm16_to_float32(raw)

        if args.debug_level and time.time() - last_debug >= 1.0:
            print("[LEVEL] rms=%.1f peak=%d in_speech=%s" % (energy, peak, in_speech))
            last_debug = time.time()

        if not in_speech:
            pre_buffer.append(audio)

            if block_index <= warmup_blocks:
                start_count = 0
                continue

            if args.ignore_start_peak > 0 and peak >= args.ignore_start_peak:
                start_count = 0
                if args.debug_level:
                    print("[SKIP] start spike ignored rms=%.1f peak=%d" % (energy, peak))
                continue

            if energy >= args.start_rms:
                start_count += 1
            else:
                start_count = 0

            if start_count >= args.start_blocks:
                in_speech = True
                silence_ms = 0
                speech_ms = 0
                start_count = 0
                utterance = list(pre_buffer)
                print("[REC] speech start rms=%.1f peak=%d" % (energy, peak))

        else:
            utterance.append(audio)
            speech_ms += args.block_ms

            if energy < args.stop_rms:
                silence_ms += args.block_ms
            else:
                silence_ms = 0

            ended = silence_ms >= args.silence_ms
            too_long = speech_ms >= args.max_utterance_ms

            if ended or too_long:
                wav = np.concatenate(utterance) if utterance else np.zeros(0, dtype=np.float32)

                in_speech = False
                utterance = []
                silence_ms = 0
                speech_ms = 0
                start_count = 0
                pre_buffer.clear()

                dur_ms = int(len(wav) * 1000 / SAMPLE_RATE)

                if dur_ms < args.min_utterance_ms:
                    print("[SKIP] too short: %d ms" % dur_ms)
                    continue

                print("[ASR] recognizing... duration=%d ms" % dur_ms)
                t0 = time.time()

                try:
                    text, infer_ms, raw_text = stt.transcribe_waveform(wav)
                    total_ms = (time.time() - t0) * 1000.0

                    if args.show_raw and raw_text:
                        print("[RAW] %s" % raw_text)

                    if text and len(text) >= args.min_text_len:
                        print("[TEXT] %s" % text)
                    else:
                        if not args.hide_no_speech:
                            print("[TEXT] <no speech>")

                    print("[TIME] total=%.1f ms, rknn_encoder=%.1f ms\n" % (total_ms, infer_ms))

                except Exception as e:
                    print("[ERROR] ASR failed: %s\n" % repr(e))


    print("\n[EXIT]")
    try:
        proc.terminate()
        proc.wait(timeout=1)
    except Exception:
        pass
    try:
        stt.release()
    except Exception:
        pass


if __name__ == "__main__":
    main()
