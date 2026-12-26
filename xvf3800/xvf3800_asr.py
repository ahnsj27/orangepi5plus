#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf


TAG_RE = re.compile(r"<\|[^|]+\|>")


def clean_text(text: str) -> str:
    """Remove SenseVoice tags such as <|ko|>, <|NEUTRAL|>, <|Speech|>."""
    if text is None:
        return ""
    text = str(text)
    text = TAG_RE.sub("", text)
    text = text.replace("\n", " ").strip()
    return " ".join(text.split())


def record_arecord(
    output_wav: Path,
    alsa_device: str = "plughw:4,0",
    seconds: int = 5,
    sample_rate: int = 16000,
    channels: int = 1,
) -> None:
    """Record one WAV chunk from XVF3800 using arecord."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "arecord",
        "-q",
        "-D", alsa_device,
        "-c", str(channels),
        "-r", str(sample_rate),
        "-f", "S16_LE",
        "-t", "wav",
        "-d", str(int(seconds)),
        str(output_wav),
    ]

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print("[ERROR] arecord failed.")
        print("        command:", " ".join(cmd))
        print("        check device busy with:")
        print("        fuser -v /dev/snd/pcmC4D0c")
        raise e


def load_audio_mono_16k(wav_path: Path) -> np.ndarray:
    """Load recorded WAV as float32 mono 16 kHz waveform."""
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)

    if sr != 16000:
        raise RuntimeError(f"Expected 16000 Hz WAV, but got {sr} Hz: {wav_path}")

    # shape: [samples, channels]
    if audio.shape[1] == 1:
        mono = audio[:, 0]
    else:
        mono = np.mean(audio, axis=1)

    mono = mono.astype(np.float32)

    # Remove small DC offset.
    mono = mono - float(np.mean(mono))

    return mono


class SenseVoiceRknnASR:
    def __init__(
        self,
        model_dir: Path,
        language: str = "ko",
        use_itn: bool = False,
        device_id: int = -1,
        num_threads: int = 4,
        min_segment_ms: int = 300,
        rms_threshold: float = 0.0003,
    ):
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.language = language
        self.use_itn = use_itn
        self.device_id = device_id
        self.num_threads = num_threads
        self.min_segment_ms = min_segment_ms
        self.rms_threshold = rms_threshold

        self._check_model_dir()
        self._import_sensevoice()
        self._load_model()

    def _check_model_dir(self) -> None:
        required = [
            "sensevoice_rknn.py",
            "sense-voice-encoder.rknn",
            "embedding.npy",
            "chn_jpn_yue_eng_ko_spectok.bpe.model",
            "am.mvn",
            "fsmnvad-offline.onnx",
            "fsmn-config.yaml",
            "fsmn-am.mvn",
        ]

        missing = []
        for name in required:
            if not (self.model_dir / name).exists():
                missing.append(name)

        if missing:
            print("[ERROR] Missing files in model directory:")
            print("        model_dir:", self.model_dir)
            for name in missing:
                print("       ", name)
            raise FileNotFoundError("SenseVoiceSmall-RKNN2 model files are missing.")

    def _import_sensevoice(self) -> None:
        sys.path.insert(0, str(self.model_dir))

        try:
            from sensevoice_rknn import (
                WavFrontend,
                SenseVoiceInferenceSession,
                FSMNVad,
                languages,
            )
        except Exception as e:
            print("[ERROR] Failed to import sensevoice_rknn.py")
            print("        model_dir:", self.model_dir)
            print("        error:", repr(e))
            raise e

        self.WavFrontend = WavFrontend
        self.SenseVoiceInferenceSession = SenseVoiceInferenceSession
        self.FSMNVad = FSMNVad
        self.languages = languages

        if self.language not in self.languages:
            print("[ERROR] Unsupported language:", self.language)
            print("        supported:", list(self.languages.keys()))
            raise ValueError("unsupported language")

        self.language_id = self.languages[self.language]

    def _load_model(self) -> None:
        print("[INFO] Loading SenseVoiceSmall-RKNN2...")
        print("[INFO] model_dir:", self.model_dir)
        print("[INFO] language :", self.language)
        print("[INFO] use_itn  :", self.use_itn)

        t0 = time.time()

        self.frontend = self.WavFrontend(str(self.model_dir / "am.mvn"))

        self.model = self.SenseVoiceInferenceSession(
            str(self.model_dir / "embedding.npy"),
            str(self.model_dir / "sense-voice-encoder.rknn"),
            str(self.model_dir / "chn_jpn_yue_eng_ko_spectok.bpe.model"),
            self.device_id,
            self.num_threads,
        )

        self.vad = self.FSMNVad(str(self.model_dir))

        print(f"[INFO] Model loaded in {time.time() - t0:.2f} sec")

    def transcribe_waveform(self, waveform: np.ndarray, verbose: bool = False) -> str:
        if waveform.ndim != 1:
            raise ValueError("waveform must be mono 1D array")

        if len(waveform) == 0:
            return ""

        rms = float(np.sqrt(np.mean(np.square(waveform)) + 1e-12))

        if verbose:
            print(f"[DEBUG] audio_len={len(waveform)/16000:.2f}s rms={rms:.6f}")

        if rms < self.rms_threshold:
            if verbose:
                print("[DEBUG] skip: too quiet")
            return ""

        try:
            vad_segments = self.vad.segments_offline(waveform)
        except Exception as e:
            print("[WARN] VAD failed, fallback to full chunk:", repr(e))
            vad_segments = []

        if not vad_segments:
            # fallback: whole chunk, unit is ms
            vad_segments = [[0, int(len(waveform) / 16)]]

        results = []

        for seg in vad_segments:
            if len(seg) < 2:
                continue

            start_ms = int(seg[0])
            end_ms = int(seg[1])

            if end_ms <= start_ms:
                continue

            if end_ms - start_ms < self.min_segment_ms:
                continue

            start_sample = start_ms * 16
            end_sample = end_ms * 16
            speech = waveform[start_sample:end_sample]

            if len(speech) < 1600:
                continue

            try:
                feats = self.frontend.get_features(speech)

                raw = self.model(
                    feats[None, ...],
                    language=self.language_id,
                    use_itn=self.use_itn,
                )

                text = clean_text(raw)

                if text:
                    if verbose:
                        print(f"[DEBUG] segment {start_ms/1000:.2f}-{end_ms/1000:.2f}s: {text}")
                    results.append(text)

            except Exception as e:
                print(f"[ERROR] ASR failed at segment {start_ms}-{end_ms} ms:", repr(e))

        # Reset VAD state for next chunk.
        try:
            self.vad.vad.all_reset_detection()
        except Exception:
            pass

        return " ".join(results).strip()

    def transcribe_wav(self, wav_path: Path, verbose: bool = False) -> str:
        waveform = load_audio_mono_16k(wav_path)
        return self.transcribe_waveform(waveform, verbose=verbose)


def run_once(args) -> None:
    work_dir = Path(args.work_dir).expanduser().resolve()
    rec_dir = work_dir / "recordings"
    rec_dir.mkdir(parents=True, exist_ok=True)

    asr = SenseVoiceRknnASR(
        model_dir=Path(args.model_dir),
        language=args.language,
        use_itn=args.use_itn,
        device_id=args.device_id,
        num_threads=args.num_threads,
        min_segment_ms=args.min_segment_ms,
        rms_threshold=args.rms_threshold,
    )

    if args.output:
        wav_path = Path(args.output).expanduser().resolve()
    else:
        ts = time.strftime("%Y%m%d_%H%M%S")
        wav_path = rec_dir / f"xvf3800_{args.language}_{ts}.wav"

    print(f"[INFO] Recording {args.seconds} sec from {args.alsa_device}")
    record_arecord(
        output_wav=wav_path,
        alsa_device=args.alsa_device,
        seconds=args.seconds,
        sample_rate=16000,
        channels=1,
    )

    print("[INFO] saved wav:", wav_path)

    text = asr.transcribe_wav(wav_path, verbose=args.verbose)

    print("")
    print("========== ASR RESULT ==========")
    print(text if text else "(no speech detected)")
    print("================================")


def run_file(args) -> None:
    asr = SenseVoiceRknnASR(
        model_dir=Path(args.model_dir),
        language=args.language,
        use_itn=args.use_itn,
        device_id=args.device_id,
        num_threads=args.num_threads,
        min_segment_ms=args.min_segment_ms,
        rms_threshold=args.rms_threshold,
    )

    wav_path = Path(args.wav).expanduser().resolve()
    text = asr.transcribe_wav(wav_path, verbose=args.verbose)

    print("")
    print("========== ASR RESULT ==========")
    print(text if text else "(no speech detected)")
    print("================================")


def run_loop(args) -> None:
    work_dir = Path(args.work_dir).expanduser().resolve()
    rec_dir = work_dir / "recordings"
    rec_dir.mkdir(parents=True, exist_ok=True)

    asr = SenseVoiceRknnASR(
        model_dir=Path(args.model_dir),
        language=args.language,
        use_itn=args.use_itn,
        device_id=args.device_id,
        num_threads=args.num_threads,
        min_segment_ms=args.min_segment_ms,
        rms_threshold=args.rms_threshold,
    )

    stop = False

    def _stop_handler(signum, frame):
        nonlocal stop
        stop = True
        print("\n[INFO] stopping...")

    signal.signal(signal.SIGINT, _stop_handler)
    signal.signal(signal.SIGTERM, _stop_handler)

    print("")
    print("[INFO] Continuous ASR started.")
    print("[INFO] Press Ctrl+C to stop.")
    print("")

    idx = 0

    while not stop:
        ts = time.strftime("%Y%m%d_%H%M%S")
        wav_path = rec_dir / f"chunk_{idx:06d}_{ts}.wav"
        idx += 1

        try:
            record_arecord(
                output_wav=wav_path,
                alsa_device=args.alsa_device,
                seconds=args.chunk_seconds,
                sample_rate=16000,
                channels=1,
            )

            text = asr.transcribe_wav(wav_path, verbose=args.verbose)

            if text:
                now = time.strftime("%H:%M:%S")
                print(f"[{now}] {text}", flush=True)

            if not args.keep_wav:
                try:
                    wav_path.unlink()
                except Exception:
                    pass

        except KeyboardInterrupt:
            break

        except Exception as e:
            print("[ERROR]", repr(e))
            time.sleep(0.5)


def parse_args():
    parser = argparse.ArgumentParser(
        description="XVF3800 microphone ASR with SenseVoiceSmall-RKNN2 on RK3588"
    )

    parser.add_argument(
        "--work-dir",
        default="~/xvf3800",
        help="working directory, default: ~/xvf3800",
    )

    parser.add_argument(
        "--model-dir",
        default="~/SenseVoiceSmall-RKNN2",
        help="SenseVoiceSmall-RKNN2 model directory",
    )

    parser.add_argument(
        "--alsa-device",
        default="plughw:4,0",
        help="XVF3800 ALSA capture device",
    )

    parser.add_argument(
        "--language",
        default="ko",
        help="language: ko, en, auto, zh, ja, yue, nospeech",
    )

    parser.add_argument(
        "--use-itn",
        action="store_true",
        help="enable inverse text normalization",
    )

    parser.add_argument(
        "--device-id",
        type=int,
        default=-1,
        help="RKNN device id, default: -1",
    )

    parser.add_argument(
        "--num-threads",
        type=int,
        default=4,
        help="CPU threads for frontend/VAD",
    )

    parser.add_argument(
        "--min-segment-ms",
        type=int,
        default=300,
        help="minimum VAD speech segment length",
    )

    parser.add_argument(
        "--rms-threshold",
        type=float,
        default=0.0003,
        help="skip audio chunk if RMS is lower than this",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="print debug logs",
    )

    sub = parser.add_subparsers(dest="mode", required=True)

    p_once = sub.add_parser("once", help="record once from XVF3800 and transcribe")
    p_once.add_argument("--seconds", type=int, default=5)
    p_once.add_argument("--output", default=None)

    p_loop = sub.add_parser("loop", help="continuous chunk-based ASR")
    p_loop.add_argument("--chunk-seconds", type=int, default=4)
    p_loop.add_argument("--keep-wav", action="store_true")

    p_file = sub.add_parser("file", help="transcribe existing 16 kHz mono WAV file")
    p_file.add_argument("wav")

    return parser.parse_args()


def main():
    args = parse_args()

    if args.mode == "once":
        run_once(args)
    elif args.mode == "loop":
        run_loop(args)
    elif args.mode == "file":
        run_file(args)
    else:
        raise RuntimeError("unknown mode")


if __name__ == "__main__":
    main()
