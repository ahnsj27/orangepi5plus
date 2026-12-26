#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("ORT_LOGGING_LEVEL", "3")

import numpy as np
import sentencepiece as spm
import soundfile as sf
from rknnlite.api.rknn_lite import RKNNLite

from sensevoice_rknn import WavFrontend

import tkinter as tk
from tkinter import filedialog, messagebox, ttk


VERSION = "v0.5.3-gui"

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


def load_wav_mono_16k(path, logger=None):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError("audio file not found: %s" % path)

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    audio = np.asarray(audio, dtype=np.float32)

    if sr != SAMPLE_RATE:
        if logger:
            logger("[INFO] resample: %d Hz -> %d Hz" % (sr, SAMPLE_RATE))
        audio = resample_audio_linear(audio, sr, SAMPLE_RATE)

    audio = np.clip(audio, -1.0, 1.0)
    audio = np.ascontiguousarray(audio.astype(np.float32))

    return audio, SAMPLE_RATE


class SenseVoiceNPU:
    def __init__(self, model_dir, language="ko", use_itn=True, core="all", logger=None):
        self.model_dir = Path(model_dir)
        self.language_id = LANGUAGES[language]
        self.use_itn = use_itn
        self.blank_id = 0
        self.logger = logger or print

        self._check_model_files()

        self.logger("[INFO] loading embedding.npy")
        self.embedding = np.load(str(self.model_dir / "embedding.npy"))

        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(self.model_dir / "chn_jpn_yue_eng_ko_spectok.bpe.model"))

        self.encoder = RKNNLite(verbose=False)

        rknn_file = str(self.model_dir / "sense-voice-encoder.rknn")
        self.logger("[INFO] loading RKNN model: %s" % rknn_file)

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
                self.logger("[WARN] core_mask is not supported. fallback to init_runtime().")
                ret = self.encoder.init_runtime()

        if ret != 0:
            raise RuntimeError("RKNN init_runtime failed: ret=%s" % ret)

        self.logger("[OK] RKNN NPU initialized. core=%s" % core)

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
                "input too long for RKNN model: %d > %d. reduce chunk-ms."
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
    def __init__(self, model_dir, language, use_itn, core, chunk_ms, overlap_ms, logger=None):
        self.model_dir = Path(model_dir)
        self.logger = logger or print
        self.frontend = WavFrontend(str(self.model_dir / "am.mvn"))
        self.asr = SenseVoiceNPU(
            model_dir=self.model_dir,
            language=language,
            use_itn=use_itn,
            core=core,
            logger=self.logger,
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
            raise ValueError("chunk-ms must be positive")

        if overlap_samples >= chunk_samples:
            raise ValueError("overlap-ms must be smaller than chunk-ms")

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
                        self.logger("[RAW %02d %.2f-%.2f] %s" % (chunk_index, start_sec, end_sec, raw_text))

                    if text and len(text) >= min_text_len:
                        final_texts.append(text)
                        self.logger("[TEXT %02d %.2f-%.2f] %s" % (chunk_index, start_sec, end_sec, text))
                    else:
                        if not hide_no_speech:
                            self.logger("[TEXT %02d %.2f-%.2f] <no speech>" % (chunk_index, start_sec, end_sec))

            if end >= len(waveform):
                break

            pos = max(end - overlap_samples, pos + 1)

        self.logger("[TIME] rknn_encoder_total=%.1f ms" % total_infer_ms)

        return " ".join(final_texts).strip()

    def release(self):
        self.asr.release()


class SenseVoiceGuiApp:
    def __init__(self, root, initial_audio_file=None, model_dir=None):
        self.root = root
        self.root.title("SenseVoice RKNN WAV STT GUI - %s" % VERSION)
        self.root.geometry("980x720")

        self.ui_queue = queue.Queue()
        self.worker_thread = None
        self.play_proc = None
        self.stt = None
        self.stt_config = None

        self.audio_file_var = tk.StringVar(value=initial_audio_file or "")
        self.model_dir_var = tk.StringVar(value=model_dir or str(Path(__file__).resolve().parent))
        self.language_var = tk.StringVar(value="ko")
        self.core_var = tk.StringVar(value="all")
        self.chunk_ms_var = tk.IntVar(value=8000)
        self.overlap_ms_var = tk.IntVar(value=0)
        self.min_text_len_var = tk.IntVar(value=2)
        self.show_raw_var = tk.BooleanVar(value=False)
        self.hide_no_speech_var = tk.BooleanVar(value=True)
        self.no_itn_var = tk.BooleanVar(value=False)
        self.playback_device_var = tk.StringVar(value="pulse:default")
        self.playback_devices = ["pulse:default"]
        self.status_var = tk.StringVar(value="Ready")

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(100, self._poll_queue)

    def _build_ui(self):
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill=tk.BOTH, expand=True)

        file_frame = ttk.LabelFrame(outer, text="WAV File", padding=8)
        file_frame.pack(fill=tk.X)

        self.audio_entry = ttk.Entry(file_frame, textvariable=self.audio_file_var)
        self.audio_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

        ttk.Button(file_frame, text="Select WAV", command=self.select_wav).pack(side=tk.LEFT, padx=2)
        ttk.Button(file_frame, text="Play", command=self.play_wav).pack(side=tk.LEFT, padx=2)
        ttk.Button(file_frame, text="Stop", command=self.stop_playback).pack(side=tk.LEFT, padx=2)

        ttk.Label(file_frame, text="Output").pack(side=tk.LEFT, padx=(12, 2))
        self.playback_combo = ttk.Combobox(
            file_frame,
            textvariable=self.playback_device_var,
            values=self.playback_devices,
            width=34,
            state="readonly",
        )
        self.playback_combo.pack(side=tk.LEFT, padx=2)
        ttk.Button(file_frame, text="Refresh", command=self.refresh_playback_devices).pack(side=tk.LEFT, padx=2)
        ttk.Button(file_frame, text="Set Default", command=self.set_selected_pulse_default_sink).pack(side=tk.LEFT, padx=2)

        opt_frame = ttk.LabelFrame(outer, text="STT Options", padding=8)
        opt_frame.pack(fill=tk.X, pady=(8, 0))

        ttk.Label(opt_frame, text="Model Dir").grid(row=0, column=0, sticky="w")
        ttk.Entry(opt_frame, textvariable=self.model_dir_var).grid(row=0, column=1, columnspan=5, sticky="ew", padx=5)
        ttk.Button(opt_frame, text="Browse", command=self.select_model_dir).grid(row=0, column=6, padx=2)

        ttk.Label(opt_frame, text="Language").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Combobox(
            opt_frame,
            textvariable=self.language_var,
            values=list(LANGUAGES.keys()),
            width=10,
            state="readonly",
        ).grid(row=1, column=1, sticky="w", padx=5, pady=(6, 0))

        ttk.Label(opt_frame, text="Core").grid(row=1, column=2, sticky="w", pady=(6, 0))
        ttk.Combobox(
            opt_frame,
            textvariable=self.core_var,
            values=["auto", "all", "0", "1", "2"],
            width=10,
            state="readonly",
        ).grid(row=1, column=3, sticky="w", padx=5, pady=(6, 0))

        ttk.Label(opt_frame, text="Chunk ms").grid(row=1, column=4, sticky="w", pady=(6, 0))
        ttk.Entry(opt_frame, textvariable=self.chunk_ms_var, width=10).grid(row=1, column=5, sticky="w", padx=5, pady=(6, 0))

        ttk.Label(opt_frame, text="Overlap ms").grid(row=2, column=0, sticky="w", pady=(6, 0))
        ttk.Entry(opt_frame, textvariable=self.overlap_ms_var, width=10).grid(row=2, column=1, sticky="w", padx=5, pady=(6, 0))

        ttk.Label(opt_frame, text="Min text len").grid(row=2, column=2, sticky="w", pady=(6, 0))
        ttk.Entry(opt_frame, textvariable=self.min_text_len_var, width=10).grid(row=2, column=3, sticky="w", padx=5, pady=(6, 0))

        ttk.Checkbutton(opt_frame, text="Show RAW", variable=self.show_raw_var).grid(row=2, column=4, sticky="w", pady=(6, 0))
        ttk.Checkbutton(opt_frame, text="Hide <no speech>", variable=self.hide_no_speech_var).grid(row=2, column=5, sticky="w", pady=(6, 0))
        ttk.Checkbutton(opt_frame, text="No ITN", variable=self.no_itn_var).grid(row=2, column=6, sticky="w", pady=(6, 0))

        opt_frame.columnconfigure(1, weight=1)
        opt_frame.columnconfigure(5, weight=1)

        action_frame = ttk.Frame(outer)
        action_frame.pack(fill=tk.X, pady=(8, 0))

        self.run_button = ttk.Button(action_frame, text="Run STT", command=self.run_stt)
        self.run_button.pack(side=tk.LEFT, padx=2)

        ttk.Button(action_frame, text="Copy Final Text", command=self.copy_result).pack(side=tk.LEFT, padx=2)
        ttk.Button(action_frame, text="Save Text", command=self.save_result).pack(side=tk.LEFT, padx=2)
        ttk.Button(action_frame, text="Clear", command=self.clear_output).pack(side=tk.LEFT, padx=2)

        ttk.Label(action_frame, textvariable=self.status_var).pack(side=tk.RIGHT)

        self.progress = ttk.Progressbar(outer, mode="indeterminate")
        self.progress.pack(fill=tk.X, pady=(8, 0))

        result_frame = ttk.LabelFrame(outer, text="Final Text", padding=8)
        result_frame.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

        self.result_text = tk.Text(result_frame, height=7, wrap=tk.WORD)
        self.result_text.pack(fill=tk.BOTH, expand=True)

        log_frame = ttk.LabelFrame(outer, text="Log", padding=8)
        log_frame.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

        self.log_text = tk.Text(log_frame, height=14, wrap=tk.WORD)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scrollbar = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.configure(yscrollcommand=scrollbar.set)

        self._log("[VERSION] %s" % VERSION)
        self._log("[INFO] Select a WAV file, then click Play or Run STT.")
        self.refresh_playback_devices(initial=True)

    def _preferred_playback_device(self, devices):
        # Prefer the confirmed ES8388 PulseAudio sink for speaker/headset output.
        preferred_keywords = [
            "pulse:alsa_output.platform-es8388-sound.stereo-fallback",
            "es8388",
            "ES8388",
            "rockchip",
        ]

        for keyword in preferred_keywords:
            for item in devices:
                if keyword in item:
                    return item

        return devices[0] if devices else "pulse:default"

    def refresh_playback_devices(self, initial=False):
        devices = ["pulse:default", "alsa:default"]

        # PulseAudio sinks
        try:
            out = subprocess.check_output(
                ["pactl", "list", "short", "sinks"],
                stderr=subprocess.STDOUT,
                text=True,
            )

            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    sink_name = parts[1]
                    label = "pulse:%s" % sink_name
                    if label not in devices:
                        devices.append(label)

        except Exception as e:
            self._log("[WARN] pactl sink list failed: %s" % repr(e))
            self._log("[WARN] install if needed: sudo apt install -y pulseaudio-utils")

        # ALSA hardware devices
        try:
            out = subprocess.check_output(
                ["aplay", "-l"],
                stderr=subprocess.STDOUT,
                text=True,
            )

            for line in out.splitlines():
                m = re.search(
                    r"card\s+(\d+):\s+([^\[]+)\s+\[([^\]]+)\],\s+device\s+(\d+):\s+([^\[]+)\s+\[([^\]]+)\]",
                    line,
                )
                if not m:
                    continue

                card = m.group(1).strip()
                card_name = m.group(3).strip()
                dev = m.group(4).strip()
                dev_name = m.group(6).strip()

                alsa_name = "alsa:plughw:%s,%s" % (card, dev)
                label = "%s  %s / %s" % (alsa_name, card_name, dev_name)
                devices.append(label)

        except Exception as e:
            if not initial:
                messagebox.showerror("aplay failed", str(e))
            self._log("[WARN] failed to refresh ALSA playback devices: %s" % repr(e))

        old_token = self._selected_playback_device_token()

        self.playback_devices = devices
        self.playback_combo.configure(values=devices)

        selected = None

        # Keep user's previous explicit selection if it still exists.
        for item in devices:
            if item.split()[0] == old_token and old_token not in ["default", "pulse:default", "alsa:default"]:
                selected = item
                break

        # Otherwise automatically prefer ES8388 PulseAudio sink.
        if selected is None:
            selected = self._preferred_playback_device(devices)

        self.playback_device_var.set(selected)

        if not initial:
            self._log("[INFO] playback devices refreshed")
        self._log("[INFO] playback output: %s" % self.playback_device_var.get())

    def set_selected_pulse_default_sink(self):
        token = self._selected_playback_device_token()

        if not token.startswith("pulse:"):
            messagebox.showwarning(
                "Not a PulseAudio sink",
                "Please select a pulse:<sink> output first."
            )
            return

        sink = token[len("pulse:"):]

        if sink == "default":
            messagebox.showinfo(
                "Default output",
                "pulse:default already uses the current PulseAudio default sink."
            )
            return

        try:
            subprocess.check_call(["pactl", "set-default-sink", sink])
            self._log("[INFO] PulseAudio default sink set: %s" % sink)
            self.status_var.set("Default sink set")
            messagebox.showinfo("Default output changed", "Default sink set:\n%s" % sink)
        except Exception as e:
            self._log("[ERROR] failed to set default sink: %s" % repr(e))
            messagebox.showerror("Failed to set default sink", str(e))

    def _selected_playback_device_token(self):
        value = self.playback_device_var.get().strip()
        if not value:
            return "pulse:default"
        return value.split()[0]

    def select_wav(self):
        path = filedialog.askopenfilename(
            title="Select WAV file",
            filetypes=[
                ("WAV files", "*.wav"),
                ("Audio files", "*.wav *.flac *.ogg *.aiff *.aif"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.audio_file_var.set(path)
            self._log("[INFO] selected: %s" % path)

    def select_model_dir(self):
        path = filedialog.askdirectory(title="Select model directory")
        if path:
            self.model_dir_var.set(path)
            self._log("[INFO] model_dir: %s" % path)

    def play_wav(self):
        path = self.audio_file_var.get().strip()
        if not path:
            messagebox.showwarning("No WAV file", "Please select a WAV file first.")
            return

        if not Path(path).exists():
            messagebox.showerror("File not found", path)
            return

        self.stop_playback()

        try:
            output_device = self._selected_playback_device_token()

            if output_device.startswith("pulse:"):
                sink = output_device[len("pulse:"):]
                if sink == "default":
                    cmd = ["paplay", path]
                else:
                    cmd = ["paplay", "--device", sink, path]

            elif output_device.startswith("alsa:"):
                alsa_dev = output_device[len("alsa:"):]
                if alsa_dev == "default":
                    cmd = ["aplay", "-q", path]
                else:
                    # PulseAudio often keeps ES8388 busy. pasuspender temporarily suspends PulseAudio.
                    if Path("/usr/bin/pasuspender").exists():
                        cmd = ["pasuspender", "--", "aplay", "-q", "-D", alsa_dev, path]
                    else:
                        cmd = ["aplay", "-q", "-D", alsa_dev, path]

            else:
                cmd = ["paplay", path]

            self.play_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.status_var.set("Playing")
            self._log("[PLAY] device=%s file=%s" % (output_device, path))
            self._log("[PLAY CMD] %s" % " ".join(cmd))
            self.root.after(300, self._poll_playback)
        except FileNotFoundError:
            messagebox.showerror("aplay not found", "Install alsa-utils: sudo apt install -y alsa-utils")
        except Exception as e:
            messagebox.showerror("Playback failed", str(e))

    def _poll_playback(self):
        if self.play_proc is None:
            return

        ret = self.play_proc.poll()
        if ret is None:
            self.root.after(300, self._poll_playback)
            return

        if ret != 0:
            err = ""
            try:
                err = self.play_proc.stderr.read()
            except Exception:
                pass
            self._log("[PLAY ERROR] %s" % err.strip())

        self.play_proc = None
        if not self.is_running():
            self.status_var.set("Ready")

    def stop_playback(self):
        if self.play_proc is not None:
            try:
                self.play_proc.terminate()
                self.play_proc.wait(timeout=1)
            except Exception:
                try:
                    self.play_proc.kill()
                except Exception:
                    pass
            self.play_proc = None
            self._log("[PLAY] stopped")
            if not self.is_running():
                self.status_var.set("Ready")

    def run_stt(self):
        if self.is_running():
            messagebox.showinfo("Running", "STT is already running.")
            return

        path = self.audio_file_var.get().strip()
        if not path:
            messagebox.showwarning("No WAV file", "Please select a WAV file first.")
            return

        if not Path(path).exists():
            messagebox.showerror("File not found", path)
            return

        self.run_button.configure(state=tk.DISABLED)
        self.progress.start(10)
        self.status_var.set("Running STT")
        self.result_text.delete("1.0", tk.END)

        self.worker_thread = threading.Thread(target=self._stt_worker, args=(path,), daemon=True)
        self.worker_thread.start()

    def _get_stt(self, logger):
        config = (
            self.model_dir_var.get().strip(),
            self.language_var.get(),
            not self.no_itn_var.get(),
            self.core_var.get(),
            int(self.chunk_ms_var.get()),
            int(self.overlap_ms_var.get()),
        )

        if self.stt is not None and self.stt_config == config:
            logger("[INFO] reuse loaded RKNN model")
            return self.stt

        if self.stt is not None:
            logger("[INFO] STT config changed. releasing previous RKNN model.")
            self.stt.release()
            self.stt = None

        model_dir, language, use_itn, core, chunk_ms, overlap_ms = config

        self.stt = WavFileSTT(
            model_dir=model_dir,
            language=language,
            use_itn=use_itn,
            core=core,
            chunk_ms=chunk_ms,
            overlap_ms=overlap_ms,
            logger=logger,
        )
        self.stt_config = config

        return self.stt

    def _stt_worker(self, path):
        def logger(msg):
            self.ui_queue.put(("log", msg))

        try:
            logger("[INFO] audio_file=%s" % path)
            audio, sr = load_wav_mono_16k(path, logger=logger)
            duration = len(audio) / float(sr) if sr > 0 else 0.0
            logger("[INFO] audio loaded: %.2f sec, sr=%d, samples=%d" % (duration, sr, len(audio)))

            stt = self._get_stt(logger)

            t0 = time.time()
            final_text = stt.transcribe_waveform(
                audio,
                show_raw=self.show_raw_var.get(),
                hide_no_speech=self.hide_no_speech_var.get(),
                min_text_len=int(self.min_text_len_var.get()),
            )
            total_ms = (time.time() - t0) * 1000.0

            if final_text:
                logger("[FINAL] %s" % final_text)
            else:
                logger("[FINAL] <no speech>")

            logger("[TIME] total=%.1f ms" % total_ms)
            self.ui_queue.put(("result", final_text if final_text else ""))

        except Exception as e:
            logger("[ERROR] %s" % repr(e))
            self.ui_queue.put(("error", str(e)))

        finally:
            self.ui_queue.put(("done", None))

    def is_running(self):
        return self.worker_thread is not None and self.worker_thread.is_alive()

    def _poll_queue(self):
        try:
            while True:
                kind, value = self.ui_queue.get_nowait()

                if kind == "log":
                    self._log(value)
                elif kind == "result":
                    self.result_text.delete("1.0", tk.END)
                    self.result_text.insert(tk.END, value)
                elif kind == "error":
                    messagebox.showerror("STT Error", value)
                elif kind == "done":
                    self.progress.stop()
                    self.run_button.configure(state=tk.NORMAL)
                    if self.play_proc is None:
                        self.status_var.set("Ready")
                    else:
                        self.status_var.set("Playing")

        except queue.Empty:
            pass

        self.root.after(100, self._poll_queue)

    def _log(self, msg):
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)

    def clear_output(self):
        self.result_text.delete("1.0", tk.END)
        self.log_text.delete("1.0", tk.END)
        self._log("[VERSION] %s" % VERSION)

    def copy_result(self):
        text = self.result_text.get("1.0", tk.END).strip()
        if not text:
            messagebox.showinfo("No text", "There is no final text to copy.")
            return

        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.status_var.set("Copied")
        self._log("[INFO] copied final text to clipboard")

    def save_result(self):
        text = self.result_text.get("1.0", tk.END).strip()
        if not text:
            messagebox.showinfo("No text", "There is no final text to save.")
            return

        default_name = "sensevoice_result.txt"
        audio_path = self.audio_file_var.get().strip()
        if audio_path:
            default_name = Path(audio_path).stem + "_stt.txt"

        path = filedialog.asksaveasfilename(
            title="Save STT text",
            defaultextension=".txt",
            initialfile=default_name,
            filetypes=[
                ("Text files", "*.txt"),
                ("All files", "*.*"),
            ],
        )

        if not path:
            return

        Path(path).write_text(text + "\n", encoding="utf-8")
        self._log("[INFO] saved: %s" % path)

    def on_close(self):
        if self.is_running():
            if not messagebox.askyesno("STT running", "STT is still running. Close anyway?"):
                return

        self.stop_playback()

        try:
            if self.stt is not None:
                self.stt.release()
        except Exception:
            pass

        self.root.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio_file", nargs="?", default=None)
    parser.add_argument("--model-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--version", action="version", version=VERSION)
    args = parser.parse_args()

    root = tk.Tk()
    SenseVoiceGuiApp(
        root,
        initial_audio_file=args.audio_file,
        model_dir=args.model_dir,
    )
    root.mainloop()


if __name__ == "__main__":
    main()
