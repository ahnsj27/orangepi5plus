#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import collections
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

try:
    from xvf3800_asr import SenseVoiceRknnASR
except Exception as e:
    print("[ERROR] Cannot import ~/xvf3800/xvf3800_asr.py")
    print(repr(e))
    raise


SAMPLE_RATE = 16000
SAMPLE_WIDTH = 2


class RealtimeASRWorker(threading.Thread):
    def __init__(
        self,
        msg_queue,
        stop_event,
        model_dir,
        alsa_device,
        language,
        use_itn,
        start_rms,
        end_rms,
        end_silence_ms,
        min_speech_ms,
        max_speech_sec,
        preroll_ms,
    ):
        super().__init__(daemon=True)
        self.msg_queue = msg_queue
        self.stop_event = stop_event

        self.model_dir = Path(model_dir).expanduser().resolve()
        self.alsa_device = alsa_device
        self.language = language
        self.use_itn = use_itn

        self.start_rms = float(start_rms)
        self.end_rms = float(end_rms)
        self.end_silence_ms = int(end_silence_ms)
        self.min_speech_ms = int(min_speech_ms)
        self.max_speech_sec = float(max_speech_sec)
        self.preroll_ms = int(preroll_ms)

        self.frame_ms = 100
        self.frame_samples = int(SAMPLE_RATE * self.frame_ms / 1000)
        self.frame_bytes = self.frame_samples * SAMPLE_WIDTH

        self.proc = None

    def emit(self, kind, value):
        self.msg_queue.put((kind, value))

    def open_arecord(self):
        cmd = [
            "arecord",
            "-q",
            "-D", self.alsa_device,
            "-c", "1",
            "-r", str(SAMPLE_RATE),
            "-f", "S16_LE",
            "-t", "raw",
        ]

        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )

        self.emit("log", "[INFO] arecord stream started: " + " ".join(cmd))

    def close_arecord(self):
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=1.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None

    def read_frame(self):
        if self.proc is None or self.proc.stdout is None:
            return None

        data = self.proc.stdout.read(self.frame_bytes)

        if not data or len(data) < self.frame_bytes:
            return None

        pcm = np.frombuffer(data, dtype=np.int16).astype(np.float32)
        audio = pcm / 32768.0
        audio = audio - float(np.mean(audio))
        return audio

    @staticmethod
    def calc_rms(audio):
        return float(np.sqrt(np.mean(np.square(audio)) + 1e-12))

    def run(self):
        try:
            self.emit("status", "모델 로딩 중...")

            asr = SenseVoiceRknnASR(
                model_dir=self.model_dir,
                language=self.language,
                use_itn=self.use_itn,
                device_id=-1,
                num_threads=4,
                min_segment_ms=300,
                rms_threshold=0.0002,
            )

            self.open_arecord()

            self.emit("status", "대기 중")
            self.emit("log", "[INFO] realtime ASR started")

            preroll_frames = max(1, int(self.preroll_ms / self.frame_ms))
            preroll = collections.deque(maxlen=preroll_frames)

            in_speech = False
            speech_frames = []
            silence_ms = 0
            speech_ms = 0
            utter_index = 0

            while not self.stop_event.is_set():
                frame = self.read_frame()

                if frame is None:
                    time.sleep(0.02)
                    continue

                rms = self.calc_rms(frame)
                self.emit("rms", rms)

                if not in_speech:
                    preroll.append(frame)

                    if rms >= self.start_rms:
                        in_speech = True
                        speech_frames = list(preroll)
                        speech_frames.append(frame)
                        silence_ms = 0
                        speech_ms = len(speech_frames) * self.frame_ms
                        self.emit("status", "말하는 중...")
                    else:
                        continue

                else:
                    speech_frames.append(frame)
                    speech_ms += self.frame_ms

                    if rms < self.end_rms:
                        silence_ms += self.frame_ms
                    else:
                        silence_ms = 0

                    max_reached = speech_ms >= int(self.max_speech_sec * 1000)
                    end_reached = silence_ms >= self.end_silence_ms

                    if max_reached or end_reached:
                        total_ms = len(speech_frames) * self.frame_ms

                        in_speech = False
                        preroll.clear()

                        if total_ms < self.min_speech_ms:
                            speech_frames = []
                            silence_ms = 0
                            speech_ms = 0
                            self.emit("status", "대기 중")
                            continue

                        utter_index += 1
                        audio = np.concatenate(speech_frames).astype(np.float32)

                        speech_frames = []
                        silence_ms = 0
                        speech_ms = 0

                        self.emit("status", "인식 중...")

                        try:
                            text = asr.transcribe_waveform(audio, verbose=False)
                        except Exception as e:
                            self.emit("log", "[ERROR] ASR failed: " + repr(e))
                            text = ""

                        if text:
                            now = time.strftime("%H:%M:%S")
                            self.emit("text", f"[{now}] {text}")

                        self.emit("status", "대기 중")

            self.emit("status", "중지됨")
            self.emit("log", "[INFO] realtime ASR stopped")

        except Exception as e:
            self.emit("status", "오류")
            self.emit("error", repr(e))

        finally:
            self.close_arecord()


class RealtimeASRWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("XVF3800 Realtime ASR")
        self.root.geometry("980x650")

        self.msg_queue = queue.Queue()
        self.stop_event = threading.Event()
        self.worker = None

        self._build_ui()
        self._poll_queue()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_ui(self):
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill=tk.X)

        ttk.Label(top, text="Model Dir").grid(row=0, column=0, sticky=tk.W, padx=4, pady=4)
        self.model_dir_var = tk.StringVar(value="~/SenseVoiceSmall-RKNN2")
        ttk.Entry(top, textvariable=self.model_dir_var, width=45).grid(row=0, column=1, sticky=tk.W, padx=4, pady=4)

        ttk.Label(top, text="ALSA").grid(row=0, column=2, sticky=tk.W, padx=4, pady=4)
        self.alsa_var = tk.StringVar(value="plughw:4,0")
        ttk.Entry(top, textvariable=self.alsa_var, width=14).grid(row=0, column=3, sticky=tk.W, padx=4, pady=4)

        ttk.Label(top, text="Language").grid(row=1, column=0, sticky=tk.W, padx=4, pady=4)
        self.lang_var = tk.StringVar(value="ko")
        ttk.Combobox(
            top,
            textvariable=self.lang_var,
            values=["ko", "en", "auto", "zh", "ja", "yue"],
            width=12,
            state="readonly",
        ).grid(row=1, column=1, sticky=tk.W, padx=4, pady=4)

        self.use_itn_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Use ITN", variable=self.use_itn_var).grid(row=1, column=2, sticky=tk.W, padx=4, pady=4)

        param = ttk.LabelFrame(self.root, text="Realtime endpoint parameters", padding=10)
        param.pack(fill=tk.X, padx=10, pady=4)

        self.start_rms_var = tk.StringVar(value="0.0020")
        self.end_rms_var = tk.StringVar(value="0.0010")
        self.silence_var = tk.StringVar(value="700")
        self.min_speech_var = tk.StringVar(value="600")
        self.max_speech_var = tk.StringVar(value="8")
        self.preroll_var = tk.StringVar(value="300")

        ttk.Label(param, text="Start RMS").grid(row=0, column=0, padx=4, pady=4)
        ttk.Entry(param, textvariable=self.start_rms_var, width=10).grid(row=0, column=1, padx=4, pady=4)

        ttk.Label(param, text="End RMS").grid(row=0, column=2, padx=4, pady=4)
        ttk.Entry(param, textvariable=self.end_rms_var, width=10).grid(row=0, column=3, padx=4, pady=4)

        ttk.Label(param, text="Silence ms").grid(row=0, column=4, padx=4, pady=4)
        ttk.Entry(param, textvariable=self.silence_var, width=10).grid(row=0, column=5, padx=4, pady=4)

        ttk.Label(param, text="Min speech ms").grid(row=0, column=6, padx=4, pady=4)
        ttk.Entry(param, textvariable=self.min_speech_var, width=10).grid(row=0, column=7, padx=4, pady=4)

        ttk.Label(param, text="Max speech sec").grid(row=1, column=0, padx=4, pady=4)
        ttk.Entry(param, textvariable=self.max_speech_var, width=10).grid(row=1, column=1, padx=4, pady=4)

        ttk.Label(param, text="Pre-roll ms").grid(row=1, column=2, padx=4, pady=4)
        ttk.Entry(param, textvariable=self.preroll_var, width=10).grid(row=1, column=3, padx=4, pady=4)

        self.rms_var = tk.StringVar(value="RMS: 0.000000")
        ttk.Label(param, textvariable=self.rms_var).grid(row=1, column=4, columnspan=4, sticky=tk.W, padx=4, pady=4)

        btn = ttk.Frame(self.root, padding=(10, 4, 10, 4))
        btn.pack(fill=tk.X)

        self.start_btn = ttk.Button(btn, text="Start", command=self.start_asr)
        self.start_btn.pack(side=tk.LEFT, padx=4)

        self.stop_btn = ttk.Button(btn, text="Stop", command=self.stop_asr, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=4)

        ttk.Button(btn, text="Clear", command=self.clear_text).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn, text="Copy All", command=self.copy_all).pack(side=tk.LEFT, padx=4)

        self.status_var = tk.StringVar(value="대기 중")
        ttk.Label(btn, textvariable=self.status_var).pack(side=tk.LEFT, padx=16)

        text_frame = ttk.Frame(self.root, padding=10)
        text_frame.pack(fill=tk.BOTH, expand=True)

        self.text = tk.Text(
            text_frame,
            wrap=tk.WORD,
            font=("DejaVu Sans", 20),
        )
        self.text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scroll = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.text.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.text.configure(yscrollcommand=scroll.set)

        bottom = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        bottom.pack(fill=tk.X)

        self.log_var = tk.StringVar(value="")
        ttk.Label(bottom, textvariable=self.log_var).pack(anchor=tk.W)

    def start_asr(self):
        if self.worker and self.worker.is_alive():
            return

        try:
            float(self.start_rms_var.get())
            float(self.end_rms_var.get())
            int(self.silence_var.get())
            int(self.min_speech_var.get())
            float(self.max_speech_var.get())
            int(self.preroll_var.get())
        except Exception:
            messagebox.showerror("Error", "Realtime parameter 값을 확인하세요.")
            return

        self.stop_event.clear()

        self.worker = RealtimeASRWorker(
            msg_queue=self.msg_queue,
            stop_event=self.stop_event,
            model_dir=self.model_dir_var.get(),
            alsa_device=self.alsa_var.get(),
            language=self.lang_var.get(),
            use_itn=self.use_itn_var.get(),
            start_rms=self.start_rms_var.get(),
            end_rms=self.end_rms_var.get(),
            end_silence_ms=self.silence_var.get(),
            min_speech_ms=self.min_speech_var.get(),
            max_speech_sec=self.max_speech_var.get(),
            preroll_ms=self.preroll_var.get(),
        )

        self.worker.start()

        self.start_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)
        self.status_var.set("시작 중...")

    def stop_asr(self):
        self.stop_event.set()
        self.status_var.set("중지 요청 중...")
        self.stop_btn.configure(state=tk.DISABLED)

    def clear_text(self):
        self.text.delete("1.0", tk.END)

    def copy_all(self):
        content = self.text.get("1.0", tk.END).strip()
        self.root.clipboard_clear()
        self.root.clipboard_append(content)
        self.log_var.set("인식 문장을 클립보드에 복사했습니다.")

    def append_text(self, line):
        self.text.insert(tk.END, line + "\n")
        self.text.see(tk.END)

    def _poll_queue(self):
        try:
            while True:
                kind, value = self.msg_queue.get_nowait()

                if kind == "status":
                    self.status_var.set(value)

                    if value in ["중지됨", "오류"]:
                        self.start_btn.configure(state=tk.NORMAL)
                        self.stop_btn.configure(state=tk.DISABLED)

                elif kind == "text":
                    self.append_text(value)

                elif kind == "log":
                    self.log_var.set(value)

                elif kind == "rms":
                    self.rms_var.set(f"RMS: {value:.6f}")

                elif kind == "error":
                    self.log_var.set("[ERROR] " + value)
                    messagebox.showerror("ASR Error", value)
                    self.start_btn.configure(state=tk.NORMAL)
                    self.stop_btn.configure(state=tk.DISABLED)

        except queue.Empty:
            pass

        self.root.after(100, self._poll_queue)

    def on_close(self):
        self.stop_event.set()
        self.root.after(300, self.root.destroy)


def main():
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    root = tk.Tk()
    RealtimeASRWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
