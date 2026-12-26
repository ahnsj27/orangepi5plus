#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import collections
import math
import queue
import signal
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import webrtcvad
import usb.core
import usb.util

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from xvf3800_asr import SenseVoiceRknnASR


SAMPLE_RATE = 16000
SAMPLE_WIDTH = 2
FRAME_MS = 30
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)
FRAME_BYTES = FRAME_SAMPLES * SAMPLE_WIDTH


class XVF3800DoAReader:
    VID = 0x2886
    PID = 0x001A
    TIMEOUT = 100000

    def __init__(self):
        self.dev = None

    def open(self):
        self.dev = usb.core.find(idVendor=self.VID, idProduct=self.PID)
        if self.dev is None:
            raise RuntimeError("XVF3800 USB device not found")
        return self

    def close(self):
        if self.dev is not None:
            try:
                usb.util.dispose_resources(self.dev)
            except Exception:
                pass
            self.dev = None

    def read_doa(self):
        if self.dev is None:
            self.open()

        # DOA_VALUE: resid=20, cmdid=18
        resp = self.dev.ctrl_transfer(
            usb.util.CTRL_IN | usb.util.CTRL_TYPE_VENDOR | usb.util.CTRL_RECIPIENT_DEVICE,
            0,
            0x80 | 18,
            20,
            5,
            self.TIMEOUT,
        )

        data = resp.tobytes()
        if len(data) < 5:
            raise RuntimeError("short DOA response")

        angle, speech = struct.unpack("<HH", data[1:5])
        return int(angle) % 360, int(speech)


class DoAWorker(threading.Thread):
    def __init__(self, msg_queue, stop_event, interval_sec=0.1):
        super().__init__(daemon=True)
        self.msg_queue = msg_queue
        self.stop_event = stop_event
        self.interval_sec = interval_sec
        self.reader = XVF3800DoAReader()

    def emit(self, kind, value):
        self.msg_queue.put((kind, value))

    def run(self):
        try:
            self.reader.open()
            self.emit("doa_log", "[INFO] DOA reader started")

            while not self.stop_event.is_set():
                try:
                    angle, speech = self.reader.read_doa()
                    self.emit("doa", (angle, speech))
                except Exception as e:
                    self.emit("doa_log", "[WARN] DOA read failed: " + repr(e))
                    time.sleep(1.0)

                time.sleep(self.interval_sec)

        except Exception as e:
            self.emit("doa_log", "[ERROR] DOA init failed: " + repr(e))

        finally:
            self.reader.close()


class VadASRWorker(threading.Thread):
    def __init__(
        self,
        msg_queue,
        stop_event,
        model_dir,
        alsa_device,
        language,
        use_itn,
        vad_mode,
        speech_trigger_frames,
        end_silence_ms,
        min_speech_ms,
        max_speech_sec,
        preroll_ms,
        rms_gate,
    ):
        super().__init__(daemon=True)

        self.msg_queue = msg_queue
        self.stop_event = stop_event

        self.model_dir = Path(model_dir).expanduser().resolve()
        self.alsa_device = alsa_device
        self.language = language
        self.use_itn = use_itn

        self.vad_mode = int(vad_mode)
        self.speech_trigger_frames = int(speech_trigger_frames)
        self.end_silence_ms = int(end_silence_ms)
        self.min_speech_ms = int(min_speech_ms)
        self.max_speech_sec = float(max_speech_sec)
        self.preroll_ms = int(preroll_ms)
        self.rms_gate = float(rms_gate)

        self.proc = None
        self.vad = webrtcvad.Vad(self.vad_mode)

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

        self.emit("log", "[INFO] arecord raw stream started")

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
            return None, None, 0.0

        data = self.proc.stdout.read(FRAME_BYTES)

        if not data or len(data) < FRAME_BYTES:
            return None, None, 0.0

        pcm_i16 = np.frombuffer(data, dtype=np.int16)
        audio = pcm_i16.astype(np.float32) / 32768.0
        audio = audio - float(np.mean(audio))
        rms = float(np.sqrt(np.mean(np.square(audio)) + 1e-12))

        return data, audio, rms

    def is_speech(self, frame_bytes, rms):
        try:
            vad_speech = self.vad.is_speech(frame_bytes, SAMPLE_RATE)
        except Exception:
            vad_speech = False

        if rms < self.rms_gate:
            return False

        return vad_speech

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

            self.emit("status", "VAD 대기 중")
            self.emit("log", "[INFO] VAD realtime ASR started")

            preroll_frames = max(1, int(self.preroll_ms / FRAME_MS))
            preroll = collections.deque(maxlen=preroll_frames)

            in_speech = False
            speech_frames = []
            speech_count = 0
            silence_ms = 0
            speech_ms = 0

            while not self.stop_event.is_set():
                frame_bytes, frame_audio, rms = self.read_frame()

                if frame_bytes is None:
                    time.sleep(0.01)
                    continue

                speech_now = self.is_speech(frame_bytes, rms)

                self.emit("rms", rms)
                self.emit("vad", speech_now)

                if not in_speech:
                    preroll.append(frame_audio)

                    if speech_now:
                        speech_count += 1
                    else:
                        speech_count = 0

                    if speech_count >= self.speech_trigger_frames:
                        in_speech = True
                        speech_frames = list(preroll)
                        speech_ms = len(speech_frames) * FRAME_MS
                        silence_ms = 0
                        speech_count = 0
                        self.emit("status", "음성 감지됨")
                    else:
                        continue

                else:
                    speech_frames.append(frame_audio)
                    speech_ms += FRAME_MS

                    if speech_now:
                        silence_ms = 0
                    else:
                        silence_ms += FRAME_MS

                    max_reached = speech_ms >= int(self.max_speech_sec * 1000)
                    end_reached = silence_ms >= self.end_silence_ms

                    if max_reached or end_reached:
                        total_ms = len(speech_frames) * FRAME_MS

                        in_speech = False
                        preroll.clear()
                        speech_count = 0
                        silence_ms = 0
                        speech_ms = 0

                        if total_ms < self.min_speech_ms:
                            speech_frames = []
                            self.emit("status", "VAD 대기 중")
                            continue

                        audio = np.concatenate(speech_frames).astype(np.float32)
                        speech_frames = []

                        self.emit("status", "인식 중...")

                        try:
                            text = asr.transcribe_waveform(audio, verbose=False)
                        except Exception as e:
                            self.emit("log", "[ERROR] ASR failed: " + repr(e))
                            text = ""

                        if text:
                            now = time.strftime("%H:%M:%S")
                            self.emit("text", f"[{now}] {text}")

                        self.emit("status", "VAD 대기 중")

            self.emit("status", "중지됨")
            self.emit("log", "[INFO] VAD realtime ASR stopped")

        except Exception as e:
            self.emit("status", "오류")
            self.emit("error", repr(e))

        finally:
            self.close_arecord()


class DoAPanel(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, padding=10)

        self.angle = None
        self.speech = 0

        ttk.Label(self, text="DOA", font=("DejaVu Sans", 22, "bold")).pack(pady=(0, 8))

        self.canvas = tk.Canvas(
            self,
            width=320,
            height=320,
            bg="#111111",
            highlightthickness=2,
            highlightbackground="#606060",
        )
        self.canvas.pack(pady=8)

        self.angle_var = tk.StringVar(value="Angle: --°")
        self.speech_var = tk.StringVar(value="Speech: --")

        ttk.Label(self, textvariable=self.angle_var, font=("DejaVu Sans", 20, "bold")).pack(pady=4)
        ttk.Label(self, textvariable=self.speech_var, font=("DejaVu Sans", 16)).pack(pady=4)

        self.status_var = tk.StringVar(value="DOA 대기 중")
        ttk.Label(self, textvariable=self.status_var, wraplength=300).pack(pady=8)

        self.draw()

    def set_doa(self, angle, speech):
        self.angle = int(angle) % 360
        self.speech = int(speech)

        self.angle_var.set(f"Angle: {self.angle}°")
        self.speech_var.set("Speech: ON" if self.speech else "Speech: OFF")
        self.status_var.set(f"DOA={self.angle}°, speech={self.speech}")

        self.draw()

    def set_log(self, msg):
        self.status_var.set(msg)

    def draw(self):
        c = self.canvas
        c.delete("all")

        w = 320
        h = 320
        cx = w // 2
        cy = h // 2
        r = 125

        # outer circle
        c.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#dddddd", width=3)

        # grid lines
        c.create_line(cx, cy - r, cx, cy + r, fill="#555555", width=1)
        c.create_line(cx - r, cy, cx + r, cy, fill="#555555", width=1)

        # labels
        c.create_text(cx, cy - r - 18, text="0°", fill="#ffffff", font=("DejaVu Sans", 13, "bold"))
        c.create_text(cx + r + 24, cy, text="90°", fill="#ffffff", font=("DejaVu Sans", 13, "bold"))
        c.create_text(cx, cy + r + 18, text="180°", fill="#ffffff", font=("DejaVu Sans", 13, "bold"))
        c.create_text(cx - r - 30, cy, text="270°", fill="#ffffff", font=("DejaVu Sans", 13, "bold"))

        # center
        c.create_oval(cx - 7, cy - 7, cx + 7, cy + 7, fill="#ffffff", outline="")

        if self.angle is None:
            c.create_text(cx, cy, text="NO DOA", fill="#ffcc00", font=("DejaVu Sans", 20, "bold"))
            return

        # 0 degree is top, 90 degree is right
        rad = math.radians(self.angle - 90)

        x = cx + math.cos(rad) * (r - 15)
        y = cy + math.sin(rad) * (r - 15)

        if self.speech:
            arrow_color = "#00ff66"
            dot_color = "#00ff66"
            text_color = "#00ff66"
        else:
            arrow_color = "#777777"
            dot_color = "#ffcc00"
            text_color = "#ffcc00"

        # arrow
        c.create_line(cx, cy, x, y, fill=arrow_color, width=8, arrow=tk.LAST, arrowshape=(24, 28, 10))
        c.create_oval(x - 14, y - 14, x + 14, y + 14, fill=dot_color, outline="")

        # angle text
        c.create_text(
            cx,
            cy + 52,
            text=f"{self.angle}°",
            fill=text_color,
            font=("DejaVu Sans", 34, "bold"),
        )


class MainWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("XVF3800 VAD ASR + DOA")
        self.root.geometry("1250x760")
        self.root.minsize(1100, 650)

        self.msg_queue = queue.Queue()
        self.stop_event = threading.Event()

        self.asr_worker = None
        self.doa_worker = None

        self.build_ui()
        self.poll_queue()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def build_ui(self):
        # root grid: left ASR area + right DOA fixed area
        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=0, minsize=360)
        self.root.rowconfigure(0, weight=1)

        left = ttk.Frame(self.root)
        left.grid(row=0, column=0, sticky="nsew")

        right = ttk.Frame(self.root, relief=tk.GROOVE, borderwidth=2)
        right.grid(row=0, column=1, sticky="ns")

        left.columnconfigure(0, weight=1)
        left.rowconfigure(3, weight=1)

        top = ttk.Frame(left, padding=10)
        top.grid(row=0, column=0, sticky="ew")

        ttk.Label(top, text="Model Dir").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        self.model_dir_var = tk.StringVar(value="~/SenseVoiceSmall-RKNN2")
        ttk.Entry(top, textvariable=self.model_dir_var, width=48).grid(row=0, column=1, sticky="ew", padx=4, pady=4)

        ttk.Label(top, text="ALSA").grid(row=0, column=2, sticky="w", padx=4, pady=4)
        self.alsa_var = tk.StringVar(value="plughw:4,0")
        ttk.Entry(top, textvariable=self.alsa_var, width=14).grid(row=0, column=3, sticky="w", padx=4, pady=4)

        ttk.Label(top, text="Language").grid(row=1, column=0, sticky="w", padx=4, pady=4)
        self.lang_var = tk.StringVar(value="ko")
        ttk.Combobox(
            top,
            textvariable=self.lang_var,
            values=["ko", "en", "auto", "zh", "ja", "yue"],
            width=12,
            state="readonly",
        ).grid(row=1, column=1, sticky="w", padx=4, pady=4)

        self.use_itn_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Use ITN", variable=self.use_itn_var).grid(row=1, column=2, sticky="w", padx=4, pady=4)

        top.columnconfigure(1, weight=1)

        vad_box = ttk.LabelFrame(left, text="VAD Parameters", padding=10)
        vad_box.grid(row=1, column=0, sticky="ew", padx=10, pady=4)

        self.vad_mode_var = tk.StringVar(value="2")
        self.trigger_var = tk.StringVar(value="3")
        self.silence_var = tk.StringVar(value="600")
        self.min_speech_var = tk.StringVar(value="500")
        self.max_speech_var = tk.StringVar(value="8")
        self.preroll_var = tk.StringVar(value="300")
        self.rms_gate_var = tk.StringVar(value="0.0005")

        ttk.Label(vad_box, text="VAD Mode").grid(row=0, column=0, padx=4, pady=4)
        ttk.Combobox(vad_box, textvariable=self.vad_mode_var, values=["0", "1", "2", "3"], width=6, state="readonly").grid(row=0, column=1, padx=4, pady=4)

        ttk.Label(vad_box, text="Trigger frames").grid(row=0, column=2, padx=4, pady=4)
        ttk.Entry(vad_box, textvariable=self.trigger_var, width=8).grid(row=0, column=3, padx=4, pady=4)

        ttk.Label(vad_box, text="End silence ms").grid(row=0, column=4, padx=4, pady=4)
        ttk.Entry(vad_box, textvariable=self.silence_var, width=8).grid(row=0, column=5, padx=4, pady=4)

        ttk.Label(vad_box, text="Min speech ms").grid(row=0, column=6, padx=4, pady=4)
        ttk.Entry(vad_box, textvariable=self.min_speech_var, width=8).grid(row=0, column=7, padx=4, pady=4)

        ttk.Label(vad_box, text="Max speech sec").grid(row=1, column=0, padx=4, pady=4)
        ttk.Entry(vad_box, textvariable=self.max_speech_var, width=8).grid(row=1, column=1, padx=4, pady=4)

        ttk.Label(vad_box, text="Pre-roll ms").grid(row=1, column=2, padx=4, pady=4)
        ttk.Entry(vad_box, textvariable=self.preroll_var, width=8).grid(row=1, column=3, padx=4, pady=4)

        ttk.Label(vad_box, text="RMS gate").grid(row=1, column=4, padx=4, pady=4)
        ttk.Entry(vad_box, textvariable=self.rms_gate_var, width=8).grid(row=1, column=5, padx=4, pady=4)

        self.rms_var = tk.StringVar(value="RMS: 0.000000")
        self.vad_var = tk.StringVar(value="VAD: idle")
        ttk.Label(vad_box, textvariable=self.rms_var).grid(row=1, column=6, padx=4, pady=4)
        ttk.Label(vad_box, textvariable=self.vad_var).grid(row=1, column=7, padx=4, pady=4)

        btn = ttk.Frame(left, padding=(10, 4, 10, 4))
        btn.grid(row=2, column=0, sticky="ew")

        self.start_btn = ttk.Button(btn, text="Start", command=self.start_all)
        self.start_btn.pack(side=tk.LEFT, padx=4)

        self.stop_btn = ttk.Button(btn, text="Stop", command=self.stop_all, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=4)

        ttk.Button(btn, text="Clear", command=self.clear_text).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn, text="Copy All", command=self.copy_all).pack(side=tk.LEFT, padx=4)

        self.status_var = tk.StringVar(value="대기 중")
        ttk.Label(btn, textvariable=self.status_var).pack(side=tk.LEFT, padx=16)

        text_frame = ttk.Frame(left, padding=10)
        text_frame.grid(row=3, column=0, sticky="nsew")

        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)

        self.text = tk.Text(text_frame, wrap=tk.WORD, font=("DejaVu Sans", 20))
        self.text.grid(row=0, column=0, sticky="nsew")

        scroll = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.text.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.text.configure(yscrollcommand=scroll.set)

        bottom = ttk.Frame(left, padding=(10, 0, 10, 10))
        bottom.grid(row=4, column=0, sticky="ew")

        self.log_var = tk.StringVar(value="")
        ttk.Label(bottom, textvariable=self.log_var).pack(anchor=tk.W)

        self.doa_panel = DoAPanel(right)
        self.doa_panel.pack(fill=tk.BOTH, expand=True)

    def start_all(self):
        if self.asr_worker and self.asr_worker.is_alive():
            return

        try:
            int(self.vad_mode_var.get())
            int(self.trigger_var.get())
            int(self.silence_var.get())
            int(self.min_speech_var.get())
            float(self.max_speech_var.get())
            int(self.preroll_var.get())
            float(self.rms_gate_var.get())
        except Exception:
            messagebox.showerror("Error", "VAD parameter 값을 확인하세요.")
            return

        self.stop_event.clear()

        self.asr_worker = VadASRWorker(
            msg_queue=self.msg_queue,
            stop_event=self.stop_event,
            model_dir=self.model_dir_var.get(),
            alsa_device=self.alsa_var.get(),
            language=self.lang_var.get(),
            use_itn=self.use_itn_var.get(),
            vad_mode=self.vad_mode_var.get(),
            speech_trigger_frames=self.trigger_var.get(),
            end_silence_ms=self.silence_var.get(),
            min_speech_ms=self.min_speech_var.get(),
            max_speech_sec=self.max_speech_var.get(),
            preroll_ms=self.preroll_var.get(),
            rms_gate=self.rms_gate_var.get(),
        )

        self.doa_worker = DoAWorker(
            msg_queue=self.msg_queue,
            stop_event=self.stop_event,
            interval_sec=0.1,
        )

        self.asr_worker.start()
        self.doa_worker.start()

        self.start_btn.configure(state=tk.DISABLED)
        self.stop_btn.configure(state=tk.NORMAL)
        self.status_var.set("시작 중...")

    def stop_all(self):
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

    def poll_queue(self):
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

                elif kind == "vad":
                    self.vad_var.set("VAD: speech" if value else "VAD: silence")

                elif kind == "doa":
                    angle, speech = value
                    self.doa_panel.set_doa(angle, speech)

                elif kind == "doa_log":
                    self.doa_panel.set_log(value)

                elif kind == "error":
                    self.log_var.set("[ERROR] " + value)
                    messagebox.showerror("ASR Error", value)
                    self.start_btn.configure(state=tk.NORMAL)
                    self.stop_btn.configure(state=tk.DISABLED)

        except queue.Empty:
            pass

        self.root.after(100, self.poll_queue)

    def on_close(self):
        self.stop_event.set()
        self.root.after(300, self.root.destroy)


def main():
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    root = tk.Tk()
    MainWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
