#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from xvf3800_asr import SenseVoiceRknnASR
from xvf3800_asr_window_doa import VadASRWorker, DoAWorker, DoAPanel


class FileSTTWorker(threading.Thread):
    def __init__(
        self,
        msg_queue,
        model_dir,
        language,
        use_itn,
        wav_path,
    ):
        super().__init__(daemon=True)
        self.msg_queue = msg_queue
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.language = language
        self.use_itn = use_itn
        self.wav_path = Path(wav_path).expanduser().resolve()

    def emit(self, kind, value):
        self.msg_queue.put((kind, value))

    def check_ffmpeg(self):
        try:
            subprocess.run(
                ["ffmpeg", "-version"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            return True
        except Exception:
            return False

    def convert_to_16k_mono(self, src_path, dst_path):
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src_path),
            "-f",
            "wav",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(dst_path),
        ]
        subprocess.run(cmd, check=True)

    def run(self):
        try:
            if not self.wav_path.exists():
                raise FileNotFoundError(str(self.wav_path))

            if not self.check_ffmpeg():
                raise RuntimeError(
                    "ffmpeg가 필요합니다. sudo apt install ffmpeg 로 설치하세요."
                )

            self.emit("file_status", "WAV 변환 중...")

            with tempfile.TemporaryDirectory(prefix="xvf3800_file_stt_") as td:
                tmp_wav = Path(td) / "input_16k_mono.wav"
                self.convert_to_16k_mono(self.wav_path, tmp_wav)

                self.emit("file_status", "파일 STT 모델 로딩 중...")

                asr = SenseVoiceRknnASR(
                    model_dir=self.model_dir,
                    language=self.language,
                    use_itn=self.use_itn,
                    device_id=-1,
                    num_threads=4,
                    min_segment_ms=300,
                    rms_threshold=0.0002,
                )

                self.emit("file_status", "파일 STT 인식 중...")

                text = asr.transcribe_wav(tmp_wav, verbose=False)

                now = time.strftime("%H:%M:%S")
                name = self.wav_path.name

                if text:
                    self.emit("text", f"[FILE {now}] {name}\n{text}")
                    self.emit("file_status", "파일 STT 완료")
                else:
                    self.emit("text", f"[FILE {now}] {name}\n(no speech detected)")
                    self.emit("file_status", "파일 STT 완료: 음성 없음")

        except Exception as e:
            self.emit("file_status", "파일 STT 오류")
            self.emit("file_error", repr(e))


def list_playback_devices():
    devices = []

    try:
        p = subprocess.run(
            ["aplay", "-l"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )

        for line in p.stdout.splitlines():
            line = line.strip()
            if not line.startswith("card "):
                continue

            # example:
            # card 3: rockchipes8388 [...], device 0: ...
            try:
                left = line.split(":", 1)[0]
                card_num = left.split()[1]

                dev_part = line.split("device ", 1)[1]
                dev_num = dev_part.split(":", 1)[0]

                dev = f"plughw:{card_num},{dev_num}"
                if dev not in devices:
                    devices.append(dev)
            except Exception:
                pass

    except Exception:
        pass

    preferred = ["plughw:3,0", "plughw:4,0"]

    for dev in preferred:
        if dev not in devices:
            devices.append(dev)

    return devices


class MainWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("XVF3800 VAD ASR + DOA + WAV")
        self.root.geometry("1280x800")
        self.root.minsize(1150, 680)

        self.msg_queue = queue.Queue()
        self.stop_event = threading.Event()

        self.asr_worker = None
        self.doa_worker = None
        self.file_stt_worker = None
        self.play_proc = None

        self.build_ui()
        self.poll_queue()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def build_ui(self):
        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=0, minsize=360)
        self.root.rowconfigure(0, weight=1)

        left = ttk.Frame(self.root)
        left.grid(row=0, column=0, sticky="nsew")

        right = ttk.Frame(self.root, relief=tk.GROOVE, borderwidth=2)
        right.grid(row=0, column=1, sticky="ns")

        left.columnconfigure(0, weight=1)
        left.rowconfigure(4, weight=1)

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

        file_box = ttk.LabelFrame(left, text="WAV File Playback / STT", padding=10)
        file_box.grid(row=2, column=0, sticky="ew", padx=10, pady=4)
        file_box.columnconfigure(1, weight=1)

        ttk.Label(file_box, text="WAV").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        self.wav_path_var = tk.StringVar(value="")
        ttk.Entry(file_box, textvariable=self.wav_path_var).grid(row=0, column=1, sticky="ew", padx=4, pady=4)

        ttk.Button(file_box, text="Browse", command=self.browse_wav).grid(row=0, column=2, padx=4, pady=4)

        ttk.Label(file_box, text="Playback Device").grid(row=1, column=0, sticky="w", padx=4, pady=4)

        self.playback_devices = list_playback_devices()
        default_play = "plughw:3,0"
        if default_play not in self.playback_devices and self.playback_devices:
            default_play = self.playback_devices[0]

        self.play_dev_var = tk.StringVar(value=default_play)
        self.play_dev_combo = ttk.Combobox(
            file_box,
            textvariable=self.play_dev_var,
            values=self.playback_devices,
            width=18,
        )
        self.play_dev_combo.grid(row=1, column=1, sticky="w", padx=4, pady=4)

        ttk.Button(file_box, text="Refresh", command=self.refresh_playback_devices).grid(row=1, column=2, padx=4, pady=4)

        file_btn = ttk.Frame(file_box)
        file_btn.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(6, 0))

        ttk.Button(file_btn, text="Play WAV", command=self.play_wav).pack(side=tk.LEFT, padx=4)
        ttk.Button(file_btn, text="Stop Play", command=self.stop_playback).pack(side=tk.LEFT, padx=4)
        ttk.Button(file_btn, text="STT WAV", command=self.stt_wav).pack(side=tk.LEFT, padx=4)

        self.file_status_var = tk.StringVar(value="파일 대기 중")
        ttk.Label(file_btn, textvariable=self.file_status_var).pack(side=tk.LEFT, padx=16)

        btn = ttk.Frame(left, padding=(10, 4, 10, 4))
        btn.grid(row=3, column=0, sticky="ew")

        self.start_btn = ttk.Button(btn, text="Start Realtime", command=self.start_all)
        self.start_btn.pack(side=tk.LEFT, padx=4)

        self.stop_btn = ttk.Button(btn, text="Stop Realtime", command=self.stop_all, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=4)

        ttk.Button(btn, text="Clear", command=self.clear_text).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn, text="Copy All", command=self.copy_all).pack(side=tk.LEFT, padx=4)

        self.status_var = tk.StringVar(value="대기 중")
        ttk.Label(btn, textvariable=self.status_var).pack(side=tk.LEFT, padx=16)

        text_frame = ttk.Frame(left, padding=10)
        text_frame.grid(row=4, column=0, sticky="nsew")

        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)

        self.text = tk.Text(text_frame, wrap=tk.WORD, font=("DejaVu Sans", 20))
        self.text.grid(row=0, column=0, sticky="nsew")

        scroll = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.text.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.text.configure(yscrollcommand=scroll.set)

        bottom = ttk.Frame(left, padding=(10, 0, 10, 10))
        bottom.grid(row=5, column=0, sticky="ew")

        self.log_var = tk.StringVar(value="")
        ttk.Label(bottom, textvariable=self.log_var).pack(anchor=tk.W)

        self.doa_panel = DoAPanel(right)
        self.doa_panel.pack(fill=tk.BOTH, expand=True)

    def browse_wav(self):
        path = filedialog.askopenfilename(
            title="Select WAV file",
            initialdir=str(Path.home()),
            filetypes=[
                ("WAV files", "*.wav"),
                ("Audio files", "*.wav *.flac *.mp3 *.m4a *.ogg"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.wav_path_var.set(path)

    def refresh_playback_devices(self):
        self.playback_devices = list_playback_devices()
        self.play_dev_combo.configure(values=self.playback_devices)

        if self.play_dev_var.get() not in self.playback_devices and self.playback_devices:
            self.play_dev_var.set(self.playback_devices[0])

        self.file_status_var.set("재생 디바이스 목록 갱신 완료")

    def get_wav_path(self):
        path = Path(self.wav_path_var.get()).expanduser()
        if not path.exists():
            messagebox.showerror("Error", "WAV 파일을 선택하세요.")
            return None
        return path

    def play_wav(self):
        wav_path = self.get_wav_path()
        if wav_path is None:
            return

        self.stop_playback()

        dev = self.play_dev_var.get().strip()
        if not dev:
            messagebox.showerror("Error", "재생 디바이스를 선택하세요.")
            return

        try:
            self.play_proc = subprocess.Popen(
                ["aplay", "-D", dev, str(wav_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.file_status_var.set(f"재생 중: {dev}")
        except Exception as e:
            self.file_status_var.set("재생 오류")
            messagebox.showerror("Playback Error", repr(e))

    def stop_playback(self):
        if self.play_proc is not None:
            try:
                if self.play_proc.poll() is None:
                    self.play_proc.terminate()
                    try:
                        self.play_proc.wait(timeout=0.5)
                    except Exception:
                        self.play_proc.kill()
            except Exception:
                pass
            self.play_proc = None
            self.file_status_var.set("재생 중지됨")

    def stt_wav(self):
        wav_path = self.get_wav_path()
        if wav_path is None:
            return

        if self.asr_worker and self.asr_worker.is_alive():
            messagebox.showwarning(
                "Realtime ASR running",
                "파일 STT는 실시간 ASR을 Stop 한 뒤 실행하세요.",
            )
            return

        if self.file_stt_worker and self.file_stt_worker.is_alive():
            messagebox.showinfo("File STT", "이미 파일 STT가 실행 중입니다.")
            return

        self.file_stt_worker = FileSTTWorker(
            msg_queue=self.msg_queue,
            model_dir=self.model_dir_var.get(),
            language=self.lang_var.get(),
            use_itn=self.use_itn_var.get(),
            wav_path=wav_path,
        )

        self.file_status_var.set("파일 STT 시작")
        self.file_stt_worker.start()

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
        self.text.insert(tk.END, line + "\n\n")
        self.text.see(tk.END)

    def poll_playback(self):
        if self.play_proc is not None and self.play_proc.poll() is not None:
            rc = self.play_proc.returncode
            if rc == 0:
                self.file_status_var.set("재생 완료")
            else:
                try:
                    _, err = self.play_proc.communicate(timeout=0.1)
                except Exception:
                    err = ""
                self.file_status_var.set("재생 오류")
                if err:
                    self.log_var.set(err.strip()[:300])
            self.play_proc = None

    def poll_queue(self):
        self.poll_playback()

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

                elif kind == "file_status":
                    self.file_status_var.set(value)

                elif kind == "file_error":
                    self.file_status_var.set("파일 STT 오류")
                    messagebox.showerror("File STT Error", value)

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
        self.stop_playback()
        self.root.after(300, self.root.destroy)


def main():
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    root = tk.Tk()
    MainWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
