#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import queue
import signal
import sys
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

# 기존에 만든 ~/xvf3800/xvf3800_asr.py 를 재사용
THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

try:
    from xvf3800_asr import SenseVoiceRknnASR, record_arecord
except Exception as e:
    print("[ERROR] Cannot import xvf3800_asr.py")
    print("        Make sure this file exists:")
    print("        ~/xvf3800/xvf3800_asr.py")
    print("        error:", repr(e))
    raise


class ASRWorker(threading.Thread):
    def __init__(
        self,
        msg_queue,
        stop_event,
        model_dir,
        alsa_device,
        language,
        chunk_seconds,
        keep_wav,
        use_itn,
        verbose,
    ):
        super().__init__(daemon=True)
        self.msg_queue = msg_queue
        self.stop_event = stop_event
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.alsa_device = alsa_device
        self.language = language
        self.chunk_seconds = int(chunk_seconds)
        self.keep_wav = keep_wav
        self.use_itn = use_itn
        self.verbose = verbose

        self.work_dir = Path("~/xvf3800").expanduser().resolve()
        self.rec_dir = self.work_dir / "recordings"
        self.rec_dir.mkdir(parents=True, exist_ok=True)

    def emit(self, kind, value):
        self.msg_queue.put((kind, value))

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
                rms_threshold=0.0003,
            )

            self.emit("status", "음성 인식 실행 중")
            self.emit("log", "[INFO] ASR started")

            idx = 0

            while not self.stop_event.is_set():
                ts = time.strftime("%Y%m%d_%H%M%S")
                wav_path = self.rec_dir / f"gui_chunk_{idx:06d}_{ts}.wav"
                idx += 1

                try:
                    self.emit("status", f"녹음 중... {self.chunk_seconds}초")

                    record_arecord(
                        output_wav=wav_path,
                        alsa_device=self.alsa_device,
                        seconds=self.chunk_seconds,
                        sample_rate=16000,
                        channels=1,
                    )

                    if self.stop_event.is_set():
                        break

                    self.emit("status", "인식 중...")

                    text = asr.transcribe_wav(wav_path, verbose=self.verbose)

                    if text:
                        now = time.strftime("%H:%M:%S")
                        self.emit("text", f"[{now}] {text}")

                    if not self.keep_wav:
                        try:
                            wav_path.unlink()
                        except Exception:
                            pass

                except Exception as e:
                    self.emit("log", f"[ERROR] {repr(e)}")
                    self.emit("status", "오류 발생, 재시도 중...")
                    time.sleep(1.0)

            self.emit("status", "중지됨")
            self.emit("log", "[INFO] ASR stopped")

        except Exception as e:
            self.emit("status", "오류")
            self.emit("error", repr(e))


class ASRWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("XVF3800 SenseVoice RKNN ASR")
        self.root.geometry("900x600")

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

        ttk.Label(top, text="ALSA Device").grid(row=0, column=2, sticky=tk.W, padx=4, pady=4)
        self.alsa_var = tk.StringVar(value="plughw:4,0")
        ttk.Entry(top, textvariable=self.alsa_var, width=15).grid(row=0, column=3, sticky=tk.W, padx=4, pady=4)

        ttk.Label(top, text="Language").grid(row=1, column=0, sticky=tk.W, padx=4, pady=4)
        self.lang_var = tk.StringVar(value="ko")
        lang_box = ttk.Combobox(
            top,
            textvariable=self.lang_var,
            values=["ko", "en", "auto", "zh", "ja", "yue"],
            width=12,
            state="readonly",
        )
        lang_box.grid(row=1, column=1, sticky=tk.W, padx=4, pady=4)

        ttk.Label(top, text="Chunk sec").grid(row=1, column=2, sticky=tk.W, padx=4, pady=4)
        self.chunk_var = tk.StringVar(value="4")
        ttk.Entry(top, textvariable=self.chunk_var, width=8).grid(row=1, column=3, sticky=tk.W, padx=4, pady=4)

        self.keep_wav_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Keep WAV", variable=self.keep_wav_var).grid(row=2, column=0, sticky=tk.W, padx=4, pady=4)

        self.use_itn_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Use ITN", variable=self.use_itn_var).grid(row=2, column=1, sticky=tk.W, padx=4, pady=4)

        self.verbose_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Verbose", variable=self.verbose_var).grid(row=2, column=2, sticky=tk.W, padx=4, pady=4)

        btn_frame = ttk.Frame(self.root, padding=(10, 0, 10, 5))
        btn_frame.pack(fill=tk.X)

        self.start_btn = ttk.Button(btn_frame, text="Start", command=self.start_asr)
        self.start_btn.pack(side=tk.LEFT, padx=4)

        self.stop_btn = ttk.Button(btn_frame, text="Stop", command=self.stop_asr, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=4)

        clear_btn = ttk.Button(btn_frame, text="Clear", command=self.clear_text)
        clear_btn.pack(side=tk.LEFT, padx=4)

        copy_btn = ttk.Button(btn_frame, text="Copy All", command=self.copy_all)
        copy_btn.pack(side=tk.LEFT, padx=4)

        self.status_var = tk.StringVar(value="대기 중")
        ttk.Label(btn_frame, textvariable=self.status_var).pack(side=tk.LEFT, padx=15)

        text_frame = ttk.Frame(self.root, padding=10)
        text_frame.pack(fill=tk.BOTH, expand=True)

        self.text = tk.Text(
            text_frame,
            wrap=tk.WORD,
            font=("DejaVu Sans", 18),
            undo=False,
        )
        self.text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        scroll = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.text.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.text.configure(yscrollcommand=scroll.set)

        log_frame = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        log_frame.pack(fill=tk.X)

        self.log_var = tk.StringVar(value="")
        ttk.Label(log_frame, textvariable=self.log_var).pack(anchor=tk.W)

    def start_asr(self):
        if self.worker and self.worker.is_alive():
            return

        try:
            chunk_seconds = int(self.chunk_var.get())
            if chunk_seconds < 1:
                raise ValueError
        except Exception:
            messagebox.showerror("Error", "Chunk sec는 1 이상의 정수여야 합니다.")
            return

        self.stop_event.clear()

        self.worker = ASRWorker(
            msg_queue=self.msg_queue,
            stop_event=self.stop_event,
            model_dir=self.model_dir_var.get(),
            alsa_device=self.alsa_var.get(),
            language=self.lang_var.get(),
            chunk_seconds=chunk_seconds,
            keep_wav=self.keep_wav_var.get(),
            use_itn=self.use_itn_var.get(),
            verbose=self.verbose_var.get(),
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
        self.log_var.set("전체 인식 문장을 클립보드에 복사했습니다.")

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
    # Ctrl+C 대응
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    root = tk.Tk()
    app = ASRWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
