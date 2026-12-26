#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import queue
import signal
import subprocess
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

from xvf3800_asr_window_doa_file import MainWindow as BaseMainWindow
from xvf3800_asr_window_doa_file import FileSTTWorker


class RecordingWorker(threading.Thread):
    def __init__(
        self,
        record_queue,
        stop_event,
        alsa_device,
        output_wav,
        duration_sec,
    ):
        super().__init__(daemon=True)
        self.record_queue = record_queue
        self.stop_event = stop_event
        self.alsa_device = alsa_device
        self.output_wav = Path(output_wav).expanduser().resolve()
        self.duration_sec = int(duration_sec)
        self.proc = None

    def emit(self, kind, value):
        self.record_queue.put((kind, value))

    def run(self):
        try:
            self.output_wav.parent.mkdir(parents=True, exist_ok=True)

            cmd = [
                "arecord",
                "-D", self.alsa_device,
                "-c", "1",
                "-r", "16000",
                "-f", "S16_LE",
                "-t", "wav",
            ]

            if self.duration_sec > 0:
                cmd += ["-d", str(self.duration_sec)]

            cmd += [str(self.output_wav)]

            self.emit("record_status", "녹음 시작")
            self.emit("record_log", " ".join(cmd))

            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            while self.proc.poll() is None:
                if self.stop_event.is_set():
                    try:
                        self.proc.terminate()
                        self.proc.wait(timeout=1.0)
                    except Exception:
                        try:
                            self.proc.kill()
                        except Exception:
                            pass
                    break

                time.sleep(0.1)

            rc = self.proc.poll()

            if self.output_wav.exists() and self.output_wav.stat().st_size > 44:
                self.emit("record_done", str(self.output_wav))
            else:
                err = ""
                try:
                    _, err = self.proc.communicate(timeout=0.2)
                except Exception:
                    pass
                self.emit("record_error", err.strip() or f"record failed, rc={rc}")

        except Exception as e:
            self.emit("record_error", repr(e))


class MainWindow(BaseMainWindow):
    def __init__(self, root):
        self.record_queue = queue.Queue()
        self.record_stop_event = threading.Event()
        self.record_worker = None

        super().__init__(root)

        self.root.title("XVF3800 VAD ASR + DOA + WAV + Recording")
        self.inject_recording_ui()
        self.poll_record_queue()

    def inject_recording_ui(self):
        # 기존 left frame 찾기
        left = self.root.grid_slaves(row=0, column=0)[0]

        # 기존 row 3 이후 위젯들을 한 줄씩 아래로 이동
        for child in left.grid_slaves():
            info = child.grid_info()
            row = int(info.get("row", 0))
            if row >= 3:
                child.grid_configure(row=row + 1)

        record_box = ttk.LabelFrame(left, text="Recording", padding=10)
        record_box.grid(row=3, column=0, sticky="ew", padx=10, pady=4)
        record_box.columnconfigure(1, weight=1)

        ttk.Label(record_box, text="Record Device").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        self.rec_dev_var = tk.StringVar(value=self.alsa_var.get())
        ttk.Entry(record_box, textvariable=self.rec_dev_var, width=18).grid(row=0, column=1, sticky="w", padx=4, pady=4)

        ttk.Label(record_box, text="Duration sec").grid(row=0, column=2, sticky="w", padx=4, pady=4)
        self.rec_duration_var = tk.StringVar(value="10")
        ttk.Entry(record_box, textvariable=self.rec_duration_var, width=8).grid(row=0, column=3, sticky="w", padx=4, pady=4)

        ttk.Label(record_box, text="Option").grid(row=0, column=4, sticky="w", padx=4, pady=4)
        self.rec_option_var = tk.StringVar(value="Record only")
        ttk.Combobox(
            record_box,
            textvariable=self.rec_option_var,
            values=["Record only", "Record + STT"],
            width=15,
            state="readonly",
        ).grid(row=0, column=5, sticky="w", padx=4, pady=4)

        self.record_btn = ttk.Button(record_box, text="Start Record", command=self.start_recording)
        self.record_btn.grid(row=1, column=0, padx=4, pady=4, sticky="w")

        self.stop_record_btn = ttk.Button(record_box, text="Stop Record", command=self.stop_recording, state=tk.DISABLED)
        self.stop_record_btn.grid(row=1, column=1, padx=4, pady=4, sticky="w")

        self.record_status_var = tk.StringVar(value="녹음 대기 중")
        ttk.Label(record_box, textvariable=self.record_status_var).grid(row=1, column=2, columnspan=4, sticky="w", padx=4, pady=4)

        ttk.Label(
            record_box,
            text="파일명: ~/xvf3800/recordings/rec_YYYYMMDD_HHMMSS.wav",
        ).grid(row=2, column=0, columnspan=6, sticky="w", padx=4, pady=(4, 0))

    def make_record_filename(self):
        rec_dir = Path("~/xvf3800/recordings").expanduser()
        rec_dir.mkdir(parents=True, exist_ok=True)

        ts = time.strftime("%Y%m%d_%H%M%S")
        return rec_dir / f"rec_{ts}.wav"

    def start_recording(self):
        if self.record_worker and self.record_worker.is_alive():
            messagebox.showinfo("Recording", "이미 녹음 중입니다.")
            return

        if self.asr_worker and self.asr_worker.is_alive():
            messagebox.showwarning(
                "Realtime ASR running",
                "같은 XVF3800 입력 장치를 사용하므로 Start Realtime을 Stop 한 뒤 녹음하세요.",
            )
            return

        try:
            duration = int(self.rec_duration_var.get())
            if duration < 0:
                raise ValueError
        except Exception:
            messagebox.showerror("Error", "Duration sec는 0 이상의 정수여야 합니다. 0은 Stop Record까지 녹음입니다.")
            return

        alsa_device = self.rec_dev_var.get().strip()
        if not alsa_device:
            messagebox.showerror("Error", "Record Device를 입력하세요. 예: plughw:4,0")
            return

        output_wav = self.make_record_filename()

        self.record_stop_event.clear()

        self.record_worker = RecordingWorker(
            record_queue=self.record_queue,
            stop_event=self.record_stop_event,
            alsa_device=alsa_device,
            output_wav=output_wav,
            duration_sec=duration,
        )

        self.record_worker.start()

        self.record_btn.configure(state=tk.DISABLED)
        self.stop_record_btn.configure(state=tk.NORMAL)

        if duration == 0:
            self.record_status_var.set("녹음 중... Stop Record를 누르면 종료")
        else:
            self.record_status_var.set(f"녹음 중... {duration}초")

    def stop_recording(self):
        self.record_stop_event.set()
        self.record_status_var.set("녹음 중지 요청 중...")
        self.stop_record_btn.configure(state=tk.DISABLED)

    def handle_record_done(self, wav_path):
        self.record_btn.configure(state=tk.NORMAL)
        self.stop_record_btn.configure(state=tk.DISABLED)

        self.wav_path_var.set(wav_path)
        self.record_status_var.set(f"녹음 완료: {Path(wav_path).name}")
        self.file_status_var.set("녹음 파일이 WAV 입력칸에 설정됨")

        self.append_text(f"[REC] saved: {wav_path}")

        if self.rec_option_var.get() == "Record + STT":
            if self.file_stt_worker and self.file_stt_worker.is_alive():
                self.record_status_var.set("녹음 완료, 하지만 기존 파일 STT가 실행 중")
                return

            self.file_stt_worker = FileSTTWorker(
                msg_queue=self.msg_queue,
                model_dir=self.model_dir_var.get(),
                language=self.lang_var.get(),
                use_itn=self.use_itn_var.get(),
                wav_path=wav_path,
            )

            self.file_status_var.set("녹음 파일 STT 시작")
            self.file_stt_worker.start()

    def poll_record_queue(self):
        try:
            while True:
                kind, value = self.record_queue.get_nowait()

                if kind == "record_status":
                    self.record_status_var.set(value)

                elif kind == "record_log":
                    self.log_var.set(value)

                elif kind == "record_done":
                    self.handle_record_done(value)

                elif kind == "record_error":
                    self.record_btn.configure(state=tk.NORMAL)
                    self.stop_record_btn.configure(state=tk.DISABLED)
                    self.record_status_var.set("녹음 오류")
                    messagebox.showerror("Recording Error", value)

        except queue.Empty:
            pass

        self.root.after(100, self.poll_record_queue)

    def on_close(self):
        self.record_stop_event.set()
        super().on_close()


def main():
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    root = tk.Tk()
    MainWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
