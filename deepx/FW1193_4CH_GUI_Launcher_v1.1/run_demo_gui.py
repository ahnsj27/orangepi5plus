#!/usr/bin/env python3
from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import BooleanVar, END, LEFT, RIGHT, BOTH, X, Y, NORMAL, DISABLED
    from tkinter import messagebox, ttk
except Exception as exc:
    print("[ERROR] Tkinter is not available.")
    print("Install it with: sudo apt install -y python3-tk")
    print(f"Details: {exc}")
    raise


@dataclass(frozen=True)
class Demo:
    key: str
    title: str
    script: str


DEMOS = [
    Demo("0", "Object Detection (YOLOv26n)", "dx_stream/pipelines/single_network/object_detection/run_yolo26n.sh"),
    Demo("1", "Object Detection (YOLOv5s with PPU)", "dx_stream/pipelines/single_network/object_detection/run_YoloV5S_PPU.sh"),
    Demo("2", "Face Detection (YOLOv5s_Face)", "dx_stream/pipelines/single_network/face_detection/run_YOLOv5s_Face.sh"),
    Demo("3", "Face Detection (SCRFD500M with PPU)", "dx_stream/pipelines/single_network/face_detection/run_SCRFD500M_PPU.sh"),
    Demo("4", "Pose Estimation (YOLOv26n_Pose)", "dx_stream/pipelines/single_network/pose_estimation/run_yolo26n-pose.sh"),
    Demo("5", "Pose Estimation (YOLOV5Pose with PPU)", "dx_stream/pipelines/single_network/pose_estimation/run_YOLOV5Pose_PPU.sh"),
    Demo("6", "Semantic Segmentation (YOLOv26n_Seg)", "dx_stream/pipelines/single_network/semantic_segmentation/run_yolo26n-seg.sh"),
    Demo("7", "Multi-Object Tracking", "dx_stream/pipelines/tracking/run_multi_object_tracker.sh"),
    Demo("8", "Multi-Channel Object Detection", "dx_stream/pipelines/multi_stream/run_multi_stream.sh"),
    Demo("9", "Multi-Channel Object Detection (RTSP)", "dx_stream/pipelines/rtsp/run_RTSP.sh"),
    Demo("a", "UVC Object Detection (USB CAM)", "dx_stream/pipelines/uvc/run_UVC.sh"),
    Demo("b", "UVC Object Detection (USB CAM)", "dx_stream/pipelines/uvc/run_UVC_YUYV.sh"),
    Demo("c", "UVC Object Detection (USB 2 CAMs)", "dx_stream/pipelines/uvc/run_UVC_v2-01.sh"),
    Demo("d", "IP Camera with RTSP (FW1193-PEF) ", "dx_stream/pipelines/rtsp/run_RTSP_FW1193_fixed.sh"),
    Demo("e", "FW1193-PEF 4CH 2x2 Object Detection", "dx_stream/pipelines/rtsp/run_RTSP_FW1193_4CH_DX.sh"),
    Demo("-", "Secondary Mode", "dx_stream/pipelines/secondary_mode/run_secondary_mode.sh"),
]


def shell_quote(value: str | Path) -> str:
    s = str(value)
    return "'" + s.replace("'", "'\"'\"'") + "'"


def has_display() -> bool:
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def env_prefix(dx_stream_path: Path) -> str:
    dx = shell_quote(dx_stream_path)
    return f"""
set +u
DX_STREAM_PATH={dx}
export DX_STREAM_PATH

for f in "$HOME/.bashrc" "$HOME/.profile" "$HOME/.bash_profile" "$HOME/.bash_login"; do
    if [ -f "$f" ]; then
        source "$f" >/dev/null 2>&1 || true
    fi
done

for d in \
    "$DX_STREAM_PATH" \
    "$DX_STREAM_PATH/build" \
    "$DX_STREAM_PATH/lib" \
    "$DX_STREAM_PATH/install/lib" \
    "$DX_STREAM_PATH/install/lib/gstreamer-1.0" \
    "$DX_STREAM_PATH/build/lib" \
    "$DX_STREAM_PATH/build/lib/gstreamer-1.0" \
    "$DX_STREAM_PATH/dx_stream/lib" \
    "/usr/local/lib" \
    "/usr/local/lib/aarch64-linux-gnu" \
    "/usr/local/lib/gstreamer-1.0" \
    "/usr/lib/aarch64-linux-gnu/gstreamer-1.0"; do
    if [ -d "$d" ]; then
        export LD_LIBRARY_PATH="$d:${{LD_LIBRARY_PATH:-}}"
        export GST_PLUGIN_PATH="$d:${{GST_PLUGIN_PATH:-}}"
    fi
done

while IFS= read -r sofile; do
    d="$(dirname "$sofile")"
    export GST_PLUGIN_PATH="$d:${{GST_PLUGIN_PATH:-}}"
    export LD_LIBRARY_PATH="$d:${{LD_LIBRARY_PATH:-}}"
done < <(
    find "$DX_STREAM_PATH" /usr/local/lib /usr/lib/aarch64-linux-gnu/gstreamer-1.0 \
        -type f \\( -name 'libgstdx*.so' -o -name '*dxstream*.so' -o -name '*dxpreprocess*.so' -o -name '*dxinfer*.so' \\) \
        2>/dev/null | sort -u
)

export GST_REGISTRY_REUSE_PLUGIN_SCANNER=0
set -u
"""


def bash_command(command: str, dx_stream_path: Path) -> str:
    return env_prefix(dx_stream_path) + "\n" + command


def run_shell(command: str, dx_stream_path: Path, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-ic", bash_command(command, dx_stream_path)],
        cwd=str(dx_stream_path),
        **kwargs,
    )


def command_ok(command: str, dx_stream_path: Path) -> bool:
    return run_shell(command, dx_stream_path, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def valid_dir_or_symlink(path: Path) -> bool:
    return path.is_dir() or (path.is_symlink() and path.resolve().is_dir())


class DemoLauncher(tk.Tk):
    def __init__(self) -> None:
        if not has_display():
            print("[ERROR] No graphical display is available.")
            print("This GUI must be launched from the desktop session, not from SSH/TTY.")
            print("Double-click the desktop icon in the HDMI desktop session, or open a terminal inside the desktop GUI and run:")
            print("  cd ~/nfs/deepx/dx-all-suite/dx-runtime/dx_stream")
            print("  python3 ./run_demo_gui.py")
            print("Current DISPLAY:", os.environ.get("DISPLAY", ""))
            print("Current WAYLAND_DISPLAY:", os.environ.get("WAYLAND_DISPLAY", ""))
            raise SystemExit(2)

        super().__init__()
        self.dx_stream_path = Path(__file__).resolve().parent
        self.logs_dir = self.dx_stream_path / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        self.process: subprocess.Popen | None = None
        self.log_file: Path | None = None
        self.tail_thread: threading.Thread | None = None
        self.stop_tail = threading.Event()

        self.internal_rtsp = BooleanVar(value=False)
        self.skip_checks = BooleanVar(value=False)

        self.title("DEEPX DX-Stream Demo Launcher")
        self.geometry("1000x700")
        self.minsize(880, 580)
        self._build_ui()
        self._set_status(f"DX_STREAM_PATH: {self.dx_stream_path}")
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(300, self.initial_check)

    def _build_ui(self) -> None:
        top = ttk.Frame(self, padding=10)
        top.pack(fill=X)
        ttk.Label(top, text="DEEPX DX-Stream Demo Launcher", font=("Sans", 16, "bold")).pack(side=LEFT)
        ttk.Button(top, text="환경 확인", command=self.initial_check).pack(side=RIGHT)

        opts = ttk.Frame(self, padding=(10, 0, 10, 8))
        opts.pack(fill=X)
        ttk.Checkbutton(opts, text="RTSP internal mode", variable=self.internal_rtsp).pack(side=LEFT)
        ttk.Checkbutton(opts, text="환경/샘플 확인 건너뛰기", variable=self.skip_checks).pack(side=LEFT, padx=16)

        main = ttk.Frame(self, padding=10)
        main.pack(fill=BOTH, expand=True)

        left = ttk.Frame(main)
        left.pack(side=LEFT, fill=Y)
        ttk.Label(left, text="실행할 데모를 마우스로 선택하세요").pack(anchor="w")

        self.demo_list = tk.Listbox(left, width=50, height=16, exportselection=False)
        self.demo_list.pack(fill=Y, expand=False, pady=(6, 8))
        for demo in DEMOS:
            self.demo_list.insert(END, f"{demo.key}: {demo.title}")
        self.demo_list.selection_set(0)
        self.demo_list.bind("<Double-Button-1>", lambda _event: self.run_selected_demo())

        buttons = ttk.Frame(left)
        buttons.pack(fill=X, pady=(0, 8))
        self.run_button = ttk.Button(buttons, text="실행", command=self.run_selected_demo)
        self.run_button.pack(side=LEFT, fill=X, expand=True)
        self.stop_button = ttk.Button(buttons, text="중지", command=self.stop_demo, state=DISABLED)
        self.stop_button.pack(side=LEFT, fill=X, expand=True, padx=(8, 0))

        ttk.Button(left, text="선택 명령 미리보기", command=self.preview_command).pack(fill=X, pady=(0, 8))
        ttk.Button(left, text="GStreamer 플러그인 진단", command=self.diagnose_plugins).pack(fill=X, pady=(0, 8))
        ttk.Button(left, text="로그 폴더 열기", command=self.open_logs_dir).pack(fill=X)

        right = ttk.Frame(main)
        right.pack(side=RIGHT, fill=BOTH, expand=True, padx=(12, 0))
        ttk.Label(right, text="상태 / 로그").pack(anchor="w")

        log_frame = ttk.Frame(right)
        log_frame.pack(fill=BOTH, expand=True, pady=(6, 0))
        self.log_text = tk.Text(log_frame, wrap="word", height=28)
        self.log_text.pack(side=LEFT, fill=BOTH, expand=True)
        scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        scroll.pack(side=RIGHT, fill=Y)
        self.log_text.configure(yscrollcommand=scroll.set)

        bottom = ttk.Frame(self, padding=10)
        bottom.pack(fill=X)
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(bottom, textvariable=self.status_var).pack(side=LEFT, fill=X, expand=True)

    def _append_log(self, text: str) -> None:
        self.log_text.insert(END, text)
        self.log_text.see(END)

    def _clear_log(self) -> None:
        self.log_text.delete("1.0", END)

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)

    def selected_demo(self) -> Demo:
        indices = self.demo_list.curselection()
        return DEMOS[indices[0]] if indices else DEMOS[0]

    def demo_command(self, demo: Demo) -> str:
        script_path = self.dx_stream_path / demo.script
        parts = [shell_quote(script_path)]

        if demo.key == "9" and self.internal_rtsp.get():
            parts.append("--internal-rtsp")

        # FW1193-PEF 4CH desktop/GUI launch defaults.
        # Show camera number, IP address and tile resolution on every tile.
        if demo.key == "e":
            parts.extend([
                "--sink", "ximagesink",
                "--low-latency",
                "--show-labels",
                "--show-resolution",
            ])

        return " ".join(parts)

    def missing_plugins(self) -> list[str]:
        required = ["dxstream", "dxpreprocess", "dxinfer", "dxpostprocess", "dxosd"]
        return [name for name in required if not command_ok(f"gst-inspect-1.0 {name}", self.dx_stream_path)]

    def initial_check(self) -> None:
        if self.skip_checks.get():
            self._set_status("환경/샘플 확인을 건너뜀")
            return

        self._append_log("\n[CHECK] GStreamer DEEPX plugins 확인 중...\n")
        missing = self.missing_plugins()
        if missing:
            self._append_log(f"[ERROR] missing plugin(s): {', '.join(missing)}\n")
            self._append_log("        'GStreamer 플러그인 진단' 버튼으로 상세 경로를 확인하세요.\n")
            self._set_status("플러그인 누락")
            return

        self._append_log("[OK] dxstream/dxpreprocess/dxinfer/dxpostprocess/dxosd found\n")

        models_dir = self.dx_stream_path / "dx_stream/samples/models"
        videos_dir = self.dx_stream_path / "dx_stream/samples/videos"
        if valid_dir_or_symlink(models_dir) and valid_dir_or_symlink(videos_dir):
            self._append_log("[OK] samples/models and samples/videos found\n")
            self._set_status("환경 확인 완료")
            return

        self._append_log("[INFO] samples/models 또는 samples/videos가 없어 setup.sh를 실행합니다.\n")
        setup = self.dx_stream_path / "setup.sh"
        if not setup.exists():
            self._append_log(f"[ERROR] setup.sh not found: {setup}\n")
            messagebox.showerror("setup.sh not found", str(setup))
            return

        rc = run_shell("./setup.sh", self.dx_stream_path).returncode
        if rc == 0:
            self._append_log("[OK] setup.sh completed\n")
            self._set_status("환경 확인 완료")
        else:
            self._append_log(f"[ERROR] setup.sh failed: rc={rc}\n")
            messagebox.showerror("setup.sh failed", f"setup.sh failed: rc={rc}")

    def diagnose_plugins(self) -> None:
        self._append_log("\n[DIAG] GStreamer plugin diagnostics\n")
        lines = [
            'echo "GST_PLUGIN_PATH=${GST_PLUGIN_PATH:-}"',
            'echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"',
            'echo',
            'for p in dxstream dxpreprocess dxinfer dxpostprocess dxosd; do',
            '  echo "---- gst-inspect-1.0 $p ----"',
            '  gst-inspect-1.0 "$p" >/tmp/gst_${p}.txt 2>&1',
            '  rc=$?',
            '  echo "rc=$rc"',
            '  head -n 20 /tmp/gst_${p}.txt',
            '  echo',
            'done',
            'echo "---- discovered DEEPX plugin .so files ----"',
            'find "$DX_STREAM_PATH" /usr/local/lib /usr/lib/aarch64-linux-gnu/gstreamer-1.0 -type f \\( -name "libgstdx*.so" -o -name "*dxstream*.so" -o -name "*dxpreprocess*.so" -o -name "*dxinfer*.so" \\) 2>/dev/null | sort -u',
        ]
        proc = run_shell("\n".join(lines), self.dx_stream_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self._append_log(proc.stdout)
        self._set_status(f"Plugin diagnostic finished: rc={proc.returncode}")

    def preview_command(self) -> None:
        demo = self.selected_demo()
        self._append_log("\n[PREVIEW]\n")
        self._append_log(self.demo_command(demo) + "\n")
        self._set_status(f"Preview: {demo.key} {demo.title}")

    def run_selected_demo(self) -> None:
        if self.process and self.process.poll() is None:
            messagebox.showwarning("Already running", "이미 실행 중인 데모가 있습니다. 먼저 중지하세요.")
            return

        demo = self.selected_demo()
        script_path = self.dx_stream_path / demo.script
        if not script_path.exists():
            messagebox.showerror("Demo script not found", str(script_path))
            return

        try:
            script_path.chmod(script_path.stat().st_mode | 0o111)
        except Exception:
            pass

        missing = self.missing_plugins()
        if missing and not self.skip_checks.get():
            messagebox.showerror("GStreamer plugin missing", "Missing: " + ", ".join(missing))
            self._append_log(f"\n[ERROR] Cannot run. Missing plugin(s): {', '.join(missing)}\n")
            return

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        safe_key = demo.key.replace("-", "secondary")
        self.log_file = self.logs_dir / f"gui_demo_{safe_key}_{timestamp}.log"

        command = self.demo_command(demo)
        full_command = bash_command(command, self.dx_stream_path)

        self._clear_log()
        self._append_log(f"[RUN] {demo.key}: {demo.title}\n")
        self._append_log(f"[CMD] {command}\n")
        self._append_log(f"[LOG] {self.log_file}\n\n")

        log_handle = self.log_file.open("w", buffering=1)
        try:
            self.process = subprocess.Popen(
                ["bash", "-ic", full_command],
                cwd=str(self.dx_stream_path),
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                preexec_fn=os.setsid,
                text=True,
            )
        except Exception as exc:
            log_handle.close()
            messagebox.showerror("Failed to run demo", str(exc))
            return
        log_handle.close()

        self.run_button.configure(state=DISABLED)
        self.stop_button.configure(state=NORMAL)
        self._set_status(f"실행 중: {demo.key} {demo.title}")

        self.stop_tail.clear()
        self.tail_thread = threading.Thread(target=self.tail_log_file, daemon=True)
        self.tail_thread.start()
        self.after(500, self.poll_process)

    def tail_log_file(self) -> None:
        if not self.log_file:
            return
        while not self.log_file.exists() and not self.stop_tail.is_set():
            time.sleep(0.1)
        try:
            with self.log_file.open("r", errors="replace") as f:
                while not self.stop_tail.is_set():
                    line = f.readline()
                    if line:
                        self.after(0, self._append_log, line)
                    else:
                        time.sleep(0.1)
        except Exception as exc:
            self.after(0, self._append_log, f"\n[LOG ERROR] {exc}\n")

    def poll_process(self) -> None:
        if not self.process:
            return
        rc = self.process.poll()
        if rc is None:
            self.after(500, self.poll_process)
            return
        self.stop_tail.set()
        self.run_button.configure(state=NORMAL)
        self.stop_button.configure(state=DISABLED)
        self._set_status(f"종료됨: rc={rc}")
        self._append_log(f"\n[EXIT] rc={rc}\n")

    def stop_demo(self) -> None:
        if not self.process or self.process.poll() is not None:
            return
        self._append_log("\n[STOP] 데모 종료 요청...\n")
        try:
            os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
        except Exception as exc:
            self._append_log(f"[WARN] SIGTERM failed: {exc}\n")
        self.after(2500, self.force_kill_if_needed)

    def force_kill_if_needed(self) -> None:
        if self.process and self.process.poll() is None:
            self._append_log("[STOP] 강제 종료...\n")
            try:
                os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
            except Exception as exc:
                self._append_log(f"[WARN] SIGKILL failed: {exc}\n")

    def open_logs_dir(self) -> None:
        subprocess.Popen(["xdg-open", str(self.logs_dir)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def on_close(self) -> None:
        if self.process and self.process.poll() is None:
            if not messagebox.askyesno("종료 확인", "데모가 실행 중입니다. 중지하고 창을 닫을까요?"):
                return
            self.stop_demo()
            time.sleep(0.3)
        self.stop_tail.set()
        self.destroy()


if __name__ == "__main__":
    app = DemoLauncher()
    app.mainloop()
