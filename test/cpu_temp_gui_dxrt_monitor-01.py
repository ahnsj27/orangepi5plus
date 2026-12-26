#!/usr/bin/env python3
import re
import shutil
import subprocess
import threading
import tkinter as tk
from pathlib import Path

THERMAL_ROOT = Path("/sys/class/thermal")
CPU_UPDATE_INTERVAL_MS = 1000

NPU_PATTERN = re.compile(
    r"NPU\s+(\d+):.*?temperature\s+([-+]?\d+(?:\.\d+)?)\s*['°℃]?\s*C",
    re.IGNORECASE
)


def zone_index(zone_path: Path) -> int:
    return int(zone_path.name.replace("thermal_zone", ""))


def get_thermal_zones():
    zones = []

    for zone in THERMAL_ROOT.glob("thermal_zone*"):
        if (zone / "type").exists() and (zone / "temp").exists():
            zones.append(zone)

    return sorted(zones, key=zone_index)


def read_cpu_thermal_lines():
    lines = []

    for zone in get_thermal_zones():
        zone_name = zone.name
        zone_type = (zone / "type").read_text().strip()
        raw_temp = (zone / "temp").read_text().strip()
        temp_c = int(raw_temp) / 1000.0

        lines.append(f"{zone_name:<14}{zone_type:<22}{temp_c:>5.1f}°C")

    return lines


class TempWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("Orange Pi Temperature Monitor")
        self.root.geometry("640x520")

        self.dxrt_process = None
        self.npu_temps = {}

        self.title_label = tk.Label(
            root,
            text="Thermal Zone Temperature",
            font=("Arial", 16, "bold")
        )
        self.title_label.pack(pady=(10, 5))

        self.cpu_text = tk.Text(
            root,
            font=("Courier New", 13),
            width=64,
            height=10
        )
        self.cpu_text.pack(padx=10, pady=5)

        self.npu_label = tk.Label(
            root,
            text="DXRT NPU Temperature",
            font=("Arial", 14, "bold")
        )
        self.npu_label.pack(pady=(15, 5))

        self.npu_text = tk.Text(
            root,
            font=("Courier New", 13),
            width=64,
            height=5
        )
        self.npu_text.pack(padx=10, pady=5)

        self.status_label = tk.Label(
            root,
            text="CPU: /sys/class/thermal, NPU: dxrt-cli -m 1",
            font=("Arial", 10)
        )
        self.status_label.pack(pady=5)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.update_cpu_temperatures()
        self.start_dxrt_monitor()

    def set_text(self, widget, lines):
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, "\n".join(lines))

    def update_cpu_temperatures(self):
        try:
            lines = read_cpu_thermal_lines()
        except Exception as e:
            lines = [f"CPU thermal error: {e}"]

        self.set_text(self.cpu_text, lines)
        self.root.after(CPU_UPDATE_INTERVAL_MS, self.update_cpu_temperatures)

    def start_dxrt_monitor(self):
        thread = threading.Thread(
            target=self.dxrt_monitor_thread,
            daemon=True
        )
        thread.start()

    def dxrt_monitor_thread(self):
        try:
            cmd = ["dxrt-cli", "-m", "1"]

            # pipe 출력에서 버퍼링을 줄이기 위해 stdbuf가 있으면 사용
            if shutil.which("stdbuf"):
                cmd = ["stdbuf", "-oL", "-eL"] + cmd

            self.dxrt_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )

            for line in self.dxrt_process.stdout:
                line = line.strip()

                match = NPU_PATTERN.search(line)
                if not match:
                    continue

                npu_id = int(match.group(1))
                temp_c = float(match.group(2))

                self.npu_temps[npu_id] = temp_c

                lines = []
                for i in sorted(self.npu_temps.keys()):
                    lines.append(f"NPU{i:<2} temperature{self.npu_temps[i]:>8.1f}°C")

                self.root.after(0, lambda lines=lines: self.set_text(self.npu_text, lines))

        except FileNotFoundError:
            self.root.after(0, lambda: self.set_text(self.npu_text, ["dxrt-cli not found"]))

        except Exception as e:
            self.root.after(0, lambda: self.set_text(self.npu_text, [f"dxrt monitor error: {e}"]))

    def on_close(self):
        if self.dxrt_process is not None:
            try:
                self.dxrt_process.terminate()
            except Exception:
                pass

        self.root.destroy()


def main():
    root = tk.Tk()
    TempWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
