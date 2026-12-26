#!/usr/bin/env python3
import re
import subprocess
import threading
import tkinter as tk
from pathlib import Path

THERMAL_ROOT = Path("/sys/class/thermal")
UPDATE_INTERVAL_MS = 1000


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


def read_dxrt_cli_output():
    result = subprocess.run(
        ["dxrt-cli", "-s"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=3
    )

    if result.returncode != 0:
        err = result.stderr.strip()
        if not err:
            err = f"dxrt-cli exited with code {result.returncode}"
        return None, err

    return result.stdout, None


def read_npu_temperature_lines():
    output, error = read_dxrt_cli_output()

    if error:
        return [f"dxrt-cli error: {error}"]

    lines = []

    # Example:
    # NPU 0: voltage 750 mV, clock 1000 MHz, temperature 50'C
    pattern = re.compile(
        r"NPU\s+(\d+):.*?temperature\s+([-+]?\d+(?:\.\d+)?)\s*['°℃]?\s*C",
        re.IGNORECASE
    )

    for match in pattern.finditer(output):
        npu_id = int(match.group(1))
        temp_c = float(match.group(2))
        lines.append(f"NPU{npu_id:<2} temperature{temp_c:>8.1f}°C")

    if not lines:
        return ["NPU temperature info not found"]

    return lines


class TempWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("Orange Pi Temperature Monitor")
        self.root.geometry("640x520")

        self.npu_update_running = False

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
            text="Update interval: 1 sec",
            font=("Arial", 10)
        )
        self.status_label.pack(pady=5)

        self.update_cpu_temperatures()
        self.update_npu_temperatures()

    def set_text(self, widget, lines):
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, "\n".join(lines))

    def update_cpu_temperatures(self):
        try:
            lines = read_cpu_thermal_lines()
        except Exception as e:
            lines = [f"CPU thermal error: {e}"]

        self.set_text(self.cpu_text, lines)
        self.root.after(UPDATE_INTERVAL_MS, self.update_cpu_temperatures)

    def update_npu_temperatures(self):
        if not self.npu_update_running:
            self.npu_update_running = True
            thread = threading.Thread(
                target=self.read_npu_temperatures_background,
                daemon=True
            )
            thread.start()

        self.root.after(UPDATE_INTERVAL_MS, self.update_npu_temperatures)

    def read_npu_temperatures_background(self):
        try:
            lines = read_npu_temperature_lines()
        except FileNotFoundError:
            lines = ["dxrt-cli not found"]
        except subprocess.TimeoutExpired:
            lines = ["dxrt-cli -s timeout"]
        except Exception as e:
            lines = [f"NPU thermal error: {e}"]

        self.root.after(0, lambda: self.finish_npu_update(lines))

    def finish_npu_update(self, lines):
        self.set_text(self.npu_text, lines)
        self.npu_update_running = False


def main():
    root = tk.Tk()
    TempWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
