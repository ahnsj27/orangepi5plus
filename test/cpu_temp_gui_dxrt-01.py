#!/usr/bin/env python3
import re
import subprocess
import threading
import tkinter as tk
from pathlib import Path

THERMAL_ROOT = Path("/sys/class/thermal")
UPDATE_INTERVAL_MS = 1000

NPU_NAMES = ["NPU0", "NPU1", "NPU2"]


def zone_index(zone_path: Path) -> int:
    return int(zone_path.name.replace("thermal_zone", ""))


def get_thermal_zones():
    zones = []

    for zone in THERMAL_ROOT.glob("thermal_zone*"):
        type_path = zone / "type"
        temp_path = zone / "temp"

        if type_path.exists() and temp_path.exists():
            zones.append(zone)

    return sorted(zones, key=zone_index)


def read_zone(zone: Path):
    zone_name = zone.name
    zone_type = (zone / "type").read_text().strip()
    raw_temp = (zone / "temp").read_text().strip()
    temp_c = int(raw_temp) / 1000.0

    return zone_name, zone_type, temp_c


def read_cpu_thermal_lines():
    lines = []

    for zone in get_thermal_zones():
        zone_name, zone_type, temp_c = read_zone(zone)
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
        return f"Error: {err}"

    return result.stdout


def extract_npu_temperature_lines(dxrt_output: str):
    """
    dxrt-cli -s 출력 형식이 버전에 따라 다를 수 있어서,
    NPU0/NPU1/NPU2가 포함된 줄 중 온도처럼 보이는 값을 우선 추출합니다.
    """

    found = []

    for line in dxrt_output.splitlines():
        stripped = line.strip()

        if not stripped:
            continue

        upper = stripped.upper()

        if not any(npu in upper for npu in NPU_NAMES):
            continue

        # 온도 정보가 포함된 줄 우선 선택
        has_temp_word = (
            "TEMP" in upper
            or "TEMPERATURE" in upper
            or "°C" in upper
            or "℃" in upper
        )

        # 예: NPU0 ... 55 C, NPU1 ... 56.2C 형태도 허용
        has_celsius_number = re.search(r"[-+]?\d+(\.\d+)?\s*(C|°C|℃)", stripped, re.IGNORECASE)

        if has_temp_word or has_celsius_number:
            found.append(stripped)

    # 온도 키워드가 없는 표 형태일 수도 있으므로,
    # 못 찾으면 NPU0/NPU1/NPU2가 들어간 줄 자체를 보여줌
    if not found:
        for line in dxrt_output.splitlines():
            stripped = line.strip()
            upper = stripped.upper()

            if any(npu in upper for npu in NPU_NAMES):
                found.append(stripped)

    if not found:
        return ["NPU temperature info not found in dxrt-cli -s output"]

    return found


def read_npu_thermal_lines():
    try:
        output = read_dxrt_cli_output()
        return extract_npu_temperature_lines(output)

    except FileNotFoundError:
        return ["dxrt-cli not found"]

    except subprocess.TimeoutExpired:
        return ["dxrt-cli -s timeout"]

    except Exception as e:
        return [f"Error: {e}"]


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
            height=7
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
            lines = [f"Error: {e}"]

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
        lines = read_npu_thermal_lines()

        self.root.after(
            0,
            lambda: self.finish_npu_update(lines)
        )

    def finish_npu_update(self, lines):
        self.set_text(self.npu_text, lines)
        self.npu_update_running = False


def main():
    root = tk.Tk()
    TempWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
