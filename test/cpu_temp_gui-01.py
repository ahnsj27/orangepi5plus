#!/usr/bin/env python3
import tkinter as tk
from pathlib import Path

THERMAL_ROOT = Path("/sys/class/thermal")
UPDATE_INTERVAL_MS = 1000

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

class CpuTempWindow:
    def __init__(self, root):
        self.root = root
        self.root.title("Orange Pi CPU Temperature")
        self.root.geometry("520x280")

        self.title_label = tk.Label(
            root,
            text="Thermal Zone Temperature",
            font=("Arial", 16, "bold")
        )
        self.title_label.pack(pady=10)

        self.text = tk.Text(
            root,
            font=("Courier New", 13),
            width=52,
            height=10
        )
        self.text.pack(padx=10, pady=5)

        self.status_label = tk.Label(
            root,
            text="Update interval: 1 sec",
            font=("Arial", 10)
        )
        self.status_label.pack(pady=5)

        self.update_temperatures()

    def update_temperatures(self):
        lines = []

        try:
            for zone in get_thermal_zones():
                zone_name, zone_type, temp_c = read_zone(zone)
                line = f"{zone_name:<14}{zone_type:<22}{temp_c:>5.1f}°C"
                lines.append(line)

        except Exception as e:
            lines.append(f"Error: {e}")

        self.text.delete("1.0", tk.END)
        self.text.insert(tk.END, "\n".join(lines))

        self.root.after(UPDATE_INTERVAL_MS, self.update_temperatures)

def main():
    root = tk.Tk()
    app = CpuTempWindow(root)
    root.mainloop()

if __name__ == "__main__":
    main()
