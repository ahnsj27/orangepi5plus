#!/usr/bin/env python3
import os
import time
from pathlib import Path

THERMAL_ROOT = Path("/sys/class/thermal")

def zone_index(zone_path: Path) -> int:
    name = zone_path.name
    return int(name.replace("thermal_zone", ""))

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

def print_temperatures():
    for zone in get_thermal_zones():
        zone_name, zone_type, temp_c = read_zone(zone)
        print(f"{zone_name:<14}{zone_type:<22}{temp_c:>5.1f}°C")

try:
    while True:
        os.system("clear")
        print_temperatures()
        time.sleep(1)

except KeyboardInterrupt:
    print("\nStopped.")
