import time
from datetime import datetime
from pathlib import Path

TEMP_PATH = Path("/sys/class/thermal/thermal_zone0/temp")

def read_temp_celsius():
    raw = TEMP_PATH.read_text().strip()
    return int(raw) / 1000.0

try:
    print("Press Ctrl+C to stop.\n")

    while True:
        temp = read_temp_celsius()
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"{now} CPU Temp: {temp:.1f}°C", flush=True)
        time.sleep(1)

except KeyboardInterrupt:
    print("\nStopped.")

except FileNotFoundError:
    print(f"Temperature file not found: {TEMP_PATH}")
