#!/usr/bin/env python3
"""Read Winsen ZPHS01C measurements over a 9600 8N1 TTL USB-UART port.

On Debian install pyserial with: sudo apt install python3-serial
GUI: python3 zphs01c_reader.py --gui --port /dev/ttyACM1
On Debian install Tkinter with: sudo apt install python3-tk
"""

import argparse
from datetime import datetime
import sys
import time


QUERY_COMMAND = bytes.fromhex("11 02 02 00 EB")
ACTIVE_COMMAND = bytes.fromhex("11 02 01 00 EC")
EXPECTED_LENGTHS = {0x01: 0x0B, 0x02: 0x0F}


def checksum(data: bytes) -> int:
    """Two's complement of the byte sum, including header and length."""
    return (-sum(data)) & 0xFF


def parse_frame(frame: bytes) -> dict:
    if len(frame) < 4 or frame[0] != 0x16:
        raise ValueError("invalid response header")
    length, command = frame[1], frame[2]
    if command not in EXPECTED_LENGTHS or length != EXPECTED_LENGTHS[command]:
        raise ValueError(f"unexpected response command/length: {command:02X}/{length}")
    if len(frame) != length + 3:
        raise ValueError(f"frame size mismatch: received {len(frame)}, expected {length + 3}")
    if sum(frame) & 0xFF:
        raise ValueError("checksum mismatch")

    data = frame[3:-1]
    word = lambda offset: (data[offset] << 8) | data[offset + 1]
    result = {
        "co2_ppm": word(0),
        "gas_raw": word(2),
        "humidity_pct": word(4) / 10.0,
        "temperature_c": (word(6) - 500) / 10.0,
        "pm2_5_ug_m3": word(8),
    }
    if command == 0x02:
        result["pm10_ug_m3"] = word(10)
        result["pm1_0_ug_m3"] = word(12)
    return result


def read_frame(port) -> bytes:
    """Find response header and read LEN + CMD/DATA + checksum.

    The serial object's read timeout determines how long each read waits.
    """
    while True:
        first = port.read(1)
        if not first:
            raise TimeoutError("no response bytes")
        if first == b"\x16":
            break
    length_byte = port.read(1)
    if not length_byte:
        raise TimeoutError("incomplete response length")
    length = length_byte[0]
    if length not in EXPECTED_LENGTHS.values():
        raise ValueError(f"unexpected frame length: {length}")
    remaining = bytearray()
    while len(remaining) < length + 1:  # CMD + DATA (LEN bytes), then CS
        chunk = port.read(length + 1 - len(remaining))
        if not chunk:
            raise TimeoutError("incomplete response frame")
        remaining.extend(chunk)
    return b"\x16" + length_byte + bytes(remaining)


def query_once(port) -> dict:
    """Request one measurement and decode its response."""
    port.write(QUERY_COMMAND)
    port.flush()
    return parse_frame(read_frame(port))


def format_measurement(data: dict, variant: str) -> str:
    gas = data["gas_raw"]
    if variant == "voc":
        gas_text = f"VOC={gas} level"
    elif variant == "ch2o":
        gas_text = f"CH2O={gas} µg/m³"
    else:
        gas_text = f"VOC/CH2O raw={gas} (select --variant)"
    fields = [
        f"CO2={data['co2_ppm']} ppm", gas_text,
        f"RH={data['humidity_pct']:.1f} %",
        f"T={data['temperature_c']:.1f} °C",
        f"PM2.5={data['pm2_5_ug_m3']} µg/m³",
    ]
    for key, label in (("pm10_ug_m3", "PM10"), ("pm1_0_ug_m3", "PM1.0")):
        if key in data:
            fields.append(f"{label}={data[key]} µg/m³")
    return " | ".join(fields)


def describe_measurement(data: dict, variant: str) -> str:
    """Plain-language snapshot; dust bands are indicative, not a 24h air-quality grade."""
    co2 = data["co2_ppm"]
    if co2 > 1000:
        co2_note = f"CO₂ {co2} ppm: 높은 편입니다. 환기를 권장합니다."
    elif co2 > 800:
        co2_note = f"CO₂ {co2} ppm: 약간 올라간 상태입니다. 환기 상태를 살펴보세요."
    else:
        co2_note = f"CO₂ {co2} ppm: 낮은 편입니다."

    # AirKorea's outdoor PM bands are for 24-hour averages. These simple
    # comparisons describe only the sensor's current reading, not an official grade.
    def dust_note(name, value, low, moderate):
        level = "적은 편" if value <= low else "보통 수준" if value <= moderate else "많은 편"
        return f"{name} {value} µg/m³: 현재 측정값은 {level}입니다."

    notes = [
        co2_note,
        dust_note("초미세먼지(PM2.5)", data["pm2_5_ug_m3"], 15, 35),
    ]
    if "pm10_ug_m3" in data:
        notes.append(dust_note("미세먼지(PM10)", data["pm10_ug_m3"], 30, 80))
    if "pm1_0_ug_m3" in data:
        notes.append(f"PM1.0 {data['pm1_0_ug_m3']} µg/m³: 1 µm 이하의 더 작은 먼지 참고값입니다.")
    if variant == "voc":
        voc = data["gas_raw"]
        description = {0: "낮은 단계", 1: "1단계", 2: "2단계", 3: "높은 단계(3단계)"}.get(voc, "범위 밖")
        notes.append(f"VOC {voc}/3: {description}입니다. 농도(ppm)는 아닙니다.")
    elif variant == "ch2o":
        notes.append(f"CH₂O {data['gas_raw']} µg/m³: 포름알데히드 측정값입니다.")
    else:
        notes.append("VOC/CH₂O: 센서 종류를 --variant 옵션으로 지정하면 해석할 수 있습니다.")
    notes.append(f"온도 {data['temperature_c']:.1f} °C, 상대습도 {data['humidity_pct']:.1f} %입니다.")
    notes.append("※ 먼지의 많고 적음은 순간값 참고 설명이며 공식 24시간 평균 등급이 아닙니다.")
    return "\n  ".join(notes)


def explanation_due(now: float, previous: float, interval: float) -> bool:
    """Whether a new explanation is due; zero disables explanations."""
    return interval > 0 and now - previous >= interval


def measurement_rows(data: dict, variant: str) -> list[tuple[str, str]]:
    """Names and formatted values for the GUI measurement panel."""
    gas_name = "VOC" if variant == "voc" else "CH₂O" if variant == "ch2o" else "VOC/CH₂O"
    gas_value = (f"{data['gas_raw']} 단계" if variant == "voc" else
                 f"{data['gas_raw']} µg/m³" if variant == "ch2o" else
                 f"{data['gas_raw']} (원시값)")
    rows = [
        ("CO₂", f"{data['co2_ppm']} ppm"),
        (gas_name, gas_value),
        ("온도", f"{data['temperature_c']:.1f} °C"),
        ("습도", f"{data['humidity_pct']:.1f} %"),
        ("PM2.5", f"{data['pm2_5_ug_m3']} µg/m³"),
    ]
    for key, label in (("pm10_ug_m3", "PM10"), ("pm1_0_ug_m3", "PM1.0")):
        if key in data:
            rows.append((label, f"{data[key]} µg/m³"))
    return rows


def run_gui(args, serial) -> int:
    """Keep serial I/O on a worker and update Tk only on its main thread."""
    try:
        import tkinter as tk
        from tkinter import ttk
    except ImportError:
        print("Tkinter is required: sudo apt install python3-tk", file=sys.stderr)
        return 2
    import queue
    import threading

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"Cannot open GUI: {exc}. Run inside a graphical desktop session.", file=sys.stderr)
        return 2
    root.title("ZPHS01C 실시간 공기 측정")
    root.geometry("1060x650")
    root.minsize(800, 480)

    style = ttk.Style(root)
    style.configure("Title.TLabel", font=("DejaVu Sans", 18, "bold"))
    style.configure("Value.TLabel", font=("DejaVu Sans", 17, "bold"))
    style.configure("Name.TLabel", font=("DejaVu Sans", 12))
    style.configure("Note.TLabel", font=("DejaVu Sans", 10))

    frame = ttk.Frame(root, padding=18)
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(0, weight=1, uniform="panels")
    frame.columnconfigure(1, weight=1, uniform="panels")
    frame.rowconfigure(1, weight=1)

    ttk.Label(frame, text="실시간 측정값", style="Title.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 14))
    ttk.Label(frame, text="상태 설명", style="Title.TLabel").grid(row=0, column=1, sticky="w", padx=(20, 0), pady=(0, 14))

    left = ttk.LabelFrame(frame, text=f"{args.port} · 9600 8N1", padding=16)
    left.grid(row=1, column=0, sticky="nsew")
    left.columnconfigure(1, weight=1)
    labels = {}
    for row, name in enumerate(("CO₂", "VOC" if args.variant == "voc" else "CH₂O" if args.variant == "ch2o" else "VOC/CH₂O",
                                "온도", "습도", "PM2.5", "PM10", "PM1.0")):
        ttk.Label(left, text=name, style="Name.TLabel").grid(row=row, column=0, sticky="w", pady=11)
        value = ttk.Label(left, text="—", style="Value.TLabel")
        value.grid(row=row, column=1, sticky="e", padx=(12, 0), pady=11)
        labels[name] = value

    right = ttk.Frame(frame, padding=(20, 0, 0, 0))
    right.grid(row=1, column=1, sticky="nsew")
    right.rowconfigure(0, weight=1)
    right.columnconfigure(0, weight=1)
    description = tk.Text(right, wrap="word", font=("DejaVu Sans", 12), padx=14, pady=14,
                          background="#f4f7fb", foreground="#172333", relief="flat", spacing3=9)
    description.grid(row=0, column=0, sticky="nsew")
    scrollbar = ttk.Scrollbar(right, orient="vertical", command=description.yview)
    scrollbar.grid(row=0, column=1, sticky="ns")
    description.configure(yscrollcommand=scrollbar.set)

    def set_description(message):
        description.configure(state="normal")
        description.delete("1.0", "end")
        description.insert("1.0", message)
        description.configure(state="disabled")

    set_description("첫 측정값을 기다리는 중입니다." if args.explain_interval else
                    "상태 설명이 꺼져 있습니다 (--explain-interval 0).")
    status = tk.StringVar(value="시리얼 포트 연결 중…")
    ttk.Label(frame, textvariable=status, style="Note.TLabel").grid(
        row=2, column=0, columnspan=2, sticky="w", pady=(14, 0))

    messages = queue.Queue()
    stop = threading.Event()

    def reader():
        count, timeouts = 0, 0
        try:
            with serial.Serial(args.port, baudrate=9600, bytesize=serial.EIGHTBITS,
                               parity=serial.PARITY_NONE, stopbits=serial.STOPBITS_ONE,
                               timeout=1, write_timeout=2) as port:
                port.reset_input_buffer()
                if args.mode == "active":
                    port.write(ACTIVE_COMMAND)
                    port.flush()
                messages.put(("status", f"연결됨: {args.port} · {args.mode} 모드"))
                while not stop.is_set() and (args.count == 0 or count < args.count):
                    try:
                        data = query_once(port) if args.mode == "query" else parse_frame(read_frame(port))
                    except TimeoutError:
                        timeouts += 1
                        if timeouts == 3:
                            messages.put(("status", "응답 대기 중 — 포트, 배선, 전원을 확인하세요."))
                    except ValueError as exc:
                        messages.put(("status", f"손상된 프레임 무시: {exc}"))
                    else:
                        count += 1
                        timeouts = 0
                        messages.put(("data", (data, datetime.now().strftime("%H:%M:%S"))))
                    if args.mode == "query" and not stop.is_set():
                        stop.wait(args.interval)
        except serial.SerialException as exc:
            messages.put(("error", f"시리얼 포트 오류: {exc}"))
        finally:
            messages.put(("done", count))

    worker = threading.Thread(target=reader, name="zphs01c-serial", daemon=True)
    worker.start()
    last_explanation = None
    closing = False

    def drain():
        nonlocal last_explanation
        try:
            while True:
                kind, value = messages.get_nowait()
                if kind == "data":
                    data, timestamp = value
                    for name, formatted in measurement_rows(data, args.variant):
                        labels[name].configure(text=formatted)
                    status.set(f"마지막 측정 {timestamp} · {args.port}")
                    now = time.monotonic()
                    if args.explain_interval > 0 and (last_explanation is None or
                            explanation_due(now, last_explanation, args.explain_interval)):
                        set_description(describe_measurement(data, args.variant))
                        last_explanation = now
                elif kind in ("status", "error"):
                    status.set(value)
                elif kind == "done" and not closing:
                    status.set(f"측정 종료 · 총 {value}회 수신")
        except queue.Empty:
            pass
        if not closing:
            root.after(100, drain)

    def on_close():
        nonlocal closing
        if closing:
            return
        closing = True
        stop.set()
        status.set("시리얼 포트 닫는 중…")

        def finish():
            if worker.is_alive():
                root.after(100, finish)
            else:
                root.destroy()

        finish()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.after(100, drain)
    root.mainloop()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Winsen ZPHS01C serial measurement reader")
    parser.add_argument("--port", default="/dev/ttyACM1", help="serial device (default: /dev/ttyACM1)")
    parser.add_argument("--gui", action="store_true", help="show live values and explanations in a window")
    parser.add_argument("--variant", choices=("raw", "voc", "ch2o"), default="voc",
                        help="installed VOC or CH2O sensor option (default: voc)")
    parser.add_argument("--mode", choices=("query", "active"), default="query",
                        help="query includes PM1.0/PM10 and polls for each sample")
    parser.add_argument("--interval", type=float, default=1.0,
                        help="seconds between query attempts (default: 1)")
    parser.add_argument("--explain-interval", type=float, default=10.0,
                        help="seconds between Korean status explanations (default: 10; 0 disables)")
    parser.add_argument("--count", type=int, default=0,
                        help="stop after N valid measurements; 0 means continuous")
    args = parser.parse_args()
    if args.count < 0 or args.interval <= 0 or args.explain_interval < 0:
        parser.error("--count and --explain-interval must be nonnegative; --interval must be positive")
    try:
        import serial
    except ImportError:
        print("pyserial is required: sudo apt install python3-serial", file=sys.stderr)
        return 2

    if args.gui:
        return run_gui(args, serial)

    try:
        with serial.Serial(args.port, baudrate=9600, bytesize=serial.EIGHTBITS,
                           parity=serial.PARITY_NONE, stopbits=serial.STOPBITS_ONE,
                           timeout=2, write_timeout=2) as port:
            port.reset_input_buffer()
            if args.mode == "active":
                port.write(ACTIVE_COMMAND)
                port.flush()
            print(f"Opened {args.port} (9600 8N1); mode={args.mode}", flush=True)
            print("Waiting for data (first power-on warm-up: at least 3 minutes). Ctrl+C to stop.", flush=True)
            valid, timeouts = 0, 0
            last_explanation = time.monotonic()
            while args.count == 0 or valid < args.count:
                try:
                    data = query_once(port) if args.mode == "query" else parse_frame(read_frame(port))
                except TimeoutError as exc:
                    timeouts += 1
                    if timeouts == 3:
                        print(f"No complete frame yet ({exc}). Check port, TX/RX, 5V and GND.",
                              file=sys.stderr, flush=True)
                except ValueError as exc:
                    print(f"Discarding frame: {exc}", file=sys.stderr, flush=True)
                else:
                    timeouts = 0
                    valid += 1
                    print(f"[{datetime.now().isoformat(timespec='seconds')}] "
                          f"{format_measurement(data, args.variant)}", flush=True)
                    now = time.monotonic()
                    if explanation_due(now, last_explanation, args.explain_interval):
                        print("\n[상태 설명]\n  "
                              f"{describe_measurement(data, args.variant)}\n", flush=True)
                        last_explanation = now
                if args.mode == "query" and (args.count == 0 or valid < args.count):
                    time.sleep(args.interval)
    except serial.SerialException as exc:
        print(f"Serial port error on {args.port}: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
