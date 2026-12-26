#!/usr/bin/env python3
"""Read Winsen ZPHS01C measurements over a 9600 8N1 TTL USB-UART port.

Install pyserial: python3 -m pip install pyserial
Example: python3 zphs01c_reader.py --port /dev/ttyACM3 --variant ch2o
"""

import argparse
from datetime import datetime
import sys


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Winsen ZPHS01C serial measurement reader")
    parser.add_argument("--port", default="/dev/ttyACM3", help="serial device (default: /dev/ttyACM3)")
    parser.add_argument("--variant", choices=("raw", "voc", "ch2o"), default="raw",
                        help="installed VOC or CH2O sensor option (default: raw)")
    parser.add_argument("--mode", choices=("query", "active"), default="query",
                        help="query includes PM1.0/PM10; command sent once")
    parser.add_argument("--count", type=int, default=0,
                        help="stop after N valid measurements; 0 means continuous")
    args = parser.parse_args()
    if args.count < 0:
        parser.error("--count must be zero or positive")
    try:
        import serial
    except ImportError:
        print("pyserial is required: python3 -m pip install pyserial", file=sys.stderr)
        return 2

    try:
        with serial.Serial(args.port, baudrate=9600, bytesize=serial.EIGHTBITS,
                           parity=serial.PARITY_NONE, stopbits=serial.STOPBITS_ONE,
                           timeout=2, write_timeout=2) as port:
            port.reset_input_buffer()
            command = QUERY_COMMAND if args.mode == "query" else ACTIVE_COMMAND
            port.write(command)
            port.flush()
            print(f"Opened {args.port} (9600 8N1); sent {command.hex(' ')}", flush=True)
            print("Waiting for data (first power-on warm-up: at least 3 minutes). Ctrl+C to stop.", flush=True)
            valid, timeouts = 0, 0
            while args.count == 0 or valid < args.count:
                try:
                    frame = read_frame(port)
                    data = parse_frame(frame)
                except TimeoutError as exc:
                    timeouts += 1
                    if timeouts == 3:
                        print(f"No complete frame yet ({exc}). Check port, TX/RX, 5V and GND.",
                              file=sys.stderr, flush=True)
                    continue
                except ValueError as exc:
                    print(f"Discarding frame: {exc}", file=sys.stderr, flush=True)
                    continue
                timeouts = 0
                valid += 1
                print(f"[{datetime.now().isoformat(timespec='seconds')}] "
                      f"{format_measurement(data, args.variant)}", flush=True)
    except serial.SerialException as exc:
        print(f"Serial port error on {args.port}: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
