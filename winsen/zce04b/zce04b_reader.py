#!/usr/bin/env python3
"""Display Winsen ZCE04B CO/H2S/O2/CH4 over UART (9600 8N1).

Install: python3 -m pip install pyserial; install python3-tk if needed.
Example: python3 zce04b_reader.py --port /dev/ttyACM2 --mode query
"""

import argparse
from dataclasses import dataclass
from datetime import datetime
from queue import Empty, Queue
import sys
from threading import Event, Thread
import time


def checksum(data: bytes) -> int:
    """Two's complement of bytes after FF (the last byte is not included)."""
    return (-sum(data[1:])) & 0xFF


def command(code: int, argument: int = 0) -> bytes:
    prefix = bytes((0xFF, 0x01, code, argument, 0, 0, 0, 0))
    return prefix + bytes((checksum(prefix),))


QUERY = command(0x86)
ACTIVE = command(0x78, 0x40)
PASSIVE = command(0x78, 0x41)


@dataclass(frozen=True)
class Reading:
    co_ppm: int
    h2s_ppm: int
    o2_percent: float
    ch4_lel_percent: int


def describe_status(value: Reading) -> str:
    """Explain values using the alarm levels in the ZCE04B user manual."""
    co = '2단계' if value.co_ppm >= 150 else '1단계' if value.co_ppm >= 75 else '정상'
    h2s = '2단계' if value.h2s_ppm >= 15 else '1단계' if value.h2s_ppm >= 10 else '정상'
    if value.o2_percent >= 23.0:
        o2 = '2단계 (O2 과다)'
    elif value.o2_percent <= 18.5:
        o2 = '1단계 (O2 부족)'
    else:
        o2 = '정상'
    ch4 = '2단계' if value.ch4_lel_percent >= 50 else '1단계' if value.ch4_lel_percent >= 20 else '정상'
    return (f'CO {co} ({value.co_ppm} ppm), H2S {h2s} ({value.h2s_ppm} ppm), '
            f'O2 {o2} ({value.o2_percent:.1f} %vol), '
            f'CH4 {ch4} ({value.ch4_lel_percent} %LEL). '
            '판정은 ZCE04B 설명서의 경보 기준을 따릅니다.')


class StatusReporter:
    """Emit a summary at fixed intervals, rejecting old UART samples."""

    def __init__(self, interval: float, stale_after: float, start: float):
        self.interval = interval
        self.stale_after = stale_after
        self.next_report = start + interval
        self.latest: Reading | None = None
        self.last_received: float | None = None

    def record(self, value: Reading, now: float) -> None:
        self.latest = value
        self.last_received = now

    def poll(self, now: float) -> str | None:
        if now < self.next_report:
            return None
        self.next_report += (int((now - self.next_report) // self.interval) + 1) * self.interval
        if self.latest is None or self.last_received is None or now - self.last_received > self.stale_after:
            return '수신 데이터 없음: 현재 가스 상태를 판단할 수 없습니다.'
        return describe_status(self.latest)


def decode_frame(frame: bytes) -> Reading:
    if len(frame) != 11 or frame[:2] != b'\xFF\x86':
        raise ValueError('invalid frame header/length')
    if checksum(frame[:-1]) != frame[-1]:
        raise ValueError('invalid frame checksum')
    values = [int.from_bytes(frame[i:i + 2], 'big') for i in (2, 4, 6, 8)]
    return Reading(values[0], values[1], values[2] / 10, values[3])


class FrameReader:
    """Recover complete frames across partial UART reads and noise."""

    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data: bytes) -> list[Reading]:
        self.buffer.extend(data)
        readings = []
        while True:
            start = self.buffer.find(b'\xFF\x86')
            if start < 0:
                # Keep FF in case the next read starts with 86.
                self.buffer[:] = b'\xFF' if self.buffer.endswith(b'\xFF') else b''
                break
            if start:
                del self.buffer[:start]
            if len(self.buffer) < 11:
                break
            try:
                reading = decode_frame(bytes(self.buffer[:11]))
            except ValueError:
                del self.buffer[0]
                continue
            readings.append(reading)
            del self.buffer[:11]
        return readings


def run_console(args, serial) -> int:
    reader = FrameReader()
    reporter = (StatusReporter(args.status_interval, max(3.0, 2 * args.interval), time.monotonic())
                if args.status_interval else None)
    try:
        with serial.Serial(args.port, 9600, bytesize=serial.EIGHTBITS,
                           parity=serial.PARITY_NONE, stopbits=serial.STOPBITS_ONE,
                           timeout=0.2, write_timeout=1) as uart:
            uart.reset_input_buffer()
            uart.write(PASSIVE if args.mode == 'query' else ACTIVE)
            uart.flush()
            next_query = time.monotonic()
            print(f'ZCE04B {args.port} | 9600 8N1 | {args.mode} | Ctrl+C to stop', flush=True)
            while True:
                if args.mode == 'query' and time.monotonic() >= next_query:
                    uart.write(QUERY)
                    uart.flush()
                    next_query = time.monotonic() + args.interval
                data = uart.read(64)
                if data and args.raw:
                    print('RX:', data.hex(' ').upper(), flush=True)
                for value in reader.feed(data):
                    if reporter:
                        reporter.record(value, time.monotonic())
                    stamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    print(f'[{stamp}] CO {value.co_ppm:4d} ppm | '
                          f'H2S {value.h2s_ppm:3d} ppm | '
                          f'O2 {value.o2_percent:4.1f} %vol | '
                          f'CH4 {value.ch4_lel_percent:3d} %LEL', flush=True)
                if reporter:
                    status = reporter.poll(time.monotonic())
                    if status:
                        stamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        print(f'[{stamp}] 상태 설명: {status}', flush=True)
    except KeyboardInterrupt:
        print('\nStopped.')
    except (serial.SerialException, OSError) as exc:
        print(f'UART error: {exc}', file=sys.stderr)
        return 1
    return 0


def run_gui(args, serial) -> int:
    try:
        import tkinter as tk
        from tkinter import ttk
    except ImportError:
        print('Tkinter is required: sudo apt install python3-tk', file=sys.stderr)
        return 2
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f'Cannot open desktop window: {exc}', file=sys.stderr)
        return 2

    root.title('ZCE04B 가스 센서 모니터')
    root.geometry('1040x610')
    root.minsize(840, 500)
    root.configure(bg='#edf2f7')
    style = ttk.Style(root)
    style.configure('Panel.TFrame', background='#ffffff')
    style.configure('Title.TLabel', background='#ffffff', font=('Sans', 18, 'bold'))
    style.configure('Name.TLabel', background='#ffffff', font=('Sans', 15))
    style.configure('Value.TLabel', background='#ffffff', font=('Sans', 28, 'bold'))
    style.configure('Info.TLabel', background='#ffffff', font=('Sans', 12))

    content = ttk.Frame(root, padding=18)
    content.pack(fill='both', expand=True)
    content.columnconfigure(0, weight=1)
    content.columnconfigure(1, weight=1)
    content.rowconfigure(0, weight=1)
    left = ttk.Frame(content, style='Panel.TFrame', padding=22)
    right = ttk.Frame(content, style='Panel.TFrame', padding=22)
    left.grid(row=0, column=0, sticky='nsew', padx=(0, 9))
    right.grid(row=0, column=1, sticky='nsew', padx=(9, 0))

    ttk.Label(left, text='실시간 센서 값', style='Title.TLabel').pack(anchor='w', pady=(0, 12))
    values = {}
    for name, unit in (('CO', 'ppm'), ('H2S', 'ppm'), ('O2', '%vol'), ('CH4', '%LEL')):
        row = ttk.Frame(left, style='Panel.TFrame')
        row.pack(fill='x', pady=7)
        ttk.Label(row, text=name, style='Name.TLabel').pack(side='left')
        value = tk.StringVar(value=f'-- {unit}')
        ttk.Label(row, textvariable=value, style='Value.TLabel').pack(side='right')
        values[name] = value
    received_text = tk.StringVar(value='센서 데이터를 기다리는 중...')
    ttk.Label(left, textvariable=received_text, style='Info.TLabel').pack(anchor='w', pady=(18, 0))

    ttk.Label(right, text='상태 설명', style='Title.TLabel').pack(anchor='w', pady=(0, 12))
    explanation = tk.StringVar(value='첫 측정값을 기다리는 중입니다.')
    ttk.Label(right, textvariable=explanation, style='Info.TLabel',
              justify='left', wraplength=420).pack(anchor='w', fill='x', pady=(8, 24))
    interval_text = (f'{args.status_interval:g}초마다 갱신'
                     if args.status_interval else '상태 설명 사용 안 함')
    ttk.Label(right, text=interval_text, style='Info.TLabel').pack(anchor='w', pady=(0, 12))
    ttk.Label(right, text='설명서 경보 기준', style='Name.TLabel').pack(anchor='w', pady=(12, 5))
    ttk.Label(right,
              text=('CO: 75 ppm 이상 1단계, 150 ppm 이상 2단계\n'
                    'H2S: 10 ppm 이상 1단계, 15 ppm 이상 2단계\n'
                    'O2: 18.5 %vol 이하 1단계, 23.0 %vol 이상 2단계\n'
                    'CH4: 20 %LEL 이상 1단계, 50 %LEL 이상 2단계'),
              style='Info.TLabel', justify='left', wraplength=420).pack(anchor='w', fill='x')

    stop = Event()
    messages = Queue()
    reporter = (StatusReporter(args.status_interval, max(3.0, 2 * args.interval), time.monotonic())
                if args.status_interval else None)

    def serial_worker():
        reader = FrameReader()
        try:
            with serial.Serial(args.port, 9600, bytesize=serial.EIGHTBITS,
                               parity=serial.PARITY_NONE, stopbits=serial.STOPBITS_ONE,
                               timeout=0.2, write_timeout=1) as uart:
                uart.reset_input_buffer()
                uart.write(PASSIVE if args.mode == 'query' else ACTIVE)
                uart.flush()
                next_query = time.monotonic()
                while not stop.is_set():
                    if args.mode == 'query' and time.monotonic() >= next_query:
                        uart.write(QUERY)
                        uart.flush()
                        next_query = time.monotonic() + args.interval
                    data = uart.read(64)
                    if data and args.raw:
                        print('RX:', data.hex(' ').upper(), flush=True)
                    for value in reader.feed(data):
                        messages.put(('reading', value, time.monotonic()))
        except (serial.SerialException, OSError) as exc:
            if not stop.is_set():
                messages.put(('error', str(exc), time.monotonic()))

    worker = Thread(target=serial_worker, daemon=True)
    worker.start()

    def refresh():
        try:
            while True:
                kind, payload, received_at = messages.get_nowait()
                if kind == 'error':
                    received_text.set(f'UART 오류: {payload}')
                    explanation.set('센서 데이터를 수신할 수 없습니다. 연결과 포트를 확인하세요.')
                    for value in values.values():
                        value.set('--')
                    continue
                values['CO'].set(f'{payload.co_ppm} ppm')
                values['H2S'].set(f'{payload.h2s_ppm} ppm')
                values['O2'].set(f'{payload.o2_percent:.1f} %vol')
                values['CH4'].set(f'{payload.ch4_lel_percent} %LEL')
                received_text.set(f'마지막 수신: {datetime.now():%Y-%m-%d %H:%M:%S}  |  {args.port}')
                if reporter:
                    reporter.record(payload, received_at)
        except Empty:
            pass
        if reporter:
            status = reporter.poll(time.monotonic())
            if status:
                explanation.set(status.replace(', ', '\n'))
                if status.startswith('수신 데이터 없음'):
                    for value in values.values():
                        value.set('--')
                    received_text.set('센서 데이터 수신 중단')
        if not stop.is_set():
            root.after(100, refresh)

    def close():
        stop.set()
        root.destroy()
        worker.join(timeout=1.3)

    ttk.Button(right, text='종료', command=close).pack(side='bottom', anchor='e', pady=(24, 0))
    root.protocol('WM_DELETE_WINDOW', close)
    root.after(100, refresh)
    root.mainloop()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description='ZCE04B UART four-gas monitor')
    parser.add_argument('--port', default='/dev/ttyACM2', help='UART device (default: /dev/ttyACM2)')
    parser.add_argument('--mode', choices=('query', 'active'), default='query',
                        help='query at an interval or receive automatic 1-second reports')
    parser.add_argument('--interval', type=float, default=1.0, help='query interval in seconds')
    parser.add_argument('--status-interval', type=float, default=15.0,
                        help='status explanation interval in seconds (0 disables, default: 15)')
    parser.add_argument('--console', action='store_true', help='print values in a terminal instead of opening a window')
    parser.add_argument('--raw', action='store_true', help='print received bytes in hex')
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error('--interval must be greater than zero')
    if args.status_interval < 0:
        parser.error('--status-interval cannot be negative')
    try:
        import serial
    except ImportError:
        print('pyserial is required: python3 -m pip install pyserial', file=sys.stderr)
        return 2
    if args.console:
        return run_console(args, serial)
    return run_gui(args, serial)


if __name__ == '__main__':
    raise SystemExit(main())
