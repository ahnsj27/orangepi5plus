#!/usr/bin/env python3
"""ZEH100 / ZPHS01C / ZCE04B 통합 모니터. Python 3.10+, python3-serial, python3-tk.
첨부된 리더의 통신/해석 함수를 접두어만 변경하여 통합했습니다.
"""
import argparse
from orangepi_snapshot import SnapshotStore
from dataclasses import dataclass
from datetime import datetime
import logging
import os
from pathlib import Path
import queue
import struct
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

zh_ALARM_BITS = {1: 'CO', 2: 'H2', 4: 'VOC', 8: '연기', 16: '온도'}
zh_FAULT_BITS = {32: 'CO', 64: 'H2', 128: 'VOC'}

def zh_crc16(data):
    crc = 65535
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = crc >> 1 ^ 40961 if crc & 1 else crc >> 1
    return crc

def zh_with_crc(payload):
    return payload + struct.pack('<H', zh_crc16(payload))

def zh_request(address):
    return zh_with_crc(bytes([address, 3, 0, 1, 0, 4]))

class zh_ProtocolError(Exception):
    pass

class zh_ReplyParser:
    """Preserve fragments, reject noise/echo and corrupt CRCs, bound buffering."""

    def __init__(self, address):
        self.address = address
        self.buffer = bytearray()
        self.bad_crc = 0

    def feed(self, chunk):
        self.buffer.extend(chunk)
        frames = []
        while len(self.buffer) >= 3:
            if self.buffer[0] != self.address:
                del self.buffer[0]
                continue
            function = self.buffer[1]
            if function == 3 and self.buffer[2] == 8:
                size = 13
            elif function == 131:
                size = 5
            else:
                del self.buffer[0]
                continue
            if len(self.buffer) < size:
                break
            frame = bytes(self.buffer[:size])
            if frame[-2:] != struct.pack('<H', zh_crc16(frame[:-2])):
                self.bad_crc += 1
                del self.buffer[0]
                continue
            del self.buffer[:size]
            frames.append(frame)
        return frames

def zh_decode(frame, address):
    if len(frame) not in (5, 13) or frame[0] != address:
        raise zh_ProtocolError('응답 주소/길이 오류')
    if frame[-2:] != struct.pack('<H', zh_crc16(frame[:-2])):
        raise zh_ProtocolError('응답 CRC 오류')
    if frame[1] == 131 and len(frame) == 5:
        raise zh_ProtocolError('Modbus 예외 응답: code=0x{:02X}'.format(frame[2]))
    if frame[1:3] != b'\x03\x08' or len(frame) != 13:
        raise zh_ProtocolError('응답 기능/데이터 길이 오류')
    co, h2, voc = struct.unpack('>HHH', frame[3:9])
    temperature = frame[9] - 40
    flags = frame[10]
    outside = [name for name, value, low, high in (('CO', co, 0, 1000), ('H2', h2, 0, 1000), ('VOC', voc, 0, 500), ('온도', temperature, -40, 85)) if not low <= value <= high]
    return {'co_ppm': co, 'h2_ppm': h2, 'voc_ppm': voc, 'temperature_c': temperature, 'status_byte': flags, 'alarms': [name for bit, name in zh_ALARM_BITS.items() if flags & bit], 'faults': [name for bit, name in zh_FAULT_BITS.items() if flags & bit], 'smoke_alarm': bool(flags & 8), 'out_of_range': outside, 'raw_hex': frame.hex(' ').upper()}

def zh_read_sample(port, address, timeout, log):
    parser = zh_ReplyParser(address)
    port.reset_input_buffer()
    command = zh_request(address)
    log.debug('TX %s', command.hex(' ').upper())
    port.write(command)
    port.flush()
    deadline = time.monotonic() + timeout
    received = 0
    while time.monotonic() < deadline:
        chunk = port.read(min(max(port.in_waiting, 1), 256))
        if not chunk:
            continue
        received += len(chunk)
        log.debug('RX %s', chunk.hex(' ').upper())
        for frame in parser.feed(chunk):
            return zh_decode(frame, address)
    raise zh_ProtocolError('응답 시간 초과: 수신 {} bytes, CRC 오류 {}회'.format(received, parser.bad_crc))

zp_EXPECTED_LENGTHS = {1: 11, 2: 15}

def zp_checksum(data: bytes) -> int:
    """Two's complement of the byte sum, including header and length."""
    return -sum(data) & 255

def zp_parse_frame(frame: bytes) -> dict:
    if len(frame) < 4 or frame[0] != 22:
        raise ValueError('invalid response header')
    length, command = (frame[1], frame[2])
    if command not in zp_EXPECTED_LENGTHS or length != zp_EXPECTED_LENGTHS[command]:
        raise ValueError(f'unexpected response command/length: {command:02X}/{length}')
    if len(frame) != length + 3:
        raise ValueError(f'frame size mismatch: received {len(frame)}, expected {length + 3}')
    if sum(frame) & 255:
        raise ValueError('checksum mismatch')
    data = frame[3:-1]
    word = lambda offset: data[offset] << 8 | data[offset + 1]
    result = {'co2_ppm': word(0), 'gas_raw': word(2), 'humidity_pct': word(4) / 10.0, 'temperature_c': (word(6) - 500) / 10.0, 'pm2_5_ug_m3': word(8)}
    if command == 2:
        result['pm10_ug_m3'] = word(10)
        result['pm1_0_ug_m3'] = word(12)
    return result

def zp_describe_measurement(data: dict, variant: str) -> str:
    """Plain-language snapshot; dust bands are indicative, not a 24h air-quality grade."""
    co2 = data['co2_ppm']
    if co2 > 1000:
        co2_note = f'CO₂ {co2} ppm: 높은 편입니다. 환기를 권장합니다.'
    elif co2 > 800:
        co2_note = f'CO₂ {co2} ppm: 약간 올라간 상태입니다. 환기 상태를 살펴보세요.'
    else:
        co2_note = f'CO₂ {co2} ppm: 낮은 편입니다.'

    def dust_note(name, value, low, moderate):
        level = '적은 편' if value <= low else '보통 수준' if value <= moderate else '많은 편'
        return f'{name} {value} µg/m³: 현재 측정값은 {level}입니다.'
    notes = [co2_note, dust_note('초미세먼지(PM2.5)', data['pm2_5_ug_m3'], 15, 35)]
    if 'pm10_ug_m3' in data:
        notes.append(dust_note('미세먼지(PM10)', data['pm10_ug_m3'], 30, 80))
    if 'pm1_0_ug_m3' in data:
        notes.append(f"PM1.0 {data['pm1_0_ug_m3']} µg/m³: 1 µm 이하의 더 작은 먼지 참고값입니다.")
    if variant == 'voc':
        voc = data['gas_raw']
        description = {0: '낮은 단계', 1: '1단계', 2: '2단계', 3: '높은 단계(3단계)'}.get(voc, '범위 밖')
        notes.append(f'VOC {voc}/3: {description}입니다. 농도(ppm)는 아닙니다.')
    elif variant == 'ch2o':
        notes.append(f"CH₂O {data['gas_raw']} µg/m³: 포름알데히드 측정값입니다.")
    else:
        notes.append('VOC/CH₂O: 센서 종류를 --variant 옵션으로 지정하면 해석할 수 있습니다.')
    notes.append(f"온도 {data['temperature_c']:.1f} °C, 상대습도 {data['humidity_pct']:.1f} %입니다.")
    notes.append('※ 먼지의 많고 적음은 순간값 참고 설명이며 공식 24시간 평균 등급이 아닙니다.')
    return '\n  '.join(notes)

def zp_measurement_rows(data: dict, variant: str) -> list[tuple[str, str]]:
    """Names and formatted values for the GUI measurement panel."""
    gas_name = 'VOC' if variant == 'voc' else 'CH₂O' if variant == 'ch2o' else 'VOC/CH₂O'
    gas_value = f"{data['gas_raw']} 단계" if variant == 'voc' else f"{data['gas_raw']} µg/m³" if variant == 'ch2o' else f"{data['gas_raw']} (원시값)"
    rows = [('CO₂', f"{data['co2_ppm']} ppm"), (gas_name, gas_value), ('온도', f"{data['temperature_c']:.1f} °C"), ('습도', f"{data['humidity_pct']:.1f} %"), ('PM2.5', f"{data['pm2_5_ug_m3']} µg/m³")]
    for key, label in (('pm10_ug_m3', 'PM10'), ('pm1_0_ug_m3', 'PM1.0')):
        if key in data:
            rows.append((label, f'{data[key]} µg/m³'))
    return rows

def zc_checksum(data: bytes) -> int:
    """Two's complement of bytes after FF (the last byte is not included)."""
    return -sum(data[1:]) & 255

def zc_command(code: int, argument: int=0) -> bytes:
    prefix = bytes((255, 1, code, argument, 0, 0, 0, 0))
    return prefix + bytes((zc_checksum(prefix),))

@dataclass(frozen=True)
class zc_Reading:
    co_ppm: int
    h2s_ppm: int
    o2_percent: float
    ch4_lel_percent: int

def zc_describe_status(value: zc_Reading) -> str:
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
    return f'CO {co} ({value.co_ppm} ppm), H2S {h2s} ({value.h2s_ppm} ppm), O2 {o2} ({value.o2_percent:.1f} %vol), CH4 {ch4} ({value.ch4_lel_percent} %LEL). 판정은 ZCE04B 설명서의 경보 기준을 따릅니다.'

def zc_decode_frame(frame: bytes) -> zc_Reading:
    if len(frame) != 11 or frame[:2] != b'\xff\x86':
        raise ValueError('invalid frame header/length')
    if zc_checksum(frame[:-1]) != frame[-1]:
        raise ValueError('invalid frame checksum')
    values = [int.from_bytes(frame[i:i + 2], 'big') for i in (2, 4, 6, 8)]
    return zc_Reading(values[0], values[1], values[2] / 10, values[3])

class zc_FrameReader:
    """Recover complete frames across partial UART reads and noise."""

    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data: bytes) -> list[zc_Reading]:
        self.buffer.extend(data)
        readings = []
        while True:
            start = self.buffer.find(b'\xff\x86')
            if start < 0:
                self.buffer[:] = b'\xff' if self.buffer.endswith(b'\xff') else b''
                break
            if start:
                del self.buffer[:start]
            if len(self.buffer) < 11:
                break
            try:
                reading = zc_decode_frame(bytes(self.buffer[:11]))
            except ValueError:
                del self.buffer[0]
                continue
            readings.append(reading)
            del self.buffer[:11]
        return readings

SENSORS = ('ZEH100', 'ZPHS01C', 'ZCE04B')
DEFAULT_PORTS = ('/dev/ttyACM0', '/dev/ttyACM1', '/dev/ttyACM2')
FIELDS = {
    'ZEH100': ('CO', 'H₂', 'VOC', '온도', '연기 경보', '상태 바이트'),
    'ZPHS01C': ('CO₂', 'VOC', '온도', '습도', 'PM2.5', 'PM10', 'PM1.0'),
    'ZCE04B': ('CO', 'H₂S', 'O₂', 'CH₄'),
}


def display_sample(sensor, data, variant='voc'):
    if sensor == 'ZEH100':
        rows = [('CO', f"{data['co_ppm']} ppm"), ('H₂', f"{data['h2_ppm']} ppm"),
                ('VOC', f"{data['voc_ppm']} ppm"), ('온도', f"{data['temperature_c']} °C"),
                ('연기 경보', 'ON' if data['smoke_alarm'] else 'OFF'),
                ('상태 바이트', f"0x{data['status_byte']:02X}")]
        notes = []
        for key, title in (('alarms', '경보'), ('faults', '센서 고장'), ('out_of_range', '범위 초과')):
            if data[key]: notes.append(title + ': ' + ', '.join(data[key]))
        return rows, '\n'.join(notes) or '경보·고장 비트 없음', bool(notes)
    if sensor == 'ZPHS01C':
        rows = zp_measurement_rows(data, variant)
        # Maintain seven display slots even when an active frame omits PM10/PM1.
        values = dict(rows)
        gas = rows[1][0]
        rows = [(label, values.get(label, '—')) for label in
                ('CO₂', gas, '온도', '습도', 'PM2.5', 'PM10', 'PM1.0')]
        return rows, zp_describe_measurement(data, variant), False
    rows = [('CO', f'{data.co_ppm} ppm'), ('H₂S', f'{data.h2s_ppm} ppm'),
            ('O₂', f'{data.o2_percent:.1f} %vol'), ('CH₄', f'{data.ch4_lel_percent} %LEL')]
    warning = (data.co_ppm >= 75 or data.h2s_ppm >= 10 or data.o2_percent <= 18.5
               or data.o2_percent >= 23 or data.ch4_lel_percent >= 20)
    return rows, zc_describe_status(data), warning


def query_sensor(sensor, port, address, stop):
    if sensor == 'ZEH100':
        return zh_read_sample(port, address, 1.5, logging.getLogger('zeh100'))
    port.reset_input_buffer()
    port.write(bytes.fromhex('11 02 02 00 EB') if sensor == 'ZPHS01C' else zc_command(0x86))
    port.flush()
    deadline = time.monotonic() + 1.5
    buffer = bytearray()
    reader = zc_FrameReader()
    while time.monotonic() < deadline and not stop.is_set():
        chunk = port.read(min(max(port.in_waiting, 1), 256))
        if sensor == 'ZCE04B':
            frames = reader.feed(chunk)
            if frames: return frames[-1]
        else:
            buffer.extend(chunk)
            while buffer:
                if buffer[0] != 0x16:
                    del buffer[0]
                    continue
                if len(buffer) < 2: break
                length = buffer[1]
                if length not in zp_EXPECTED_LENGTHS.values():
                    del buffer[0]
                    continue
                if len(buffer) < length + 3: break
                frame = bytes(buffer[:length + 3])
                try:
                    return zp_parse_frame(frame)
                except ValueError:
                    del buffer[0]
    raise TimeoutError('응답 시간 초과: 포트·배선·전원을 확인하세요.')


class Monitor:
    def __init__(self, root, args, serial_module):
        self.root, self.args, self.serial = root, args, serial_module
        self.events = queue.Queue(maxsize=100)
        self.workers, self.stops, self.panels = {}, {}, {}
        self.closing = False
        self.started = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.snapshot = SnapshotStore(SENSORS)
        self.web_address = tk.StringVar(value='외부 웹 주소: 생성 대기')
        root.title('3종 센서 통합 모니터 — ZEH100 / ZPHS01C / ZCE04B')
        root.geometry('1280x850')
        root.minsize(1040, 740)
        style = ttk.Style(root)
        style.configure('Title.TLabel', font=('Noto Sans CJK KR', 18, 'bold'))
        style.configure('Value.TLabel', font=('Noto Sans CJK KR', 16, 'bold'))
        main = ttk.Frame(root, padding=14)
        main.pack(fill='both', expand=True)
        ttk.Label(main, text='3종 센서 실시간 모니터', style='Title.TLabel').pack(anchor='w')
        web_bar = ttk.Frame(main)
        web_bar.pack(fill='x', pady=(6, 2))
        ttk.Button(web_bar, text='외부 주소 복사', command=self.copy_web_address).pack(side='right', padx=(8, 0))
        web_label = ttk.Label(web_bar, textvariable=self.web_address,
                             foreground='#1558a6',
                             font=('Noto Sans CJK KR', 12, 'bold'),
                             wraplength=700, justify='left')
        web_label.pack(side='left', fill='x', expand=True)
        web_label.bind('<Configure>', lambda event: web_label.configure(
            wraplength=max(120, event.width - 8)))
        toolbar = ttk.Frame(main)
        toolbar.pack(fill='x', pady=10)
        ttk.Button(toolbar, text='포트 목록 새로고침', command=self.refresh_ports).pack(side='left')
        ttk.Button(toolbar, text='전체 연결', command=self.start_all).pack(side='left', padx=6)
        ttk.Button(toolbar, text='전체 중지', command=self.stop_all).pack(side='left')
        ttk.Label(toolbar, text='9600 bps · 8N1 · 측정 완료 후 1초 대기').pack(side='right')
        body = ttk.Frame(main)
        body.pack(fill='both', expand=True)
        for col, sensor in enumerate(SENSORS):
            body.columnconfigure(col, weight=1, uniform='sensor')
            box = ttk.LabelFrame(body, text=sensor, padding=12)
            box.grid(row=0, column=col, sticky='nsew', padx=4)
            panel = {}
            self.panels[sensor] = panel
            panel['port'] = tk.StringVar(value=getattr(args, sensor.lower() + '_port'))
            ttk.Label(box, text='시리얼 포트 (직접 입력 가능)').pack(anchor='w')
            panel['combo'] = ttk.Combobox(box, textvariable=panel['port'])
            panel['combo'].pack(fill='x', pady=5)
            options = ttk.Frame(box)
            options.pack(fill='x', pady=3)
            panel['option'] = tk.StringVar(value=str(args.address) if sensor == 'ZEH100' else args.variant)
            if sensor == 'ZEH100':
                ttk.Label(options, text='Modbus 주소').pack(side='left')
                ttk.Entry(options, textvariable=panel['option'], width=5).pack(side='left', padx=5)
            elif sensor == 'ZPHS01C':
                ttk.Label(options, text='가스 종류').pack(side='left')
                ttk.Combobox(options, textvariable=panel['option'], values=('voc', 'ch2o', 'raw'),
                             state='readonly', width=8).pack(side='left', padx=5)
            else:
                ttk.Label(options, text='O₂: %vol / CH₄: %LEL').pack(side='left')
            controls = ttk.Frame(box)
            controls.pack(fill='x', pady=6)
            panel['connect'] = ttk.Button(controls, text='연결', command=lambda s=sensor: self.start(s))
            panel['connect'].pack(side='left')
            ttk.Button(controls, text='중지', command=lambda s=sensor: self.stop(s)).pack(side='left', padx=5)
            # ZEH100_WARMUP_COUNTDOWN_V1
            panel['warmup_started'] = None
            if sensor == 'ZEH100':
                panel['warmup_text'] = tk.StringVar(value='예열 시간: 연결 대기')
                ttk.Label(box, textvariable=panel['warmup_text'],
                          foreground='#a45a00', font=('Noto Sans CJK KR', 11, 'bold'),
                          wraplength=300, justify='left').pack(fill='x', pady=(4, 2))
            values = ttk.Frame(box)
            values.pack(fill='x', pady=8)
            values.columnconfigure(1, weight=1)
            panel['labels'], panel['values'] = [], []
            for row, field in enumerate(FIELDS[sensor]):
                label = ttk.Label(values, text=field)
                label.grid(row=row, column=0, sticky='w', pady=7)
                value = ttk.Label(values, text='—', style='Value.TLabel')
                value.grid(row=row, column=1, sticky='e', pady=7)
                panel['labels'].append(label)
                panel['values'].append(value)
            panel['status'] = tk.StringVar(value='미연결')
            ttk.Label(box, textvariable=panel['status'], wraplength=340).pack(fill='x', pady=5)
            panel['last'] = tk.StringVar(value='마지막 수신: —')
            ttk.Label(box, textvariable=panel['last']).pack(anchor='w', pady=4)
            panel['note'] = tk.StringVar(value='측정값을 기다립니다.')
            panel['note_label'] = ttk.Label(box, textvariable=panel['note'], wraplength=330, justify='left')
            panel['note_label'].pack(fill='x', pady=10)
            panel['received'] = None
            panel['error'] = False
        body.rowconfigure(0, weight=1)
        ttk.Label(main, text='시작 시간: ' + self.started).pack(anchor='e', pady=(8, 0))
        self.refresh_ports()
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(100, self.drain)
        if args.autoconnect: root.after(300, self.start_all)

    def refresh_ports(self):
        ports = [p.device for p in self.serial.tools.list_ports.comports()]
        for panel in self.panels.values():
            panel['combo']['values'] = sorted(ports)

    def emit(self, sensor, kind, value):
        try: self.events.put_nowait((sensor, kind, value))
        except queue.Full: pass

    def start(self, sensor):
        if self.closing or (sensor in self.workers and self.workers[sensor].is_alive()): return
        panel = self.panels[sensor]
        if panel['connect'].instate(['disabled']): return
        path = panel['port'].get().strip()
        if not path:
            messagebox.showerror('포트 오류', '시리얼 포트를 입력하세요.', parent=self.root)
            return
        for other, thread in self.workers.items():
            if other != sensor and thread.is_alive() and os.path.realpath(self.panels[other]['active_path']) == os.path.realpath(path):
                messagebox.showerror('포트 중복', f'{other}에서 이미 사용하는 포트입니다.', parent=self.root)
                return
        try:
            address = int(panel['option'].get(), 0) if sensor == 'ZEH100' else self.args.address
            if not 1 <= address <= 253: raise ValueError()
        except ValueError:
            messagebox.showerror('주소 오류', 'Modbus 주소는 1~253으로 입력하세요.', parent=self.root)
            return
        variant = panel['option'].get() if sensor == 'ZPHS01C' else 'voc'
        panel['active_path'], panel['variant'] = path, variant
        self.snapshot.connecting(sensor, path, variant)
        panel['received'], panel['error'] = None, False
        panel['warmup_started'] = None
        if sensor == 'ZEH100':
            panel['warmup_text'].set('예열 시간: 시리얼 연결 대기')
        for value in panel['values']: value.configure(text='—', foreground='#182433')
        panel['note'].set('측정값을 기다립니다.')
        panel['last'].set('마지막 수신: —')
        panel['status'].set('연결 중…')
        panel['connect'].configure(state='disabled')
        panel['combo'].configure(state='disabled')
        stop = threading.Event()
        self.stops[sensor] = stop
        worker = threading.Thread(target=self.read_loop, args=(sensor, path, address, stop), daemon=True)
        self.workers[sensor] = worker
        worker.start()

    def read_loop(self, sensor, path, address, stop):
        try:
            with self.serial.Serial(path, 9600, bytesize=8, parity='N', stopbits=1,
                                    timeout=0.05, write_timeout=1, exclusive=True) as port:
                port.reset_input_buffer()
                if sensor == 'ZCE04B':
                    port.write(zc_command(0x78, 0x41))
                    port.flush()
                self.emit(sensor, 'status', '연결됨 · 첫 응답 대기 중')
                connected = time.monotonic()
                self.emit(sensor, 'connected_at', connected)
                while not stop.is_set():
                    try:
                        sample = query_sensor(sensor, port, address, stop)
                    except (zh_ProtocolError, TimeoutError, ValueError) as exc:
                        if not stop.is_set(): self.emit(sensor, 'error', str(exc))
                    else:
                        if not stop.is_set():
                            self.emit(sensor, 'sample', (sample, datetime.now().strftime('%H:%M:%S'),
                                                       time.monotonic(), connected))
                    stop.wait(1)
        except Exception as exc:
            self.emit(sensor, 'error', '연결 오류: ' + str(exc))
        finally:
            self.emit(sensor, 'done', None)

    def stop(self, sensor):
        if sensor in self.stops: self.stops[sensor].set()
        if sensor in self.workers and self.workers[sensor].is_alive():
            self.panels[sensor]['status'].set('중지 중…')

    def start_all(self):
        for sensor in SENSORS: self.start(sensor)

    def stop_all(self):
        for sensor in SENSORS: self.stop(sensor)

    def drain(self):
        for _ in range(100):
            try: sensor, kind, data = self.events.get_nowait()
            except queue.Empty: break
            panel = self.panels[sensor]
            if kind == 'sample':
                sample, stamp, received, connected = data
                rows, note, warning = display_sample(sensor, sample, panel.get('variant', 'voc'))
                if sensor == 'ZEH100' and received - connected < 180:
                    rows = [(name, '예열 중' if name == '온도' else text) for name, text in rows]
                for label, value, (name, text) in zip(panel['labels'], panel['values'], rows):
                    label.configure(text='[' + name + ']' if name.startswith('PM') else name)
                    value.configure(text=text, foreground='#182433')
                if sensor in ('ZEH100', 'ZPHS01C') and received - connected < 180:
                    note = f'참고 예열 중: 연결 후 {int(received - connected)}초 / 180초\n' + note
                self.snapshot.sample(sensor, sample, rows, note, warning, received, connected)
                panel['received'], panel['error'] = received, False
                panel['last'].set('마지막 수신: ' + stamp)
                panel['status'].set('수신 정상 · ' + panel['active_path'])
                panel['note'].set(note)
                panel['note_label'].configure(foreground='#bc2026' if warning else '#182433')
            elif kind == 'error':
                self.snapshot.state(sensor, 'error', str(data))
                panel['error'] = True
                panel['status'].set(data)
                panel['note'].set('현재 상태 판정 불가: 새 유효 데이터를 기다립니다.')
                panel['note_label'].configure(foreground='#bc2026')
                for value in panel['values']: value.configure(foreground='#888888')
            elif kind == 'connected_at':
                panel['warmup_started'] = data
            elif kind == 'status': panel['status'].set(data)
            elif kind == 'done':
                panel['warmup_started'] = None
                if sensor == 'ZEH100':
                    panel['warmup_text'].set('예열 타이머 중지')
                self.snapshot.finished(sensor)
                if not panel['error']: panel['status'].set('측정 중지')
                panel['connect'].configure(state='normal')
                panel['combo'].configure(state='normal')
                for value in panel['values']: value.configure(foreground='#888888')
                panel['note'].set('측정 중지됨. 표시된 값은 마지막 수신값입니다.')
        for sensor, panel in self.panels.items():
            if sensor == 'ZEH100' and panel.get('warmup_started') is not None:
                elapsed = max(0, int(time.monotonic() - panel['warmup_started']))
                remaining = max(0, 180 - elapsed)
                if remaining:
                    panel['warmup_text'].set(
                        f'WARM UP 남은 {remaining // 60:02d}:{remaining % 60:02d}\n'
                        f'연결 기준 · {min(elapsed, 180)} / 180초')
                else:
                    panel['warmup_text'].set('예열 대기 180초 경과\n연결 기준 · 온도 수신값 표시')
            received = panel['received']
            if received and time.monotonic() - received > 5 and not panel['error']:
                panel['error'] = True
                panel['note'].set('5초 이상 새 데이터 없음. 표시된 값은 이전 측정값입니다.')
                panel['note_label'].configure(foreground='#bc2026')
                for value in panel['values']: value.configure(foreground='#888888')
        if not self.closing:
            self.snapshot.publish()
            self.web_address.set(self.snapshot.tunnel_label())
            self.root.after(100, self.drain)

    def copy_web_address(self):
        url = self.snapshot.tunnel_url()
        if url:
            self.root.clipboard_clear()
            self.root.clipboard_append(url)

    def close(self):
        self.closing = True
        self.stop_all()
        def finish():
            if any(t.is_alive() for t in self.workers.values()): self.root.after(100, finish)
            else:
                self.snapshot.close()
                self.root.destroy()
        finish()


def main():
    parser = argparse.ArgumentParser(description='3종 센서 통합 GUI')
    for sensor, default in zip(SENSORS, DEFAULT_PORTS):
        parser.add_argument('--' + sensor.lower() + '-port', default=default)
    parser.add_argument('--address', type=int, default=1)
    parser.add_argument('--variant', choices=('voc', 'ch2o', 'raw'), default='voc')
    parser.add_argument('--autoconnect', action='store_true')
    args = parser.parse_args()
    embedded = bool(os.environ.get('ORANGEPI_DASH_PARENT'))
    if embedded:
        from orangepi_embed import create_tk
        root = create_tk()
    else:
        root = tk.Tk()
    try:
        import serial
        import serial.tools.list_ports
    except ImportError:
        root.withdraw()
        messagebox.showerror('패키지 필요', 'sudo apt install python3-serial python3-tk 명령으로 패키지를 설치하세요.')
        root.destroy()
        return
    monitor = Monitor(root, args, serial)
    if embedded:
        from orangepi_embed import attach_tk
        attach_tk(root, monitor, (1280, 850))
    root.mainloop()


if __name__ == '__main__':
    main()
