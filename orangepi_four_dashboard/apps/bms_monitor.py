#!/usr/bin/env python3
"""JBD BMS read-only Tk GUI. Ubuntu 22.04 / USB-RS485 / 9600 8N1.
Install: sudo apt install python3-serial python3-tk fonts-noto-cjk
Run: python3 bms_monitor.py --port /dev/ttyUSB0
Read-only JBDTools-style UI: PackInfo / Parameter / Calibration / Other functions.
DD A5 commands 03/04/05/FA/AA only; calibration is a local comparison tool.
"""
import argparse
import datetime as dt
import logging
import queue
import struct
import threading
import time

PROTECTIONS = [
    '셀 과전압', '셀 저전압', '팩 과전압', '팩 저전압',
    '충전 과온', '충전 저온', '방전 과온', '방전 저온',
    '충전 과전류', '방전 과전류', '단락', '검출 IC 오류',
    '소프트웨어 MOS 잠금', '충전 MOS 고장(V11)', '방전 MOS 고장(V11)', '예약 비트 15',
]
ALARMS = ['셀 고전압', '셀 저전압', '팩 고전압', '팩 저전압',
          '충전 고온', '충전 저온', '방전 고온', '방전 저온',
          '충전 과전류', '방전 과전류', '셀 전압 편차', '잔량 부족']


def read_request(command, payload=b''):
    if command not in (3, 4, 5, 0xAA, 0xFA):
        raise ValueError('허용되지 않은 읽기 명령')
    if command == 0xFA:
        if len(payload) != 3 or not 1 <= payload[2] <= 95:
            raise ValueError('FA 읽기에는 시작 주소와 레지스터 개수(1~95)가 필요합니다')
    elif payload:
        raise ValueError('이 명령은 요청 데이터를 사용하지 않습니다')
    body = bytes((command, len(payload))) + payload
    return b'\xDD\xA5' + body + struct.pack('>H', (-sum(body)) & 0xFFFF) + b'\x77'


class FrameParser:
    """Incremental decoder; resynchronize on noise, echo, invalid CRC/end byte."""
    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data):
        self.buffer.extend(data)
        result = []
        while self.buffer:
            start = self.buffer.find(b'\xDD')
            if start < 0:
                self.buffer.clear()
                break
            del self.buffer[:start]
            if len(self.buffer) < 4:
                break
            # Only receive responses to supported read commands. This also skips TX echoes.
            if self.buffer[1] not in (3, 4, 5, 0xFA, 0xAA):
                del self.buffer[0]
                continue
            length = self.buffer[3]
            size = length + 7
            if len(self.buffer) < size:
                break
            f = self.buffer[:size]
            crc = int.from_bytes(f[-3:-1], 'big')
            if f[-1] != 0x77 or crc != (-sum(f[2:-3])) & 0xFFFF:
                del self.buffer[0]
                continue
            result.append((f[1], f[2], bytes(f[4:-3])))
            del self.buffer[:size]
        return result


def decode_basic(payload):
    if len(payload) < 23:
        raise ValueError('기본 정보가 23바이트보다 짧습니다')
    n = payload[22]
    end = 23 + n * 2
    if len(payload) < end:
        raise ValueError('NTC 데이터가 잘렸습니다')
    u16 = lambda i: int.from_bytes(payload[i:i+2], 'big')
    scale = 0.1 if payload[20] & 0x80 else 0.01
    date = u16(10)
    try:
        date_text = dt.date(2000 + (date >> 9), (date >> 5) & 15, date & 31).isoformat()
    except ValueError:
        date_text = f'미설정/유효하지 않음 (0x{date:04X})'
    d = dict(voltage=u16(0) * 0.01,
             current=int.from_bytes(payload[2:4], 'big', signed=True) * scale,
             remaining=u16(4) * scale, nominal=u16(6) * scale,
             cycles=u16(8), date=date_text,
             balance=u16(12) | (u16(14) << 16), protection=u16(16),
             version=f'{payload[18] >> 4}.{payload[18] & 15}',
             soc=payload[19], fet=payload[20], cell_count=payload[21],
             temperatures=[(u16(i) - 2731) / 10 for i in range(23, end, 2)])
    # Optional V11 extension; absent fields remain absent. Units here are 10 mAh/mA.
    extra = payload[end:]
    if len(extra) >= 1:
        d['humidity'] = extra[0]
    if len(extra) >= 3:
        d['alarm'] = int.from_bytes(extra[1:3], 'big')
    if len(extra) >= 5:
        d['full_capacity'] = int.from_bytes(extra[3:5], 'big') * 0.01
    if len(extra) >= 7:
        d['extra_remaining'] = int.from_bytes(extra[5:7], 'big') * 0.01
    if len(extra) >= 9:
        d['balance_current'] = int.from_bytes(extra[7:9], 'big')
    return d


def decode_cells(payload):
    if not payload or len(payload) % 2:
        raise ValueError('셀 전압 길이가 잘못되었습니다')
    return [value / 1000 for value in struct.unpack('>' + 'H' * (len(payload)//2), payload)]


class JBDClient:
    def __init__(self, port, baud, timeout, stop, trace=None):
        import serial
        self.stop = stop
        self.trace = trace
        self.timeout = timeout
        self.serial = serial.Serial(port, baudrate=baud, bytesize=8, parity='N',
                                    stopbits=1, timeout=0.05, write_timeout=timeout,
                                    exclusive=True)

    def close(self):
        self.serial.close()

    def query(self, command, payload=b''):

        # First request can wake a sleeping BMS. Retry the same read command once.
        for attempt in range(2):
            if self.stop.is_set():
                raise InterruptedError('중지')
            self.serial.reset_input_buffer()
            parser = FrameParser()
            packet = read_request(command, payload)
            if self.trace:
                self.trace('TX', packet)
            logging.debug('TX %s', packet.hex(' '))
            self.serial.write(packet)
            deadline = time.monotonic() + self.timeout
            while time.monotonic() < deadline and not self.stop.is_set():
                data = self.serial.read(max(1, min(self.serial.in_waiting, 1024)))
                if data and self.trace:
                    self.trace('RX', data)
                if data:
                    logging.debug('RX %s', data.hex(' '))
                for cmd, status, payload in parser.feed(data):
                    if cmd != command:
                        continue
                    if status:
                        raise ValueError(f'명령 0x{command:02X}: BMS 오류 0x{status:02X}')
                    return payload
            if self.stop.wait(0.15):
                raise InterruptedError('중지')
        raise TimeoutError(f'명령 0x{command:02X} 응답 없음/유효한 프레임 없음')


def demo_snapshot():
    d = decode_basic(bytes.fromhex('17 00 00 00 02 D0 03 E8 00 00 20 78 00 00 00 00 00 00 10 48 03 0F 02 0B 76 0B 82'))
    d.update(voltage=57.6, current=-1.25, cell_count=15, model='DEMO - 실제 BMS 데이터 아님')
    return d, [3.840 + ((i % 5) - 2) * 0.001 for i in range(15)], ''

HISTORY_NAMES = ['단락', '충전 과전류', '방전 과전류', '셀 과전압', '셀 저전압',
                 '충전 과온', '충전 저온', '방전 과온', '방전 저온', '팩 과전압', '팩 저전압', '시스템 재시작']
FUNCTION_NAMES = ['SW_EN', 'LOAD_EN', 'BAL_EN', 'CHG_BAL', 'LED_EN', 'LED_NUM',
                  'FCC_LIMIT', 'RTC', 'CHG_HANDSHAKE', 'GPS_EN', 'BUZZER_EN', 'START_MODE', 'LARGE_UNIT']
PARAM_NAMES = [
    '정격 용량', '사이클 용량', '완충 셀 전압', '방전 종료 셀 전압', '시스템 소비 전류', '제조일', '시리얼 번호', '사이클 횟수',
    '충전 과온 보호', '충전 과온 해제', '충전 저온 보호', '충전 저온 해제',
    '방전 과온 보호', '방전 과온 해제', '방전 저온 보호', '방전 저온 해제',
    '팩 과전압 보호', '팩 과전압 해제', '팩 저전압 보호', '팩 저전압 해제',
    '셀 과전압 보호', '셀 과전압 해제', '셀 저전압 보호', '셀 저전압 해제',
    '충전 과전류 보호', '방전 과전류 보호', '밸런싱 시작 전압', '밸런싱 전압차', '검출 저항', '기능 설정', 'NTC 설정', '셀 직렬 수',
    '스위치 제어 시간', 'LED 동작 시간', 'SOC 80% 전압', 'SOC 60% 전압', 'SOC 40% 전압', 'SOC 20% 전압',
    '하드웨어 과전압', '하드웨어 저전압', '2차 과전류 설정', '단락 보호 설정', '하드웨어 과/저전압 지연', '단락 해제 지연',
    '충전 저온 지연', '충전 과온 지연', '방전 저온 지연', '방전 과온 지연', '팩 저전압 지연', '팩 과전압 지연',
    '셀 저전압 지연', '셀 과전압 지연', '충전 과전류 지연', '충전 과전류 해제 지연', '방전 과전류 지연', '방전 과전류 해제 지연',
]
EXT_NAMES = ['GPS 차단 전압', 'GPS 차단 지연', 'SOC 90% 전압', 'SOC 70% 전압', 'SOC 50% 전압',
             'SOC 30% 전압', 'SOC 10% 전압', 'SOC 100% 전압', '학습 용량', '용량 보정 간격', '정격 전압',
             '정격 전류', '최대 전력', '정격 충전 전압', '정격 방전 전류', '정격 충전 전류',
             '정격 방전 전력', '최소 인식 전류', '절전 시간']


def decode_parameters(payload, address, count):
    if len(payload) != 3 + 2 * count or int.from_bytes(payload[:2], 'big') != address or payload[2] != count:
        raise ValueError('FA 파라미터 응답의 주소/개수/길이가 요청과 다릅니다')
    return dict(zip(range(address, address + count), struct.unpack('>' + 'H' * count, payload[3:])))


def decode_history(payload):
    if len(payload) not in (22, 24):
        raise ValueError('보호 이력 응답은 22 또는 24바이트여야 합니다')
    return dict(zip(HISTORY_NAMES, struct.unpack('>' + 'H' * (len(payload)//2), payload)))


def parameter_value(address, value, regs):
    large = bool(regs.get(29, 0) & 0x1000)
    unit = 100 if large else 10
    if address in (0, 1, 112):
        return f'{value * unit} mAh'
    if 8 <= address <= 15:
        return f'{(value - 2731) / 10:.1f} °C'
    if 16 <= address <= 19:
        return f'{value * 10} mV'
    if address in (24, 25):
        signed = value if value < 32768 else value - 65536
        return f'{signed * unit} mA'
    if address == 28:
        scale = 0.01 if value & 0x8000 or large else 0.1
        return f'{(value & 0x7FFF) * scale:g} mΩ'
    if address in (29, 30, 40, 41, 42):
        return f'0x{value:04X}'  # IC-specific fields are kept raw rather than misinterpreted.
    if address == 5:
        try:
            return dt.date(2000 + (value >> 9), (value >> 5) & 15, value & 31).isoformat()
        except ValueError:
            return f'미설정 (0x{value:04X})'
    if address in (2, 3, 20, 21, 22, 23, 26, 27, 34, 35, 36, 37, 38, 39, 104, 106, 107, 108, 109, 110, 111):
        return f'{value} mV'
    if address in (32, 33, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 105, 113, 122):
        return f'{value} s'
    if address in (114, 117):
        return f'{value / 10:g} V'
    if address in (115, 118, 119):
        return f'{value} A'
    if address in (116, 120):
        return f'{value} W'
    if address in (4, 121):
        return f'{value} mA'
    return str(value)

class Monitor:
    def __init__(self, root, args):
        import tkinter as tk
        from tkinter import ttk, font as tkfont
        families = set(tkfont.families(root))
        self.font_family = next((f for f in ('Noto Sans CJK KR', 'Noto Sans CJK SC', 'NanumGothic') if f in families), tkfont.nametofont('TkDefaultFont').actual('family'))
        self.tk, self.ttk, self.root, self.args = tk, ttk, root, args
        self.events, self.requests = queue.Queue(), queue.Queue()
        self.stop = threading.Event()
        self.worker = None
        self.closing = False
        self.last = None
        self.values, self.references, self.measured, self.deviations = {}, {}, {}, {}
        root.title('JBD BMS Monitor · OrangePi 5 Plus' + (' [DEMO]' if args.demo else ''))
        root.geometry('1220x820')
        root.minsize(1130, 760)
        root.configure(bg='#e7edf7')
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('.', font=(self.font_family, 9), background='#e7edf7')
        style.configure('TLabel', background='#e7edf7')
        style.configure('TLabelframe.Label', foreground='#17365d', font=(self.font_family, 10, 'bold'))
        style.configure('TNotebook.Tab', padding=(16, 7))
        style.map('TNotebook.Tab', background=[('selected', '#d0def4')])
        style.configure('Treeview', rowheight=25, background='white', fieldbackground='white')
        style.configure('Treeview.Heading', background='#d0def4', font=(self.font_family, 9, 'bold'))
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)
        top = ttk.Frame(root, padding=12)
        top.grid(row=0, column=0, sticky='ew')
        ttk.Label(top, text='JBD BMS', font=(self.font_family, 16, 'bold'), foreground='#17365d').pack(side='left', padx=(0, 20))
        ttk.Label(top, text='ComPort').pack(side='left')
        self.port = tk.StringVar(value=args.port)
        self.port_widget = ttk.Entry(top, textvariable=self.port, width=20)
        self.port_widget.pack(side='left', padx=6)
        self.baud = tk.StringVar(value=str(args.baud))
        self.baud_widget = ttk.Combobox(top, textvariable=self.baud, width=8, values=('9600', '19200', '38400', '57600', '115200'))
        self.baud_widget.pack(side='left', padx=6)
        self.connect = ttk.Button(top, text='Start / 연결', command=self.start)
        self.connect.pack(side='left', padx=6)
        self.disconnect = ttk.Button(top, text='Stop / 해제', command=self.disconnect_now, state='disabled')
        self.disconnect.pack(side='left', padx=6)
        ttk.Label(top, text='8N1 · 읽기 전용', foreground='#17365d').pack(side='right')
        self.status = tk.Label(root, text='연결 준비', bg='#e7edf7', fg='#555555', anchor='w',
                               justify='left', wraplength=1180, padx=12, pady=5, font=(self.font_family, 10, 'bold'))
        self.status.grid(row=1, column=0, sticky='ew')
        self.notebook = ttk.Notebook(root)
        self.notebook.grid(row=2, column=0, sticky='nsew', padx=10, pady=6)
        self.tabs = {}
        for title in ('PackInfo', 'Parameter', 'Calibration', 'Other functions'):
            tab = ttk.Frame(self.notebook, padding=10)
            self.notebook.add(tab, text=title)
            self.tabs[title] = tab
        self.build_pack(self.tabs['PackInfo'])
        self.build_parameter(self.tabs['Parameter'])
        self.build_calibration(self.tabs['Calibration'])
        self.build_other(self.tabs['Other functions'])
        self.summary = tk.Label(root, text='보호 상태: 수신 대기', bg='#e7edf7', fg='#555555',
                                anchor='w', justify='left', wraplength=1180, padx=12, font=(self.font_family, 9))
        self.summary.grid(row=3, column=0, sticky='ew', pady=4)
        bottom = ttk.Frame(root, padding=(12, 3, 12, 8))
        bottom.grid(row=4, column=0, sticky='ew')
        self.updated = tk.StringVar(value='최종 수신: —')
        ttk.Label(bottom, textvariable=self.updated).pack(side='left')
        ttk.Label(bottom, text='시작: ' + dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')).pack(side='right')
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(100, self.drain)
        root.after(250, self.start)

    def box(self, parent, title):
        return self.ttk.LabelFrame(parent, text=title, padding=8)

    def tree(self, parent, columns, widths=None, height=8):
        frame = self.ttk.Frame(parent)
        frame.pack(fill='both', expand=True)
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        tree = self.ttk.Treeview(frame, columns=columns, show='headings', height=height)
        for i, name in enumerate(columns):
            tree.heading(name, text=name)
            tree.column(name, width=(widths[i] if widths else 100), minwidth=45, anchor='center')
        scroll = self.ttk.Scrollbar(frame, command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.grid(row=0, column=0, sticky='nsew')
        scroll.grid(row=0, column=1, sticky='ns')
        tree.tag_configure('active', foreground='#c62828')
        tree.tag_configure('normal', foreground='#18743a')
        tree.tag_configure('unknown', foreground='#777777')
        return tree

    def fields(self, parent, labels, start=0):
        parent.columnconfigure(1, weight=1)
        for row, (key, title) in enumerate(labels, start):
            self.ttk.Label(parent, text=title).grid(row=row, column=0, sticky='w', pady=5)
            value = self.tk.StringVar(value='—')
            self.values[key] = value
            self.ttk.Label(parent, textvariable=value, background='white', anchor='center', padding=(6, 3),
                           wraplength=200).grid(row=row, column=1, sticky='ew', padx=(8, 0), pady=5)

    def build_pack(self, tab):
        tab.rowconfigure(0, weight=1)
        for i, weight in enumerate((4, 3, 2, 3)):
            tab.columnconfigure(i, weight=weight)
        cells = self.box(tab, '셀 전압 · Balance · NTC')
        cells.grid(row=0, column=0, sticky='nsew', padx=(0, 8))
        self.cells = self.tree(cells, ('NO.', 'Voltage (V)', 'Balance', 'Temp (°C)'), (50, 110, 80, 90))
        self.cell_note = self.tk.StringVar(value='수신 대기')
        self.ttk.Label(cells, textvariable=self.cell_note, wraplength=340).pack(anchor='w', pady=(6, 0))
        middle = self.box(tab, 'Pack information')
        middle.grid(row=0, column=1, sticky='nsew', padx=(0, 8))
        self.fields(middle, [('voltage', 'Voltage'), ('current', 'Current'), ('avg_cell', 'Avg Cell'),
                            ('max_cell', 'Max Cell'), ('min_cell', 'Min Cell'), ('diff', 'Diff'),
                            ('cycles', 'CycleCount'), ('nominal', 'NominalCap'), ('full_capacity', 'FCC'),
                            ('remaining', 'RemainCap'), ('version', 'Version'), ('date', 'Date')])
        meter = self.box(tab, 'SOC / MOS')
        meter.grid(row=0, column=2, sticky='nsew', padx=(0, 8))
        self.fields(meter, [('chg_mos', 'CHG_FET'), ('dsg_mos', 'DSG_FET'), ('soc', 'SOC'),
                           ('mode', '상태'), ('power', '전력')])
        self.battery = self.tk.Canvas(meter, width=145, height=250, bg='#e7edf7', highlightthickness=0)
        self.battery.grid(row=5, column=0, columnspan=2, pady=15)
        self.paint_battery(None)
        flags = self.box(tab, 'Protection / Alarm')
        flags.grid(row=0, column=3, sticky='nsew')
        self.flags = self.tree(flags, ('항목', '상태'), (170, 65))
        self.hardware = self.tk.StringVar(value='HardwareInfo: —')
        self.ttk.Label(tab, textvariable=self.hardware, wraplength=1100).grid(row=1, column=0, columnspan=4, sticky='w', pady=8)

    def paint_battery(self, soc):
        c = self.battery
        c.delete('all')
        c.create_rectangle(57, 10, 92, 23, fill='#697990', outline='')
        c.create_rectangle(23, 23, 126, 225, fill='#f8fbff', outline='#697990', width=3)
        if soc is not None:
            clipped = min(100, max(0, soc))
            color = '#24b95a' if clipped > 30 else '#efb930' if clipped > 15 else '#e05252'
            c.create_rectangle(27, 221 - 194*clipped/100, 122, 221, fill=color, outline='')
        c.create_text(75, 125, text='—' if soc is None else f'{soc}%', font=(self.font_family, 22, 'bold'), fill='#17365d')

    def build_parameter(self, tab):
        bar = self.ttk.Frame(tab)
        bar.pack(fill='x', pady=(0, 8))
        self.param_button = self.ttk.Button(bar, text='Read / 파라미터 읽기', command=lambda: self.request('parameters'), state='disabled')
        self.param_button.pack(side='left')
        self.param_status = self.tk.StringVar(value='읽기 버튼을 누르면 BMS의 V11 FA 파라미터를 조회합니다.')
        self.ttk.Label(bar, textvariable=self.param_status, wraplength=870).pack(side='left', padx=12)
        notebook = self.ttk.Notebook(tab)
        notebook.pack(fill='both', expand=True)
        overview = self.ttk.Frame(notebook, padding=8)
        raw = self.ttk.Frame(notebook, padding=8)
        notebook.add(overview, text='설정 요약')
        notebook.add(raw, text='전체 레지스터 / 장치 정보')
        overview.rowconfigure(0, weight=1)
        for i in range(3):
            overview.columnconfigure(i, weight=1)
        protection = self.box(overview, 'Basic protected parameter')
        protection.grid(row=0, column=0, sticky='nsew', padx=(0, 8))
        self.protection_params = self.tree(protection, ('항목', '보호값', '해제값', '지연'), (95, 90, 90, 60))
        center = self.ttk.Frame(overview)
        center.grid(row=0, column=1, sticky='nsew', padx=(0, 8))
        center.columnconfigure(0, weight=1)
        center.rowconfigure(0, weight=3)
        center.rowconfigure(1, weight=2)
        functions = self.box(center, 'Function / NTC configuration')
        functions.grid(row=0, column=0, sticky='nsew', pady=(0, 8))
        self.functions = self.tree(functions, ('기능', '설정'), (185, 100), height=7)
        balanced = self.box(center, 'Balanced / Advanced protection')
        balanced.grid(row=1, column=0, sticky='nsew')
        self.balance_params = self.tree(balanced, ('항목', '값'), (185, 100), height=5)
        capacity = self.box(overview, 'Capacity / SOC configuration')
        capacity.grid(row=0, column=2, sticky='nsew')
        self.capacity_params = self.tree(capacity, ('항목', '값'), (175, 110))
        self.parameter_raw = self.tree(raw, ('주소', '항목', '값', 'RAW HEX'), (100, 340, 220, 120))
        self.ttk.Label(tab, text='V4 장치가 FA 명령을 지원하지 않으면 미지원으로 표시됩니다. IC별 해석이 필요한 하드웨어 설정은 HEX로 표시합니다.',
                       wraplength=1100).pack(anchor='w', pady=(8, 0))

    def build_calibration(self, tab):
        self.ttk.Label(tab, text='Voltage / Temperature comparison · 기준값을 입력해 측정 오차를 확인합니다 (BMS 교정값을 변경하지 않음).',
                       wraplength=1100).pack(anchor='w', pady=(0, 10))
        grid = self.ttk.Frame(tab)
        grid.pack(fill='both', expand=True)
        grid.rowconfigure(0, weight=1)
        for col in range(5):
            grid.columnconfigure(col, weight=1)
            title = f'Cell {col*8+1}–{col*8+8} (mV)' if col < 4 else 'NTC 1–8 (°C)'
            box = self.box(grid, title)
            box.grid(row=0, column=col, sticky='nsew', padx=(0, 6))
            for j, title in enumerate(('NO.', '측정', '기준', '오차')):
                self.ttk.Label(box, text=title).grid(row=0, column=j, padx=2, pady=6)
            kind = 'cell' if col < 4 else 'ntc'
            for j in range(8):
                index = col*8+j if col < 4 else j
                key = kind, index
                self.ttk.Label(box, text=str(index+1)).grid(row=j+1, column=0, pady=9)
                self.measured[key] = self.tk.StringVar(value='—')
                self.references[key] = self.tk.StringVar(value='')
                self.deviations[key] = self.tk.StringVar(value='—')
                self.ttk.Label(box, textvariable=self.measured[key], width=6, anchor='center').grid(row=j+1, column=1)
                self.ttk.Entry(box, textvariable=self.references[key], width=6).grid(row=j+1, column=2, padx=2)
                self.ttk.Label(box, textvariable=self.deviations[key], width=7, anchor='center').grid(row=j+1, column=3)
        current = self.box(tab, 'Current comparison (A)')
        current.pack(fill='x', pady=(12, 8))
        self.ttk.Label(current, text='측정 전류:').pack(side='left')
        self.measured['current'] = self.tk.StringVar(value='—')
        self.ttk.Label(current, textvariable=self.measured['current'], width=12).pack(side='left')
        self.ttk.Label(current, text='기준 전류:').pack(side='left')
        self.references['current'] = self.tk.StringVar(value='')
        self.ttk.Entry(current, textvariable=self.references['current'], width=12).pack(side='left', padx=6)
        self.deviations['current'] = self.tk.StringVar(value='—')
        self.ttk.Label(current, textvariable=self.deviations['current'], width=18).pack(side='left', padx=8)
        self.ttk.Button(current, text='Compare / 오차 계산', command=self.compare).pack(side='right')
        self.ttk.Label(tab, text='오차 = BMS 측정값 − 입력 기준값. 연결 해제 시 표시값은 마지막 수신 데이터입니다.').pack(anchor='w')

    def build_other(self, tab):
        tab.rowconfigure(1, weight=1)
        tab.columnconfigure(0, weight=1)
        tab.columnconfigure(1, weight=2)
        bar = self.ttk.Frame(tab)
        bar.grid(row=0, column=0, columnspan=2, sticky='ew', pady=(0, 8))
        self.history_button = self.ttk.Button(bar, text='Read / 보호 이력 읽기', command=lambda: self.request('history'), state='disabled')
        self.history_button.pack(side='left')
        self.history_status = self.tk.StringVar(value='보호 이력: 미조회')
        self.ttk.Label(bar, textvariable=self.history_status).pack(side='left', padx=12)
        self.ttk.Button(bar, text='로그 저장', command=self.save_log).pack(side='right')
        self.ttk.Button(bar, text='로그 지우기', command=lambda: self.log.delete('1.0', 'end')).pack(side='right', padx=6)
        counts = self.box(tab, 'Protection Count')
        counts.grid(row=1, column=0, sticky='nsew', padx=(0, 10))
        self.history_tree = self.tree(counts, ('보호 항목', '횟수'), (180, 80))
        diagnostics = self.box(tab, 'TX / RX · JBD protocol')
        diagnostics.grid(row=1, column=1, sticky='nsew')
        self.log = self.tk.Text(diagnostics, width=70, height=15, font=('DejaVu Sans Mono', 9), wrap='char')
        scroll = self.ttk.Scrollbar(diagnostics, command=self.log.yview)
        self.log.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        self.log.pack(fill='both', expand=True)
        self.ttk.Label(tab, text='조회 명령: 03 / 04 / 05 / FA / AA · MOS 제어, 강제 밸런싱, 설정 쓰기, 펌웨어 업데이트는 포함하지 않습니다.',
                       wraplength=1100).grid(row=2, column=0, columnspan=2, sticky='w', pady=10)

    def set_status(self, text, color='#555555'):
        self.status.configure(text=text, fg=color)

    def log_line(self, text):
        self.log.insert('end', dt.datetime.now().strftime('%H:%M:%S') + ' ' + text + '\n')
        if int(self.log.index('end-1c').split('.')[0]) > 800:
            self.log.delete('1.0', '101.0')
        self.log.see('end')

    def request(self, kind):
        if not self.worker or not self.worker.is_alive() or self.stop.is_set():
            return
        button = self.param_button if kind == 'parameters' else self.history_button
        button.configure(state='disabled')
        target = self.param_status if kind == 'parameters' else self.history_status
        target.set('읽기 대기 / 조회 중…')
        self.requests.put(kind)

    def start(self):
        if self.closing or (self.worker and self.worker.is_alive()):
            return
        try:
            baud = int(self.baud.get())
            if baud <= 0 or not self.port.get().strip():
                raise ValueError()
        except ValueError:
            self.set_status('포트와 통신 속도를 확인하세요', '#c62828')
            return
        for q in (self.events, self.requests):
            while not q.empty():
                q.get_nowait()
        self.stop = threading.Event()
        self.last = None
        for tree in (self.cells, self.flags, self.protection_params, self.functions, self.balance_params,
                     self.capacity_params, self.parameter_raw, self.history_tree):
            tree.delete(*tree.get_children())
        for value in self.values.values():
            value.set('—')
        for value in list(self.measured.values()) + list(self.deviations.values()):
            value.set('—')
        self.paint_battery(None)
        self.cell_note.set('수신 대기')
        self.hardware.set('HardwareInfo: —')
        self.summary.configure(text='보호 상태: 수신 대기', fg='#555555')
        self.param_status.set('미조회 — Read 버튼으로 설정값을 읽으세요.')
        self.history_status.set('보호 이력: 미조회')
        self.updated.set('최종 수신: —')
        self.connect.configure(state='disabled')
        self.disconnect.configure(state='normal')
        self.param_button.configure(state='normal')
        self.history_button.configure(state='normal')
        self.port_widget.configure(state='disabled')
        self.baud_widget.configure(state='disabled')
        self.set_status('연결 및 BMS 응답 확인 중…')
        self.worker = threading.Thread(target=self.poll, args=(self.port.get().strip(), baud, self.stop), daemon=True)
        self.worker.start()

    def poll(self, port, baud, stop):
        client = None
        model = '미지원/미확인'
        try:
            if not self.args.demo:
                client = JBDClient(port, baud, self.args.timeout, stop,
                                   trace=lambda kind, data: self.events.put(('trace', f'{kind} {data.hex(" ").upper()}')))
            while not stop.is_set():
                started = time.monotonic()
                try:
                    if self.args.demo:
                        data, cells, warning = demo_snapshot()
                    else:
                        data = decode_basic(client.query(3))
                        warning, cells = '', []
                        try:
                            cells = decode_cells(client.query(4))
                            if len(cells) != data['cell_count']:
                                warning = f'셀 수 불일치: 기본 {data["cell_count"]} / 응답 {len(cells)}'
                        except (ValueError, TimeoutError) as exc:
                            warning = f'셀 전압 수신 실패: {exc}'
                        if model == '미지원/미확인':
                            try:
                                model = client.query(5).decode('ascii', errors='replace').rstrip('\x00') or '이름 없음'
                            except (ValueError, TimeoutError):
                                model = '모델명 읽기 미지원/응답 없음'
                        data['model'] = model
                    self.events.put(('data', (data, cells, warning, dt.datetime.now())))
                except (ValueError, TimeoutError) as exc:
                    self.events.put(('error', str(exc)))
                try:
                    kind = self.requests.get_nowait()
                except queue.Empty:
                    kind = None
                if kind and not stop.is_set():
                    self.process_request(client, kind, stop)
                stop.wait(max(0.05, self.args.interval - (time.monotonic() - started)))
        except InterruptedError:
            pass
        except Exception as exc:
            logging.exception('BMS 통신 중단')
            self.events.put(('error', f'{exc} | 포트·권한·USB 연결 확인 후 다시 연결하세요'))
        finally:
            if client:
                client.close()
            self.events.put(('stopped', None))

    def process_request(self, client, kind, stop):
        try:
            if self.args.demo:
                self.events.put(('request_error', (kind, '데모에서는 실제 설정·이력을 읽지 않습니다.')))
            elif kind == 'history':
                self.events.put(('history', decode_history(client.query(0xAA))))
            else:
                regs, errors = {}, []
                # Basic and extended groups are independently decoded; preserve partial results.
                for address, count in ((0, 56), (104, 19), (56, 48)):
                    if stop.is_set():
                        raise InterruptedError('중지')
                    try:
                        payload = client.query(0xFA, struct.pack('>HB', address, count))
                        regs.update(decode_parameters(payload, address, count))
                    except (ValueError, TimeoutError) as exc:
                        errors.append(f'{address}~{address+count-1}: {exc}')
                        if address == 0:
                            break
                self.events.put(('parameters', (regs, errors)))
        except (ValueError, TimeoutError) as exc:
            self.events.put(('request_error', (kind, str(exc))))

    def disconnect_now(self):
        self.stop.set()
        for button in (self.disconnect, self.param_button, self.history_button):
            button.configure(state='disabled')
        self.set_status('연결 해제 중 — 표시값은 이전 데이터입니다', '#b36b00')

    def close(self):
        self.closing = True
        self.stop.set()
        self.wait_close()

    def wait_close(self):
        if self.worker and self.worker.is_alive():
            self.root.after(100, self.wait_close)
        else:
            self.root.destroy()

    def drain(self):
        for _ in range(300):
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == 'trace':
                self.log_line(payload)
            elif kind == 'data' and not self.stop.is_set():
                self.show_data(*payload)
            elif kind == 'error':
                self.log_line('ERROR ' + payload)
                self.set_status('통신 오류 — 표시값은 이전 데이터입니다 | ' + payload, '#c62828')
            elif kind == 'parameters':
                self.show_parameters(*payload)
                self.param_button.configure(state='disabled' if self.stop.is_set() else 'normal')
            elif kind == 'history':
                self.history_tree.delete(*self.history_tree.get_children())
                for name in HISTORY_NAMES:
                    self.history_tree.insert('', 'end', values=(name, payload.get(name, '미지원')))
                self.history_status.set('보호 이력 수신: ' + dt.datetime.now().strftime('%H:%M:%S'))
                self.history_button.configure(state='disabled' if self.stop.is_set() else 'normal')
            elif kind == 'request_error':
                action, error = payload
                target = self.param_status if action == 'parameters' else self.history_status
                button = self.param_button if action == 'parameters' else self.history_button
                target.set('조회 실패/미지원: ' + error)
                button.configure(state='disabled' if self.stop.is_set() else 'normal')
                self.log_line('QUERY ' + error)
            elif kind == 'stopped':
                self.connect.configure(state='normal')
                for button in (self.disconnect, self.param_button, self.history_button):
                    button.configure(state='disabled')
                self.port_widget.configure(state='normal')
                self.baud_widget.configure(state='normal')
                if self.stop.is_set():
                    self.set_status('연결 해제 — 표시값은 이전 데이터입니다', '#b36b00')
        if not self.closing:
            self.root.after(100, self.drain)

    def show_data(self, d, cells, warning, stamp):
        self.last = d, cells
        current, fet = d['current'], d['fet']
        v = dict(voltage=f'{d["voltage"]:.2f} V', current=f'{current:+.2f} A',
                 power=f'{d["voltage"]*current:+.2f} W', soc=f'{d["soc"]} %',
                 remaining=f'{d["remaining"]*1000:.0f} mAh', nominal=f'{d["nominal"]*1000:.0f} mAh',
                 full_capacity=f'{d["full_capacity"]*1000:.0f} mAh' if 'full_capacity' in d else '미수신',
                 cycles=str(d['cycles']), version=d['version'], date=d['date'],
                 chg_mos='ON' if fet & 1 else 'OFF', dsg_mos='ON' if fet & 2 else 'OFF',
                 mode='충전' if current > 0 else '방전' if current < 0 else '대기',
                 avg_cell=f'{sum(cells)/len(cells):.3f} V' if cells else '—',
                 max_cell=f'{max(cells):.3f} V' if cells else '—',
                 min_cell=f'{min(cells):.3f} V' if cells else '—',
                 diff=f'{(max(cells)-min(cells))*1000:.0f} mV' if cells else '—')
        for key, value in v.items():
            self.values[key].set(value)
        self.paint_battery(d['soc'])
        self.cells.delete(*self.cells.get_children())
        for i in range(max(len(cells), len(d['temperatures']))):
            bal = ('ON' if d['balance'] & (1 << i) else 'OFF') if i < min(len(cells), 32) else '—'
            temp = f'NTC{i+1}: {d["temperatures"][i]:.1f}' if i < len(d['temperatures']) else '—'
            self.cells.insert('', 'end', values=(i+1, f'{cells[i]:.3f}' if i < len(cells) else '—', bal, temp))
        self.cell_note.set(f'{d["cell_count"]}S · NTC {len(d["temperatures"])}개. NTC 번호는 센서 번호이며 같은 행의 셀 온도를 의미하지 않습니다.')
        self.flags.delete(*self.flags.get_children())
        for prefix, names, mask in [('P', PROTECTIONS, d['protection']), ('A', ALARMS, d.get('alarm'))]:
            for i, name in enumerate(names):
                active = mask is not None and bool(mask & (1 << i))
                tag = 'unknown' if mask is None else 'active' if active else 'normal'
                self.flags.insert('', 'end', values=(f'{prefix}: {name}', '미수신' if mask is None else '활성' if active else '—'), tags=(tag,))
        active = [name for i, name in enumerate(PROTECTIONS) if d['protection'] & (1 << i)]
        self.summary.configure(text='보호: ' + (', '.join(active) or '활성 플래그 없음'), fg='#c62828' if active else '#18743a')
        extra = [f'{name}: {d[key]:g}{unit}' for key, name, unit in
                 [('humidity', '습도', '%'), ('extra_remaining', '확장 잔량', ' Ah'), ('balance_current', '밸런싱 전류', ' mA')] if key in d]
        self.hardware.set(f'HardwareInfo: {d["model"]} | FET 0x{fet:02X}' + (' | ' + ' / '.join(extra) if extra else ''))
        self.compare()
        self.updated.set('최종 수신: ' + stamp.strftime('%Y-%m-%d %H:%M:%S'))
        text = 'DEMO — 실제 BMS 데이터 아님' if self.args.demo else '연결됨 · PackInfo 수신 정상'
        self.set_status(text + (' | ' + warning if warning else ''), '#b36b00' if warning or self.args.demo else '#18743a')

    def compare(self):
        if not self.last:
            return
        d, cells = self.last
        for key in self.measured:
            if key == 'current':
                actual = d['current']
            else:
                kind, index = key
                array = cells if kind == 'cell' else d['temperatures']
                actual = array[index] * (1000 if kind == 'cell' else 1) if index < len(array) else None
            self.measured[key].set('—' if actual is None else f'{actual:.2f}' if key == 'current' else f'{actual:.0f}' if key[0] == 'cell' else f'{actual:.1f}')
            try:
                reference = float(self.references[key].get())
                if not (-1e9 < reference < 1e9):
                    raise ValueError()
                text = f'{actual-reference:+.2f}' if actual is not None else '—'
            except ValueError:
                text = '—'
            self.deviations[key].set(text)

    def show_parameters(self, regs, errors):
        for tree in (self.protection_params, self.functions, self.balance_params, self.capacity_params, self.parameter_raw):
            tree.delete(*tree.get_children())
        value = lambda addr: parameter_value(addr, regs[addr], regs) if addr in regs else '미수신'
        for name, trip, release, delay in [('Cell OVP', 20, 21, 51), ('Cell UVP', 22, 23, 50),
                                          ('Pack OVP', 16, 17, 49), ('Pack UVP', 18, 19, 48),
                                          ('CHG OTP', 8, 9, 45), ('CHG UTP', 10, 11, 44),
                                          ('DSG OTP', 12, 13, 47), ('DSG UTP', 14, 15, 46),
                                          ('CHG OCP', 24, None, 52), ('DSG OCP', 25, None, 54)]:
            self.protection_params.insert('', 'end', values=(name, value(trip), value(release) if release is not None else '—', value(delay)))
        for bit, name in enumerate(FUNCTION_NAMES):
            state = '미수신' if 29 not in regs else 'ON' if regs[29] & (1 << bit) else 'OFF'
            self.functions.insert('', 'end', values=(name, state))
        for bit in range(8):
            state = '미수신' if 30 not in regs else 'ON' if regs[30] & (1 << bit) else 'OFF'
            self.functions.insert('', 'end', values=(f'NTC{bit+1}', state))
        for addr in (26, 27, 28, 31, 38, 39, 40, 41, 42, 43, 53, 55):
            self.balance_params.insert('', 'end', values=(PARAM_NAMES[addr], value(addr)))
        for addr in (0, 1, 2, 3, 4, 32, 33, 111, 106, 34, 107, 35, 108, 36, 109, 37, 110):
            name = PARAM_NAMES[addr] if addr < 56 else EXT_NAMES[addr-104]
            self.capacity_params.insert('', 'end', values=(name, value(addr)))
        for addr in list(range(56)) + list(range(104, 123)):
            name = PARAM_NAMES[addr] if addr < 56 else EXT_NAMES[addr-104]
            self.parameter_raw.insert('', 'end', values=(f'{addr} / 0x{addr:04X}', name, value(addr), f'{regs[addr]:04X}' if addr in regs else '—'))
        for address, name in ((56, '제조사'), (72, 'BMS 코드'), (88, '바코드')):
            if all(i in regs for i in range(address, address+16)):
                data = b''.join(struct.pack('>H', regs[i]) for i in range(address, address+16))
                length = data[0]
                text = data[1:1+length].decode('ascii', errors='replace') if length <= 31 else '유효하지 않은 길이'
            else:
                text = '미수신'
            self.parameter_raw.insert('', 'end', values=(address, name, text, ''))
        stamp = dt.datetime.now().strftime('%H:%M:%S')
        self.param_status.set(f'{stamp} · {len(regs)}개 레지스터 수신' + (' · 일부/전체 미지원: 로그 참조' if errors else ''))
        for error in errors:
            self.log_line('PARAM ' + error)

    def save_log(self):
        from tkinter import filedialog, messagebox
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension='.log', initialfile='bms_communication.log')
        if path:
            try:
                with open(path, 'w', encoding='utf-8') as out:
                    out.write(self.log.get('1.0', 'end-1c'))
            except OSError as exc:
                messagebox.showerror('로그 저장 실패', str(exc), parent=self.root)


def main():
    parser = argparse.ArgumentParser(description='JBD BMS USB-RS485 윈도우 모니터 (읽기 전용)')
    parser.add_argument('--port', default='/dev/ttyUSB0')
    parser.add_argument('--baud', type=int, default=9600)
    parser.add_argument('--interval', type=float, default=1.0, help='갱신 간격(초)')
    parser.add_argument('--timeout', type=float, default=1.0, help='명령 응답 제한시간(초), 1회 재시도')
    parser.add_argument('--demo', action='store_true', help='장치 연결 없이 예제 데이터 표시')
    parser.add_argument('--debug-log', metavar='FILE', help='TX/RX HEX 및 오류 기록 파일')
    args = parser.parse_args()
    if args.interval <= 0 or args.timeout <= 0 or args.baud <= 0:
        parser.error('interval, timeout, baud는 양수여야 합니다')
    if args.debug_log:
        logging.basicConfig(filename=args.debug_log, level=logging.DEBUG,
                            format='%(asctime)s %(levelname)s %(message)s')
    else:
        logging.basicConfig(level=logging.CRITICAL)
    import tkinter as tk
    from tkinter import messagebox
    try:
        root = __import__('orangepi_embed').create_tk()
    except tk.TclError as exc:
        raise SystemExit(f'GUI를 열 수 없습니다: {exc}\nUbuntu 바탕화면의 터미널에서 실행하세요. SSH에서는 X11 전달이 필요합니다.')
    if not args.demo:
        try:
            import serial
        except ImportError:
            messagebox.showerror('필수 패키지 없음', 'sudo apt install python3-serial python3-tk 를 실행하세요.', parent=root)
            root.destroy()
            return 1
    monitor = Monitor(root, args)
    from orangepi_embed import attach_tk
    attach_tk(root, monitor, (1220, 820))
    root.mainloop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
