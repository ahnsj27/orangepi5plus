#!/usr/bin/env python3
"""JBD BMS read-only Tk GUI. Ubuntu 22.04 / USB-RS485 / 9600 8N1.
Install: sudo apt install python3-serial python3-tk fonts-noto-cjk
Run: python3 bms_monitor.py --port /dev/ttyUSB0
Only DD A5 read commands 03/04/05 are transmitted. No parameter/MOS writes.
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


def read_request(command):
    if command not in (3, 4, 5):
        raise ValueError('허용되지 않은 읽기 명령')
    return bytes((0xDD, 0xA5, command, 0)) + struct.pack('>H', (-command) & 0xFFFF) + b'\x77'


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
            # Only receive responses to the three read commands. This also skips TX echoes.
            if self.buffer[1] not in (3, 4, 5):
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
    def __init__(self, port, baud, timeout, stop):
        import serial
        self.stop = stop
        self.timeout = timeout
        self.serial = serial.Serial(port, baudrate=baud, bytesize=8, parity='N',
                                    stopbits=1, timeout=0.05, write_timeout=timeout,
                                    exclusive=True)

    def close(self):
        self.serial.close()

    def query(self, command):
        # First request can wake a sleeping BMS. Retry the same read command once.
        for attempt in range(2):
            if self.stop.is_set():
                raise InterruptedError('중지')
            self.serial.reset_input_buffer()
            parser = FrameParser()
            packet = read_request(command)
            logging.debug('TX %s', packet.hex(' '))
            self.serial.write(packet)
            deadline = time.monotonic() + self.timeout
            while time.monotonic() < deadline and not self.stop.is_set():
                data = self.serial.read(max(1, min(self.serial.in_waiting, 1024)))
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


class Monitor:
    def __init__(self, root, args):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.root, self.args = root, args
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.worker = None
        self.closing = False
        root.title('BMS 정보 모니터' + (' [데모]' if args.demo else ''))
        root.geometry('1080x790')
        root.minsize(870, 760)
        style = ttk.Style()
        style.configure('.', font=('Noto Sans CJK KR', 10))
        style.configure('Treeview', rowheight=27)
        style.configure('Treeview.Heading', font=('Noto Sans CJK KR', 10, 'bold'))
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)
        top = ttk.Frame(root, padding=10)
        top.grid(row=0, column=0, sticky='ew')
        ttk.Label(top, text='포트').pack(side='left')
        self.port = tk.StringVar(value=args.port)
        self.port_widget = ttk.Entry(top, textvariable=self.port, width=23)
        self.port_widget.pack(side='left', padx=6)
        ttk.Label(top, text='속도').pack(side='left')
        self.baud = tk.StringVar(value=str(args.baud))
        self.baud_widget = ttk.Combobox(top, textvariable=self.baud, width=8,
                                       values=['9600', '19200', '38400', '57600', '115200'])
        self.baud_widget.pack(side='left', padx=6)
        self.connect = ttk.Button(top, text='연결', command=self.start)
        self.connect.pack(side='left', padx=4)
        self.disconnect = ttk.Button(top, text='연결 해제', command=self.disconnect_now, state='disabled')
        self.disconnect.pack(side='left', padx=4)
        ttk.Label(top, text=f'JBD · 8N1 · 갱신 {args.interval:g}초').pack(side='right')
        self.status = tk.Label(root, text='연결 준비', anchor='w', padx=12, pady=6,
                               wraplength=1020, justify='left',
                               font=('Noto Sans CJK KR', 11, 'bold'), fg='#555555')
        self.status.grid(row=1, column=0, sticky='ew')
        self.notebook = ttk.Notebook(root)
        self.notebook.grid(row=2, column=0, sticky='nsew', padx=10, pady=(4, 8))
        tabs = {}
        for title in ('기본 정보', '셀별 전압', '온도', '보호·경보', '장치·추가 정보'):
            tab = ttk.Frame(self.notebook, padding=12)
            tab.columnconfigure(0, weight=1)
            tabs[title] = tab
            self.notebook.add(tab, text=title)
        self.values = {}
        basic = tabs['기본 정보']
        basic_labels = [
            ('voltage', '총 전압'), ('current', '전류 (+충전 / −방전)'),
            ('power', '전력 (+충전 / −방전)'), ('soc', '잔량 SOC'),
            ('remaining', '남은 용량'), ('nominal', '정격 용량'),
            ('mode', '현재 상태'), ('mos', '충전 / 방전 MOS'),
            ('cell_count', '셀 직렬 수'),
        ]
        self.add_value_rows(basic, basic_labels)
        self.soc_bar = ttk.Progressbar(basic, maximum=100)
        self.soc_bar.grid(row=len(basic_labels), column=0, columnspan=2, sticky='ew', pady=12)
        ttk.Label(basic, text='셀 전압·온도·보호 상태는 위쪽 탭에서 확인할 수 있습니다.').grid(
            row=len(basic_labels)+1, column=0, columnspan=2, sticky='w', pady=8)

        cell_tab = tabs['셀별 전압']
        cell_tab.rowconfigure(0, weight=1)
        self.cells = self.make_tree(cell_tab, '실시간 셀 전압 / 밸런싱', ('셀', '전압 (V)', '밸런싱'), 0)
        self.cell_summary = tk.StringVar(value='최저 / 최고 / 편차: —')
        ttk.Label(cell_tab, textvariable=self.cell_summary, wraplength=950).grid(row=1, column=0, sticky='w', pady=8)
        self.cell_balance = tk.StringVar(value='밸런싱 셀: —')
        ttk.Label(cell_tab, textvariable=self.cell_balance, wraplength=950).grid(row=2, column=0, sticky='w', pady=4)

        temp_tab = tabs['온도']
        temp_tab.rowconfigure(0, weight=1)
        self.temps = self.make_tree(temp_tab, '온도 센서 (NTC)', ('센서', '온도 (°C)'), 0)
        self.temp_summary = tk.StringVar(value='온도 센서: 수신 대기')
        ttk.Label(temp_tab, textvariable=self.temp_summary).grid(row=1, column=0, sticky='w', pady=8)

        flags_tab = tabs['보호·경보']
        flags_tab.rowconfigure(0, weight=1)
        self.flags = self.make_tree(flags_tab, '보호 / 경보 비트별 상태', ('구분', '비트', '항목', '상태'), 0)
        self.flags.column('항목', width=350)
        self.flags.tag_configure('active', foreground='#c62828')
        self.flags.tag_configure('normal', foreground='#18743a')
        self.flags.tag_configure('unknown', foreground='#777777')
        self.flag_summary = tk.StringVar(value='보호 / 경보: 수신 대기')
        ttk.Label(flags_tab, textvariable=self.flag_summary).grid(row=1, column=0, sticky='w', pady=8)
        ttk.Label(flags_tab, text='경보 필드가 없는 BMS는 경보 상태를 “미지원/미수신”으로 표시합니다.').grid(
            row=2, column=0, sticky='w', pady=4)

        device = tabs['장치·추가 정보']
        device_labels = [
            ('model', 'BMS 모델'), ('version', '펌웨어 버전'), ('date', '제조일'),
            ('cycles', '충·방전 사이클'), ('balance', '밸런싱 셀'),
            ('humidity', '습도'), ('full_capacity', '완충 용량'),
            ('extra_remaining', '확장 잔량'), ('balance_current', '밸런싱 전류'),
            ('fet_raw', 'FET 상태 원시값'), ('units', '전류 / 기본 용량 단위'),
        ]
        self.add_value_rows(device, device_labels)
        ttk.Label(device, text='확장 항목은 BMS에서 해당 필드를 전송한 경우에만 표시됩니다.',
                  wraplength=950).grid(row=len(device_labels), column=0, columnspan=2, sticky='w', pady=10)

        protection_box = ttk.LabelFrame(root, text='보호 상태 요약 (모든 탭 공통)', padding=8)
        protection_box.grid(row=3, column=0, sticky='ew', padx=10, pady=(0, 6))
        self.protection = tk.Label(protection_box, text='수신 대기', anchor='w', justify='left',
                                   wraplength=1000, font=('Noto Sans CJK KR', 10))
        self.protection.pack(fill='x')
        bottom = ttk.Frame(root, padding=(10, 3, 10, 8))
        bottom.grid(row=4, column=0, sticky='ew')
        self.updated = tk.StringVar(value='최종 수신: —')
        ttk.Label(bottom, textvariable=self.updated).pack(side='left')
        ttk.Label(bottom, text='시작: ' + dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')).pack(side='right')
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(100, self.drain)
        root.after(250, self.start)

    def add_value_rows(self, parent, labels):
        parent.columnconfigure(0, weight=0)
        parent.columnconfigure(1, weight=1)
        for row, (key, label) in enumerate(labels):
            self.ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', pady=8)
            self.values[key] = self.tk.StringVar(value='—')
            self.ttk.Label(parent, textvariable=self.values[key], wraplength=620).grid(
                row=row, column=1, sticky='w', padx=(30, 0), pady=8)

    def make_tree(self, parent, title, columns, row):
        box = self.ttk.LabelFrame(parent, text=title, padding=5)
        box.grid(row=row, column=0, sticky='nsew', pady=(0, 6))
        box.columnconfigure(0, weight=1)
        box.rowconfigure(0, weight=1)
        tree = self.ttk.Treeview(box, columns=columns, show='headings', height=4)
        for name in columns:
            tree.heading(name, text=name)
            tree.column(name, width=100, minwidth=60, anchor='center')
        scroll = self.ttk.Scrollbar(box, orient='vertical', command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.grid(row=0, column=0, sticky='nsew')
        scroll.grid(row=0, column=1, sticky='ns')
        return tree

    def set_status(self, text, color='#555555'):
        self.status.configure(text=text, fg=color)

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
        while not self.events.empty():
            self.events.get_nowait()
        self.stop = threading.Event()
        self.cells.delete(*self.cells.get_children())
        self.temps.delete(*self.temps.get_children())
        for value in self.values.values():
            value.set('—')
        self.soc_bar['value'] = 0
        self.protection.configure(text='수신 대기', fg='#555555')
        self.flags.delete(*self.flags.get_children())
        self.flag_summary.set('보호 / 경보: 수신 대기')
        self.temp_summary.set('온도 센서: 수신 대기')
        self.cell_balance.set('밸런싱 셀: —')
        self.cell_summary.set('최저 / 최고 / 편차: —')
        self.updated.set('최종 수신: —')
        self.connect.configure(state='disabled')
        self.disconnect.configure(state='normal')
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
                client = JBDClient(port, baud, self.args.timeout, stop)
            while not stop.is_set():
                started = time.monotonic()
                try:
                    if self.args.demo:
                        data, cells, warning = demo_snapshot()
                    else:
                        data = decode_basic(client.query(3))
                        warning = ''
                        cells = []
                        try:
                            cells = decode_cells(client.query(4))
                            if len(cells) != data['cell_count']:
                                warning = f'셀 수 불일치: 기본 {data["cell_count"]} / 응답 {len(cells)}'
                        except (ValueError, TimeoutError) as exc:
                            warning = f'셀 전압 수신 실패: {exc}'
                        if model == '미지원/미확인':
                            # Optional command: do not keep delaying every poll on unsupported boards.
                            try:
                                model = client.query(5).decode('ascii', errors='replace').rstrip('\x00') or '이름 없음'
                            except (ValueError, TimeoutError):
                                model = '모델명 읽기 미지원/응답 없음'
                        data['model'] = model
                    self.events.put(('data', (data, cells, warning, dt.datetime.now())))
                except (ValueError, TimeoutError) as exc:
                    logging.warning('%s', exc)
                    self.events.put(('error', str(exc)))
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

    def disconnect_now(self):
        self.stop.set()
        self.disconnect.configure(state='disabled')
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
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == 'data':
                    if not self.stop.is_set():
                        self.show_data(*payload)
                elif kind == 'error':
                    self.set_status('통신 오류 — 표시값은 이전 데이터입니다 | ' + payload, '#c62828')
                elif kind == 'stopped':
                    self.connect.configure(state='normal')
                    self.disconnect.configure(state='disabled')
                    self.port_widget.configure(state='normal')
                    self.baud_widget.configure(state='normal')
                    if self.stop.is_set():
                        self.set_status('연결 해제 — 표시값은 이전 데이터입니다', '#b36b00')
        except queue.Empty:
            pass
        if not self.closing:
            self.root.after(100, self.drain)

    def show_data(self, d, cells, warning, stamp):
        current = d['current']
        fet = d['fet']
        active = [name for bit, name in enumerate(PROTECTIONS) if d['protection'] & (1 << bit)]
        mode = '충전' if current > 0 else '방전' if current < 0 else '대기 (0 A)'
        values = dict(model=d['model'], voltage=f'{d["voltage"]:.2f} V',
                      current=f'{current:+.2f} A', power=f'{d["voltage"] * current:+.2f} W',
                      soc=f'{d["soc"]} %', remaining=f'{d["remaining"]:.2f} Ah',
                      nominal=f'{d["nominal"]:.2f} Ah', cycles=f'{d["cycles"]} 회',
                      mode=mode, mos=f'{"ON" if fet & 1 else "OFF"} / {"ON" if fet & 2 else "OFF"}',
                      cell_count=f'{d["cell_count"]} S', date=d['date'], version=d['version'],
                      balance=', '.join(str(i+1) for i in range(min(d['cell_count'], 32)) if d['balance'] & (1 << i)) or '없음')
        for key, value in values.items():
            self.values[key].set(value)
        self.soc_bar['value'] = max(0, min(d['soc'], 100))
        self.cells.delete(*self.cells.get_children())
        for i, voltage in enumerate(cells):
            self.cells.insert('', 'end', values=(f'셀 {i+1:02d}', f'{voltage:.3f}',
                              ('ON' if d['balance'] & (1 << i) else 'OFF') if i < 32 else '미지원'))
        self.temps.delete(*self.temps.get_children())
        for i, temp in enumerate(d['temperatures']):
            self.temps.insert('', 'end', values=(f'NTC {i+1}', f'{temp:.1f}'))
        if cells:
            self.cell_summary.set(f'최저 {min(cells):.3f} V / 최고 {max(cells):.3f} V / 편차 {(max(cells)-min(cells))*1000:.0f} mV')
        else:
            self.cell_summary.set('셀 전압: 수신하지 못했습니다')
        self.protection.configure(text=('보호 활성: ' + ', '.join(active)) if active else 'BMS 보호 플래그: 없음',
                                  fg='#c62828' if active else '#18743a')
        self.cell_balance.set('밸런싱 셀: ' + values['balance'])
        temperatures = d['temperatures']
        if temperatures:
            self.temp_summary.set(f'센서 {len(temperatures)}개 / 최저 {min(temperatures):.1f} °C / 최고 {max(temperatures):.1f} °C')
        else:
            self.temp_summary.set('BMS에서 보고한 NTC 센서: 0개')
        for key, suffix in [('humidity', ' %'), ('full_capacity', ' Ah'),
                            ('extra_remaining', ' Ah'), ('balance_current', ' mA')]:
            self.values[key].set(f'{d[key]:g}{suffix}' if key in d else '미지원/미수신')
        self.values['fet_raw'].set(f'0x{fet:02X}')
        self.values['units'].set('100 mA / 100 mAh' if fet & 0x80 else '10 mA / 10 mAh')
        self.flags.delete(*self.flags.get_children())
        for category, names, mask in [('보호', PROTECTIONS, d['protection']),
                                       ('경보', ALARMS + [f'예약 비트 {i}' for i in range(12, 16)], d.get('alarm'))]:
            for bit, name in enumerate(names):
                triggered = mask is not None and bool(mask & (1 << bit))
                state = '미지원/미수신' if mask is None else '활성' if triggered else '비활성'
                tag = 'unknown' if mask is None else 'active' if triggered else 'normal'
                self.flags.insert('', 'end', values=(category, bit, name, state), tags=(tag,))
        alarm_text = f'0x{d["alarm"]:04X}' if 'alarm' in d else '미지원/미수신'
        self.flag_summary.set(f'보호 원시값: 0x{d["protection"]:04X} / 경보 원시값: {alarm_text}')
        self.updated.set('최종 기본 정보 수신: ' + stamp.strftime('%Y-%m-%d %H:%M:%S'))
        text = '데모 데이터 — 실제 BMS 데이터 아님' if self.args.demo else '연결됨 · 기본 정보 수신 정상'
        self.set_status(text + (' | ' + warning if warning else ''), '#b36b00' if warning or self.args.demo else '#18743a')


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
        root = tk.Tk()
    except tk.TclError as exc:
        raise SystemExit(f'GUI를 열 수 없습니다: {exc}\nUbuntu 바탕화면의 터미널에서 실행하세요. SSH에서는 X11 전달이 필요합니다.')
    if not args.demo:
        try:
            import serial
        except ImportError:
            messagebox.showerror('필수 패키지 없음', 'sudo apt install python3-serial python3-tk 를 실행하세요.', parent=root)
            root.destroy()
            return 1
    Monitor(root, args)
    root.mainloop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
