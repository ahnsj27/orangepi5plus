#!/usr/bin/env python3
"""ZEH100 RS-485 reader for IDEA3588 (default /dev/ttyACM0).

Reference: supplied ZEH100 protocol, page 4; Boardcon manual section 6.16.
Only function 03, registers 0001..0004 is sent; no address/calibration writes.
CRC is Modbus CRC16, low byte first, matching both manual examples.
The manual specifies 9600bps; 8N1 is the initial serial setting, not explicitly
specified by the supplied protocol. Change --parity if firmware requires it.
"""
import argparse
from datetime import datetime
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import struct
import sys
import time

ALARM_BITS = {0x01: 'CO', 0x02: 'H2', 0x04: 'VOC', 0x08: '연기', 0x10: '온도'}
FAULT_BITS = {0x20: 'CO', 0x40: 'H2', 0x80: 'VOC'}


def crc16(data):
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc


def with_crc(payload):
    return payload + struct.pack('<H', crc16(payload))


def request(address):
    return with_crc(bytes([address, 3, 0, 1, 0, 4]))


class ProtocolError(Exception):
    pass


class ReplyParser:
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
            elif function == 0x83:
                size = 5
            else:
                del self.buffer[0]
                continue
            if len(self.buffer) < size:
                break
            frame = bytes(self.buffer[:size])
            if frame[-2:] != struct.pack('<H', crc16(frame[:-2])):
                self.bad_crc += 1
                del self.buffer[0]
                continue
            del self.buffer[:size]
            frames.append(frame)
        return frames


def decode(frame, address):
    if len(frame) not in (5, 13) or frame[0] != address:
        raise ProtocolError('응답 주소/길이 오류')
    if frame[-2:] != struct.pack('<H', crc16(frame[:-2])):
        raise ProtocolError('응답 CRC 오류')
    if frame[1] == 0x83 and len(frame) == 5:
        raise ProtocolError('Modbus 예외 응답: code=0x{:02X}'.format(frame[2]))
    if frame[1:3] != b'\x03\x08' or len(frame) != 13:
        raise ProtocolError('응답 기능/데이터 길이 오류')
    co, h2, voc = struct.unpack('>HHH', frame[3:9])
    temperature = frame[9] - 40
    flags = frame[10]
    outside = [name for name, value, low, high in (
        ('CO', co, 0, 1000), ('H2', h2, 0, 1000), ('VOC', voc, 0, 500),
        ('온도', temperature, -40, 85)) if not low <= value <= high]
    return {'co_ppm': co, 'h2_ppm': h2, 'voc_ppm': voc,
            'temperature_c': temperature, 'status_byte': flags,
            'alarms': [name for bit, name in ALARM_BITS.items() if flags & bit],
            'faults': [name for bit, name in FAULT_BITS.items() if flags & bit],
            'smoke_alarm': bool(flags & 0x08), 'out_of_range': outside,
            'raw_hex': frame.hex(' ').upper()}


def read_sample(port, address, timeout, log):
    parser = ReplyParser(address)
    port.reset_input_buffer()
    command = request(address)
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
            return decode(frame, address)
    raise ProtocolError('응답 시간 초과: 수신 {} bytes, CRC 오류 {}회'.format(received, parser.bad_crc))


def self_test():
    assert request(1).hex(' ') == '01 03 00 01 00 04 15 c9'
    example = bytes.fromhex('01 03 08 01 2c 00 00 00 64 41 41 08 66')
    parser = ReplyParser(1)
    assert parser.feed(b'\x99' + request(1) + example[:6]) == []
    assert parser.feed(example[6:]) == [example]
    sample = decode(example, 1)
    assert (sample['co_ppm'], sample['h2_ppm'], sample['voc_ppm'], sample['temperature_c']) == (300, 0, 100, 25)
    assert sample['alarms'] == ['CO'] and sample['faults'] == ['H2']
    damaged = bytearray(example); damaged[4] ^= 1
    parser = ReplyParser(1)
    assert parser.feed(bytes(damaged) + example) == [example] and parser.bad_crc >= 1
    assert ReplyParser(2).feed(example) == []
    smoke = decode(with_crc(bytes.fromhex('01 03 08 00 00 00 00 00 00 28 08')), 1)
    assert smoke['smoke_alarm'] and smoke['temperature_c'] == 0
    for bit, name in {**ALARM_BITS, **FAULT_BITS}.items():
        test = decode(with_crc(bytes.fromhex('01 03 08 00 00 00 00 00 00 28') + bytes([bit])), 1)
        assert name in test['alarms' if bit < 0x20 else 'faults']
    try:
        decode(with_crc(bytes([1, 0x83, 2])), 1)
    except ProtocolError as exc:
        assert '0x02' in str(exc)
    else:
        raise AssertionError('Exception reply must be rejected')
    print('SELF-TEST OK: 문서 TX/RX 예시, CRC, 분할 수신, 잡음/에코, 경보/고장 비트')


def positive(text):
    import math
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('0보다 큰 유한한 숫자 필요')
    return value


def nonnegative(text):
    if text == '0' or text == '0.0':
        return 0.0
    return positive(text)


def address_number(text):
    try:
        value = int(text, 0)
    except ValueError:
        raise argparse.ArgumentTypeError('주소는 정수 또는 0x01 형식이어야 합니다')
    if not 1 <= value <= 253:
        raise argparse.ArgumentTypeError('응답 가능한 주소 1..253만 허용합니다 (0은 방송 주소)')
    return value


def main(argv=None):
    ap = argparse.ArgumentParser(description='MEC-B5760 ZEH100 RS-485 센서 리더')
    ap.add_argument('--port', default='/dev/ttyACM0')
    ap.add_argument('--address', type=address_number, default=1)
    ap.add_argument('--baudrate', type=int, default=9600)
    ap.add_argument('--parity', choices=['N', 'E', 'O'], default='N')
    ap.add_argument('--interval', type=positive, default=1.0, help='측정 완료 후 대기 시간(초)')
    ap.add_argument('--timeout', type=positive, default=1.0)
    ap.add_argument('--warmup', type=nonnegative, default=180.0, help='시작 후 참고 예열 시간(초); 이미 예열 시 0')
    ap.add_argument('--once', action='store_true', help='한 번 측정 후 종료')
    ap.add_argument('--debug', action='store_true', help='TX/RX도 콘솔에 표시')
    ap.add_argument('--log-dir', type=Path, default=Path(__file__).resolve().parent / 'zeh100_logs')
    ap.add_argument('--jsonl', type=Path, help='측정값을 지정 JSON Lines 파일에 추가 저장')
    ap.add_argument('--rs485-kernel', action='store_true', help='커널 RS485 RTS 방향 제어 요청; 기본은 BSP 설정 사용')
    ap.add_argument('--rts-low', action='store_true', help='--rs485-kernel의 송신 RTS를 low로 설정')
    ap.add_argument('--self-test', action='store_true', help='하드웨어 없이 문서 프레임 검증')
    args = ap.parse_args(argv)
    if args.self_test:
        self_test(); return 0
    if args.baudrate <= 0:
        ap.error('--baudrate는 0보다 커야 합니다')
    if args.rts_low and not args.rs485_kernel:
        ap.error('--rts-low는 --rs485-kernel과 함께 사용하세요')
    try:
        import serial
    except ImportError:
        print('pyserial 필요: sudo apt install python3-serial', file=sys.stderr)
        return 2
    logger = logging.getLogger('zeh100'); logger.setLevel(logging.DEBUG)
    try:
        args.log_dir.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(args.log_dir / 'zeh100.log', maxBytes=5*1024*1024,
                                      backupCount=3, encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(handler)
        console = logging.StreamHandler(); console.setLevel(logging.DEBUG if args.debug else logging.WARNING)
        console.setFormatter(logging.Formatter('%(levelname)s: %(message)s')); logger.addHandler(console)
        if args.jsonl:
            args.jsonl.parent.mkdir(parents=True, exist_ok=True)
        print('ZEH100 {} | {} 8{}1 | 주소 {} | 측정 후 대기 {}초 | Ctrl+C 종료'.format(
            args.port, args.baudrate, args.parity, args.address, args.interval), flush=True)
        print('읽는 항목: CO / H2 / VOC / 온도 / 연기 경보 / 경보·고장 비트', flush=True)
        print('예열 {}초 (프로그램 시작 기준, 센서 전원 상태는 자동 확인되지 않음)'.format(args.warmup), flush=True)
        logger.info('START port=%s address=%s baud=%s parity=%s warmup=%s',
                    args.port, args.address, args.baudrate, args.parity, args.warmup)
        started = time.monotonic()
        with serial.Serial(args.port, args.baudrate, bytesize=8, parity=args.parity,
                           stopbits=1, timeout=min(0.05, args.timeout), write_timeout=args.timeout,
                           xonxoff=False, rtscts=False, dsrdtr=False, exclusive=True) as port:
            if args.rs485_kernel:
                from serial.rs485 import RS485Settings
                port.rs485_mode = RS485Settings(rts_level_for_tx=not args.rts_low,
                                                rts_level_for_rx=args.rts_low)
            while True:
                try:
                    sample = read_sample(port, args.address, args.timeout, logger)
                except ProtocolError as exc:
                    logger.warning('%s', exc)
                    if args.once:
                        return 1
                else:
                    remaining = max(0.0, args.warmup - (time.monotonic() - started))
                    sample.update(timestamp=datetime.now().astimezone().isoformat(timespec='milliseconds'),
                                  port=args.port, address=args.address, warmup_remaining_s=round(remaining, 1),
                                  warming_up=remaining > 0, calibration_verified=False)
                    state = []
                    if remaining > 0: state.append('예열 중 {:.0f}초'.format(remaining))
                    if sample['alarms']: state.append('경보: ' + ', '.join(sample['alarms']))
                    if sample['faults']: state.append('고장: ' + ', '.join(sample['faults']))
                    if sample['out_of_range']: state.append('범위 초과: ' + ', '.join(sample['out_of_range']))
                    if not state: state.append('경보·고장 비트 없음')
                    print('[{}] CO {:4d} ppm | H2 {:4d} ppm | VOC {:3d} ppm | 온도 {:3d} °C | 연기 경보 {} | {} | 상태 0x{:02X}'.format(
                        sample['timestamp'], sample['co_ppm'], sample['h2_ppm'], sample['voc_ppm'],
                        sample['temperature_c'], 'ON' if sample['smoke_alarm'] else 'OFF',
                        ' / '.join(state), sample['status_byte']), flush=True)
                    logger.info('SAMPLE %s', json.dumps(sample, ensure_ascii=False))
                    if args.jsonl:
                        with args.jsonl.open('a', encoding='utf-8') as stream:
                            stream.write(json.dumps(sample, ensure_ascii=False, allow_nan=False) + '\n')
                    if args.once: return 0
                time.sleep(args.interval)
    except KeyboardInterrupt:
        logger.info('STOP Ctrl+C'); print('\n종료합니다.'); return 0
    except (OSError, ValueError, serial.SerialException) as exc:
        logger.exception('실행 오류')
        print('실행 오류: {}\n포트 경로·접근 권한·다른 리더 실행 여부 및 RS485 방향 제어를 확인하세요.'.format(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
