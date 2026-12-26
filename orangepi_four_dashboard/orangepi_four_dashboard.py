#!/usr/bin/env python3
"""OrangePi 5 Plus X11 dashboard: stereo / RGB-IR face / BMS / three sensors."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import tkinter as tk
from tkinter import messagebox

from dashboard_core import ROLES, boxes, Supervisor

BASE = Path(__file__).resolve().parent
NAMES = {'stereo': '스테레오 · XCG11860 / DX-M1', 'face': '얼굴인식 · RGB / IR',
         'bms': 'BMS · 배터리', 'sensor': '센서 · ZEH100 / ZPHS01C / ZCE04B'}
RUNNERS = {'stereo': 'run_xcg11860_stereo_depth_deepx_person_v1_3.sh',
           'face': 'run_gui_face_recognition.sh', 'bms': 'run_bms_monitor.sh',
           'sensor': 'run_three_sensor_monitor.sh'}
APPS = {'stereo': 'xcg11860_stereo_depth_deepx_person_v1_2.py',
        'face': 'face_gui_rknn_demo.py', 'bms': 'bms_monitor.py',
        'sensor': 'three_sensor_monitor.py'}


def resolve_directories(config):
    result, unresolved = {}, []
    for role in ROLES:
        value = config[role].get('directory', 'auto')
        args = config[role].get('args', [])
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise ValueError(f'{role}.args must be an array of strings')
        if value == 'auto':
            unresolved.append(role)
        else:
            path = Path(value).expanduser().resolve()
            if not path.is_dir():
                raise ValueError(f'{role}: 원본 폴더 없음: {path}')
            if role == 'face' and not (path / RUNNERS[role]).is_file():
                explicit = any(a == '--det-model' or a.startswith('--det-model=') for a in args)
                if not explicit:
                    raise ValueError(f'{role}: 실행 파일 없음: {path / RUNNERS[role]}')
            result[role] = path
    matches = {role: [] for role in unresolved}
    if unresolved:
        search = Path(config.get('search_root', '~/nfs')).expanduser()
        for directory, subdirs, files in os.walk(search):
            subdirs[:] = [d for d in subdirs if not d.startswith('.') and
                          d not in ('node_modules', 'venv', 'env', '__pycache__', 'log', 'logs', 'build') and
                          not d.startswith(('venv-', 'orangepi_four_dashboard', 'mec_four_dashboard')) and
                          (Path(directory) / d).resolve() != BASE]
            for role in unresolved:
                matched = RUNNERS[role] in files and APPS[role] in files
                if role == 'stereo':
                    # The dashboard runs its own embedded copy; the original folder is
                    # needed for calibration/resources, not a second launcher.
                    matched = matched or any(
                        name.startswith('xcg11860_stereo_depth') and name.endswith('.py')
                        for name in files) or (
                        'stereo_calibration_xcg11860_1920x1080_baseline50mm.yml' in files)
                if matched:
                    matches[role].append(Path(directory).resolve())
        for role in unresolved:
            candidates = sorted(set(matches[role]))
            if len(candidates) != 1:
                found = '\n'.join(str(p) for p in candidates) or '검색 결과 없음'
                raise ValueError(f'{role}: 원본 폴더 자동 선택 실패 (후보 {len(candidates)}개).\n{found}\n'
                                 f'dashboard_config.json의 {role}.directory에 실제 폴더를 지정하세요.')
            result[role] = candidates[0]
    return result


class Dashboard:
    def __init__(self, root, config, directories, demo=False):
        self.root, self.config, self.directories, self.demo = root, config, directories, demo
        self.selected, self.closing = None, False
        self.panes, self.hosts, self.status, self.status_labels = {}, {}, {}, {}
        root.title('OrangePi 5 Plus · Four Test Dashboard')
        root.configure(bg='#111827')
        root.geometry('1920x1080+0+0')
        root.overrideredirect(True)
        for role in ROLES:
            pane = tk.Frame(root, bg='#111827', bd=0, highlightthickness=0)
            bar = tk.Frame(pane, bg='#17243b', height=38)
            bar.pack(side='top', fill='x')
            bar.pack_propagate(False)
            tk.Label(bar, text=NAMES[role] + (' [DEMO]' if demo else ''), fg='#f3f4f6',
                     bg='#17243b', font=('Noto Sans CJK KR', 10, 'bold')).pack(side='left', padx=8)
            for label, action, color in (
                ('전체종료', self.close, '#a63232'),
                ('2×2 화면', self.grid, '#30577f'),
                ('전체화면', lambda r=role: self.full(r), '#30577f')):
                tk.Button(bar, text=label, command=action, bg=color, fg='white',
                          activebackground='#456787', activeforeground='white', relief='flat',
                          font=('Noto Sans CJK KR', 9), padx=9, pady=3).pack(side='right', padx=(0, 5), pady=4)
            # This native X window is the parent of the application's real GUI.
            host = tk.Frame(pane, container=True, bg='#0b1220', bd=0, highlightthickness=0)
            host.pack(fill='both', expand=True)
            status = tk.StringVar(value='실행 준비 중…')
            label = tk.Label(pane, textvariable=status, bg='#0b1220', fg='#d1d5db',
                             font=('Noto Sans CJK KR', 11), wraplength=800, justify='left')
            label.place(x=0, y=38, relwidth=1, relheight=1, height=-38)
            self.status_labels[role] = label
            self.panes[role], self.hosts[role], self.status[role] = pane, host, status
        self.arrange()
        root.update_idletasks()
        self.supervisor = Supervisor(self.command, BASE / 'log', self.event)
        self.supervisor.request(set(ROLES))
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.bind('<Escape>', lambda _: self.grid())
        root.bind('<Control-q>', lambda _: self.close())
        signal.signal(signal.SIGTERM, lambda *_: self.close())
        signal.signal(signal.SIGINT, lambda *_: self.close())
        root.after(100, self.tick)

    def event(self, role, text):
        self.status[role].set(NAMES[role] + '\n' + text)
        label = self.status_labels[role]
        if text.startswith('실행 중'):
            label.place_forget()
        else:
            label.place(x=0, y=38, relwidth=1, relheight=1, height=-38)
            label.lift()
        print(f'[{role}] {text}', flush=True)

    def command(self, role):
        # Tk destroys a -container window when its embedded application exits.
        # A restarted application must receive a fresh native parent window.
        if not self.hosts[role].winfo_exists():
            host = tk.Frame(self.panes[role], container=True, bg='#0b1220',
                            bd=0, highlightthickness=0)
            host.pack(fill='both', expand=True)
            self.hosts[role] = host
            self.root.update_idletasks()
        env = dict(os.environ)
        env['ORANGEPI_DASH_PARENT'] = str(self.hosts[role].winfo_id())
        env['ORANGEPI_DASH_LIB'] = str(BASE)
        env['PYTHONUNBUFFERED'] = '1'
        env['PYTHONPATH'] = str(BASE) + os.pathsep + env.get('PYTHONPATH', '')
        if self.demo:
            return [sys.executable, str(BASE / 'demo_child.py'), role], str(BASE), env
        env['ORANGEPI_ORIGINAL_DIR'] = str(self.directories[role])
        env['ORANGEPI_DASH_APP'] = str(BASE / 'apps' / APPS[role])
        if role == 'face':
            extra = self.config[role].get('args', [])
            if any(a == '--det-model' or a.startswith('--det-model=') for a in extra):
                if not any(a == '--rec-model' or a.startswith('--rec-model=') for a in extra):
                    raise ValueError('face.args: --det-model과 --rec-model을 모두 지정하세요.')
                env['ORANGEPI_FACE_EXPLICIT_ARGS'] = '1'
        return ['/bin/bash', str(BASE / 'runners' / RUNNERS[role]),
                *self.config[role].get('args', [])], str(self.directories[role]), env

    def arrange(self):
        visible = boxes(self.selected)
        for role, pane in self.panes.items():
            if role in visible:
                x, y, width, height = visible[role]
                pane.place(x=x, y=y, width=width, height=height)
                pane.lift()
            else:
                pane.place_forget()

    def full(self, role):
        if self.closing:
            return
        self.selected = role
        self.arrange()
        self.supervisor.request({role})

    def grid(self):
        if self.closing:
            return
        self.selected = None
        self.arrange()
        self.supervisor.request(set(ROLES))

    def close(self):
        if self.closing:
            return
        self.closing = True
        self.supervisor.request(set())
        self.root.title('종료 중 · 카메라 및 시리얼 해제')

    def tick(self):
        self.supervisor.tick()
        if self.closing and not self.supervisor.children:
            self.root.destroy()
            return
        self.root.after(100, self.tick)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=BASE / 'dashboard_config.json')
    parser.add_argument('--demo', action='store_true', help='장치 없이 배치 및 전환 동작 확인')
    parser.add_argument('--check', action='store_true', help='설정 및 원본 폴더 확인; 장치를 열지 않음')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    directories = {} if args.demo else resolve_directories(config)
    if args.check:
        if not args.demo:
            for role in ROLES:
                app_path = BASE / 'apps' / APPS[role]
                if not app_path.is_file():
                    raise ValueError(f'통합 프로그램 없음: {app_path}')
            face_args = config['face'].get('args', [])
            if not any(a == '--det-model' or a.startswith('--det-model=') for a in face_args):
                from face_launch import adapted_script
                adapted_script(directories['face'] / RUNNERS['face'], BASE / 'apps' / APPS['face'])
        print(json.dumps({k: str(v) for k, v in directories.items()}, ensure_ascii=False, indent=2))
        return 0
    if not os.environ.get('DISPLAY'):
        raise RuntimeError('X11 DISPLAY가 없습니다. 보드의 X11 데스크톱에서 실행하세요.')
    if os.environ.get('XDG_SESSION_TYPE') == 'wayland':
        raise RuntimeError('이 통합 실행기는 X11 세션이 필요합니다. Xorg 데스크톱에서 실행하세요.')
    runtime = Path(os.environ.get('XDG_RUNTIME_DIR') or tempfile.gettempdir())
    lock = (runtime / f'orangepi-four-dashboard-{os.getuid()}.lock').open('w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('통합 실행기가 이미 실행 중입니다.')
    root = tk.Tk()
    if root.winfo_screenwidth() < 1920 or root.winfo_screenheight() < 1080:
        root.destroy()
        raise RuntimeError('모니터 해상도를 1920×1080 이상으로 설정하세요.')
    app = Dashboard(root, config, directories, args.demo)
    try:
        root.mainloop()
    finally:
        app.supervisor.request(set())
        # Unexpected Tk failure still releases every process owned by this run.
        import time
        deadline = time.monotonic() + 8
        while app.supervisor.children and time.monotonic() < deadline:
            app.supervisor.tick()
            time.sleep(.05)
        for child in app.supervisor.children.values():
            app.supervisor.send(child, signal.SIGKILL)
            child.proc.wait(timeout=3)
            child.log.close()
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f'[ERROR] {exc}', file=sys.stderr)
        if os.environ.get('DISPLAY'):
            try:
                popup = tk.Tk()
                popup.withdraw()
                messagebox.showerror('OrangePi 5 Plus Dashboard', str(exc), parent=popup)
                popup.destroy()
            except Exception:
                pass
        raise SystemExit(1)
