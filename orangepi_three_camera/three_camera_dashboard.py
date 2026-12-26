#!/usr/bin/env python3
"""Launch existing camera scripts and tile only their windows on an X11 desktop."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox

BASE = Path(__file__).resolve().parent
CONFIG = BASE / 'camera_scripts.json'
SPECS = [
    ('uvc', 'Single UVC', Path.home() / 'nfs/single_uvc/orangepi_uvc_dxm1'),
    ('face', 'RGB_IR', Path.home() / 'nfs/rgb_ir/face_recognition'),
    ('stereo', 'Stereo', Path.home() / 'nfs/stereo'),
]


def layout(width, height, toolbar=36):
    top = (height - toolbar) // 2
    return [(0, toolbar, width // 2, top),
            (width // 2, toolbar, width - width // 2, top),
            (0, toolbar + top, width, height - toolbar - top)]


def group_of(pid):
    try:
        # comm can contain spaces and parentheses; fields after its final ')' start at state.
        tail = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return int(tail[2])
    except (OSError, ValueError, IndexError):
        return None


def run(*args):
    try:
        result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, timeout=2, check=False)
        if result.returncode:
            print(f'[WINDOW ERROR] {args!r}: {result.stderr.strip()}', file=sys.stderr, flush=True)
        return result.stdout
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f'[WINDOW ERROR] {args!r}: {exc}', file=sys.stderr, flush=True)
        return ''


def remove_window_states(wid):
    # wmctrl accepts at most TWO state names per request.
    for states in ('fullscreen,above', 'maximized_vert,maximized_horz', 'below,hidden'):
        run('wmctrl', '-ir', wid, '-b', 'remove,' + states)


def no_decorations(wid):
    run('xprop', '-id', wid, '-f', '_MOTIF_WM_HINTS', '32c', '-set',
        '_MOTIF_WM_HINTS', '2, 0, 0, 0, 0')


def discover(key, folder):
    if key == 'uvc':
        preferred = folder / 'run_orangepi_uvc_dxm1.sh'
        if preferred.is_file():
            return preferred
    if key == 'face':
        preferred = folder / 'run_gui_face_recognition.sh'
        return preferred if preferred.is_file() else None
    if key == 'stereo':
        preferred = folder / 'run_xcg11860_stereo_depth_deepx_person_v1_3.sh'
        return preferred if preferred.is_file() else None
    candidates = sorted(p for p in folder.glob('run*.sh')
                        if not any(s in p.name.lower() for s in ('install', 'server', 'launcher')))
    return candidates[0] if len(candidates) == 1 else None


class Dashboard:
    def __init__(self, root):
        self.root = root
        self.jobs = []
        self.closing = False
        self.started = time.monotonic()
        self.rects = layout(1920, 1080)
        root.title('OrangePi Three Camera Dashboard')
        root.geometry('1920x1080+0+0')
        # All surfaces must be WM-managed; an override-redirect backdrop can
        # cover the managed camera windows regardless of their WM stacking.
        root.overrideredirect(False)
        root.configure(bg='#101820')
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.bind('<Escape>', lambda e: self.close())
        for (key, title, _), rect in zip(SPECS, self.rects):
            x, y, w, h = rect
            pane = tk.Frame(root, bg='#172735', highlightbackground='#405365', highlightthickness=1)
            pane.place(x=x, y=y, width=w, height=h)
            tk.Label(pane, text=f'{title}\nStarting camera...', fg='white', bg='#172735',
                     font=('Sans', 18)).pack(expand=True)
        self.bar = tk.Toplevel(root)
        self.bar.overrideredirect(False)
        self.bar.title('OrangePi Camera Controls')
        self.bar.geometry('1920x36+0+0')
        self.bar.attributes('-topmost', True)
        self.bar.configure(bg='#172735')
        self.status = tk.StringVar(value='Starting camera applications...')
        tk.Label(self.bar, textvariable=self.status, fg='white', bg='#172735',
                 anchor='w').pack(side='left', padx=12, fill='x', expand=True)
        tk.Button(self.bar, text='전체종료 / EXIT ALL', command=self.close,
                  bg='#bb3030', fg='white', font=('Sans', 12, 'bold'),
                  padx=24).pack(side='right', fill='y')
        self.bar.protocol('WM_DELETE_WINDOW', self.close)
        root.after(300, self.prepare_windows)

    def prepare_windows(self, attempt=0):
        found = {}
        for line in run('wmctrl', '-l').splitlines():
            fields = line.split(None, 3)
            if len(fields) == 4:
                found[fields[3]] = fields[0]
        background = found.get('OrangePi Three Camera Dashboard')
        controls = found.get('OrangePi Camera Controls')
        if not background or not controls:
            if attempt < 15:
                self.root.after(200, lambda: self.prepare_windows(attempt + 1))
                return
            messagebox.showerror('Window manager',
                                 '대시보드 창을 찾지 못했습니다. log/dashboard_*.log를 확인하세요.',
                                 parent=self.bar)
            self.close()
            return
        no_decorations(background)
        run('wmctrl', '-ir', background, '-b', 'add,below,skip_taskbar')
        run('wmctrl', '-ir', background, '-e', '0,0,0,1920,1080')
        no_decorations(controls)
        run('wmctrl', '-ir', controls, '-b', 'add,above,sticky')
        run('wmctrl', '-ir', controls, '-e', '0,0,0,1920,36')
        self.root.lower()
        self.bar.lift()
        print(f'[DASHBOARD] background={background} controls={controls}', flush=True)
        self.start()

    def select_scripts(self):
        config = json.loads(CONFIG.read_text()) if CONFIG.exists() else {}
        selected = []
        for key, title, folder in SPECS:
            raw = os.environ.get(f'THREE_CAMERA_{key.upper()}_SCRIPT') or config.get(key)
            path = Path(raw).expanduser() if raw else discover(key, folder)
            if path is None or not path.is_file():
                initial = folder if folder.is_dir() else Path.home() / 'nfs'
                chosen = filedialog.askopenfilename(
                    parent=self.bar, title=f'{title}: select the working run shell script',
                    initialdir=str(initial), filetypes=[('Shell script', '*.sh')])
                if not chosen:
                    raise RuntimeError(f'{title}: 실행 스크립트 선택이 취소되었습니다.')
                path = Path(chosen)
            path = path.resolve()
            selected.append(path)
            config[key] = str(path)
        tmp = CONFIG.with_suffix('.tmp')
        tmp.write_text(json.dumps(config, indent=2, ensure_ascii=False) + '\n')
        tmp.replace(CONFIG)
        return selected

    def start(self):
        try:
            paths = self.select_scripts()
            logdir = BASE / 'log' / time.strftime('%Y%m%d_%H%M%S')
            logdir.mkdir(parents=True, exist_ok=True)
            for (key, title, _), path, rect in zip(SPECS, paths, self.rects):
                log = (logdir / f'{key}.log').open('w')
                try:
                    proc = subprocess.Popen(['bash', str(path)], cwd=str(path.parent),
                                            stdout=log, stderr=subprocess.STDOUT,
                                            start_new_session=True,
                                            env={**os.environ, 'PYTHONUNBUFFERED': '1'})
                finally:
                    log.close()
                self.jobs.append(dict(key=key, title=title, proc=proc, group=proc.pid,
                                      rect=rect, windows=set(), last='Starting'))
            self.started = time.monotonic()
            self.root.after(500, self.tick)
        except Exception as exc:
            messagebox.showerror('Camera dashboard', str(exc), parent=self.bar)
            self.close()

    def tile(self, wid, rect):
        x, y, w, h = rect
        remove_window_states(wid)
        no_decorations(wid)
        run('wmctrl', '-ir', wid, '-e', f'0,{x},{y},{w},{h}')
        run('xdotool', 'windowraise', wid)

    def tick(self):
        if self.closing:
            return
        windows = []
        for line in run('wmctrl', '-lp').splitlines():
            fields = line.split(None, 4)
            if len(fields) >= 4:
                try:
                    windows.append((fields[0], int(fields[2])))
                except ValueError:
                    pass
        texts = []
        for job in self.jobs:
            owned = {wid for wid, pid in windows if group_of(pid) == job['group']}
            # Tile the first app window only: registration dialogs keep their normal size/focus.
            alive = job['windows'] & owned
            if not alive and owned:
                wid = next(wid for wid, pid in windows if wid in owned)
                self.tile(wid, job['rect'])
                job['windows'] = {wid}
            elif not owned:
                job['windows'].clear()
            code = job['proc'].poll()
            if job['windows']:
                state = 'Running'
            elif code is not None:
                state = f'Exited({code}); see log/{job["key"]}.log'
            elif time.monotonic() - self.started > 60:
                state = 'Waiting for window; see log'
            else:
                state = 'Starting'
            if job['last'] != state:
                print(f'[APP] {job["key"]}: {state}; windows={sorted(job["windows"])}; '
                      f'group={job["group"]}', flush=True)
                job['last'] = state
            texts.append(f'{job["title"]}: {state}')
        self.status.set('   |   '.join(texts))
        self.root.lower()
        self.bar.lift()
        self.root.after(1500, self.tick)

    def close(self):
        if self.closing:
            return
        self.closing = True
        self.status.set('Closing all three camera applications...')
        # Signal the process groups we created, including children after launcher exit.
        for job in self.jobs:
            try:
                os.killpg(job['group'], signal.SIGTERM)
            except ProcessLookupError:
                pass
        self.deadline = time.monotonic() + 5
        self.root.after(100, self.finish_close)

    def finish_close(self):
        for job in self.jobs:
            job['proc'].poll()
        groups = {group_of(p.name) for p in Path('/proc').iterdir() if p.name.isdigit()}
        alive = [j for j in self.jobs if j['group'] in groups]
        if alive and time.monotonic() < self.deadline:
            self.root.after(100, self.finish_close)
            return
        for job in alive:
            try:
                os.killpg(job['group'], signal.SIGKILL)
            except ProcessLookupError:
                pass
        for job in self.jobs:
            try:
                job['proc'].wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        self.root.destroy()


def main():
    for cmd in ('wmctrl', 'xdotool', 'xprop'):
        if not shutil.which(cmd):
            raise SystemExit('Install dependencies: sudo apt install python3-tk wmctrl xdotool x11-utils')
    if not os.environ.get('DISPLAY') or os.environ.get('XDG_SESSION_TYPE') == 'wayland':
        raise SystemExit('Run from the OrangePi X11 desktop (Wayland is unsupported).')
    if not run('wmctrl', '-m').strip():
        raise SystemExit('X11 window manager unavailable. Run from the OrangePi desktop terminal.')
    lock = (BASE / 'dashboard.lock').open('w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Dashboard already running.')
    root = tk.Tk()
    if root.winfo_screenwidth() < 1920 or root.winfo_screenheight() < 1080:
        root.withdraw()
        messagebox.showerror('Display resolution', '1920x1080 이상의 데스크톱 해상도가 필요합니다.')
        root.destroy()
        return
    dashboard = Dashboard(root)
    def callback_error(kind, value, tb):
        traceback.print_exception(kind, value, tb)
        dashboard.status.set('Dashboard error: see log/dashboard_*.log')
        dashboard.bar.lift()
    root.report_callback_exception = callback_error
    pending_signal = []
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda s, f: pending_signal.append(s))
    def check_signal():
        if pending_signal:
            dashboard.close()
        if not dashboard.closing:
            root.after(150, check_signal)
    root.after(150, check_signal)
    try:
        root.mainloop()
    finally:
        for job in dashboard.jobs:
            try:
                os.killpg(job['group'], signal.SIGKILL)
            except ProcessLookupError:
                pass
        lock.close()


if __name__ == '__main__':
    main()
