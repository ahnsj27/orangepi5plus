"""Layout and asynchronous process lifecycle; no GUI or hardware imports."""
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

ROLES = ('stereo', 'face', 'bms', 'sensor')


def boxes(selected=None):
    if selected is not None:
        if selected not in ROLES:
            raise ValueError(selected)
        return {selected: (0, 0, 1920, 1080)}
    return {role: ((i % 2) * 960, (i // 2) * 540, 960, 540)
            for i, role in enumerate(ROLES)}


@dataclass
class Child:
    proc: subprocess.Popen
    log: object
    stopping: bool = False
    deadline: float = 0
    killed: bool = False


class Supervisor:
    def __init__(self, command, log_dir, event, grace=6.0):
        self.command, self.event, self.grace = command, event, grace
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.children, self.failed, self.wanted = {}, set(), set()

    def request(self, wanted):
        wanted = set(wanted)
        if not wanted <= set(ROLES):
            raise ValueError(wanted)
        self.wanted = wanted
        self.failed.clear()  # An explicit button click also retries failed apps.

    @staticmethod
    def send(child, sig):
        try:
            os.killpg(child.proc.pid, sig)
        except ProcessLookupError:
            pass

    def tick(self):
        now = time.monotonic()
        for role, child in list(self.children.items()):
            rc = child.proc.poll()
            if rc is not None:
                # Clean up any descendants left behind by a launcher that exited.
                self.send(child, signal.SIGKILL)
                child.log.close()
                del self.children[role]
                if not child.stopping:
                    self.failed.add(role)
                    self.event(role, f'종료됨 (code {rc}) · log/{role}.log 확인')
                else:
                    self.event(role, '종료 완료')
                continue
            if role not in self.wanted and not child.stopping:
                child.stopping = True
                child.deadline = now + self.grace
                self.send(child, signal.SIGTERM)
                self.event(role, '종료 중 · 장치 해제 대기')
            if child.stopping and now >= child.deadline and not child.killed:
                self.send(child, signal.SIGKILL)
                child.killed = True
        # Never reopen devices before all apps being stopped have exited.
        if any(c.stopping for c in self.children.values()):
            return
        for role in ROLES:
            if role not in self.wanted or role in self.children or role in self.failed:
                continue
            log = None
            try:
                argv, cwd, env = self.command(role)
                log = (self.log_dir / f'{role}.log').open('ab', buffering=0)
                log.write(f'\n--- {time.strftime("%Y-%m-%d %H:%M:%S")} START ---\n'.encode())
                proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, start_new_session=True)
                self.children[role] = Child(proc, log)
                self.event(role, f'실행 중 · PID {proc.pid}')
            except Exception as exc:
                if log is not None:
                    log.close()
                self.failed.add(role)
                self.event(role, f'실행 실패: {exc}')
