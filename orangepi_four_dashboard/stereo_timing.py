"""Low overhead wall-clock timing of the stereo application's actual stages."""
import time


class FrameTimer:
    NAMES = ('capture', 'remap', 'ai', 'depth', 'overlay', 'display')

    def __init__(self, clock=time.monotonic, emit=None, interval=5.0):
        self.clock = clock
        self.emit = emit or (lambda line: print(line, flush=True))
        self.interval = interval
        self.window = clock()
        self.reset()

    def reset(self):
        self.sums = dict.fromkeys(self.NAMES, 0.0)
        self.count, self.total, self.maximum = 0, 0.0, 0.0

    def begin(self):
        self.started = self.previous = self.clock()

    def mark(self, name):
        now = self.clock()
        self.sums[name] += now - self.previous
        self.previous = now

    def finish(self):
        now = self.clock()
        elapsed = now - self.started
        self.total += elapsed
        self.maximum = max(self.maximum, elapsed)
        self.count += 1
        if now - self.window >= self.interval:
            values = ' '.join(f'{name}={self.sums[name]*1000/self.count:.1f}' for name in self.NAMES)
            self.emit(f'[PROFILE] n={self.count} mean_ms: {values} '
                      f'total={self.total*1000/self.count:.1f} max_total={self.maximum*1000:.1f}')
            self.window = now
            self.reset()
