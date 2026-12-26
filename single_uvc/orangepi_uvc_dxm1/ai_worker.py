"""Bounded asynchronous AI processing; capture never waits for model loading."""
import threading
import time
import traceback


class AIWorker:
    def __init__(self, factory):
        self.factory = factory
        self.enabled = threading.Event()
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.lock = threading.Lock()
        self.frame = None
        self.generation = 0
        self.result = dict(state='off',error='',detections=[],infer_ms=0.,
                           fps=0.,timestamp=0.,render=None)
        self.thread = threading.Thread(target=self.run,name='dx-inference',daemon=True)
        self.thread.start()

    def set_enabled(self, enabled):
        with self.lock:
            self.generation += 1
            self.frame = None
            self.result = dict(state='loading' if enabled else 'off',error='',
                               detections=[],infer_ms=0.,fps=0.,timestamp=0.,render=None)
            if enabled: self.enabled.set()
            else: self.enabled.clear()
        self.wake.set()

    def submit(self,frame):
        if self.enabled.is_set():
            with self.lock: self.frame = frame
            self.wake.set()

    def snapshot(self):
        with self.lock: return self.result.copy()

    def close(self):
        self.stop.set()
        self.wake.set()
        self.thread.join(timeout=.2)

    def run(self):
        detector = None
        while not self.stop.is_set():
            self.wake.wait(.1)
            self.wake.clear()
            with self.lock:
                frame,self.frame = self.frame,None
                generation = self.generation
            if frame is None or not self.enabled.is_set(): continue
            try:
                if detector is None: detector = self.factory()
                # A completed model load must not revive an AI request canceled meanwhile.
                if self.stop.is_set() or not self.enabled.is_set(): continue
                with self.lock:
                    if generation != self.generation: continue
                started = time.perf_counter()
                detections,infer_ms = detector.detect(frame)
                elapsed = time.perf_counter()-started
                with self.lock:
                    if generation == self.generation and self.enabled.is_set():
                        self.result = dict(state='ready',error='',detections=detections,
                            infer_ms=infer_ms,fps=1/max(elapsed,1e-6),
                            timestamp=time.monotonic(),render=detector.render)
            except Exception as exc:
                traceback.print_exc()
                detector = None
                with self.lock:
                    if generation == self.generation:
                        self.enabled.clear()
                        self.frame = None
                        self.result = dict(state='error',error=str(exc),detections=[],
                            infer_ms=0.,fps=0.,timestamp=0.,render=None)
