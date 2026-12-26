import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dashboard_core import ROLES, boxes, Supervisor


class LayoutTests(unittest.TestCase):
    def test_grid_and_fullscreen(self):
        self.assertEqual(boxes(None), {
            'stereo': (0, 0, 960, 540), 'face': (960, 0, 960, 540),
            'bms': (0, 540, 960, 540), 'sensor': (960, 540, 960, 540)})
        self.assertEqual(boxes('bms'), {'bms': (0, 0, 1920, 1080)})


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.events = []
        self.s = Supervisor(lambda role: ([sys.executable, '-c',
            'import time; time.sleep(60)'], None, None),
            Path(self.tmp.name), lambda *args: self.events.append(args), grace=.2)

    def tearDown(self):
        self.s.request(set())
        self.until(lambda: not self.s.children)
        self.tmp.cleanup()

    def until(self, condition):
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            self.s.tick()
            if condition(): return
            time.sleep(.02)
        self.fail('Transition did not finish')

    def test_selected_process_survives_and_others_restart(self):
        self.s.request(set(ROLES))
        self.until(lambda: len(self.s.children) == 4)
        old = {k: v.proc.pid for k, v in self.s.children.items()}
        self.s.request({'face'})
        self.until(lambda: set(self.s.children) == {'face'})
        self.assertEqual(self.s.children['face'].proc.pid, old['face'])
        self.s.request(set(ROLES))
        self.until(lambda: len(self.s.children) == 4)
        self.assertEqual(self.s.children['face'].proc.pid, old['face'])
        for role in ('stereo', 'bms', 'sensor'):
            self.assertNotEqual(self.s.children[role].proc.pid, old[role])

    def test_rapid_toggle_does_not_duplicate_processes(self):
        self.s.request(set(ROLES)); self.s.tick()
        self.s.request({'stereo'}); self.s.tick()
        self.s.request({'bms'}); self.s.tick()
        self.s.request(set(ROLES))
        self.until(lambda: len(self.s.children) == 4 and not any(c.stopping for c in self.s.children.values()))
        self.assertEqual(len({c.proc.pid for c in self.s.children.values()}), 4)

    def test_failure_is_visible_without_restart_storm(self):
        self.s.command = lambda role: (['/missing-program'], None, None)
        self.s.request({'stereo'}); self.s.tick(); self.s.tick()
        self.assertEqual(self.s.failed, {'stereo'})
        self.assertTrue(any('missing-program' in str(e) for e in self.events))

    def test_unresponsive_process_is_killed_after_grace(self):
        ready = Path(self.tmp.name) / 'ready'
        self.s.command = lambda role: ([sys.executable, '-c',
            'import signal,time,pathlib; signal.signal(signal.SIGTERM,signal.SIG_IGN); '
            f'pathlib.Path({str(ready)!r}).touch(); time.sleep(60)'], None, None)
        self.s.request({'bms'})
        self.until(ready.exists)
        child = self.s.children['bms']
        self.s.request(set())
        self.until(lambda: not self.s.children)
        self.assertEqual(child.proc.returncode, -9)


if __name__ == '__main__': unittest.main()
