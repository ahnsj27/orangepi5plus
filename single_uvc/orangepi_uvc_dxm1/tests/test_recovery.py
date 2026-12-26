import tempfile
import threading
import time
import unittest
from pathlib import Path
from core import resolve_sdk
from ai_worker import AIWorker

class RecoveryTests(unittest.TestCase):
    def test_finds_actual_sdk_despite_stale_environment_path(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            root = home/'nfs/deepx/dx-all-suite'
            file = root/'dx-runtime/dx_app/src/python_example/common/processors/yolo_postprocessor.py'
            file.parent.mkdir(parents=True)
            file.touch()
            self.assertEqual(resolve_sdk(home/'dx-all-suite', home=home)[0],root)

    def test_ai_failure_does_not_escape_into_capture_caller(self):
        def missing(): raise RuntimeError('SDK missing')
        worker = AIWorker(missing)
        try:
            worker.set_enabled(True)
            worker.submit('frame')
            deadline = time.monotonic()+2
            while worker.snapshot()['state'] != 'error' and time.monotonic()<deadline:
                time.sleep(.01)
            self.assertEqual(worker.snapshot()['state'],'error')
            self.assertIn('SDK missing',worker.snapshot()['error'])
            self.assertFalse(worker.enabled.is_set())
            worker.submit('next preview frame')
        finally: worker.close()

    def test_successful_inference_and_disable_clear_results(self):
        class FakeDetector:
            def detect(self,frame): return ['person'],2.0
            def render(self,frame,results): return (frame,results)
        worker = AIWorker(FakeDetector)
        try:
            worker.set_enabled(True)
            worker.submit('camera frame')
            deadline = time.monotonic()+2
            while worker.snapshot()['state'] != 'ready' and time.monotonic()<deadline:
                time.sleep(.01)
            result = worker.snapshot()
            self.assertEqual(result['detections'],['person'])
            self.assertEqual(result['render']('new frame',result['detections']),('new frame',['person']))
            worker.set_enabled(False)
            self.assertEqual(worker.snapshot()['state'],'off')
            self.assertEqual(worker.snapshot()['detections'],[])
        finally: worker.close()

    def test_slow_initialization_does_not_block_frame_submission(self):
        entered,release = threading.Event(),threading.Event()
        class FakeDetector:
            def detect(self,frame): return [],1.0
            def render(self,frame,results): return frame
        def slow():
            entered.set()
            release.wait(2)
            return FakeDetector()
        worker = AIWorker(slow)
        try:
            worker.set_enabled(True)
            worker.submit('frame')
            self.assertTrue(entered.wait(1))
            start = time.monotonic()
            for i in range(100): worker.submit(i)
            self.assertLess(time.monotonic()-start,.2)
            self.assertEqual(worker.snapshot()['state'],'loading')
            worker.set_enabled(False)
            release.set()
        finally:
            release.set()
            worker.close()

if __name__ == '__main__': unittest.main()
