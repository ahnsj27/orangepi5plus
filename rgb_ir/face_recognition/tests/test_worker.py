import ast
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import xcg1200_camera as c

class Signal:
    def emit(self, *args):
        pass

class WorkerTests(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).resolve().parents[1]/'face_gui_rknn_demo.py'
        tree=ast.parse(path.read_text())
        worker=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='VideoWorker')
        self.cv2=Mock()
        self.cap=self.cv2.VideoCapture.return_value
        self.cap.isOpened.return_value=True
        self.cap.read.return_value=(True,object())
        self.validate=Mock()
        self.led=Mock()
        self.ns=dict(QThread=object,pyqtSignal=lambda *a:Signal(),QImage=object,
                     threading=threading,Optional=__import__('typing').Optional,
                     cv2=self.cv2,validate_node=self.validate,set_camera_led=self.led,
                     time=SimpleNamespace(sleep=lambda x:None),subprocess=Mock())
        exec(compile(ast.Module(body=[worker],type_ignores=[]),str(path),'exec'),self.ns)
        rgb=c.CameraNode(2,'IR USB Camera','0bda','2719','usb-rgb','uvcvideo',True)
        ir=c.CameraNode(4,'USB IRCamera','0bda','2719','usb-ir','uvcvideo',True)
        self.args=SimpleNamespace(threshold=.45,camera=2,rgb_camera=2,ir_camera=4,
                                  camera_nodes={2:rgb,4:ir},width=1280,height=720,fps=30,
                                  led_off_value=0,led_on_value=1,db='unused')
        self.worker=self.ns['VideoWorker'](self.args)

    def test_open_unknown_camera_never_opens_capture(self):
        with self.assertRaises(RuntimeError):
            self.worker.open_camera(0)
        self.cv2.VideoCapture.assert_not_called()

    def test_open_revalidates_identity_and_sets_led_off_after_first_frame(self):
        self.worker.open_camera(2)
        self.validate.assert_called_once_with(self.args.camera_nodes[2])
        self.assertTrue(self.led.called,'opening a stream must explicitly turn LED off')
        self.cap.read.assert_called_once()

    def test_led_failure_releases_capture(self):
        self.led.side_effect=RuntimeError('LED rejected')
        with self.assertRaises(RuntimeError):
            self.worker.open_camera(2)
        self.cap.release.assert_called_once()

    def test_button_led_request_is_queued(self):
        self.worker.set_led(True)
        self.assertTrue(self.worker.pending_led)
        self.led.assert_not_called()

    def test_startup_led_off_precedes_model_loading(self):
        order=[]
        self.ns['FaceDB']=lambda p:SimpleNamespace(unique_names=[])
        self.led.side_effect=lambda *a,**kw:order.append('off')
        def model(**kw):
            order.append('model')
            raise RuntimeError('test ends before model init')
        self.ns['RetinaFaceDetector']=model
        for key,value in dict(det_model='m',det_input_h=480,det_input_w=640,det_name='retinaface',core='012',det_data_format='nhwc',det_color='bgr').items():
            setattr(self.args,key,value)
        self.worker.run()
        self.assertEqual(order[:3],['off','off','model'])

if __name__=='__main__': unittest.main()
