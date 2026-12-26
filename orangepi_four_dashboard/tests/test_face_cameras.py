from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))

class CameraMappingTests(unittest.TestCase):
    def mapping(self):
        try:
            from face_cameras import resolve_cameras
        except ImportError:
            self.fail('Face cameras must be selected by device identity rather than stale indices')
        return resolve_cameras

    def test_stereo_zero_ir_two_rgb_four_are_mapped_correctly(self):
        resolve=self.mapping()
        args=SimpleNamespace(camera=2,rgb_camera=2,ir_camera=0)
        devices=[{'index':0,'name':'USB Camera','capture':True,'usb_id':'1bcf:0b15'},
                 {'index':1,'name':'USB Camera','capture':False,'usb_id':'1bcf:0b15'},
                 {'index':2,'name':'IR CAMERA','capture':True,'usb_id':''},
                 {'index':3,'name':'IR CAMERA','capture':False,'usb_id':''},
                 {'index':4,'name':'RGB CAMERA','capture':True,'usb_id':''}]
        self.assertEqual(resolve(args,devices),(4,4,2))

    def test_initial_ir_mode_survives_device_renumbering(self):
        resolve=self.mapping()
        args=SimpleNamespace(camera=0,rgb_camera=2,ir_camera=0)
        devices=[{'index':6,'name':'RGB CAMERA','capture':True,'usb_id':''},
                 {'index':8,'name':'IR CAMERA','capture':True,'usb_id':''}]
        self.assertEqual(resolve(args,devices),(8,6,8))

    def test_stereo_is_never_used_when_face_names_are_unknown(self):
        resolve=self.mapping()
        args=SimpleNamespace(camera=2,rgb_camera=2,ir_camera=0)
        devices=[{'index':0,'name':'USB Camera','capture':True,'usb_id':'1bcf:0b15'},
                 {'index':2,'name':'Unknown Camera','capture':True,'usb_id':''}]
        with self.assertRaisesRegex(ValueError,'stereo|스테레오'):
            resolve(args,devices)

    def test_multiple_rgb_devices_require_manual_selection(self):
        resolve=self.mapping()
        args=SimpleNamespace(camera=2,rgb_camera=2,ir_camera=0)
        devices=[{'index':4,'name':'RGB CAMERA','capture':True,'usb_id':''},
                 {'index':6,'name':'RGB CAMERA','capture':True,'usb_id':''},
                 {'index':8,'name':'IR CAMERA','capture':True,'usb_id':''}]
        with self.assertRaisesRegex(ValueError,'RGB'):
            resolve(args,devices)
