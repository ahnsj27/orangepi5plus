import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import xcg1200_camera as c
except ImportError:
    c = None

class CameraTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(c, 'XCG1200 identity-based camera discovery is missing')

    def node(self, n, name, vid='0bda', pid='2719', capture=True, usb=None):
        return c.CameraNode(n, name, vid, pid, usb or '/usb/'+name, 'uvcvideo', capture)

    def test_renumbered_pair_excludes_2093_and_metadata(self):
        nodes = [self.node(0,'2093','1bcf','2ccb'),
                 self.node(9,'IR USB Camera',capture=False),
                 self.node(8,'IR USB Camera'), self.node(12,'USB IRCamera')]
        rgb, ir = c.select_pair(nodes)
        self.assertEqual((rgb.index, ir.index), (8, 12))

    def test_same_names_wrong_usb_id_are_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'RGB'):
            c.select_pair([self.node(2,'IR USB Camera','1234'), self.node(4,'USB IRCamera')])

    def test_missing_ir_does_not_fall_back_to_another_camera(self):
        with self.assertRaisesRegex(RuntimeError, 'IR'):
            c.select_pair([self.node(2,'IR USB Camera'),self.node(0,'2093','1bcf','2ccb')])

    def test_ambiguous_role_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'ambiguous'):
            c.select_pair([self.node(2,'IR USB Camera'),self.node(6,'IR USB Camera',usb='/usb/other'),self.node(4,'USB IRCamera')])

    def test_explicit_wrong_index_rejected(self):
        with self.assertRaises(RuntimeError):
            c.select_pair([self.node(2,'IR USB Camera'),self.node(4,'USB IRCamera'),self.node(0,'2093','1bcf','2ccb')],rgb_index=0)

    def test_device_caps_override_physical_device_caps(self):
        self.assertFalse(c.supports_capture(0x80000000|0x04000001, 0x04800000))
        self.assertTrue(c.supports_capture(0x80000000|0x04000001, 0x04000001))

    def test_led_set_checks_readback(self):
        n=self.node(2,'IR USB Camera')
        with patch.object(c,'validate_node'), patch.object(c,'control_command',side_effect=['','backlight_compensation: 1']):
            with self.assertRaisesRegex(RuntimeError,'readback'):
                c.set_led(n,False)

    def test_led_off_success(self):
        n=self.node(2,'IR USB Camera')
        with patch.object(c,'validate_node'), patch.object(c,'control_command',side_effect=['','backlight_compensation: 0']):
            c.set_led(n,False)

    def test_reused_video_number_is_rejected(self):
        n=self.node(2,'IR USB Camera')
        with patch.object(c,'inspect_node',return_value=self.node(2,'2093','1bcf','2ccb')):
            with self.assertRaises(RuntimeError):
                c.validate_node(n)

class InspectionTests(unittest.TestCase):
    def test_sysfs_ancestry_and_per_node_capabilities(self):
        import tempfile
        import struct
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            usb=root/'usb'/'3-1'
            physical=usb/'3-1:1.0'
            physical.mkdir(parents=True)
            for key,val in [('idVendor','0bda'),('idProduct','2719'),('product','IR USB Camera')]:
                (usb/key).write_text(val)
            entry=root/'class'/'video8'
            entry.mkdir(parents=True)
            (entry/'device').symlink_to(physical)
            def ioctl(fd, request, buf, mutate):
                self.assertEqual(request,0x80685600)
                buf[:8]=b'uvcvideo'
                struct.pack_into('=III',buf,80,0,0x84000001,0x04800000)
            with patch('builtins.open',unittest.mock.mock_open()), patch.object(c.fcntl,'ioctl',side_effect=ioctl):
                node=c.inspect_node(8,root/'class')
            self.assertEqual((node.name,node.vid,node.pid),('IR USB Camera','0bda','2719'))
            self.assertEqual(node.usb_path,str(usb))
            self.assertFalse(node.capture,'metadata node must not inherit sibling video capabilities')

if __name__ == '__main__':
    unittest.main()
