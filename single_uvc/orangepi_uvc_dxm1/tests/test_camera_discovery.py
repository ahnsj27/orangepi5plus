import tempfile
import unittest
from pathlib import Path
from camera_discovery import discover_camera
from core import Mode

class DiscoveryTests(unittest.TestCase):
    def make_node(self,root,index,usb='1-3',product='2093',vid='1bcf',pid='2ccb',serial=''):
        parent=root/'devices'/usb
        parent.mkdir(parents=True,exist_ok=True)
        for key,value in [('idVendor',vid),('idProduct',pid),('product',product),('serial',serial)]:
            (parent/key).write_text(value)
        device=parent/'interface'
        device.mkdir(exist_ok=True)
        node=root/'class/video4linux'/f'video{index}'
        node.mkdir(parents=True)
        (node/'device').symlink_to(device)
        (node/'name').write_text(product)

    def test_changed_video_number_and_metadata_node(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            self.make_node(root,7)
            self.make_node(root,8)
            def probe(device): return [Mode('MJPG',1280,720,30)] if device=='/dev/video7' else []
            result=discover_camera(sysfs_root=root/'class/video4linux',probe=probe)
            self.assertEqual(result.device,'/dev/video7')

    def test_unrelated_camera_is_never_used(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            self.make_node(root,0,vid='046d',pid='0825',product='Other webcam')
            with self.assertRaisesRegex(RuntimeError,'XCG15357D116'):
                discover_camera(sysfs_root=root/'class/video4linux',probe=lambda d:[1])

    def test_model_name_match_without_matching_usb_id(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            self.make_node(root,12,product='XCG15357D116 USB Camera',vid='1234',pid='5678')
            result=discover_camera(sysfs_root=root/'class/video4linux',probe=lambda d:[1])
            self.assertEqual(result.device,'/dev/video12')

    def test_duplicate_usb_cameras_require_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            self.make_node(root,2,usb='1-1',serial='A')
            self.make_node(root,6,usb='1-2',serial='B')
            with self.assertRaisesRegex(RuntimeError,'Multiple'):
                discover_camera(sysfs_root=root/'class/video4linux',probe=lambda d:[1])
            result=discover_camera(sysfs_root=root/'class/video4linux',probe=lambda d:[1],serial='B')
            self.assertEqual(result.device,'/dev/video6')

if __name__=='__main__': unittest.main()
