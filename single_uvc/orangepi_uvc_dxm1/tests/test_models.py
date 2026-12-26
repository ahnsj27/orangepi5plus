import tempfile
import unittest
from pathlib import Path
from core import find_yolov5_model

class ModelTests(unittest.TestCase):
    def test_finds_current_version_and_lowercase_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = root/'workspace/res/models/models-2_4_0/yolov5-s_640x640.dxnn'
            expected.parent.mkdir(parents=True)
            expected.touch()
            self.assertEqual(find_yolov5_model(root,root/'dx-runtime/dx_app'),expected)

    def test_excludes_face_pose_ppu_and_other_families(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/'workspace/res/models/current'
            folder.mkdir(parents=True)
            for name in ['YOLOv5s_Face','YoloV5S_PPU','YOLOV5Pose','YOLOV11N']:
                (folder/(name+'.dxnn')).touch()
            with self.assertRaisesRegex(RuntimeError,'--model'):
                find_yolov5_model(root,root/'dx-runtime/dx_app')

    def test_newest_model_directory_is_preferred(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for version in ['2_3_0','2_10_0']:
                model=root/f'workspace/res/models/models-{version}/YoloV5S.dxnn'
                model.parent.mkdir(parents=True)
                model.touch()
            self.assertIn('models-2_10_0',str(find_yolov5_model(root,root/'dx-runtime/dx_app')))

if __name__=='__main__': unittest.main()
