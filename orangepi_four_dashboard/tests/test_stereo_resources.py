import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

class StereoResourceTests(unittest.TestCase):
    def resolver(self):
        spec = importlib.util.find_spec('stereo_resources')
        self.assertIsNotNone(spec, 'Model lookup must support SDK model folders other than models-2_4_0')
        from stereo_resources import resolve_model
        return resolve_model

    def test_model_in_new_sdk_version_folder_is_found(self):
        resolve = self.resolver()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root/'sdk/workspace/res/models/models-2_5_0/yolov5-s_640x640.dxnn'
            model.parent.mkdir(parents=True)
            model.touch()
            self.assertEqual(resolve(root/'sdk',root/'stereo'), model)

    def test_explicit_missing_model_does_not_fall_back(self):
        resolve = self.resolver()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                resolve(Path(tmp),Path(tmp),str(Path(tmp)/'missing.dxnn'))

    def test_ambiguous_models_require_explicit_selection(self):
        resolve = self.resolver()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('a','b'):
                directory=root/name
                directory.mkdir()
                (directory/'yolov5-s_640x640.dxnn').touch()
            with self.assertRaisesRegex(ValueError, 'DX_MODEL'):
                resolve(root,root/'original')

    def test_ppu_or_different_model_is_not_substituted(self):
        resolve = self.resolver()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'YoloV5S_PPU.dxnn').touch()
            with self.assertRaisesRegex(FileNotFoundError, 'DX_MODEL'):
                resolve(root,root/'original')

    def test_runner_uses_discovered_model_before_import_probe(self):
        import os
        import subprocess
        with tempfile.TemporaryDirectory(prefix='stereo sdk ') as tmp:
            root=Path(tmp)
            sdk=root/'sdk'
            original=root/'original'
            original.mkdir()
            examples=sdk/'dx-runtime/dx_app/src/python_example'
            (examples/'common').mkdir(parents=True)
            config=examples/'object_detection/yolov5s/config.json'
            config.parent.mkdir(parents=True)
            config.write_text('{}')
            model=sdk/'workspace/res/models/new-version/yolov5-s_640x640.dxnn'
            model.parent.mkdir(parents=True)
            model.touch()
            (original/'stereo_calibration_xcg11860_1920x1080_baseline50mm.yml').touch()
            probe=root/'probe-python'
            probe.write_text('#!/bin/bash\nexit 0\n')
            probe.chmod(0o755)
            env=dict(os.environ,ORANGEPI_DASH_LIB=str(BASE),ORANGEPI_ORIGINAL_DIR=str(original),
                     ORANGEPI_DASH_APP=str(BASE/'apps/xcg11860_stereo_depth_deepx_person_v2.py'),
                     DX_SDK_ROOT=str(sdk),DX_PYTHON=str(probe),DASHBOARD_PYTHON=sys.executable)
            env.pop('DX_MODEL',None)
            result=subprocess.run(['bash',str(BASE/'runners/run_xcg11860_stereo_depth_deepx_person_v2.sh'),'--check'],env=env,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('[INFO] Model: '+str(model),result.stdout)
            override=original/'verified-custom.dxnn'
            override.touch()
            result=subprocess.run(['bash',str(BASE/'runners/run_xcg11860_stereo_depth_deepx_person_v2.sh'),'--check','--dx-model',str(override)],env=env,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('[INFO] Model: '+str(override),result.stdout)
