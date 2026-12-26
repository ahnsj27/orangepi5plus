import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
BASE = Path(__file__).resolve().parents[1]
APP = BASE/'apps/xcg11860_stereo_depth_deepx_person_v1_2.py'
RUNNER = BASE/'runners/run_xcg11860_stereo_depth_deepx_person_v1_3.sh'

class VerifiedStereoTests(unittest.TestCase):
    def test_uploaded_algorithms_are_preserved(self):
        self.assertTrue(APP.is_file(), 'Bundle the verified OrangePi stereo app')
        tree=ast.parse(APP.read_text())
        nodes=[ast.dump(n) for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name!='main']
        expected='acd35c6621edaa6f2f0e4bab075addac3b0975418c944247adf90fed29e9b780'
        self.assertEqual(hashlib.sha256('\n'.join(nodes).encode()).hexdigest(),expected)

    def test_runner_preserves_verified_resources_and_capture_options(self):
        self.assertTrue(RUNNER.is_file(), 'Use the uploaded v1_3 launcher settings')
        with tempfile.TemporaryDirectory(prefix='verified stereo ') as tmp:
            root=Path(tmp)
            sdk=root/'sdk'
            original=root/'stereo'
            original.mkdir()
            examples=sdk/'dx-runtime/dx_app/src/python_example'
            (examples/'common').mkdir(parents=True)
            config=examples/'object_detection/yolov5s/config.json'
            config.parent.mkdir(parents=True)
            config.write_text('{}')
            model=sdk/'workspace/res/models/models-2_3_0/YoloV5S.dxnn'
            model.parent.mkdir(parents=True)
            model.touch()
            (original/'stereo_calibration.yml').touch()
            python=sdk/'dx-runtime/venv-dx-runtime/bin/python'
            python.parent.mkdir(parents=True)
            python.write_text('#!'+sys.executable+'\nimport json,os,sys\nfrom pathlib import Path\nPath(os.environ["TEST_CAPTURE"]).write_text(json.dumps([sys.argv[1:],os.environ["DX_ROOT"],os.environ["PYTHONPATH"]]))\n')
            python.chmod(0o755)
            output=root/'arguments.json'
            env=dict(os.environ,DX_SDK_ROOT=str(sdk),ORANGEPI_ORIGINAL_DIR=str(original),ORANGEPI_DASH_APP=str(APP),ORANGEPI_DASH_LIB=str(BASE),TEST_CAPTURE=str(output))
            for name in ('DX_MODEL','DX_PYTHON','STEREO_CALIBRATION','DX_CONFIG'): env.pop(name,None)
            result=subprocess.run(['bash',str(RUNNER),'--capture-fps','10'],env=env,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)
            args,dx_root,pythonpath=json.loads(output.read_text())
            self.assertEqual(args[0],str(APP))
            self.assertEqual(args[args.index('--dx-model')+1],str(model))
            self.assertEqual(args[args.index('--calibration')+1],str(original/'stereo_calibration.yml'))
            self.assertEqual(args[args.index('--process-scale')+1],'0.5')
            self.assertEqual(args[args.index('--num-disparities')+1],'96')
            self.assertEqual(args[-2:],['--capture-fps','10'])
            self.assertEqual(dx_root,str(sdk))
            self.assertIn(str(BASE),pythonpath.split(':'))
