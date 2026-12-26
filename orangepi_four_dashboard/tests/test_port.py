import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

BASE = Path(__file__).resolve().parents[1]

class PortTests(unittest.TestCase):
    def test_all_local_imports_resolve_after_rename(self):
        missing = []
        for path in BASE.rglob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                names = [node.module] if isinstance(node, ast.ImportFrom) else ([x.name for x in node.names] if isinstance(node, ast.Import) else [])
                for name in names:
                    if name and name.startswith(('orangepi_embed', 'orangepi_snapshot', 'orangepi_embed', 'orangepi_snapshot')):
                        if not any((folder / (name + '.py')).exists() for folder in (BASE, BASE / 'apps')):
                            missing.append((path.name, name))
        self.assertEqual(missing, [])

    def test_installer_uses_actual_orangepi_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, HOME=tmp, XDG_DATA_HOME=tmp + '/data')
            proc = subprocess.run(['bash', str(BASE / 'install_orangepi_four_dashboard_launcher.sh')], env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            entry = Path(tmp, 'data/applications/orangepi-four-dashboard.desktop').read_text()
            self.assertIn('run_orangepi_four_dashboard.sh', entry)

    def test_face_runner_preserves_standalone_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            app = folder / 'embedded.py'
            app.write_text("import json, os, sys; print(json.dumps([os.getcwd(), sys.argv[1:]]))")
            (folder / 'run_gui_face_recognition.sh').write_text('''#!/bin/bash
set -eu
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
exec /usr/bin/python3 "$SCRIPT_DIR/face_gui_rk3588.py" --det-model "$SCRIPT_DIR/models_rk3588/det.rknn" --rec-preprocess none "$@"
''')
            env = dict(os.environ, ORANGEPI_DASH_LIB=str(BASE), ORANGEPI_ORIGINAL_DIR=tmp, ORANGEPI_DASH_APP=str(app))
            proc = subprocess.run(['bash', str(BASE / 'runners/run_gui_face_recognition.sh'), '--threshold', '0.45'], env=env, text=True, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            import json
            cwd, args = json.loads(proc.stdout)
            self.assertEqual(cwd, tmp)
            self.assertEqual(args, ['--det-model', tmp + '/models_rk3588/det.rknn', '--rec-preprocess', 'none', '--threshold', '0.45'])

class DirectoryTests(unittest.TestCase):
    def test_auto_finds_rk3588_original_and_rejects_duplicates(self):
        sys.path.insert(0, str(BASE))
        from orangepi_four_dashboard import APPS, RUNNERS, resolve_directories
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {'search_root': tmp}
            for role in APPS:
                config[role] = {'directory': 'auto', 'args': []}
                directory = root / role
                directory.mkdir()
                (directory / APPS[role]).touch()
                (directory / RUNNERS[role]).touch()
            result = resolve_directories(config)
            self.assertEqual(result['face'], root / 'face')
            duplicate = root / 'face_backup'
            duplicate.mkdir()
            (duplicate / APPS['face']).touch()
            (duplicate / RUNNERS['face']).touch()
            with self.assertRaisesRegex(ValueError, 'face'):
                resolve_directories(config)
            config['face']['directory'] = str(root / 'face')
            self.assertEqual(resolve_directories(config)['face'], root / 'face')

    def test_check_runs_without_display_or_devices(self):
        import json
        sys.path.insert(0, str(BASE))
        from orangepi_four_dashboard import APPS, RUNNERS
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {'search_root': tmp}
            for role in APPS:
                directory = root / role
                directory.mkdir()
                config[role] = {'directory': str(directory), 'args': []}
                (directory / APPS[role]).touch()
                (directory / RUNNERS[role]).write_text('exec python3 "$SCRIPT_DIR/face_gui_rk3588.py" "$@"' if role == 'face' else '#!/bin/bash\n')
            path = root / 'config.json'
            path.write_text(json.dumps(config))
            env = dict(os.environ)
            env.pop('DISPLAY', None)
            result = subprocess.run([sys.executable, str(BASE / 'orangepi_four_dashboard.py'), '--check', '--config', str(path)], env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)['face'], str(root / 'face'))

class LegacyStereoTests(unittest.TestCase):
    def test_existing_v1_stereo_folder_is_accepted_without_v2_pair(self):
        sys.path.insert(0, str(BASE))
        from orangepi_four_dashboard import APPS, RUNNERS, resolve_directories
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {'search_root': tmp}
            for role in APPS:
                directory = root / role
                directory.mkdir()
                config[role] = {'directory': 'auto', 'args': []}
                if role == 'stereo':
                    (directory / 'xcg11860_stereo_depth_deepx_person_v1_4.py').touch()
                    (directory / 'stereo_calibration_xcg11860_1920x1080_baseline50mm.yml').touch()
                else:
                    (directory / APPS[role]).touch()
                    (directory / RUNNERS[role]).touch()
            self.assertEqual(resolve_directories(config)['stereo'], root / 'stereo')
            config['stereo']['directory'] = str(root / 'stereo')
            self.assertEqual(resolve_directories(config)['stereo'], root / 'stereo')

class VerifiedFaceTests(unittest.TestCase):
    def test_demo_face_launcher_activation_and_options_are_reused(self):
        import json
        with tempfile.TemporaryDirectory(prefix='face test ') as tmp:
            folder = Path(tmp)
            (folder / 'activate').write_text('export FACE_ACTIVATION_TEST=active\n')
            app = folder / 'embedded.py'
            app.write_text("import json,os,sys; print(json.dumps([os.environ.get('FACE_ACTIVATION_TEST'),os.getcwd(),sys.argv[1:]]))")
            (folder / 'run_gui_face_recognition.sh').write_text('''#!/bin/bash
set -e
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
source "$SCRIPT_DIR/activate"
exec python3 "$SCRIPT_DIR/face_gui_rknn_demo.py" --camera 2 --rgb-camera 2 --ir-camera 0 --det-model "$SCRIPT_DIR/models/retinaface_mobilenet0.25_480x640.rknn" --rec-model "$SCRIPT_DIR/models/auraface.rknn" --rec-data-format nchw --rec-color bgr --rec-preprocess none --threshold 0.45
''')
            env = dict(os.environ, ORANGEPI_DASH_LIB=str(BASE), ORANGEPI_ORIGINAL_DIR=tmp, ORANGEPI_DASH_APP=str(app))
            result = subprocess.run(['bash', str(BASE/'runners/run_gui_face_recognition.sh'), '--fps', '15'], env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            active, cwd, args = json.loads(result.stdout)
            self.assertEqual(active, 'active')
            self.assertEqual(cwd, tmp)
            self.assertEqual(args[args.index('--rec-model')+1], str(folder/'models/auraface.rknn'))
            self.assertEqual(args[-2:], ['--fps','15'])

    def test_verified_face_detector_and_database_defaults(self):
        import argparse
        source = BASE/'apps/face_gui_rknn_demo.py'
        self.assertTrue(source.is_file(), 'Verified face application must be bundled')
        tree = ast.parse(source.read_text())
        parser = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'parse_args')
        ns = {'argparse':argparse}
        exec(compile(ast.Module(body=[parser], type_ignores=[]), str(source), 'exec'), ns)
        from unittest.mock import patch
        with patch.object(sys, 'argv', [str(source), '--det-model','det.rknn','--rec-model','auraface.rknn']):
            args = ns['parse_args']()
        self.assertEqual((args.det_input_h,args.det_input_w), (480,640))
        self.assertEqual(args.db,'faces_db.npz')
        self.assertEqual(args.core,'012')
