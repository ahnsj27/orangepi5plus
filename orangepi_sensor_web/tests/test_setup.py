import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
import launch_web
from web_setup import service_unit,verify_sensor_script

class SetupTests(unittest.TestCase):
    def test_existing_sensor_source_is_checked_without_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            script=Path(tmp)/'three_sensor_monitor.py'
            original='from orangepi_snapshot import SnapshotStore\nstore=SnapshotStore([])\n'
            script.write_text(original)
            helper=Path(tmp)/'orangepi_snapshot.py'
            helper.write_text("DEFAULT='nfs/orangepi_sensor_web/data/latest.json'\n")
            before=script.read_bytes()
            self.assertEqual(verify_sensor_script(script),script)
            self.assertEqual(script.read_bytes(),before)
            script.write_text('print("no JSON hook")\n')
            with self.assertRaisesRegex(ValueError,'JSON'):
                verify_sensor_script(script)
    def test_service_and_manual_start_share_config(self):
        with tempfile.TemporaryDirectory(prefix='web config ') as tmp:
            root=Path(tmp)
            script=root/'gui/three_sensor_monitor.py'
            script.parent.mkdir()
            script.write_text('from orangepi_snapshot import SnapshotStore\nstore=SnapshotStore([])\n')
            script.with_name('orangepi_snapshot.py').write_text("DEFAULT='nfs/orangepi_sensor_web/data/latest.json'")
            output=root/'unit.service'
            args=[sys.executable,str(BASE/'web_setup.py'),'--app-dir',str(root),'--sensor-script',str(script),'--port','8123','--no-tunnel','--user','orangepi','--unit-output',str(output)]
            subprocess.run(args,check=True,capture_output=True,text=True)
            config=json.loads((root/'server_config.json').read_text())
            argv=launch_web.arguments(config)
            self.assertEqual(argv[argv.index('--port')+1],'8123')
            self.assertIn('--no-tunnel',argv)
            self.assertEqual(config['sensor_json'],str(root/'data/latest.json'))
            unit=output.read_text()
            self.assertIn('User=orangepi',unit)
            self.assertIn('launch_web.py',unit)
            self.assertNotIn('mec',unit.lower())
            subprocess.run(args,check=True,capture_output=True,text=True)
            self.assertEqual(len(list((root/'backups').glob('server_config_*.json'))),1)

    def test_standalone_gui_reuses_uart_settings_and_clears_embedding(self):
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            wrapper=root/'run_sensor_gui.py'
            shutil.copy2(BASE/'run_sensor_gui.py',wrapper)
            gui=root/'dashboard/apps/three_sensor_monitor.py'
            gui.parent.mkdir(parents=True)
            gui.write_text('import os,sys,json; print(json.dumps([sys.argv[1:],os.environ.get("ORANGEPI_DASH_PARENT"),os.environ["SENSOR_JSON"]]))')
            (gui.parent.parent/'dashboard_config.json').write_text(json.dumps({'sensor':{'args':['--autoconnect','--zeh100-port','/dev/ttyACM5']}}))
            snapshot=root/'data/latest.json'
            (root/'server_config.json').write_text(json.dumps({'sensor_script':str(gui),'sensor_json':str(snapshot)}))
            env=dict(os.environ,ORANGEPI_DASH_PARENT='123',SENSOR_PYTHON=sys.executable)
            result=subprocess.run([sys.executable,str(wrapper),'--variant','voc'],env=env,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)
            args,parent,data=json.loads(result.stdout)
            self.assertEqual(args,['--autoconnect','--zeh100-port','/dev/ttyACM5','--variant','voc'])
            self.assertIsNone(parent)
            self.assertEqual(data,str(snapshot))

    def test_systemd_accepts_generated_unit_with_space_in_path(self):
        import pwd
        import shutil
        if not shutil.which('systemd-analyze'):
            self.skipTest('systemd-analyze is unavailable')
        with tempfile.TemporaryDirectory(prefix='systemd web ') as tmp:
            root=Path(tmp)
            deployment=root/'deployment with spaces'
            (deployment/'.venv/bin').mkdir(parents=True)
            (deployment/'.venv/bin/python').symlink_to(sys.executable)
            (deployment/'launch_web.py').touch()
            unit=root/'orangepi-sensor-web.service'
            unit.write_text(service_unit(deployment,pwd.getpwuid(os.getuid()).pw_name))
            result=subprocess.run(['systemd-analyze','verify',str(unit)],text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr)
