import io
import json
from datetime import datetime,timedelta,timezone
from pathlib import Path
import sys
import tempfile
import unittest
from fastapi.testclient import TestClient
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
import sensor_web as web

class WebTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.old=web.DATA_FILE
        web.DATA_FILE=Path(self.tmp.name)/'latest.json'
        self.enabled=web.TUNNEL_ENABLED
        web.TUNNEL_ENABLED=False
        self.client=TestClient(web.app)
    def tearDown(self):
        self.client.close()
        web.DATA_FILE=self.old
        web.TUNNEL_ENABLED=self.enabled
        self.tmp.cleanup()
    def sample(self,phase='running',age=0):
        data=json.loads((BASE/'examples/latest.sample.json').read_text())
        data['phase']=phase
        data['timestamp']=(datetime.now(timezone.utc)-timedelta(seconds=age)).isoformat()
        web.DATA_FILE.write_text(json.dumps(data))
        return data
    def test_orangepi_page_and_default_data_path(self):
        response=self.client.get('/')
        self.assertEqual(response.status_code,200)
        self.assertIn('OrangePi 5 Plus',response.text)
        source=(BASE/'sensor_web.py').read_text()
        self.assertNotIn('nfs/mec_sensor_web',source)
    def test_uploaded_schema_is_renderable_but_stopped_is_not_live(self):
        data=self.sample('stopped')
        result=self.client.get('/api/latest').json()
        self.assertEqual(result['_web']['state'],'stopped')
        self.assertEqual(result['sensors'],data['sensors'])
        self.assertEqual([s['model'] for s in result['sensors']],['ZEH100','ZPHS01C','ZCE04B'])
    def test_running_and_stale_data_are_distinguished(self):
        self.sample()
        self.assertEqual(self.client.get('/api/latest').json()['_web']['state'],'updating')
        self.sample(age=30)
        self.assertEqual(self.client.get('/api/latest').json()['_web']['state'],'stale')
    def test_missing_and_invalid_json_are_explicit(self):
        self.assertEqual(self.client.get('/api/latest').status_code,503)
        web.DATA_FILE.write_text('{broken')
        self.assertEqual(self.client.get('/api/latest').json()['error'],'unreadable_data')
    def test_tunnel_announcement_is_saved_for_the_existing_gui(self):
        manager=web.TunnelManager(web.DATA_FILE.parent/'web_tunnel.json',8000)
        try:
            process=type('Process',(),{'stdout':io.StringIO('INF https://test-sensor.trycloudflare.com\nINF Registered tunnel connection\n')})()
            manager.read_output(process)
            status=json.loads(manager.path.read_text())
            self.assertEqual(status['state'],'connected')
            self.assertEqual(status['url'],'https://test-sensor.trycloudflare.com')
        finally:
            manager.stop()

    def test_future_clock_and_invalid_numeric_values(self):
        self.sample(age=-60)
        self.assertEqual(self.client.get('/api/latest').json()['_web']['state'],'clock_error')
        web.DATA_FILE.write_text('{"timestamp":"2026-10-23T00:00:00+00:00","sensors":[],"bad":NaN}')
        self.assertEqual(self.client.get('/api/latest').status_code,503)

    def test_tunnel_child_starts_and_stops_without_leaking(self):
        import os
        import sys
        import time
        from unittest.mock import patch
        binary=Path(self.tmp.name)/'cloudflared'
        binary.write_text('#!'+sys.executable+'\nimport time\nprint("https://local-test.trycloudflare.com",flush=True)\nprint("Registered tunnel connection",flush=True)\ntime.sleep(30)\n')
        binary.chmod(0o755)
        manager=web.TunnelManager(web.DATA_FILE.parent/'web_tunnel.json',8000)
        with patch.dict(os.environ,PATH=str(binary.parent)+os.pathsep+os.environ.get('PATH','')):
            manager.start()
            process=None
            try:
                deadline=time.monotonic()+5
                while time.monotonic()<deadline:
                    if manager.snapshot()['state']=='connected':
                        process=manager.process
                        break
                    time.sleep(.02)
                self.assertIsNotNone(process)
            finally:
                manager.stop()
            self.assertFalse(manager.worker.is_alive())
            self.assertIsNotNone(process.poll())
            self.assertEqual(manager.snapshot()['state'],'stopped')
