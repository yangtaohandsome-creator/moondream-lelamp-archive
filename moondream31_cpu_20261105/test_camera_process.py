"""Real IPC/cancellation lifecycle with a tiny owned child, no camera or model."""
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import psutil
from PIL import Image
import camera_inference


class ProcessTests(unittest.TestCase):
    def test_cancel_kills_owned_descendant_and_discards_stale_events(self):
        worker = '''import json, subprocess, sys
for line in sys.stdin:
    req=json.loads(line)
    p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)'])
    print(json.dumps(dict(kind='status',text='waiting',child=p.pid)),flush=True)
    p.wait()
'''
        with tempfile.TemporaryDirectory() as folder:
            Path(folder,'camera_model_worker.py').write_text(worker)
            with patch.object(camera_inference,'HERE',Path(folder)), patch.object(camera_inference,'PYTHON',Path(sys.executable)):
                engine=camera_inference.InferenceProcess()
                try:
                    engine.submit(Image.new('RGB',(8,8)), 'test')
                    end=time.monotonic()+10
                    child=None
                    while time.monotonic()<end and child is None:
                        for event in engine.poll(): child=event.get('child')
                        time.sleep(.02)
                    self.assertIsNotNone(child)
                    pid=engine.process.pid
                    self.assertNotEqual(os.getpgid(pid),os.getpgrp())
                    engine.close()
                    end=time.monotonic()+3
                    while time.monotonic()<end:
                        if not psutil.pid_exists(child) or psutil.Process(child).status()==psutil.STATUS_ZOMBIE: break
                        time.sleep(.02)
                    self.assertTrue(not psutil.pid_exists(child) or psutil.Process(child).status()==psutil.STATUS_ZOMBIE)
                    self.assertIsNone(engine.process)
                    self.assertEqual(engine.poll(),[])
                finally:
                    engine.close()


if __name__=='__main__': unittest.main()
