"""Cooperative pause outside measured query time; shared by future runner workers."""
import json
import os
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'


def wait_at_question_boundary(phase,config_id):
    announced=False
    while True:
        try:pending=json.loads((RESULTS/'terminal_control.json').read_text()).get('pending')
        except (OSError,ValueError):pending=False
        if not pending:return
        if not announced:
            start=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]
            record=dict(state='paused',phase=phase,config_id=config_id,pid=os.getpid(),
                        start=start,at=time.time(),pause_protocol=1,
                        note='Paused between questions; previous answers already saved')
            for name in ('pause_ready.json','active.json'):
                path=RESULTS/name;temporary=path.with_suffix('.tmp')
                temporary.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)
            announced=True
        time.sleep(.5)
