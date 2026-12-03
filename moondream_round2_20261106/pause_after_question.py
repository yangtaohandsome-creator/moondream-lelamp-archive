"""Bridge for a worker started before question-boundary pause support existed.

Wait for its current answer to be saved, then release only that owned worker
tree. The already-gated pipeline retries from saved question IDs on continuation.
"""
import fcntl
import json
import os
from pathlib import Path
import signal
import time
from progress_terminal import ROOT, RESULTS, CONTROL, read, save, proc, same, process_tree


def main():
    singleton=(RESULTS/'pause_after_question.lock').open('a')
    try:fcntl.flock(singleton,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return
    active=read(RESULTS/'active.json')
    identity=proc(active.get('pid',0))
    control=read(CONTROL)
    gates={p['pid'] for p in control.get('gates',[]) if same(p)}
    if (not control.get('pending') or not identity or identity['parent'] not in gates
            or str(ROOT/'runner.py') not in identity['cmd'] or '--worker' not in identity['cmd']):return
    phase=active.get('phase');question=active.get('question_id')
    if phase not in ('core','boundary','cue_ablation','temporal') or not question:return
    path=RESULTS/f'{phase}_runs.jsonl'
    position=max(0,path.stat().st_size-1024*1024)
    saved=None
    while same(identity) and read(CONTROL).get('pending'):
        with path.open('rb') as stream:
            stream.seek(position)
            while True:
                start=stream.tell();line=stream.readline()
                if not line or not line.endswith(b'\n'):
                    position=start;break
                try:row=json.loads(line)
                except ValueError:continue
                if row.get('question_id')==question and row.get('config_id')==active.get('config_id'):
                    saved=row;break
        if saved:break
        time.sleep(.1)
    if not saved:return
    with (RESULTS/'terminal_control.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        control=read(CONTROL)
        if not control.get('pending') or not same(identity):return
        # Flush the completed answer before releasing model memory. A next
        # question already started in the old loop is unfinished and reruns.
        with path.open('rb') as stream:os.fsync(stream.fileno())
        owned=process_tree(identity['pid'])
        owned.sort(key=lambda p:p['pid']!=identity['pid'])
        for p in owned:
            if same(p):
                try:os.kill(p['pid'],signal.SIGTERM)
                except ProcessLookupError:pass
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            if not any((p:=same(x)) and p['state'] not in ('Z','X') for x in owned):break
            time.sleep(.1)
        for p in owned:
            current=same(p)
            if current and current['state'] not in ('Z','X'):
                try:os.kill(p['pid'],signal.SIGKILL)
                except ProcessLookupError:pass
        action=dict(at=time.time(),action='legacy_worker_checkpoint_pause',worker_pid=identity['pid'],
                    phase=phase,config_id=active['config_id'],last_saved_question=question,
                    reason='User expected pause after current question; old worker had no live pause hook',
                    continuation='Gated supervisor may record a signal exit; pipeline resumes exact saved IDs on retry')
        with (RESULTS/'control_actions.jsonl').open('a') as output:output.write(json.dumps(action,ensure_ascii=False)+'\n')
        control.update(paused_at=time.time(),finishing_processes=0,legacy_checkpoint_pause=action)
        save(CONTROL,control)
        save(RESULTS/'active.json',dict(state='paused',phase=phase,config_id=active['config_id'],
            question_id=question,pid=identity['pid'],at=time.time(),pause_protocol=1,
            note='Answer saved; old worker released; continuation resumes from checkpoint'))
        print(json.dumps(action,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
