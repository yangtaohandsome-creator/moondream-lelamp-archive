"""Durable, locked stage controller. Independent of an interactive agent's lifetime.

Never treats a missing stage or an unavailable annotation as successful. Existing
healthy runs keep the same PID; a restart reads stage receipts and JSONL keys.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from process_cleanup import terminate_owned_tree

HERE=Path(__file__).resolve().parent
PYTHON=HERE.parent/'moondream_benchmark_20261105/.venv/bin/python'
RESULTS=HERE/'results'


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)


def append(path,value):
    with Path(path).open('a') as f:f.write(json.dumps(value,ensure_ascii=False)+'\n')


def load(path,default=None):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return default


def healthy(pid):
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False


def manifest_info(kind):
    folder=HERE/'frozen'
    return folder/f'{kind}.questions.jsonl',folder/f'{kind}.freeze.json'


def ready(kind):
    manifest,freeze=manifest_info(kind)
    if not manifest.exists() or not freeze.exists():return False
    f=load(freeze)
    return f.get('manifest_sha256')==hashlib.sha256(manifest.read_bytes()).hexdigest() and f.get('validation',{}).get('ok',False)


def selected():
    matrix=load(RESULTS/'runtime_matrix.json')
    if not matrix:raise RuntimeError('Runtime matrix not frozen')
    return ','.join(x['id'] for x in matrix['runnable'])


def stage_command(stage):
    scope=load(HERE/'run_scope.json',{})
    if stage in scope.get('deferred_stages',[]):
        raise RuntimeError('User deferred stage: '+stage)
    manifest,freeze=manifest_info('core' if stage in ('smoke','core_dev','core_test') else stage)
    if stage=='smoke':
        return [str(PYTHON),'-u',str(HERE/'runner.py'),'--manifest',str(manifest),'--freeze',str(freeze),'--phase','smoke','--suite','core','--split','dev','--limit','3']
    if stage in ('core_dev','core_test','boundary','temporal','cue_ablation','temporal_pilot'):
        phase='core' if stage.startswith('core_') else stage
        split='dev' if stage=='core_dev' else 'test' if stage=='core_test' else 'all'
        suite='boundary' if stage=='cue_ablation' else 'temporal' if stage=='temporal_pilot' else phase
        configs=','.join(load(freeze)['configs']) if stage=='temporal_pilot' else selected()
        return [str(PYTHON),'-u',str(HERE/'runner.py'),'--manifest',str(manifest),'--freeze',str(freeze),'--phase',phase,'--suite',suite,'--split',split,'--only',configs]
    if stage=='box':
        return [str(PYTHON),'-u',str(HERE/'box_runtime/benchmark_box.py'),'--resume']
    if stage=='report':
        return [str(PYTHON),'-u',str(HERE/'finalize_round2.py')]
    raise ValueError(stage)


def freeze_matrix():
    from runner import candidates,rows
    smoke=rows(RESULTS/'smoke_runs.jsonl')
    exits=rows(RESULTS/'config_exits.jsonl')
    configs=candidates();runnable=[];unavailable=[]
    for c in configs:
        answers=[r for r in smoke if r['config_id']==c['id'] and r.get('status')=='ok']
        code=next((r['exit_code'] for r in reversed(exits) if r['config_id']==c['id'] and r['phase']=='smoke'),None)
        if len(answers)>=3 and code==0:runnable.append(c)
        else:unavailable.append(dict(config=c,successful_smoke_answers=len(answers),exit_code=code))
    if not runnable:raise RuntimeError('No model passed load/3-question smoke')
    save(RESULTS/'runtime_matrix.json',dict(frozen_at=time.time(),runnable=runnable,unavailable=unavailable,
        source_model_manifest=str(HERE.parent/'moondream_benchmark_20261105/results/manifest.json'),
        notes='Unavailable rows remain explicit; no silent CPU fallback. Differences in engine/arithmetic are documented.'))


def report_progress(state,stage,**extra):
    progress=load(HERE/'progress.json',{})
    progress.update(state=state,phase=stage,updated_at=time.time(),pipeline_pid=os.getpid(),completed=False,**extra)
    save(HERE/'progress.json',progress)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    RESULTS.mkdir(parents=True,exist_ok=True)
    lock=(HERE/'pipeline.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('A healthy pipeline already owns pipeline.lock; refusing duplicate')
    save(RESULTS/'pipeline_pid.json',dict(pid=os.getpid(),started_at=time.time()))
    scope=load(HERE/'run_scope.json',{})
    stages=scope.get('allowed_stages',['smoke','core_dev','core_test','boundary','temporal','box','report'])
    receipt_dir=RESULTS/'stage_receipts';receipt_dir.mkdir(exist_ok=True)
    for stage in stages:
        receipt=load(receipt_dir/f'{stage}.json')
        if receipt and receipt.get('success'):
            if stage=='smoke' and not (RESULTS/'runtime_matrix.json').exists():freeze_matrix()
            continue
        dependency='core' if stage in ('smoke','core_dev','core_test') else stage
        while stage not in ('box','report') and not ready(dependency):
            report_progress('waiting_for_frozen_manifest',stage,waiting_for=dependency)
            print(time.strftime('%Y-%m-%d %H:%M:%S'),stage,'waiting for reviewed frozen manifest',flush=True)
            time.sleep(30)
        script=HERE/'box_runtime/benchmark_box.py' if stage=='box' else HERE/'finalize_round2.py' if stage=='report' else None
        while script is not None and not script.exists():
            report_progress('waiting_for_stage_implementation',stage,waiting_for=str(script))
            print(stage,'waiting for required implementation',flush=True);time.sleep(30)
        succeeded=False
        for attempt in range(1,4):
            report_progress('running',stage,attempt=attempt,model_inference_started=stage!='report')
            command=stage_command(stage)
            began=time.time()
            with (RESULTS/f'pipeline_{stage}.log').open('a') as log:
                child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                save(RESULTS/'pipeline_child.json',dict(stage=stage,pid=child.pid,command=command,at=began))
                def cancel(signum,frame):
                    terminate_owned_tree(child)
                    raise SystemExit(128+signum)
                signal.signal(signal.SIGTERM,cancel);signal.signal(signal.SIGINT,cancel)
                rc=child.wait()
            record=dict(stage=stage,attempt=attempt,command=command,started_at=began,finished_at=time.time(),returncode=rc,success=rc==0)
            append(RESULTS/'stage_attempts.jsonl',record)
            if rc==0:
                if stage=='smoke':freeze_matrix()
                # A supervisor exiting is not enough: phases may contain expected
                # unsupported/error combinations, and finalizer must audit them.
                save(receipt_dir/f'{stage}.json',record);succeeded=True;break
            print(stage,'failed attempt',attempt,'rc',rc,'resume in 20 seconds',flush=True)
            time.sleep(20)
        if not succeeded:
            report_progress('needs_repair',stage,error='stage failed three attempts; evidence preserved')
            raise SystemExit(2)
    if scope.get('mode')=='pilot_then_stop':
        from temporal_pilot import execution_audit
        audit=execution_audit()
        save(RESULTS/'current_scope_completion.json',audit)
        if not audit['ready_for_user_analysis']:
            report_progress('needs_repair','temporal_pilot',error='Current approved inputs not all attempted; see current_scope_completion.json')
            raise SystemExit(3)
        progress=load(HERE/'progress.json',{})
        progress.update(state='awaiting_user_analysis',phase='temporal_pilot',completed=False,
            current_scope_complete=True,updated_at=time.time(),stopped_at=time.time(),
            deferred_stages=scope['deferred_stages'],automatic_analysis=False,automatic_expansion=False)
        save(HERE/'progress.json',progress)
        (RESULTS/'WAITING_FOR_USER_ANALYSIS.txt').write_text('当前有框/无框对比和连续动作小样本验证已结束。原始回答已保存。等待用户要求分析后再决定是否扩大。全量连续动作与盒子优化未执行。\n')
        print('Current comparison + small pilot finished. Stopped, awaiting user-requested analysis.',flush=True)
        return
    final=load(RESULTS/'completion.json',{})
    if not final.get('complete'):
        report_progress('needs_final_audit','report',error='Finalizer did not confirm every required phase')
        raise SystemExit(3)
    save(HERE/'progress.json',dict(state='complete',completed=True,updated_at=time.time(),report=str(HERE/'report.html')))
    print('All required phases audited and complete',flush=True)


if __name__=='__main__':main()
