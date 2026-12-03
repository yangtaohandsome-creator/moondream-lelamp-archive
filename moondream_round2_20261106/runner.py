"""Frozen-manifest, serial, resumable Moondream round-2 ability runner.

Only the supervisor owns the global heavy-work lock. Each configuration executes
in an isolated process session; failure cleanup never targets other services.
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
import threading
import time
import traceback
from process_cleanup import terminate_owned_tree

HERE = Path(__file__).resolve().parent
DATA = Path('/media/yangyue/新加卷/moondream_round2_20261106')
PYTHON = HERE.parent/'moondream_benchmark_20261105/.venv/bin/python'
RESULTS = HERE/'results'


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def append(path, value):
    with Path(path).open('a') as output:
        output.write(json.dumps(value, ensure_ascii=False)+'\n')
        output.flush()


def rows(path):
    if not Path(path).exists():
        return []
    out = []
    for n, line in enumerate(Path(path).read_text().splitlines()):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            # Preserve malformed/interrupted lines for audit; never silently
            # treat them as completed work.
            append(RESULTS/'malformed_rows.jsonl', dict(path=str(path), line=n+1, raw=line))
    return out


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def failure_status(exc,prior_errors):
    if isinstance(exc,NotImplementedError):return 'unsupported'
    if prior_errors<1:return 'error'
    message=str(exc).lower()
    return 'oom' if 'out of memory' in message or 'outofmemory' in message or 'cuda oom' in message else 'failed_after_retry'


def candidates():
    out = []
    def native(key, device):
        return dict(id=key+'_'+device,engine='native',key=key,device=device)
    # Useful primary candidates first; expensive references remain required.
    out += [native('md2_apr_qat4','cuda'), native('md2_apr_ptq4','cuda')]
    for q, file in [('q4','moondream3.1-q4k.gguf'),('q6','moondream3.1-q6k.gguf'),('q8','moondream3.1-q8_0.gguf')]:
        out.append(dict(id=f'md31_{q}_cpu', engine='sky',file=file,device='cpu'))
    out += [native('md2_apr','cpu'),native('md2_jun','cpu')]
    for q, file, device in [('q8','moondream2-text-q8_0.gguf','cuda'),('q4','moondream2-text-q4_k_m.gguf','cuda'),('f16','moondream2-text-model-f16_ct-vicuna.gguf','cpu')]:
        out.append(dict(id=f'md2_gguf_{q}_{device}',engine='llama',file=file,device=device))
    out += [dict(id='md05_int8_cpu',engine='native',key='int8',device='cpu'),
            native('md31_original','cpu'),native('md2_apr_ptq8','cpu')]
    # Native key differs from the uniform public ID for the reference loader.
    out[-2]['key'] = 'md31_original'
    return out


class Monitor:
    def __init__(self, name):
        import psutil
        self.psutil = psutil
        self.name = name
        self.stop = threading.Event()
        self.samples = []
        self.phase = 'load'
        self.tracked = {}
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self.nv = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        p = self.psutil
        while not self.stop.is_set():
            try:
                root=p.Process()
                procs=[root]+root.children(recursive=True)
                rss=pss=cpu=0
                pids=[]
                for proc in procs:
                    try:
                        proc=self.tracked.setdefault(proc.pid,proc)
                        pids.append(proc.pid)
                        mem=proc.memory_full_info()
                        rss+=mem.rss
                        pss+=getattr(mem,'pss',0)
                        cpu+=proc.cpu_percent()
                    except p.Error:
                        pass
                row=dict(at=time.time(),config_id=self.name,phase=self.phase,rss=rss,pss=pss,
                         cpu_percent=cpu,system_cpu=p.cpu_percent(),ram_available=p.virtual_memory().available,
                         system_swap=p.swap_memory().used,load1=os.getloadavg()[0])
                if self.nv:
                    n=self.nv
                    try:
                        row.update(gpu_own=sum(x.usedGpuMemory for x in n.nvmlDeviceGetComputeRunningProcesses(self.gpu) if x.pid in pids and x.usedGpuMemory<2**60),
                            gpu_total_used=n.nvmlDeviceGetMemoryInfo(self.gpu).used,
                            gpu_temp=n.nvmlDeviceGetTemperature(self.gpu,n.NVML_TEMPERATURE_GPU))
                    except Exception:
                        pass
                self.samples.append(row)
                if len(self.samples)>1800:
                    self.samples=self.samples[-900:]
                append(RESULTS/'telemetry.jsonl',row)
            except Exception as exc:
                append(RESULTS/'monitor_errors.jsonl',dict(at=time.time(),error=repr(exc)))
            self.stop.wait(1)

    def summary(self, began):
        selected=[x for x in self.samples if x['at']>=began]
        if not selected:
            selected=self.samples[-1:]
        out={'sample_n':len(selected)}
        for key in ('rss','pss','cpu_percent','system_cpu','system_swap','gpu_own','gpu_total_used','gpu_temp','load1'):
            values=[r[key] for r in selected if key in r]
            if values:
                out[key+'_peak']=max(values)
                out[key+'_mean']=sum(values)/len(values)
        return out

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)


def execute(args):
    scope_file=HERE/'run_scope.json'
    if scope_file.exists() and args.phase in json.loads(scope_file.read_text()).get('deferred_stages',[]):
        raise SystemExit('User deferred this full stage; only the small temporal_pilot is authorized now')
    from execution_policy import exclusion, POLICY
    excluded = exclusion({'id': args.only})
    if excluded:
        # Also protects already-running supervisors whose original --only list
        # still includes this route: each child reads the current policy first.
        receipt = dict(at=time.time(), config_id=args.only, phase=args.phase,
                       status='user_pruned', policy=str(POLICY), reason=excluded['reason'],
                       model_loaded=False, answer_rows_created=0)
        RESULTS.mkdir(parents=True, exist_ok=True)
        append(RESULTS/'user_pruned_runs.jsonl', receipt)
        print(json.dumps(receipt, ensure_ascii=False), flush=True)
        return
    sys.path.insert(0,str(HERE/'runtime'))
    from adapters import create
    config=next(c for c in candidates() if c['id']==args.only)
    manifest=Path(args.manifest)
    manifest_sha=sha(manifest)
    freeze=json.loads(Path(args.freeze).read_text())
    if freeze['manifest_sha256']!=manifest_sha:
        raise RuntimeError('Manifest differs from frozen protocol')
    tasks=rows(manifest)
    tasks=[t for t in tasks if (args.suite=='all' or t['suite']==args.suite) and (args.split=='all' or t['split']==args.split)]
    if args.limit:
        if args.split=='test':
            raise ValueError('Do not limit the sealed test set')
        tasks=tasks[:args.limit]
    runfile=RESULTS/f'{args.phase}_runs.jsonl'
    previous=rows(runfile)
    completed={(r['config_id'],r['question_id']) for r in previous
               if r.get('status') in ('ok','unsupported','oom','failed_after_retry') and r.get('manifest_sha256')==manifest_sha}
    tasks=[t for t in tasks if (config['id'],t['question_id']) not in completed]
    # Keep source/scene/condition together, so repeated questions can reuse only
    # the exact image prefix. Each native query restores that prefix independently.
    tasks.sort(key=lambda t:(t['source_group_id'],t['scene_id'],t['condition'],t['image_path'],t['question_id']))
    if not tasks:
        print('No remaining tasks',config['id'],flush=True)
        return
    from question_pause import wait_at_question_boundary
    wait_at_question_boundary(args.phase,config['id'])
    monitor=Monitor(config['id'])
    backend=None
    began=time.time()
    try:
        atomic(RESULTS/'active.json',dict(state='loading',phase=args.phase,config_id=config['id'],pid=os.getpid(),at=began,pause_protocol=1))
        backend=create(config)
        append(RESULTS/'loads.jsonl',dict(config_id=config['id'],phase=args.phase,ready=backend.ready,command=backend.command,
            resources=monitor.summary(began),at=time.time(),manifest_sha256=manifest_sha))
        last=None
        for index, task in enumerate(tasks):
            wait_at_question_boundary(args.phase,config['id'])
            began=time.time()
            qid=task['question_id']
            image=task['image_path']
            if not Path(image).is_file():
                raise FileNotFoundError(image)
            if sha(image)!=task['image_sha256']:
                raise RuntimeError('Frozen image was modified: '+image)
            atomic(RESULTS/'active.json',dict(state='inference',phase=args.phase,config_id=config['id'],question_id=qid,index=index,remaining=len(tasks)-index,pid=os.getpid(),at=began,pause_protocol=1))
            monitor.phase=qid
            try:
                if task['task']=='localization' and config['engine']=='llama':
                    raise NotImplementedError('No region head API in this legacy GGUF runtime')
                start=time.perf_counter()
                result=backend.query(image,task['question'],fresh=image!=last,
                    op='detect' if task['task']=='localization' else 'query',
                    reasoning=False,max_tokens=task.get('max_tokens',48))
                boxes=[]
                if task['task']=='localization':
                    detection=json.loads(result.get('answer','{}'))
                    for b in detection.get('objects',detection.get('boxes',[])):
                        keys=('x_min','y_min','x_max','y_max') if 'x_min' in b else ('x1','y1','x2','y2')
                        boxes.append([float(b[k]) for k in keys])
                elapsed=time.perf_counter()-start
                record=dict(question_id=qid,config_id=config['id'],answer=result.get('answer',''),status='ok',
                    metrics={k:v for k,v in result.items() if k not in ('answer','event')},
                    outer_client_e2e_s=elapsed,fresh=image!=last,at=time.time(),
                    resources=monitor.summary(began),manifest_sha256=manifest_sha,
                    scene_id=task['scene_id'],source_group_id=task['source_group_id'],split=task['split'],suite=task['suite'],condition=task['condition'])
                if task['task']=='localization':record['boxes']=boxes
                append(runfile,record)
                last=image
                print(config['id'],qid,round(elapsed,3),record['answer'][:100].replace('\n',' '),flush=True)
            except Exception as exc:
                prior_errors=sum(r.get('status')=='error' and r.get('question_id')==qid and r.get('config_id')==config['id'] and r.get('manifest_sha256')==manifest_sha for r in previous)
                record=dict(question_id=qid,config_id=config['id'],status=failure_status(exc,prior_errors),attempt_number=prior_errors+1,
                    error=repr(exc),traceback=traceback.format_exc(),at=time.time(),resources=monitor.summary(began),manifest_sha256=manifest_sha)
                append(runfile,record)
                print('QUESTION FAILED',config['id'],qid,str(exc)[:180],flush=True)
                if not isinstance(exc,NotImplementedError):
                    # Recreate potentially corrupt caches after a device error.
                    backend.close()
                    backend=None
                    backend=create(config)
                    last=None
        wait_at_question_boundary(args.phase,config['id'])
        latest={(r['config_id'],r['question_id']):r for r in rows(runfile) if r.get('manifest_sha256')==manifest_sha}
        pending=[t['question_id'] for t in tasks if latest.get((config['id'],t['question_id']),{}).get('status')=='error']
        if pending:
            raise RuntimeError(f'{len(pending)} query failures require one explicit resumable retry; raw attempts retained')
        atomic(RESULTS/'active.json',dict(state='config_complete',phase=args.phase,config_id=config['id'],at=time.time()))
    except BaseException as exc:
        append(RESULTS/'failures.jsonl',dict(config_id=config['id'],phase=args.phase,error=repr(exc),traceback=traceback.format_exc(),at=time.time(),resources=monitor.summary(began),manifest_sha256=manifest_sha))
        raise
    finally:
        if backend is not None:
            backend.close()
        monitor.close()


def supervise(args):
    RESULTS.mkdir(parents=True,exist_ok=True)
    lock=(HERE/'heavy.lock').open('a+')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('Another round-2 heavy operation holds heavy.lock')
    ids=args.only.split(',') if args.only else [c['id'] for c in candidates()]
    atomic(RESULTS/'supervisor.json',dict(pid=os.getpid(),state='running',ids=ids,phase=args.phase,at=time.time()))
    failures=0
    for config in ids:
        command=[str(PYTHON),'-u',str(HERE/'runner.py'),'--worker','--only',config,
            '--manifest',str(Path(args.manifest).resolve()),'--freeze',str(Path(args.freeze).resolve()),
            '--phase',args.phase,'--suite',args.suite,'--split',args.split]
        if args.limit:
            command+=['--limit',str(args.limit)]
        with (RESULTS/f'{args.phase}_{config}.log').open('a') as log:
            child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            def cancel(signum,frame):
                terminate_owned_tree(child)
                raise SystemExit(128+signum)
            signal.signal(signal.SIGTERM,cancel)
            signal.signal(signal.SIGINT,cancel)
            try:
                rc=child.wait()
            finally:
                # Also reap engine descendants after constructor failures.
                try:
                    os.killpg(child.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
            append(RESULTS/'config_exits.jsonl',dict(config_id=config,phase=args.phase,exit_code=rc,at=time.time()))
            failures+=int(rc!=0)
    atomic(RESULTS/'supervisor.json',dict(pid=os.getpid(),state='phase_exited',ids=ids,phase=args.phase,failed_configs=failures,at=time.time()))
    if failures and args.phase!='smoke':
        raise SystemExit(2)


def dispatch(args):
    scope_file=HERE/'run_scope.json'
    if scope_file.exists() and args.phase in json.loads(scope_file.read_text()).get('deferred_stages',[]):
        raise SystemExit('User deferred stage: '+args.phase)
    if args.worker:
        return execute(args)
    if args.phase == 'temporal':
        # The live pipeline already has its original stage list in memory. Its
        # future temporal supervisor starts this fresh code and serially runs
        # the approved supplement before the main temporal inputs. Both use
        # heavy.lock; a pipeline retry resumes both from exact JSONL IDs.
        supplement = argparse.Namespace(**vars(args))
        supplement.phase = 'cue_ablation'
        supplement.manifest = str(HERE/'frozen/cue_ablation.questions.jsonl')
        supplement.freeze = str(HERE/'frozen/cue_ablation.freeze.json')
        supplement.suite = 'boundary'
        supplement.split = 'all'
        supplement.limit = None
        if not Path(supplement.freeze).is_file():
            raise RuntimeError('User-authorized cue supplement must be frozen before temporal stage')
        supervise(supplement)
        atomic(RESULTS/'stage_receipts/cue_ablation.json',dict(success=True,
            manifest_sha256=sha(supplement.manifest),configs=supplement.only,
            completed_before='temporal',at=time.time(),
            note='Requested workers exited; finalizer separately audits all frozen question IDs'))
    return supervise(args)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--only')
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--freeze',required=True)
    parser.add_argument('--phase',choices=['smoke','core','boundary','temporal','cue_ablation','temporal_pilot'],required=True)
    parser.add_argument('--suite',default='all')
    parser.add_argument('--split',choices=['dev','test','all'],default='all')
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    dispatch(args)


if __name__=='__main__':
    main()
