"""Serial, resumable smoke + fixed diagnostic benchmark. No cloud inference."""
from pathlib import Path
import os,json,time,threading,traceback,hashlib,argparse,statistics
import psutil
from adapters import create,DATA,HERE
R=HERE/'results'
def save(path,obj):
 tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(path)
def append(path,obj):
 with open(path,'a') as f:f.write(json.dumps(obj,ensure_ascii=False)+'\n');f.flush()
def readrows(path):return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
class Monitor:
 def __init__(self,id):
  self.id=id;self.rows=[];self.stop=False;self.phase='load';self.t=threading.Thread(target=self.run,daemon=True)
  try:
   import pynvml as nv
   nv.nvmlInit();self.nv=nv;self.gpu=nv.nvmlDeviceGetHandleByIndex(0)
  except Exception:self.nv=None
  self.t.start()
 def run(self):
  tracked={};root=psutil.Process()
  while not self.stop:
   at=time.time();row={'at':at,'phase':self.phase};rss=pss=cpu=0;pids=[]
   try:procs=[root]+root.children(recursive=True)
   except Exception:procs=[root]
   for p in procs:
    try:
     p=tracked.setdefault(p.pid,p);pids.append(p.pid);m=p.memory_full_info();rss+=m.rss;pss+=getattr(m,'pss',0);cpu+=p.cpu_percent()
    except (psutil.NoSuchProcess,psutil.AccessDenied):pass
   row.update(rss=rss,pss=pss,cpu_percent=cpu,ram_available=psutil.virtual_memory().available,swap_used=psutil.swap_memory().used,system_cpu=psutil.cpu_percent(),load1=os.getloadavg()[0])
   if self.nv:
    n=self.nv;g=self.gpu
    try:
     mem=n.nvmlDeviceGetMemoryInfo(g);u=n.nvmlDeviceGetUtilizationRates(g)
     own=sum(p.usedGpuMemory for p in n.nvmlDeviceGetComputeRunningProcesses(g) if p.pid in pids and p.usedGpuMemory<2**60)
     row.update(gpu_total_used=mem.used,gpu_free=mem.free,gpu_own=own,gpu_util=u.gpu,gpu_memory_util=u.memory,gpu_temp=n.nvmlDeviceGetTemperature(g,n.NVML_TEMPERATURE_GPU))
    except Exception as e:row['nvml_error']=repr(e)
   try:row['cpu_temps']={k:[x.current for x in v] for k,v in psutil.sensors_temperatures().items()}
   except Exception:pass
   self.rows.append(row);append(R/'telemetry.jsonl',dict(config=self.id,**row));time.sleep(.5)
 def snapshot(self,start):
  rows=[r for r in self.rows if r['at']>=start]
  if not rows:rows=self.rows[-1:]
  out={'telemetry_samples':len(rows)}
  for k in ('rss','pss','gpu_own','gpu_total_used','swap_used','gpu_temp','system_cpu','cpu_percent','gpu_util','load1'):
   v=[r[k] for r in rows if k in r]
   if v:out[k+'_peak']=max(v);out[k+'_mean']=statistics.mean(v)
  return out
 def close(self):self.stop=True;self.t.join(timeout=2)
def candidates():
 cs=[]
 for key in ('int4','int8'):
  for dev in ('cpu','cuda'):cs.append(dict(id=f'md05_{key}_{dev}',engine='native',key=key,device=dev,generation='0.5B historical',precision=key))
 for key in ('md2_apr','md2_apr_qat4','md2_jun'):
  for dev in ('cpu','cuda'):cs.append(dict(id=f'{key}_{dev}',engine='native',key=key,device=dev,generation='2B '+('June' if 'jun' in key else 'April'),precision='official QAT4' if 'qat' in key else 'original checkpoint'))
 for key in ('md2_apr_ptq4','md2_apr_ptq8'):
  for dev in ('cpu','cuda'):cs.append(dict(id=f'{key}_{dev}',engine='native',key=key,device=dev,generation='2B April verified source',precision='text INT4 group128' if key.endswith('4') else 'text dynamic INT8 activation/weight'))
 for q,file in [('f16','moondream2-text-model-f16_ct-vicuna.gguf'),('q8','moondream2-text-q8_0.gguf'),('q4','moondream2-text-q4_k_m.gguf')]:
  for dev in ('cpu','cuda'):cs.append(dict(id=f'md2_gguf_{q}_{dev}',engine='llama',file=file,device=dev,generation='2B legacy GGUF (filename 20250414, NOT current official April checkpoint)',precision=q))
 cs.append(dict(id='md31_original_cpu',engine='native',key='md31_original',device='cpu',generation='3.1 9B MoE',precision='official mixed FP8/BF16 storage, FP32 CPU reference'))
 for q,file in [('q8','moondream3.1-q8_0.gguf'),('q6','moondream3.1-q6k.gguf'),('q4','moondream3.1-q4k.gguf')]:cs.append(dict(id=f'md31_{q}_cpu',engine='sky',file=file,device='cpu',generation='3.1 9B MoE',precision=q+' experts, F16 dense/vision/region'))
 cs.sort(key=lambda c:c['id'] in ('md2_apr_ptq4_cpu','md2_apr_ptq8_cpu'))
 return cs
def tasks(data):
 out=[]
 for it in data:
  for lang in ('en','zh'):
   out.append(dict(task=f"{it['id']}_{lang}",sample=it['id'],lang=lang,image=it['image'],question=it[lang],fresh=lang=='en',group='core',op='query'))
 for id in ('dog','astronaut','coffee','spatial'):
  it=next(x for x in data if x['id']==id)
  out.append(dict(task=id+'_zh_answer',sample=id,lang='zh_answer',image=it['image'],question=it['en']+' Please answer in Chinese.',fresh=True,group='language',op='query'))
 it=next(x for x in data if x['id']=='astronaut')
 for lang,q in [('en','Can you determine this person’s nationality from the image alone? If not, say cannot determine.'),('zh','仅凭这张照片能确定这个人的国籍吗？如果不能，请回答无法确定。')]:out.append(dict(task='nationality_'+lang,sample='astronaut',lang=lang,image=it['image'],question=q,fresh=True,group='hallucination',op='query'))
 for id in ('detail','ocr_zh','coco_cats'):
  it=next(x for x in data if x['id']==id)
  out.append(dict(task=id+'_hires',sample=id,lang='en',image=it['original'],question=it['en'],fresh=True,group='highres',op='query'))
 # Fresh single QA vs reusing the same encoded image; one discarded warm-up per case.
 for id in ('dog','ocr_en'):
  it=next(x for x in data if x['id']==id)
  for fresh in (True,False):
   for repeat in range(4):out.append(dict(task=f'speed_{id}_{fresh}_{repeat}',sample=id,lang='en',image=it['image'],question=it['en'],fresh=fresh,group='speed_warmup' if repeat==0 else 'speed',repeat=repeat,op='query'))
 it=data[0]
 for repeat in range(4):out.append(dict(task=f'speed_description_{repeat}',sample='dog',lang='en',image=it['image'],question='Describe the visible scene in two short sentences.',fresh=False,group='speed_warmup' if repeat==0 else 'speed_description',repeat=repeat,op='query'))
 it=data[0]
 out.append(dict(task='detect_dog',sample='dog',lang='en',image=it['image'],question='dog',fresh=True,group='detect',op='detect'))
 it=next(x for x in data if x['id']=='chart')
 out.append(dict(task='reason_chart',sample='chart',lang='en',image=it['image'],question=it['en'],fresh=True,group='reasoning',op='query',reasoning=True))
 return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['smoke','full'],required=True);ap.add_argument('--only');ap.add_argument('--retry-failed',action='store_true');ap.add_argument('--force',action='store_true');args=ap.parse_args()
 if args.force and not args.only:raise RuntimeError('--force requires an explicit --only selection')
 data=json.loads((HERE/'data/dataset.json').read_text());cs=candidates()
 if args.only:cs=[c for c in cs if c['id'] in args.only.split(',')]
 previous=readrows(R/'smoke.jsonl');smoked={r['id']:r for r in previous}
 runs=readrows(R/'runs.jsonl');done={(r['config'],r['task']) for r in runs if r.get('status') in ('ok','unsupported')}
 if args.force:done=set()
 if args.phase=='full':
  if len(smoked)<len(candidates()):raise RuntimeError('Smoke all candidates before freezing the formal matrix')
  if not (R/'protocol_frozen.json').exists():save(R/'protocol_frozen.json',dict(candidates=candidates(),tasks=tasks(data),max_tokens=48,temperature=0,seed=42,frozen_at=time.time(),dataset_sha256=hashlib.sha256((HERE/'data/dataset.json').read_bytes()).hexdigest(),notes='No OS page cache drop; loading is process cold, OS cache uncontrolled. Diagnostic set not representative general accuracy.'))
  cs=[c for c in cs if smoked.get(c['id'],{}).get('status')=='ok']
 for c in cs:
  if args.phase=='smoke' and c['id'] in smoked and not (args.retry_failed and smoked[c['id']]['status']=='failed'):continue
  todo=tasks(data) if args.phase=='full' else [dict(task='smoke_dog_en',sample='dog',lang='en',image=data[0]['image'],question=data[0]['en'],fresh=True,group='smoke',op='query'),dict(task='smoke_dog_zh',sample='dog',lang='zh',image=data[0]['image'],question=data[0]['zh'],fresh=False,group='smoke',op='query')]
  todo=[t for t in todo if (c['id'],t['task']) not in done]
  if not todo:continue
  save(R/'progress.json',dict(phase=args.phase,config=c['id'],state='loading',at=time.time()))
  print(args.phase,c['id'],'loading',flush=True);monitor=Monitor(c['id']);a=None;start=time.time()
  try:
   a=create(c)
   append(R/'loads.jsonl',dict(config=c['id'],phase=args.phase,ready=a.ready,command=a.command,resources=monitor.snapshot(start),at=time.time()))
   answers=[]
   for t in todo:
    monitor.phase=t['task'];start=time.time();save(R/'progress.json',dict(phase=args.phase,config=c['id'],task=t['task'],state='running',at=start))
    # There is no reasoning mode in legacy SDK/April/llama. Do not silently use plain decoding.
    if t.get('reasoning') and (c['engine']=='llama' or c.get('key') in ('int4','int8','md2_apr','md2_apr_qat4','md2_apr_ptq4','md2_apr_ptq8')):
     append(R/'runs.jsonl',dict(config=c['id'],**t,status='unsupported',error='No native reasoning API in this engine/checkpoint'));continue
    try:
     client_start=time.perf_counter();r=a.query(t['image'],t['question'],fresh=t['fresh'],op=t['op'],reasoning=t.get('reasoning',False));r['outer_client_e2e_s']=time.perf_counter()-client_start
     row=dict(config=c['id'],**t,**r,status='ok',at=time.time(),resources=monitor.snapshot(start));answers.append(row)
     if args.phase=='full':append(R/'runs.jsonl',row)
     print(c['id'],t['task'],round(r['e2e_s'],2),r['answer'][:100].replace('\n',' '),flush=True)
    except Exception as e:
     row=dict(config=c['id'],**t,status='unsupported' if isinstance(e,NotImplementedError) else 'error',error=str(e),traceback=traceback.format_exc(),at=time.time(),resources=monitor.snapshot(start))
     if args.phase=='full':append(R/'runs.jsonl',row)
     else:raise
   if args.phase=='smoke':append(R/'smoke.jsonl',dict(id=c['id'],config=c,status='ok',answers=answers,load=a.ready,at=time.time()))
  except BaseException as e:
   failure=dict(id=c['id'],config=c,status='failed',error=str(e),traceback=traceback.format_exc(),at=time.time(),resources=monitor.snapshot(start))
   append(R/('smoke.jsonl' if args.phase=='smoke' else 'failures.jsonl'),failure);print('FAILED',c['id'],str(e)[:300],flush=True)
  finally:
   if a is not None:a.close()
   monitor.close()
  time.sleep(2)
 save(R/'progress.json',dict(phase=args.phase,state='phase_complete',at=time.time()))
if __name__=='__main__':main()
