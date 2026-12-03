import os,sys,json,time,subprocess,threading,select,collections,urllib.request,base64,socket
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD=Path('/home/yangyue/LeLamp/experiments/moondream_benchmark_20261105')
DATA=Path('/media/yangyue/新加卷/moondream_benchmark_20261105')
LLAMA=Path('/media/yangyue/新加卷/LeLamp-model-lab/d2-gemma-prompt-20261030/cuda/llama-b11756')
def env():
 e=os.environ.copy();cache=Path('/media/yangyue/新加卷/moondream_round2_20261106/cache');e.update(OMP_NUM_THREADS='6',MKL_NUM_THREADS='6',TOKENIZERS_PARALLELISM='false',HF_HOME=str(cache/'hf'),XDG_CACHE_HOME=str(cache),CUDA_CACHE_PATH=str(cache/'cuda'),TRITON_CACHE_DIR=str(cache/'triton'),TORCHINDUCTOR_CACHE_DIR=str(cache/'torchinductor'),TORCH_HOME=str(cache/'torch'),TMPDIR='/media/yangyue/新加卷/moondream_round2_20261106/tmp');return e
def readline_timeout(p,timeout=1800,preserve_invalid_utf8=False):
 ready=select.select([p.stdout],[],[],timeout)[0]
 if not ready:raise TimeoutError('Model response timeout')
 line=p.stdout.buffer.readline() if preserve_invalid_utf8 else p.stdout.readline()
 if not line:raise RuntimeError(f'Model process exited ({p.poll()})')
 if preserve_invalid_utf8:
  try:return json.loads(line.decode('utf-8'))
  except UnicodeDecodeError as error:
   response=json.loads(line.decode('utf-8',errors='replace'))
   response['_transport_utf8_error']=str(error)
   response['_transport_raw_base64']=base64.b64encode(line).decode('ascii')
   return response
 return json.loads(line)
class Native:
 def __init__(self,c):
  self.c=c;self.log=open(HERE/'results'/f"engine_{c['id']}.log",'a')
  self.command=[str(OLD/'.venv/bin/python'),'-u',str(HERE/'native_worker.py'),c['key'],c['device']]
  self.p=subprocess.Popen(self.command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1,env=env())
  self.ready=readline_timeout(self.p)
  if self.ready['event']!='ready':self.close();raise RuntimeError(json.dumps(self.ready,ensure_ascii=False))
 def query(self,image,question,fresh=True,op='query',reasoning=False,max_tokens=48):
  self.p.stdin.write(json.dumps(dict(image=image,question=question,fresh=fresh,op=op,max_tokens=max_tokens,reasoning=reasoning),ensure_ascii=False)+'\n');self.p.stdin.flush()
  r=readline_timeout(self.p)
  if r.get('event')!='answer':raise RuntimeError(json.dumps(r,ensure_ascii=False))
  return r
 def close(self):
  if self.p.poll() is None:
   try:self.p.stdin.write('{"op":"exit"}\n');self.p.stdin.flush();self.p.wait(timeout=20)
   except Exception:self.p.terminate();self.p.wait(timeout=10)
  self.log.close()
class Sky:
 def __init__(self,c):
  self.c=c;self.metrics=[];self.log=open(HERE/'results'/f"engine_{c['id']}.log",'a');self.serial=0
  self.command=[str(DATA/'sources/SkyVision.cpp/build-cpu/vqa-cli'),'--mcp','--model',str(DATA/'models/md31_gguf'/c['file']),'--tokenizer','/media/yangyue/新加卷/moondream31_cpu_20261105/model/tokenizer.json','--threads','6','--cpu','--n-ctx','1536']
  self.p=subprocess.Popen(self.command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1,env=env())
  self.t=threading.Thread(target=self.logs,daemon=True);self.t.start()
  self.rpc('initialize',{'protocolVersion':'2024-11-05','capabilities':{},'clientInfo':{'name':'local-benchmark','version':'1'}})
  t=time.perf_counter()
  r=self.call('load_model',{'model':str(DATA/'models/md31_gguf'/c['file']),'gpu':False,'threads':6,'n_ctx':1536})
  if r.get('isError'):self.close();raise RuntimeError(str(r))
  self.ready={'event':'ready','load_s':time.perf_counter()-t,'metadata':r}
 def logs(self):
  for line in self.p.stderr:
   self.log.write(line);self.log.flush()
   for tag in ('[BENCH_QUERY]','[BENCH_IMAGE]'):
    if line.startswith(tag):
     try:self.metrics.append((tag,json.loads(line[len(tag):])))
     except Exception:pass
 def rpc(self,method,params):
  self.serial+=1;self.p.stdin.write(json.dumps({'jsonrpc':'2.0','id':self.serial,'method':method,'params':params},ensure_ascii=False)+'\n');self.p.stdin.flush()
  r=readline_timeout(self.p,preserve_invalid_utf8=True)
  if 'error' in r:raise RuntimeError(str(r))
  for key in ('_transport_utf8_error','_transport_raw_base64'):
   if key in r:r['result'][key]=r[key]
  return r['result']
 def call(self,name,args):return self.rpc('tools/call',{'name':name,'arguments':args})
 def query(self,image,question,fresh=True,op='query',reasoning=False,max_tokens=48):
  self.metrics.clear();t=time.perf_counter()
  name='detect_objects' if op=='detect' else 'ask_image'
  args={'image':image,'question':question,'target':question,'max_tokens':max_tokens,'temperature':0,'bench_fresh':fresh}
  if reasoning:args['mode']='ask-think'
  r=self.call(name,args);elapsed=time.perf_counter()-t
  if r.get('isError'):raise RuntimeError(str(r))
  answer='\n'.join(x.get('text','') for x in r.get('content',[]))
  out={'event':'answer','answer':answer,'e2e_s':elapsed,'raw':r}
  for tag,m in self.metrics:
   if tag=='[BENCH_QUERY]':out.update(m)
   else:out.update(m);out['encode_s']=m['vision_s']+m['image_prefill_s']
  if 'prefill_s' in out:
   out['ttft_s']=out['encode_s']+out['prefill_s'];out['query_s']=out['prefill_s']+out['decode_s']
   out['truncated']=not out['eos'] and out['n_tokens']>=max_tokens
  if '_transport_utf8_error' in r:
   out['invalid_utf8_response']=True;out['transport_utf8_error']=r['_transport_utf8_error'];out['transport_raw_base64']=r['_transport_raw_base64']
  if out.get('token_ids'):
   if not hasattr(self,'diagnostic_tokenizer'):
    from tokenizers import Tokenizer
    self.diagnostic_tokenizer=Tokenizer.from_file('/media/yangyue/新加卷/moondream31_cpu_20261105/model/tokenizer.json')
   out['whole_token_decode_diagnostic']=self.diagnostic_tokenizer.decode(out['token_ids'])
  return out
 def close(self):
  if self.p.poll() is None:
   self.p.stdin.close()
   try:self.p.wait(timeout=20)
   except subprocess.TimeoutExpired:self.p.terminate();self.p.wait(timeout=10)
  self.t.join(timeout=2);self.log.close()
class Llama:
 def http(self,path,data=None):
  req=urllib.request.Request(self.url+path,data=None if data is None else json.dumps(data,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
  with urllib.request.urlopen(req,timeout=1800) as r:return json.load(r)
 def __init__(self,c):
  self.c=c;self.log=open(HERE/'results'/f"engine_{c['id']}.log",'a')
  with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
  self.url=f'http://127.0.0.1:{port}'
  self.command=[str(LLAMA/'llama-server'),'-m',str(DATA/'models/md2_gguf'/c['file']),'--mmproj',str(DATA/'models/md2_gguf/moondream2-mmproj-f16-20250414.gguf'),'--host','127.0.0.1','--port',str(port),'--ctx-size','1536','--parallel','1','--threads','6','--threads-batch','6','--gpu-layers','all' if c['device']=='cuda' else '0','--fit','off','--flash-attn','off','--no-warmup','--no-webui','--log-timestamps']
  if c['device']=='cpu':self.command+=['--no-mmproj-offload','--device','none']
  else:self.command+=['--device','CUDA0','--mmproj-device','CUDA0']
  override_path=OLD/'results/runtime_overrides.json'
  override=json.loads(override_path.read_text()).get(c['id'],{}) if override_path.exists() else {}
  if 'ubatch_size' in override:self.command+=['--ubatch-size',str(override['ubatch_size'])]
  launch=env()
  if c['device']=='cuda':
   libs=list(Path('/home/yangyue/LeLamp/lelamp_runtime/.venv/lib/python3.12/site-packages/nvidia').glob('*/lib'))
   launch['LD_LIBRARY_PATH']=':'.join([str(LLAMA)]+[str(x) for x in libs]+[launch.get('LD_LIBRARY_PATH','')])
  t=time.perf_counter();self.p=subprocess.Popen(self.command,stdout=self.log,stderr=self.log,text=True,env=launch)
  for _ in range(240):
   if self.p.poll() is not None:self.close();raise RuntimeError('llama-server exited: see engine log')
   try:
    h=self.http('/health')
    if h.get('status')=='ok':break
   except Exception:pass
   time.sleep(.5)
  else:self.close();raise TimeoutError('llama load timeout')
  self.props=self.http('/props');self.marker=self.props.get('media_marker','<__media__>')
  self.ready={'event':'ready','load_s':time.perf_counter()-t,'metadata':self.props}
 def query(self,image,question,fresh=True,op='query',reasoning=False,max_tokens=48):
  if op=='detect':raise NotImplementedError('llama.cpp moondream2 does not expose region detection head')
  data=base64.b64encode(Path(image).read_bytes()).decode()
  # Native April template, bypassing the added Vicuna chat template.
  payload={'prompt':{'prompt_string':self.marker+'\n\nQuestion: '+question+'\n\nAnswer:','multimodal_data':[data]},'n_predict':max_tokens,'temperature':0,'top_k':1,'repeat_penalty':1,'cache_prompt':not fresh,'seed':42,'stream':True,'return_tokens':True}
  t=time.perf_counter();first=None;pieces=[];token_ids=[];events=[];firstprint=None
  req=urllib.request.Request(self.url+'/completion',data=json.dumps(payload,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
  with urllib.request.urlopen(req,timeout=1800) as response:
   for line in response:
    if not line.startswith(b'data: '):continue
    if line.strip()==b'data: [DONE]':break
    ev=json.loads(line[6:]);events.append(ev)
    if ev.get('tokens'):
     if first is None:first=time.perf_counter()
     token_ids.extend(ev['tokens'])
    if ev.get('content'):
     if firstprint is None:firstprint=time.perf_counter()
     pieces.append(ev['content'])
  elapsed=time.perf_counter()-t;r=dict(events[-1]) if events else {};r['stream_events']=events
  tm=r.get('timings',{});prefill=tm.get('prompt_ms',0)/1000;decode=tm.get('predicted_ms',0)/1000
  visible_ids=[i for i in token_ids if i!=50256]
  return dict(event='answer',answer=''.join(pieces),e2e_s=elapsed,encode_s=None,prefill_s=prefill,decode_s=decode,n_tokens=len(visible_ids),server_predicted_tokens=r.get('tokens_predicted',tm.get('predicted_n')),token_ids=visible_ids,ttft_s=first-t if first else None,ttft_method='first SSE event with an explicit token ID' if first else 'unavailable',first_printable_chunk_s=firstprint-t if firstprint else None,truncated=r.get('stop_type')=='limit',eos=r.get('stop_type')=='eos',raw=r,visual_tokens=729,crops=1,prompt_tokens_including_text_and_image=tm.get('prompt_n'))
 def close(self):
  if self.p.poll() is None:
   self.p.terminate()
   try:self.p.wait(timeout=20)
   except subprocess.TimeoutExpired:self.p.kill();self.p.wait()
  self.log.close()
def create(c):return {'native':Native,'sky':Sky,'llama':Llama}[c['engine']](c)
