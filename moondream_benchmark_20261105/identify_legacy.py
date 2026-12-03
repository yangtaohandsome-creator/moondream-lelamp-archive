"""Tiny official HF range fingerprints; never redownload whole old checkpoints."""
import json,struct,time,concurrent.futures as cf
from pathlib import Path
import urllib.request
import numpy as np
import gguf
from adapters import HERE,DATA
reader=gguf.GGUFReader(str(DATA/'models/md2_gguf/moondream2-text-model-f16_ct-vicuna.gguf'))
reference=next(t for t in reader.tensors if t.name=='token_embd.weight').data
def getrange(url,start,end):
 req=urllib.request.Request(url+f'?fingerprint={start}-{end}',headers={'Range':f'bytes={start}-{end}'})
 with urllib.request.urlopen(req,timeout=25) as r:
  assert r.status==206,(r.status,'range not supported')
  b=r.read(end-start+2);assert len(b)==end-start+1;return b
def check(tag):
 try:
  meta=json.load(urllib.request.urlopen(f'https://huggingface.co/api/models/vikhyatk/moondream2/revision/{tag}?blobs=true',timeout=25))
  p=HERE/'results'/('legacy_tag_'+tag+'.json');p.write_text(json.dumps(meta,indent=2))
  file=next(x for x in meta['siblings'] if x['rfilename']=='model.safetensors')
  url=f"https://huggingface.co/vikhyatk/moondream2/resolve/{meta['sha']}/model.safetensors"
  n=struct.unpack('<Q',getrange(url,0,7))[0];assert n<4*1024*1024
  header=json.loads(getrange(url,8,8+n-1))
  key=next(k for k in header if k.endswith(('text.wte','embd.wte.weight','embed_tokens.weight')) and header[k]['shape']==[51200,2048])
  t=header[key];assert t['dtype'] in ('F16','BF16')
  offset=8+n+t['data_offsets'][0];samples=[]
  for row in (0,1000,10000,40000):
   b=getrange(url,offset+row*2048*2,offset+row*2048*2+511)
   a=np.frombuffer(b,dtype='<f2') if t['dtype']=='F16' else (np.frombuffer(b,dtype='<u2').astype(np.uint32)<<16).view(np.float32)
   ref=reference[row,:256];samples.append({'row':row,'equal':bool(np.array_equal(a,ref)),'max_diff':float(np.max(np.abs(a.astype('float32')-ref.astype('float32'))))})
  return dict(tag=tag,sha=meta['sha'],checkpoint_sha256=file.get('lfs',{}).get('sha256'),checkpoint_size=file['size'],embedding_key=key,samples=samples,matched=all(x['equal'] for x in samples))
 except Exception as e:return dict(tag=tag,error=repr(e))
tags=['2025-01-09','2024-08-26','2024-07-23','2024-05-20','2025-03-27']
with cf.ThreadPoolExecutor(max_workers=3) as pool:
 result=list(pool.map(check,tags))
(HERE/'results/legacy_base_fingerprints.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
