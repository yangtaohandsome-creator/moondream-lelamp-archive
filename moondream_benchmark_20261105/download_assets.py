"""Download pinned public model assets to the data disk; verify original hashes."""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import urllib.request

HERE=Path(__file__).resolve().parent
DATA=Path('/media/yangyue/新加卷/moondream_benchmark_20261105')
CHUNK=4*1024*1024

def urlget(url, timeout=30):
    return urllib.request.urlopen(url,timeout=timeout)

def download_file(repo, revision, file, dest, urls_override=None):
    name=file['rfilename']; size=file.get('size',0)
    expected=(file.get('lfs') or {}).get('sha256')
    dest.parent.mkdir(parents=True,exist_ok=True)
    stamp=dest.with_name(dest.name+'.verified.json')
    if stamp.exists() and dest.exists() and dest.stat().st_size==size:
        return
    urls=[f'https://modelscope.cn/models/{repo}/resolve/master/{name}',
          f'https://huggingface.co/{repo}/resolve/{revision}/{name}']
    if urls_override:urls=urls_override
    if size<32*1024*1024:
        blob=file.get('blobId')
        for url in urls*3:
            try:
                with urlget(url) as r: data=r.read()
                if len(data)!=size: raise ValueError(f'wrong size {len(data)} != {size}')
                if expected and hashlib.sha256(data).hexdigest()!=expected:raise ValueError('hash mismatch')
                if blob and not expected and hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()!=blob:raise ValueError('git blob mismatch')
                dest.write_bytes(data); break
            except Exception as e: print(name,str(e),flush=True)
        else: raise RuntimeError(f'Download failed: {repo}/{name}')
    else:
        base=None
        for url in urls:
            try:
                req=urllib.request.Request(url,headers={'Range':'bytes=0-1023'})
                with urlget(req) as r:
                    if r.status!=206:raise ValueError('range unsupported')
                    r.read(1024)
                base=url;break
            except Exception as e:print('Source probe',repo,str(e),flush=True)
        if base is None:raise RuntimeError('No working range source')
        state=dest.with_name(dest.name+'.ranges.json')
        done=set(json.loads(state.read_text())) if state.exists() else set()
        fd=os.open(dest,os.O_RDWR|os.O_CREAT,0o664);os.ftruncate(fd,size)
        lock=threading.Lock();total=(size+CHUNK-1)//CHUNK
        def part(i):
            first=i*CHUNK;last=min(size,first+CHUNK)-1
            for attempt in range(6):
                try:
                    req=urllib.request.Request(base+f'?part={i}',headers={'Range':f'bytes={first}-{last}'})
                    with urlget(req,60) as r:
                        if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {first}-{last}/{size}':raise ValueError('range mismatch')
                        offset=first
                        while data:=r.read(1024*1024):os.pwrite(fd,data,offset);offset+=len(data)
                        if offset!=last+1:raise ValueError('truncated')
                    with lock:
                        done.add(i);state.write_text(json.dumps(sorted(done)))
                        if len(done)%50==0 or len(done)==total:print(repo,name,f'{len(done)}/{total}',flush=True)
                    return
                except Exception as e:
                    if attempt==5:raise
                    time.sleep(min(2**attempt,10))
        try:
            with cf.ThreadPoolExecutor(max_workers=20) as pool:list(pool.map(part,[i for i in range(total) if i not in done]))
        finally:os.close(fd)
    actual=hashlib.file_digest(dest.open('rb'),'sha256').hexdigest()
    if expected and actual!=expected:raise RuntimeError(f'Hash mismatch: {dest}')
    stamp.write_text(json.dumps({'repo':repo,'revision':revision,'file':name,'size':size,'sha256':actual,'official_sha256':expected},indent=2))
    print('VERIFIED',repo,name,actual,flush=True)

def main():
    specs=[
        ('md2_apr','moondream/moondream-2b-2025-04-14','4cc8251f75e40c392c7a612df374edff4aa6b7de',None),
        ('md2_apr_qat4','moondream/moondream-2b-2025-04-14-4bit','a89c59223ef8b5bb7826780728eeec172727ca84',None),
        ('md2_jun','vikhyatk/moondream2','9a7d4024050840e001defacec2b00727e89149e6',None),
        ('md2_gguf','ggml-org/moondream2-20250414-GGUF','97d0efa4667189aea70998d0b1ee36a7a3214fcb','gguf'),
    ]
    for key,repo,revision,kind in specs:
        url=f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true'
        saved=HERE/'results'/f'metadata_{key}.json'
        if saved.exists():meta=json.loads(saved.read_text())
        else:
            with urlget(url) as r:meta=json.load(r)
            saved.write_text(json.dumps(meta,indent=2))
        directory=DATA/'models'/key;directory.mkdir(parents=True,exist_ok=True)
        files=meta['siblings']
        chosen=[f for f in files if (f['rfilename'].endswith('.gguf') if kind else f['rfilename']=='model.safetensors' or f['rfilename'].endswith(('.py','.json','.txt','.md')))]
        # Fetch code/config first so adapters can be prepared while weights download.
        chosen.sort(key=lambda f:f.get('size',0))
        small=[f for f in chosen if f.get('size',0)<32*1024*1024]
        with cf.ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(download_file,repo,meta['sha'],f,directory/f['rfilename']) for f in small]
            for future in futures:
                try:future.result()
                except Exception as e:print('SMALL_FILE_FAILURE',str(e),flush=True)
        for file in chosen:
            if file not in small:download_file(repo,meta['sha'],file,directory/file['rfilename'])
    (HERE/'results/downloads_done.json').write_text(json.dumps({'complete':True,'time':time.time()}))

if __name__=='__main__':main()
