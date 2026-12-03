"""Resumable selected-image downloader with integrity and duplicate metadata."""
import concurrent.futures
import hashlib
import json
import pathlib
import time
import urllib.request

from PIL import Image

HERE=pathlib.Path(__file__).resolve().parent

def download(scene):
    p=pathlib.Path(scene['image_path']);p.parent.mkdir(parents=True,exist_ok=True)
    try:
        if not p.exists():
            for attempt in range(4):
                try:
                    partial=p.with_name(p.name+'.part')
                    with urllib.request.urlopen(scene['source']['url'],timeout=60) as r,open(partial,'wb') as f:
                        while b:=r.read(256*1024):f.write(b)
                    with Image.open(partial) as im:im.verify()
                    partial.rename(p);break
                except Exception:
                    if attempt==3:raise
                    time.sleep(2+attempt)
        raw=p.read_bytes();scene['image_sha256']=hashlib.sha256(raw).hexdigest()
        scene['image_bytes']=len(raw)
        with Image.open(p) as im:
            if im.size!=(scene['width'],scene['height']):raise RuntimeError('Image/annotation size mismatch')
            im=im.convert('L').resize((9,8))
            v=list(im.getdata());bits=[v[y*9+x]>v[y*9+x+1] for y in range(8) for x in range(8)]
            scene['image_dhash64']=f'{sum(int(b)<<i for i,b in enumerate(bits)):016x}'
        return dict(status='ok',scene=scene)
    except Exception as e:return dict(status='error',scene_id=scene['scene_id'],error=repr(e))

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--workers',type=int,default=6);a.add_argument('--input',default=str(HERE/'scenes.candidate.jsonl'))
    args=a.parse_args();scenes=[json.loads(x) for x in pathlib.Path(args.input).read_text().splitlines()]
    results={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(download,scenes):
            sid=r.get('scene_id') or r['scene']['scene_id'];results[sid]=r
            (HERE/'download_progress.json').write_text(json.dumps(dict(done=len(results),total=len(scenes),errors=[x for x in results.values() if x['status']!='ok']),ensure_ascii=False,indent=2))
            if len(results)%20==0:print(f'{len(results)}/{len(scenes)} downloaded',flush=True)
    downloaded=[results[s['scene_id']]['scene'] for s in scenes if results[s['scene_id']]['status']=='ok']
    (HERE/'scenes.downloaded.jsonl').write_text(''.join(json.dumps(s,ensure_ascii=False)+'\n' for s in downloaded))
    groups={}
    for s in downloaded:groups.setdefault(s['image_sha256'],[]).append(s['scene_id'])
    (HERE/'exact_duplicates.json').write_text(json.dumps([v for v in groups.values() if len(v)>1],indent=2))
    print('OK',len(downloaded),'errors',len(scenes)-len(downloaded),flush=True)
