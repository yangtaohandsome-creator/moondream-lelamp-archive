"""Choose 100 independently sourced indoor-action clips before model inference."""
import collections
import concurrent.futures
import csv
import hashlib
import json
import pathlib
import random
import subprocess

from remote_zip import fetch_indexed_member

HERE=pathlib.Path(__file__).resolve().parent
DATA=pathlib.Path('/media/yangyue/新加卷/moondream_round2_20261106')
ANNOT=DATA/'annotations/charades/Charades'
ARCHIVE='https://ai2-public-datasets.s3.amazonaws.com/charades/Charades_v1_480.zip'
ARCHIVE_SIZE=16339546533

def prepare():
    classes=dict(line.rstrip().split(' ',1) for line in (ANNOT/'Charades_v1_classes.txt').read_text().splitlines())
    rows=[]
    for source_split in ['test','train']:
        for row in csv.DictReader(open(ANNOT/f'Charades_v1_{source_split}.csv')):
            row['source_split']=source_split;rows.append(row)
    entries={pathlib.Path(e['name']).stem:e for e in json.load(open(DATA/'annotations/charades_video_index.json')) if e['name'].endswith('.mp4')}
    rng=random.Random(20261106);rng.shuffle(rows)
    targets=['c148','c155','c151','c154','c144','c019','c106','c052','c150','c139','c146','c153']
    parsed=[]
    for row in rows:
        if row['id'] not in entries or row['verified']!='Yes':continue
        acts=[]
        for item in row['actions'].split(';'):
            if not item:continue
            c,a,b=item.split();a=float(a);b=min(float(b),float(row['length']))
            if b>a:acts.append(dict(action_id=c,label=classes[c],start_s=a,end_s=b))
        row=dict(row);row['parsed_actions']=acts
        parsed.append(row)
    selected=[];subjects=set();ids=set();counts=collections.Counter()
    while len(selected)<100:
        progress=False
        for cls in sorted(targets,key=lambda c:(counts[c],targets.index(c))):
            pool=[r for r in parsed if r['id'] not in ids and r['subject'] not in subjects
                  and any(a['action_id']==cls and a['end_s']-a['start_s']>=1.0 for a in r['parsed_actions'])]
            if not pool:continue
            # Prefer well-rated clips and avoid ambiguous simultaneous dress+undress labels.
            pool.sort(key=lambda r:(-int(r['quality'] or 0),
                any(a['action_id']==('c155' if cls=='c148' else 'c148') for a in r['parsed_actions']) if cls in ('c148','c155') else False,
                entries[r['id']]['size']))
            r=pool[0];selected.append((r,cls));ids.add(r['id']);subjects.add(r['subject']);counts[cls]+=1;progress=True
            if len(selected)==100:break
        if not progress:break
    # If test-only subject diversity is too small, report the gap; never duplicate clips.
    indexes=list(range(len(selected)));rng.shuffle(indexes);dev=set(indexes[:20])
    out=[]
    for i,(r,cls) in enumerate(selected):
        act=next(a for a in r['parsed_actions'] if a['action_id']==cls)
        midpoint=(act['start_s']+act['end_s'])/2
        start=max(0.0,midpoint-3.0);end=min(float(r['length']),midpoint+3.0)
        times=[round(start+(end-start)*f,3) for f in (.05,.275,.5,.725,.95)]
        sid='charades_'+r['id'];base=DATA/'videos/charades'/f"{r['id']}.mp4"
        frames=[str(DATA/'images/charades'/f"{r['id']}_{j:02d}.jpg") for j in range(5)]
        out.append(dict(scene_id=sid,source_group_id='charades_subject_'+r['subject'],
            split='dev' if i in dev else 'test',suite='temporal',
            video_path=str(base),video_sha256=None,video_id=r['id'],subject=r['subject'],
            scene=r['scene'],duration_s=float(r['length']),segment_start_s=start,segment_end_s=end,
            frame_times_s=times,frame_paths=frames,selection_action_id=cls,selection_action=classes[cls],
            clip_actions=r['parsed_actions'],script=r['script'],source_descriptions=r['descriptions'],
            objects=r['objects'].split(';'),quality=r['quality'],verified_by_source=r['verified'],
            annotation=dict(level='source_clip',frame_verified=False,reviewer=None,
                            scope='Temporal source labels; never assume all actions visible in every sampled frame'),
            source=dict(dataset='Charades v1',original_split=r['source_split'],archive_url=ARCHIVE,archive_bytes=ARCHIVE_SIZE,
                        zip_entry=entries[r['id']],license_path=str(ANNOT/'license.txt'),
                        license_summary='Non-commercial research/evaluation; no third-party redistribution')))
    (HERE/'temporal.candidate.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in out))
    report=dict(clips=len(out),unique_subjects=len(subjects),selection_action_counts={classes[k]:v for k,v in counts.items()},
                source_pool_clips=len(parsed),source_pool_subjects=len(set(r['subject'] for r in parsed)),
                limitations=['No explicit stretching, arm-raise, or eye-rubbing class in Charades ontology',
                   'Dressing/undressing is generic, not necessarily coat-specific',
                   'Source temporal actions can overlap or contradict; image/frame review required',
                   'Each selected subject appears once to avoid subject leakage'])
    (HERE/'temporal_selection_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    return out

def acquire(s):
    try:
        p=fetch_indexed_member(ARCHIVE,s['source']['zip_entry'],s['video_path'],ARCHIVE_SIZE)
        s['video_sha256']=hashlib.sha256(p.read_bytes()).hexdigest();s['video_bytes']=p.stat().st_size
        for t,dest in zip(s['frame_times_s'],s['frame_paths']):
            dest=pathlib.Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
            sidecar=dest.with_suffix('.timing.json')
            expected=dict(video_sha256=s['video_sha256'],requested_time_s=t,ffmpeg_jpeg_q=2)
            reusable=dest.exists() and sidecar.exists() and json.loads(sidecar.read_text())==expected
            if not reusable:
                subprocess.run(['ffmpeg','-v','error','-threads','1','-ss',str(t),'-i',str(p),'-frames:v','1','-threads','1','-q:v','2','-y',str(dest)],check=True,timeout=30)
                sidecar.write_text(json.dumps(expected,indent=2))
        s['frame_sha256']=[hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() for p in s['frame_paths']]
        return dict(status='ok',scene=s)
    except Exception as e:return dict(status='error',scene_id=s['scene_id'],error=repr(e))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--download',action='store_true');p.add_argument('--workers',type=int,default=6);args=p.parse_args()
    scenes=prepare()
    if args.download:
        result=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(acquire,scenes):
                result.append(r)
                (HERE/'temporal_download_progress.json').write_text(json.dumps(dict(done=len(result),total=len(scenes),errors=[r for r in result if r['status']!='ok']),ensure_ascii=False,indent=2))
                if len(result)%10==0:print('clips',len(result),'/',len(scenes),flush=True)
        (HERE/'temporal.downloaded.jsonl').write_text(''.join(json.dumps(r['scene'],ensure_ascii=False)+'\n' for r in result if r['status']=='ok'))
        print('downloaded',sum(r['status']=='ok' for r in result),'/',len(result),flush=True)
