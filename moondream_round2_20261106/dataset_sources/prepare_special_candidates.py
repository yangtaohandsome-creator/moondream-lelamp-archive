"""Human-description candidates for rare hand/face/stretch/coat review.

Text matches are candidate retrieval only, NEVER frame ground truth.
"""
import concurrent.futures
import csv
import hashlib
import json
import pathlib
import random
import re
from prepare_charades import ANNOT,ARCHIVE,ARCHIVE_SIZE,DATA,HERE,acquire

PATTERNS={
    'rub_eyes':r'rub\w* (?:his |her |their |the |one.s )?eyes?|eyes?.{0,20}rub',
    'stretch':r'stretch',
    'raise_arm':r'(?:rais|lift)\w*.{0,25}(?:arm|hand)',
    'coat':r'jacket|\bcoat\b',
}

def prepare():
    rows=[]
    for split in ['train','test']:
        for r in csv.DictReader(open(ANNOT/f'Charades_v1_{split}.csv')):
            r['original_split']=split;rows.append(r)
    index={pathlib.Path(e['name']).stem:e for e in json.load(open(DATA/'annotations/charades_video_index.json')) if e['name'].endswith('.mp4')}
    groups={s['subject']:s['split'] for s in map(json.loads,(HERE/'temporal.candidate.jsonl').read_text().splitlines())}
    rng=random.Random(20261106);rng.shuffle(rows)
    selected={};hits={}
    for label,pattern in PATTERNS.items():
        matches=[r for r in rows if r['id'] in index and re.search(pattern,r['script']+' '+r['descriptions'],re.I)]
        hits[label]=len(matches)
        if label=='stretch':
            diverse=[];seen_subjects=set()
            for r in matches:
                if r['subject'] in seen_subjects:continue
                diverse.append(r);seen_subjects.add(r['subject'])
                if len(diverse)==25:break
            matches=diverse
        # All rare classes; coat balanced across dressing and undressing, prefer independent subjects.
        if label=='coat':
            chosen=[];subjects=set()
            for cls in ['c148','c155']:
                candidates=[r for r in matches if cls in r['actions']]
                for r in candidates:
                    if r['subject'] in subjects:continue
                    chosen.append(r);subjects.add(r['subject'])
                    if sum(cls in x['actions'] for x in chosen)>=10:break
            matches=chosen
        for r in matches:
            entry=selected.setdefault(r['id'],dict(row=r,candidate_labels=[]))
            entry['candidate_labels'].append(label)
    out=[]
    for vid,entry in sorted(selected.items()):
        r=entry['row'];length=float(r['length']);subject=r['subject']
        split=groups.get(subject,'dev' if int(hashlib.sha256(subject.encode()).hexdigest()[:8],16)%5==0 else 'test')
        times=[round(length*(i+.5)/16,3) for i in range(16)]
        out.append(dict(scene_id='charades_special_'+vid,source_group_id='charades_subject_'+subject,
            split=split,suite='special_frame_candidates',video_id=vid,subject=subject,
            video_path=str(DATA/'videos/charades'/f'{vid}.mp4'),video_sha256=None,
            duration_s=length,frame_times_s=times,
            frame_paths=[str(DATA/'images/charades_special'/f'{vid}_{i:02d}.jpg') for i in range(16)],
            candidate_labels=entry['candidate_labels'],script=r['script'],source_descriptions=r['descriptions'],
            clip_action_source=r['actions'],scene=r['scene'],
            annotation=dict(level='source_clip_text_candidate',frame_verified=False,reviewer=None,
                scope='Retrieved from source human descriptions; not an action/frame truth; manual review required'),
            source=dict(dataset='Charades v1',original_split=r['original_split'],archive_url=ARCHIVE,
                archive_bytes=ARCHIVE_SIZE,zip_entry=index[vid],license_path=str(ANNOT/'license.txt'),
                license_summary='Non-commercial research/evaluation; no redistribution')))
    (HERE/'special_frames.candidate.jsonl').write_text(''.join(json.dumps(s,ensure_ascii=False)+'\n' for s in out))
    report=dict(text_hits=hits,selected_clips=len(out),candidate_label_counts={k:sum(k in x['candidate_labels'] for x in out) for k in PATTERNS},
                status='retrieval candidates only, no verified action labels',frame_count=sum(len(s['frame_paths']) for s in out))
    (HERE/'special_selection_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    return out

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--download',action='store_true');p.add_argument('--workers',type=int,default=6);args=p.parse_args()
    scenes=prepare()
    if args.download:
        results=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(acquire,scenes):
                results.append(r)
                (HERE/'special_download_progress.json').write_text(json.dumps(dict(done=len(results),total=len(scenes),errors=[r for r in results if r['status']!='ok']),indent=2))
                if len(results)%10==0:print('special',len(results),'/',len(scenes),flush=True)
        (HERE/'special_frames.downloaded.jsonl').write_text(''.join(json.dumps(r['scene'],ensure_ascii=False)+'\n' for r in results if r['status']=='ok'))
