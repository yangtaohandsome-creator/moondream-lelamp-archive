import json,datetime
from pathlib import Path
P=Path(__file__).resolve().parent
scenes=[json.loads(x) for x in (P.parent/'scenes.review_first200.jsonl').read_text().splitlines()]
records=[]
for line in (P/'extra_observations.txt').read_text().splitlines():
    if not line.strip():continue
    i,positive,unclear,objects,notes=line.split('|',4);i=int(i);s=scenes[i]
    records.append({'scene_id':s['scene_id'],'local_index':i,'verified_positive_actions':positive.split(',') if positive else [],
         'unclear_source_actions':unclear.split(',') if unclear else [],'global_visible_actions':positive.split(',') if positive else [],
         'visible_objects':objects.split(',') if objects else [],'objects_exhaustive':False,'person_count_verified':False,
         'notes':notes,'reviewer':'evaluation_protocol','reviewer_type':'assistant_visual','review_artifact':str(P/f'sheet_{i//8:02d}.jpg'),
         'source_image_sha256':s['image_sha256'],'reviewed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'scope':'Actual view_image inspection of target crop and full image; positive visible subset, no exhaustive negative certification. Source negatives retain proxy provenance.'})
assert len({r['scene_id'] for r in records})==len(records)
(P/'audits_extra_eval.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
print(len(records))
