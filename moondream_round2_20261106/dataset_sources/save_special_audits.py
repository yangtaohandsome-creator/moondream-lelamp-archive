"""Serialize actual assistant visual-review decisions from explicit batch records."""
import datetime
import json
import pathlib
HERE=pathlib.Path(__file__).resolve().parent

def record(vid,flag,actions,frames,notes):
    return dict(video_id=vid,sequence_target_visible=flag,sequence_observed_actions=actions,
        static_frames=[dict(frame_index=i,visible_actions=a,unclear_actions=u,notes=n) for i,a,u,n in frames],notes=notes)

def save(records):
    scenes={s['video_id']:s for s in map(json.loads,(HERE/'special_frames.downloaded.jsonl').read_text().splitlines())}
    outpath=HERE/'special_visual_audit.json'
    old={r['video_id']:r for r in json.loads(outpath.read_text())} if outpath.exists() else {}
    for r in records:
        s=scenes[r['video_id']];i=list(scenes).index(r['video_id'])
        r.update(scene_id=s['scene_id'],source_group_id=s['source_group_id'],split=s['split'],
            selection_action=','.join(s['candidate_labels']),candidate_labels=s['candidate_labels'],
            reviewer='dataset_sources',reviewer_type='assistant_visual',
            reviewed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            review_artifact=str(HERE/'special_sheets'/f"{i:03d}_{r['video_id']}.jpg"),
            frame_sha256=s['frame_sha256'],frame_times_s=s['frame_times_s'],
            review_scope='16 ordered sampled frames visually inspected; no tested-model answers; source text was a retrieval cue only')
        for f in r['static_frames']:
            f['image_path']=s['frame_paths'][f['frame_index']]
            f['image_sha256']=s['frame_sha256'][f['frame_index']]
            f['time_s']=s['frame_times_s'][f['frame_index']]
        old[r['video_id']]=r
    result=[old[v] for v in scenes if v in old]
    outpath.write_text(json.dumps(result,ensure_ascii=False,indent=2));print('audited',len(result),'of',len(scenes))

if __name__=='__main__':
    import sys
    save(json.load(open(sys.argv[1])))
