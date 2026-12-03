"""Re-decode every requested timestamp to a new immutable audit directory."""
import concurrent.futures
import hashlib
import json
import pathlib
import subprocess

HERE=pathlib.Path(__file__).resolve().parent
DATA=pathlib.Path('/media/yangyue/新加卷/moondream_round2_20261106')

def run_frame(job):
    scene,j,t,old=job
    new=DATA/'images/charades_timevalidated'/f"{scene['video_id']}_{j:02d}_t{t:.3f}.jpg"
    new.parent.mkdir(parents=True,exist_ok=True)
    if not new.exists():
        subprocess.run(['ffmpeg','-v','error','-threads','1','-ss',str(t),'-i',scene['video_path'],
            '-frames:v','1','-threads','1','-q:v','2','-y',str(new)],check=True,timeout=30)
    oldsha=hashlib.sha256(pathlib.Path(old).read_bytes()).hexdigest();newsha=hashlib.sha256(new.read_bytes()).hexdigest()
    return dict(scene_id=scene['scene_id'],frame_index=j,requested_time_s=t,old_path=old,new_path=str(new),
                old_sha256=oldsha,new_sha256=newsha,identical=oldsha==newsha)

if __name__=='__main__':
    scenes=[json.loads(x) for x in (HERE/'temporal.downloaded.jsonl').read_text().splitlines()]
    jobs=[(s,j,t,p) for s in scenes for j,(t,p) in enumerate(zip(s['frame_times_s'],s['frame_paths']))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:results=list(ex.map(run_frame,jobs))
    lookup={(r['scene_id'],r['frame_index']):r for r in results}
    for s in scenes:
        s['previous_frame_paths']=s['frame_paths'];s['previous_frame_sha256']=s['frame_sha256']
        s['frame_paths']=[lookup[(s['scene_id'],j)]['new_path'] for j in range(len(s['frame_times_s']))]
        s['frame_sha256']=[lookup[(s['scene_id'],j)]['new_sha256'] for j in range(len(s['frame_times_s']))]
        s['frame_extraction_validation']='All timestamps re-decoded independently; timestamp included in filename'
    (HERE/'temporal.timevalidated.jsonl').write_text(''.join(json.dumps(s,ensure_ascii=False)+'\n' for s in scenes))
    report=dict(frames=len(results),identical=sum(r['identical'] for r in results),
        changed_frames=[r for r in results if not r['identical']],
        changed_scenes=sorted({r['scene_id'] for r in results if not r['identical']}))
    (HERE/'temporal_timing_validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='changed_frames'},indent=2),flush=True)
