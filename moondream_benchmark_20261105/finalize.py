"""Bounded local artifact finalization; no model runs or unrelated process changes."""
import json,time,subprocess,hashlib,zipfile,shutil
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parent;R=ROOT/'results';D=Path('/media/yangyue/新加卷/moondream_benchmark_20261105')
def save(name,obj):(R/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
save('finalized.json',{'review_complete':True,'requested_at':time.time()})
old=[278977,278983,279251,294382,294708,281980]
limit=time.time()+20
while any(psutil.pid_exists(pid) for pid in old) and time.time()<limit:time.sleep(.25)
left=[pid for pid in old if psutil.pid_exists(pid)]
assert not left,('Owned pipeline did not exit',left)
models=[]
for p in psutil.process_iter(['pid','ppid','cmdline']):
 try:
  cmd=p.info['cmdline'] or []
  native=str(ROOT/'native_worker.py') in cmd
  cpp=bool(cmd) and Path(cmd[0]).name in ('llama-server','vqa-cli') and any(str(D/'models') in a for a in cmd)
  if native or cpp:models.append(p.info)
 except (psutil.NoSuchProcess,psutil.AccessDenied):pass
assert not models,('Unexpected benchmark-model process remains; inspect without killing unrelated work',models)
def command(args):
 p=subprocess.run(args,capture_output=True,text=True,timeout=15);return {'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
now=time.time();hw={'at':now,'gpu':command(['nvidia-smi','--query-gpu=memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu','--format=csv']),'compute_processes':command(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv']),'ram':dict(psutil.virtual_memory()._asdict()),'swap':dict(psutil.swap_memory()._asdict()),'disk':{str(p):dict(zip(('total','used','free'),shutil.disk_usage(p))) for p in (Path('/'),D)}};save('hardware_end.json',hw)
cleanup={'at':now,'state':'complete','owned_pipeline_pids_exited':old,'remaining_benchmark_model_processes':models,'original_9b_reused_without_redownload':True,'weights_exports_and_reports_retained':True,'production_defaults_changed':False,'temporary_inhibitor_note':'Original pipeline inhibitor exited. The bounded finalization inhibitor is released automatically when this command returns.'};save('cleanup.json',cleanup)
save('post_status.json',{'state':'complete','reviewed':True,'finished_at':now});save('progress.json',{'state':'completed','finished_at':now,'configs':24,'runnable_configs':20,'main_unique_tasks':1340,'supplemental_tasks':68});save('active_pipeline.json',{'state':'complete','finished_at':now,'former_session_id':28372,'former_pids':old,'model_processes':[]});save('finalized.json',{'state':'complete','review_complete':True,'finished_at':now})
status=json.loads((R/'delivery_status.json').read_text());status.update(completed_at=now,cleanup_complete=True);save('delivery_status.json',status)
qa=json.loads((R/'artifact_qa.json').read_text());qa['png_visual_review']='All4 final PNGs visually reviewed: Chinese glyphs, labels, outside legends and no clipped bars.';save('artifact_qa.json',qa)
notes=json.loads((R/'review_notes.json').read_text());notes['cleanup_complete']=True;notes['finished_at']=now;save('review_notes.json',notes)
with (ROOT/'TASK_STATUS.txt').open('a') as f:f.write('\nFINAL: Complete and reviewed.24 configurations accounted for;20 runnable x67=1340 main tasks (1318ok,20unsupported,2highresOOM);4 GPU capacity failures.68 auxiliary tasks (63ok,5unsupported region). All own model/test processes and original inhibitor exited. No production default changed. Original9B asset unchanged; models/exports retained ondata. Main report report.html; data/CSV/manifest inresults; report_bundle.zip is portable without model weights. The small finalization inhibitor exits withfinalize.py.\n')
files=[ROOT/'report.html',ROOT/'REPRODUCE.txt',ROOT/'TASK_STATUS.txt']+list(ROOT.glob('*.py'))
for directory in ('results','data','figures','source_snapshots'):files.extend(p for p in (ROOT/directory).rglob('*') if p.is_file())
archive=ROOT/'report_bundle.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for path in sorted(set(files)):z.write(path,path.relative_to(ROOT))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
with archive.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
archive.with_suffix('.zip.sha256').write_text(sha+'  '+archive.name+'\n')
print(json.dumps({'state':'complete','report':str(ROOT/'report.html'),'archive':str(archive),'archive_bytes':archive.stat().st_size,'sha256':sha,'cleanup':cleanup,'gpu_end':hw['gpu']['stdout'],'compute_end':hw['compute_processes']['stdout']},ensure_ascii=False))
