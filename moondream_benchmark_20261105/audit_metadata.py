"""Post-run provenance, tokenizer conformance, and explicit limitation audits."""
import json,hashlib,subprocess,collections,time
from pathlib import Path
from tokenizers import Tokenizer
from adapters import HERE,DATA,LLAMA,env
from benchmark import save,tasks,candidates,readrows
R=HERE/'results'
def main():
 manifest=json.loads((R/'manifest.json').read_text())
 apr=json.loads((R/'history_revision_2025-04-14.json').read_text())
 official_weight=next(f for f in apr['siblings'] if f['rfilename']=='model.safetensors')['lfs']['sha256']
 assert official_weight=='96dce588e4a319fde7af3c70fbf27e726f4850e22522d0fdc4b165d5e6003ad5'
 tokenizer=Path('/media/yangyue/新加卷/moondream31_cpu_20261105/model/tokenizer.json')
 tm=json.loads((R/'metadata_starmie.json').read_text());tf=next(f for f in tm['siblings'] if f['rfilename']=='tokenizer.json');raw=tokenizer.read_bytes()
 assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==tf['blobId']
 gpt_meta=json.loads((R/'legacy_tag_2025-01-09.json').read_text());gpt_file=next(f for f in gpt_meta['siblings'] if f['rfilename']=='tokenizer.json');gpt_raw=(DATA/'models/md2_apr_qat4/tokenizer.json').read_bytes()
 assert hashlib.sha1(b'blob '+str(len(gpt_raw)).encode()+b'\0'+gpt_raw).hexdigest()==gpt_file['blobId']
 manifest['gpt2_tokenizer']={'model_id':'vikhyatk/moondream2','requested_revision':'2025-01-09','revision':gpt_meta['sha'],'git_blob':gpt_file['blobId'],'sha256':hashlib.sha256(gpt_raw).hexdigest(),'local_identical_file':str(DATA/'models/md2_apr_qat4/tokenizer.json')}
 manifest['starmie_revision']=tm['sha'];manifest['source_aliases']={'moondream/moondream-2b-2025-04-14':{'alias':'vikhyatk/moondream2@2025-04-14','alias_revision':apr['sha'],'identical_weight_sha256':official_weight}}
 for model in manifest['models']:
  source=model['source'];key=model.get('key','')
  if model['generation']=='3.1 9B MoE':source['architecture_parameter_count']=9268626928;source['parameter_count_note']='sum of reference neural parameters; excludes120 KV-quant auxiliary scalars and5,242,880 FP8 scale elements'
  if key=='md2_jun':
   source['published_weight_dtype']='BF16';source['runtime']='native pinned HF architecture; CPU FP32, CUDA published BF16 (strict final capacity audit)'
  if key=='md2_apr':source['published_weight_dtype']='FP16'
  if key=='md2_apr_qat4':source['unquantized_components']='BF16 vision/projector, token embedding AND output head; INT4 text blocks and region'
  if key in ('int4','int8'):
   source['architecture_parameter_count']=None;source['parameter_count_note']='Exact original floating-point architecture checkpoint unavailable; do not use packed array element counts as parameter counts.';source['graph_architecture']='24 text blocks hidden1024; 27 vision blocks hidden720; graph initializer/matmul inventories retained in md05_onnx_inventory.json'
  if 'ptq' in key:source['output_head_quantized']=True
  if model['engine']=='llama':
   source['gpu_topology']='CUDA transformer/output layers + vision; CPU input token embedding in native llama placement. This is explicitly a hybrid path, not all model tensors on GPU.'
   source['placement_source']='https://github.com/ggml-org/llama.cpp/blob/b11756/src/llama-model.cpp (dev_input assigned CPU)'
   source['base_fingerprint_audit']='legacy_base_fingerprints.json; no match established among checked official historical revisions'
   proof_path=R/'legacy_source_proof.json'
   if proof_path.exists():
    proof=json.loads(proof_path.read_text())
    if proof.get('complete_tensor_payload_identity_proved'):
     source['verified_original_prebuilt_asset']={k:proof[k] for k in ('source_model','source_revision','source_file','source_sha256','source_size')};source['source_proof']='legacy_source_proof.json: complete tensor payload identity proved; underlying floating-point release still unspecified'
   import gguf,math
   files=[DATA/'models/md2_gguf/moondream2-text-model-f16_ct-vicuna.gguf',DATA/'models/md2_gguf/moondream2-mmproj-f16-20250414.gguf']
   if all(f.exists() for f in files):
    source['logical_tensor_elements_text_plus_vision']=sum(math.prod(t.shape.tolist()) for f in files for t in gguf.GGUFReader(str(f)).tensors)
    source['parameter_count_note']='Logical elements of the exposed F16 text+vision tensors; region head absent. Exact underlying original neural-module parameter count not independently established.'
 unique_assets={}
 for model in manifest['models']:
  for asset in model['assets']:
   path=Path(asset['path'])
   origin='reused_existing_original' if 'moondream31_cpu_20261105' in str(path) else 'generated_export_or_identical_component_copy' if ('md31_gguf' in str(path) or 'md2_apr_ptq' in str(path) or path.name in ('moondream2-text-q8_0.gguf','moondream2-text-q4_k_m.gguf')) else 'downloaded_verified_release'
   asset['origin']=origin;unique_assets[asset['path']]=asset
 asset_audit=[]
 for asset in unique_assets.values():
  path=Path(asset['path']);stat=path.stat();unchanged=stat.st_size==asset['size'] and stat.st_mtime_ns==asset['mtime_ns'];check=dict(path=str(path),expected_sha256=asset['sha256'],size=stat.st_size,mtime_ns=stat.st_mtime_ns,unchanged_size_and_mtime=unchanged)
  if not unchanged:
   with path.open('rb') as stream:check['recomputed_sha256']=hashlib.file_digest(stream,'sha256').hexdigest()
   assert check['recomputed_sha256']==asset['sha256'],'Weight asset changed: '+str(path)
  asset_audit.append(check)
 save(R/'asset_integrity_end.json',asset_audit);manifest['asset_integrity_end_file']='asset_integrity_end.json'
 manifest['unique_weight_asset_bytes_by_origin']={origin:sum(a['size'] for a in unique_assets.values() if a['origin']==origin) for origin in sorted({a['origin'] for a in unique_assets.values()})}
 manifest['asset_size_note']='Source/download files or runnable export dependencies; compressed MF releases retain gzip size. Shared files are counted once globally; cache/build/environment files excluded.'
 # Headers only: establish the actual quant tensor types and all-GPU
 # lower bound; GGUF file sizes alone include headers and are not sufficient.
 import gguf,math
 inventories={}
 for model in manifest['models']:
  for asset in model['assets']:
   path=Path(asset['path'])
   if path.suffix!='.gguf' or str(path) in inventories:continue
   reader=gguf.GGUFReader(str(path));ts=[dict(name=t.name,shape=t.shape.tolist(),type=gguf.GGMLQuantizationType(int(t.tensor_type)).name,logical_elements=math.prod(t.shape.tolist()),storage_bytes=int(t.n_bytes)) for t in reader.tensors]
   inventories[str(path)]=dict(tensor_storage_bytes=sum(t['storage_bytes'] for t in ts),matrix_storage_bytes=sum(t['storage_bytes'] for t in ts if len(t['shape'])>=2),tensors=ts)
 save(R/'gguf_tensor_inventory.json',inventories)
 for model in manifest['models']:
  if model['engine']=='sky':
   text=next(a for a in model['assets'] if Path(a['path']).name==model['file'])
   model['source']['full_gpu_matrix_storage_lower_bound_bytes']=inventories[text['path']]['matrix_storage_bytes']
   model['source']['full_gpu_fit_note']='Text matrix storage alone exceeds physical4GiB; dense/vision/cache/workspace add more. This bounds full offload for the tested format, not possible mixed CPU/GPU offload.'
 manifest['gguf_tensor_inventory_file']='gguf_tensor_inventory.json'
 overrides=json.loads((R/'runtime_overrides.json').read_text()) if (R/'runtime_overrides.json').exists() else {}
 manifest['runtime_overrides']=overrides
 for model in manifest['models']:
  if model['id'] in overrides:model['source']['runtime_override']=overrides[model['id']]
  if model['engine']=='llama':model['source']['engine_warning']='GGUF lacks pre-tokenizer type; engine uses default GPT2/BPE fallback and emits a generic generation-quality warning. Same legacy tokenizer metadata for this F16/Q8/Q4 cohort; parity to original HF tokenizer not yet established.'
 # No inference/model load: the existing CLI's tokenizer self-test only.
 protocol=json.loads((R/'protocol_frozen.json').read_text());questions=list(dict.fromkeys(t['question'] for t in protocol['tasks']))
 tok=Tokenizer.from_file(str(tokenizer));binary=DATA/'sources/SkyVision.cpp/build-cpu/vqa-cli'
 def check(q,group):
  command=[str(binary),'--model',str(DATA/'models/md31_gguf/moondream3.1-q8_0.gguf'),'--arch','moondream3','--tokenizer',str(tokenizer),'--dump-ids','--ask',q]
  r=subprocess.run(command,capture_output=True,text=True,check=True)
  line=next(x for x in r.stdout.splitlines() if x.startswith('ids:'));ids=[int(x) for x in line[4:].split()];official=tok.encode(q).ids
  return dict(group=group,question=q,equal=ids==official,cpp_ids=ids,official_ids=official)
 # The legacy GGUF omits a pre-tokenizer-name field. Check the actual
 # prompt text against the pinned official GPT2 tokenizer instead of guessing
 # that a generic fallback warning necessarily changed these inputs.
 import ast
 legacy_results=[];gpt=Tokenizer.from_file(str(DATA/'models/md2_apr_qat4/tokenizer.json'))
 try:
  for question in questions:
   for prefix in (False,True):
    prompt='\n\nQuestion: '+question+'\n\nAnswer:' if prefix else question
    command=[str(LLAMA/'llama-tokenize'),'-m',str(DATA/'models/md2_gguf/moondream2-text-model-f16_ct-vicuna.gguf'),'--ids','--no-bos','--no-parse-special','--offline','--device','none','--gpu-layers','0','-p',prompt]
    output=subprocess.run(command,capture_output=True,text=True,env=env(),timeout=30,check=True)
    ids=ast.literal_eval(output.stdout.strip());official=gpt.encode(prompt,add_special_tokens=False).ids
    legacy_results.append(dict(question=question,with_text_template=prefix,equal=ids==official,cpp_ids=ids,official_ids=official))
  save(R/'legacy_tokenizer_conformance.json',legacy_results)
  manifest['legacy_tokenizer_conformance']={'tests':len(legacy_results),'matched':sum(x['equal'] for x in legacy_results),'scope':'raw frozen questions and actual Question/Answer text template, no image embeddings/BOS; compared to pinned official April GPT2 tokenizer; this does not identify the unknown historical base checkpoint'}
 except Exception as e:
  manifest['legacy_tokenizer_conformance']={'error':repr(e),'partial_tests':len(legacy_results)};save(R/'legacy_tokenizer_conformance.json',legacy_results)
 conformance=[check(q,'benchmark') for q in questions]
 conformance += [check(q,'extra_not_in_benchmark') for q in ['Read 12345 and 67890.','A-|-B','日期20261105，数值123456789。']]
 save(R/'tokenizer_conformance.json',conformance)
 data=json.loads((HERE/'data/dataset.json').read_text())
 assert hashlib.sha256((HERE/'data/dataset.json').read_bytes()).hexdigest()==protocol['dataset_sha256']
 assert tasks(data)==protocol['tasks'],'Frozen tasks have changed'
 assert candidates()==protocol['candidates'],'Frozen candidate definitions have changed'
 dataset_audit=[]
 for item in data:
  for role in ('image','original'):
   path=Path(item[role]);sha=hashlib.sha256(path.read_bytes()).hexdigest()
   if role=='image':assert sha==item['sha256']
   dataset_audit.append(dict(sample=item['id'],role=role,path=str(path),sha256=sha,bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns,core_frozen_hash_match=(sha==item['sha256']) if role=='image' else None))
 save(R/'dataset_integrity_audit.json',dataset_audit)
 manifest['tokenizer_conformance']={'actual_benchmark_questions':len(questions),'matched':sum(x['equal'] for x in conformance if x['group']=='benchmark'),'extra_tests_matched':sum(x['equal'] for x in conformance if x['group']!='benchmark'),'note':'Sky plain byte BPE omits the official Starmie numeric-splitting regex. Exact tested prompt IDs audited; extra numeric probes are not benchmark inputs.'}
 import psutil
 contention=[]
 latest_main={(r['config'],r['task']):r for r in readrows(R/'runs.jsonl')}
 for row in latest_main.values():
  if row.get('status')!='ok':continue
  res=row.get('resources',{});own=res.get('cpu_percent_mean');system=res.get('system_cpu_mean')
  if row.get('group') not in ('speed','speed_description') or res.get('telemetry_samples',0)<10 or own is None or system is None:continue
  gap=system-own/psutil.cpu_count()
  if gap>15:contention.append(dict(config=row['config'],task=row['task'],at=row.get('at'),system_cpu_mean=system,own_cpu_mean_all_cores=own,other_cpu_percentage_point_estimate=gap,note='Potential external CPU contention or sampling discrepancy; inspect before final interpretation/retest.'))
 outside_gpu={}
 for line in (R/'telemetry.jsonl').open():
  row=json.loads(line)
  if 'gpu_total_used' not in row or 'gpu_own' not in row:continue
  external=max(0,row['gpu_total_used']-row['gpu_own']);id=row['config'];st=outside_gpu.setdefault(id,dict(min_bytes=external,max_bytes=external,samples=0));st['min_bytes']=min(st['min_bytes'],external);st['max_bytes']=max(st['max_bytes'],external);st['samples']+=1
 save(R/'resource_contention_audit.json',dict(potential_other_cpu_load=contention,outside_experiment_gpu_memory=outside_gpu,method='For measured speed cases with at least10 samples: system CPU mean minus process-tree CPU mean divided by12 logical cores; flag gap>15 percentage points. Approximate, not a per-process attribution. GPU outside includes desktop/driver and unrelated jobs; no unrelated process stopped.'))
 manifest['resource_contention_audit_file']='resource_contention_audit.json'
 ort_placement={}
 for row in readrows(R/'runs.jsonl'):
  if not row.get('profile_paths'):continue
  profile_summary=[]
  for path in row['profile_paths']:
   counts=collections.Counter();durations=collections.Counter()
   for event in json.loads(Path(path).read_text()):
    args=event.get('args',{});provider=args.get('provider');op=args.get('op_name')
    if provider:
     key=(provider,op);counts[key]+=1;durations[key]+=event.get('dur',0)
   profile_summary.append(dict(path=path,operators=[dict(provider=k[0],op=k[1],event_count=counts[k],sum_duration_us=durations[k]) for k in counts]))
  ort_placement[row['config']]=profile_summary
 save(R/'ort_provider_audit.json',ort_placement);manifest['ort_provider_audit_file']='ort_provider_audit.json'
 failures=[]
 latest={r['id']:r for r in map(json.loads,(R/'smoke.jsonl').read_text().splitlines())}
 for id,row in latest.items():
  if row['status']=='ok':continue
  path=R/f'engine_{id}.log';lines=path.read_text(errors='replace').splitlines() if path.exists() else []
  evidence=[x for x in lines if any(s in x.lower() for s in ['out of memory','cudamalloc failed','failed to allocate','cuda error'])]
  failures.append({'config':id,'smoke_error':row['error'],'engine_evidence':evidence[-12:],'resources':row.get('resources',{})})
 save(R/'failure_causes.json',failures);manifest['failure_causes_file']='failure_causes.json';manifest['protocol_amendments_file']='protocol_amendments.jsonl'
 reference=HERE.parent/'moondream31_cpu_20261105/cpu_reference.py';snap=HERE/'source_snapshots';snap.mkdir(exist_ok=True)
 (snap/'cpu_reference.py').write_bytes(reference.read_bytes())
 code_paths=[reference]+list((reference.parent/'upstream_moondream/moondream/torch').rglob('*.py'))+list((DATA/'sources/moondream_sdk_005/moondream').rglob('*.py'))
 manifest['external_reference_code']=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),mtime_ns=p.stat().st_mtime_ns,mtime_precedes_formal_freeze=p.stat().st_mtime<protocol['frozen_at']) for p in code_paths]
 manifest['reference_adapter_snapshot_note']='Snapshot saved after inference for audit, with file mtime relative to freeze; runtime imports retained original adapter/upstream paths. Official source Git revision also recorded. No original file modified.'
 version=subprocess.run([str(LLAMA/'llama-server'),'--version'],capture_output=True,text=True,timeout=30,env=env())
 manifest['llama_version_output']={'returncode':version.returncode,'stdout':version.stdout,'stderr':version.stderr}
 manifest['final_inference_code_hashes']={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in ('benchmark.py','adapters.py','native_worker.py')}
 manifest['dataset_integrity_audit_file']='dataset_integrity_audit.json'
 manifest['final_report_code_hashes']={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in ('summarize.py','report_extras.py','post_run.py','supplement.py','audit_metadata.py')}
 save(R/'manifest.json',manifest)
 print('metadata audit completed; benchmark tokenizer matches',manifest['tokenizer_conformance'])
if __name__=='__main__':main()
