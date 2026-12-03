"""Asset provenance, hashes, exact sources, quantization/runtime disclosures."""
from pathlib import Path
import json,hashlib,time,subprocess,importlib.metadata
from adapters import HERE,DATA,LLAMA
from benchmark import candidates,save
R=HERE/'results'
def digest(path):
 p=Path(path);st=p.stat();old=hashes.get(str(p))
 if old and old['size']==st.st_size and old['mtime_ns']==st.st_mtime_ns:return old
 result={'path':str(p),'size':st.st_size,'mtime_ns':st.st_mtime_ns,'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest()};hashes[str(p)]=result;return result
hashes=json.loads((R/'asset_hashes.json').read_text()) if (R/'asset_hashes.json').exists() else {}
def main():
 models=[];gitchecks=[];metadata={}
 for key in ('md2_apr','md2_apr_qat4','md2_jun','md2_gguf'):
  j=json.loads((R/f'metadata_{key}.json').read_text());metadata[key]=j
  for f in j['siblings']:
   p=DATA/'models'/key/f['rfilename']
   if p.exists() and f.get('blobId') and not f.get('lfs') and p.stat().st_size<32*1024*1024:
    data=p.read_bytes();actual=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest();ok=actual==f['blobId'];gitchecks.append(dict(path=str(p),expected_git_blob=f['blobId'],actual_git_blob=actual,match=ok))
    if not ok:raise RuntimeError('Source code revision mismatch: '+str(p))
 for c in candidates():
  m=dict(c);key=c.get('key','');assets=[]
  if key in ('int4','int8'):
   assets=[DATA/'models/md05'/f'moondream-0_5b-{key}.mf.gz'];source={'model_id':'vikhyatk/moondream2','revision':'9dddae84d54db4ac56fe37817aeaeb502ed083e2','base_checkpoint':'official historical 0.5B, exact floating-point base hash not published/verified','quantization':'official ONNX INT4 block128 text/region (vision dynamic INT8; embeddings FP16)' if key=='int4' else 'official ONNX dynamic INT8 (embeddings FP16)','calibration_data':'not publicly established','runtime':'official moondream SDK 0.0.5 + ORT 1.23.2; packed shape metadata canonicalized for INT4 without changing packed bytes; raw Unicode output preserved','gpu_topology':'CUDA EP + CPU EP; actual node providers recorded by ORT profiling'}
  elif key=='md31_original' or c['engine']=='sky':
   source={'model_id':'moondream/moondream3.1-9B-A2B','revision':'1da27e6c2d2f9118de14560df456881dc62d91f3','base_checkpoint_sha256':'26dde16af961d3a486c7b86b9a34fc8487be7917f7e62324b751400ef4d391b4','logical_weight_elements_excluding_FP8_scales':9268627048,'architecture':'24 text layers; first4 dense, then64 experts/top8; 2048 hidden; 27 vision blocks','calibration_data':'no new calibration/imatrix; original FP8 row scales reused','tokenizer':'moondream/starmie-v1'}
   if key=='md31_original':assets=[Path('/media/yangyue/新加卷/moondream31_cpu_20261105/model/model.safetensors')];source['runtime']='official architecture CPU reference, FP8 experts expanded on demand to FP32; no native FP8 CPU matmul; GPU numerical parity unverified'
   else:
    assets=[DATA/'models/md31_gguf'/c['file'],DATA/'models/md31_gguf/moondream3.1-vision.gguf',DATA/'models/md31_gguf/moondream3.1-region.gguf']
    source['quantization']={'q8':'expert Q8_0, block32 (8-bit + FP16 scale)','q6':'expert Q6_K, superblock256, 16-weight subblocks','q4':'expert Q4_K, superblock256, 32-weight subblocks'}[c['precision'][:2]]
    source['unquantized_components']='dense text, embedding/output, vision and region F16 exports; some small arrays expanded F32 by engine'
  elif c['engine']=='llama':
   j=metadata['md2_gguf'];assets=[DATA/'models/md2_gguf'/c['file'],DATA/'models/md2_gguf/moondream2-mmproj-f16-20250414.gguf']
   source={'model_id':j['id'],'revision':j['sha'],'base_checkpoint':'legacy HF base revision not established; NOT identical to current official April model (0/245 text tensors equal)','quantization':c['precision']+' via llama-quantize b11756, no imatrix','unquantized_components':'same F16 vision/projector side file; region head not included/exposed','calibration_data':'none added','tokenizer':'GPT2 BPE embedded in GGUF; native Question/Answer prompt bypasses added Vicuna chat template','engine':'llama.cpp b11756, CUDA12 libraries reused read-only from existing environment'}
  else:
   base='md2_apr' if 'ptq' in key else key;j=metadata[base];assets=[DATA/'models'/base/'model.safetensors']
   source={'model_id':j['id'],'revision':j['sha'],'logical_parameters':1927237104,'architecture':'24x2048 text; 27x1152 vision; region head included','tokenizer':'moondream/starmie-v1 (ignoring obsolete repository tokenizer.json)' if key=='md2_jun' else 'official GPT2/BPE tokenizer 2025-01-09','runtime':'native pinned HF architecture, CPU FP32 unless official QAT BF16; CUDA FP16 unless QAT/PTQ4 BF16'}
   if 'qat' in key:source.update(quantization='official QAT INT4 group128 text+region; embeddings and vision unquantized; official dequant/repack into torchao runtime layout',calibration_data='QAT training data not publicly established',cpu_layout='Int4CPULayout uses aten::_weight_int4pack_mm_for_cpu',cuda_layout='TensorCoreTiledLayout uses BF16 int4 tensorcore path; one-layer-at-a-time loading')
   elif 'ptq' in key:
    assets=[DATA/'models/md2_apr_ptq'/f'{key}_{c["device"]}.pt',DATA/'models/md2_apr_ptq/vision_region_f16.safetensors']
    source.update(quantization='text-only weight INT4 group128; CPU FP32 activations / GPU BF16 activations' if key.endswith('4') else 'text-only symmetric weight INT8 per-channel + runtime reduced-range symmetric activation INT8 per-token',calibration_data='none',runtime='torchao0.11 / torch2.7.1; CPU and CUDA packed artifacts separate',unquantized_components='vision, projector, region and embedding; vision/region FP16 source shared verbatim')
  m['source']=source;m['assets']=[digest(p) for p in assets if p.exists()];m['total_asset_bytes']=sum(x['size'] for x in m['assets']);models.append(m)
 # Model tokenizers are small and have their own exact hash, independent of old repo metadata.
 tokenizers=[Path('/media/yangyue/新加卷/moondream31_cpu_20261105/model/tokenizer.json'),DATA/'models/md2_apr_qat4/tokenizer.json']
 versions={}
 for name in ('torch','torchao','transformers','onnxruntime-gpu','tokenizers','numpy','safetensors','gguf','pyvips','Pillow','psutil'):
  try:versions[name]=importlib.metadata.version(name)
  except importlib.metadata.PackageNotFoundError:pass
 git={}
 for key,p in [('SkyVision',DATA/'sources/SkyVision.cpp'),('ggml',DATA/'sources/SkyVision.cpp/ggml'),('original_reference',HERE.parent/'moondream31_cpu_20261105/upstream_moondream')]:git[key]=subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip()
 result={'created_at':time.time(),'models':models,'tokenizers':[digest(p) for p in tokenizers],'source_git_checks':gitchecks,'git_revisions':git,'python_versions':versions,'executables':[digest(DATA/'sources/SkyVision.cpp/build-cpu/vqa-cli'),digest(LLAMA/'llama-server'),digest(LLAMA/'llama-quantize'),digest(LLAMA/'libggml-base.so')],'excluded':[{'model':'0.5B original FP16/BF16','reason':'No verifiable official floating-point checkpoint located; quantized historical official releases tested instead'},{'model':'moondream/md3p-int4','reason':'Moondream3 Preview MLX format, different generation from3.1; not treated as3.1 quantization and no supported Linux/CUDA path verified'},{'model':'3.1 all-GPU','reason':'minimum resident text weights of available exports exceed physical 4GB GPU; requested CPU testing performed, no silent offload'}],'notes':['Official3.1 original already mixed FP8/BF16, not full BF16. Q8 export may be larger than official original.','Exact quantizer commands in logs/scripts. SkyVision uses static ggml build; two aligned_alloc fixes only affect storage alignment. Telemetry-only source patch saved.','Legacy GGUF is a distinct checkpoint cohort; weight equivalence failure recorded, never merged with current April quantization ablation.']}
 save(R/'asset_hashes.json',hashes);save(R/'manifest.json',result)
 print('manifest',len(models),'model/device combinations,',len(hashes),'hashed files')
if __name__=='__main__':main()
