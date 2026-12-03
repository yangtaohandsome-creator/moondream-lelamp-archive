"""One resident native model. JSON lines in/out; model logs stay on stderr."""
import os,sys,json,time,traceback,contextlib,types,importlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DATA=Path('/media/yangyue/新加卷/moondream_benchmark_20261105')
def emit(x):print(json.dumps(x,ensure_ascii=False),flush=True)
device=sys.argv[2];key=sys.argv[1]
THREADS=int(os.environ.get('MOONDREAM_THREADS','6'))
stats={};ids=[]
def sync():
 if device.startswith('cuda'):torch.cuda.synchronize()

def load_torch():
 global torch,model,mm
 import torch
 from safetensors import safe_open
 from tokenizers import Tokenizer
 if key=='md31_original':
  sys.path.insert(0,str(Path('/home/yangyue/LeLamp/experiments/moondream31_cpu_20261105')))
  import cpu_reference
  cpu_reference.HERE=ROOT  # keep this adapter's parameter inventory in the new experiment
  model=cpu_reference.load_model('/media/yangyue/新加卷/moondream31_cpu_20261105/model',threads=THREADS)
  mm=cpu_reference.moondream
 else:
  torch.set_num_threads(THREADS);torch.set_num_interop_threads(1)
  ptq='ptq' in key
  path=DATA/'models'/('md2_apr' if ptq else key)
  pkg=types.ModuleType('benchmodel');pkg.__path__=[str(path)];sys.modules['benchmodel']=pkg
  conf=importlib.import_module('benchmodel.config');mm=importlib.import_module('benchmodel.moondream')
  tokenizer_path=path/'tokenizer.json'
  if key=='md2_jun':tokenizer_path=Path('/media/yangyue/新加卷/moondream31_cpu_20261105/model/tokenizer.json')
  if not tokenizer_path.exists():tokenizer_path=DATA/'models/md2_apr_qat4/tokenizer.json'
  tok=Tokenizer.from_file(str(tokenizer_path))
  class LocalTokenizer:
   @staticmethod
   def from_pretrained(*a,**k):return tok
  mm.Tokenizer=LocalTokenizer
  dtype=torch.bfloat16 if 'qat' in key or (key.endswith('ptq4') or key=='md2_jun') and device!='cpu' else torch.float32 if device=='cpu' else torch.float16
  confdata=json.loads((path/'config.json').read_text()).get('config',{})
  cfg=conf.MoondreamConfig.from_dict(confdata)
  with torch.device('meta'):model=mm.MoondreamModel(cfg,dtype=dtype,setup_caches=False)
  component=DATA/'models/md2_apr_ptq/vision_region_f16.safetensors'
  packed_artifact=DATA/'models/md2_apr_ptq'/f'{key}_{device}.pt'
  component_load=ptq and component.exists() and packed_artifact.exists()
  with safe_open(component if component_load else path/'model.safetensors',framework='pt') as f:
   keys=set(f.keys())
   for name,param in list(model.named_parameters()):
    if component_load and name.startswith('text.'):continue
    source='model.'+name
    if source not in keys:raise KeyError(source)
    v=f.get_tensor(source)
    targetdtype=dtype if v.is_floating_point() else v.dtype
    if 'qat' in key and name.endswith(('.scale','.zero_point')):targetdtype=v.dtype
    # Stage packed QAT weights on host. Repack one linear at a time before
    # uploading dense vision weights, avoiding the official eager load's peak.
    v=v.to(device='cpu' if 'qat' in key or ptq else device,dtype=targetdtype)
    parent,leaf=name.rsplit('.',1);model.get_submodule(parent)._parameters[leaf]=torch.nn.Parameter(v,requires_grad=False)
  if 'qat' in key:
   from benchmodel import layers
   if device=='cpu':
    from torchao.dtypes import Int4CPULayout
    original_int4=layers.int4_weight_only
    layers.int4_weight_only=lambda **kw:original_int4(layout=Int4CPULayout(),**kw)
   for module in list(model.modules()):
    if isinstance(module,layers.QuantizedLinear):module.to(device);module.unpack()
  if ptq:
   from torchao.quantization import quantize_,int4_weight_only,int8_dynamic_activation_int8_weight
   from torchao.dtypes import Int4CPULayout
   out=DATA/'models/md2_apr_ptq';out.mkdir(exist_ok=True)
   artifact=out/f'{key}_{device}.pt'
   if artifact.exists():
    location='cuda:0' if device=='cuda' else device
    model.text.load_state_dict(torch.load(artifact,map_location=location,weights_only=False),assign=True)
   else:
    for module in model.text.modules():
     if not isinstance(module,torch.nn.Linear):continue
     # INT8 packing is device-independent: stage it on CPU to avoid large
     # temporary int32/float32 allocations for the GPU output head.
     module.to('cpu' if key.endswith('ptq8') else device)
     config=int4_weight_only(group_size=128,layout=Int4CPULayout()) if key.endswith('ptq4') and device=='cpu' else int4_weight_only(group_size=128) if key.endswith('ptq4') else int8_dynamic_activation_int8_weight()
     quantize_(module,config)
     if key.endswith('ptq8') and device!='cpu':module.to(device)
    temp=artifact.with_suffix('.tmp');torch.save(model.text.state_dict(),temp);temp.replace(artifact)
   stats['ptq_artifact']=str(artifact);stats['ptq_scope']='text linear weights only; vision/region/embedding unquantized';stats['ptq_calibration']='none; INT8 uses runtime per-token activation quantization'
  from benchmodel.rope import precompute_freqs_cis
  model.text.freqs_cis=precompute_freqs_cis(cfg.text.dim//(2*cfg.text.n_heads),cfg.text.max_context).to(device)
  model.attn_mask=torch.ones(1,1,cfg.text.max_context,cfg.text.max_context,device=device,dtype=torch.bool).tril_()
  model.attn_mask[:,:,:730,:730]=True
  if 'qat' in key or ptq:model.to(device)
  oldprep=mm.prepare_crops
  def prep(*a,**kw):
   x,t=oldprep(*a,**kw);stats['crops']=len(x);return x.to(dtype=dtype),t
  mm.prepare_crops=prep
  model._setup_caches();model.eval()
 # Count generated IDs at the model boundary, before Unicode buffering.
 prefill=model._prefill_prompt
 def pf(*a,**k):
  r=prefill(*a,**k);sync();stats['first_token_at']=time.perf_counter()
  # Official variants return (logits, hidden, token, position).
  token=r[2];ids.append(int(token.item()));return r
 model._prefill_prompt=pf
 decode=model._decode_one_tok
 def dt(*a,**k):
  r=decode(*a,**k);sync();ids.append(int(r[0].argmax(dim=-1).item()));return r
 model._decode_one_tok=dt
 if key=='md31_original':
  old=mm.prepare_crops
  def prep31(*a,**k):
   x,t=old(*a,**k);stats['crops']=len(x);return x,t
  mm.prepare_crops=prep31
 stats['actual_torch_threads']=torch.get_num_threads();stats['actual_torch_interop_threads']=torch.get_num_interop_threads()
 stats['parameters']=sum(p.numel() for p in model.parameters())
 stats['dtype']=str(next(model.parameters()).dtype)
 stats['parameter_devices']=sorted({str(p.device) for p in model.parameters()})
 assert all(p.device.type==torch.device(device).type for p in model.parameters()),stats['parameter_devices']
 if device!='cpu':stats['load_torch_peak_allocated']=torch.cuda.max_memory_allocated();stats['load_torch_peak_reserved']=torch.cuda.max_memory_reserved()

def load_onnx():
 global model,ort,ov,torch
 # torch loads CUDA/cuDNN dependencies for the CUDA EP, without a model.
 import torch
 import onnxruntime as ort
 sys.path.insert(0,str(DATA/'sources/moondream_sdk_005'))
 from moondream import onnx_vl as ov
 if device!='cpu' and hasattr(ort,'preload_dlls'):ort.preload_dlls()
 factory=ort.InferenceSession;sessions=[];compat=[]
 def session(contents,**kw):
  # Legacy official files allocated packed arrays with reversed shape metadata.
  # Canonicalize only dimensions; preserve every packed byte and N/K attribute.
  if key=='int4':
   import onnx,math,hashlib
   graph=onnx.load_from_string(contents);initializers={x.name:x for x in graph.graph.initializer};changed=0
   for node in graph.graph.node:
    if node.op_type!='MatMulNBits':continue
    attrs={a.name:onnx.helper.get_attribute_value(a) for a in node.attribute}
    tensor=initializers[node.input[1]];shape=[attrs['N'],(attrs['K']+attrs['block_size']-1)//attrs['block_size'],attrs['block_size']//2]
    assert math.prod(tensor.dims)==math.prod(shape)
    if list(tensor.dims)!=shape:
     before=hashlib.sha256(tensor.raw_data).hexdigest();del tensor.dims[:];tensor.dims.extend(shape)
     assert before==hashlib.sha256(tensor.raw_data).hexdigest();changed+=1
   if changed:contents=graph.SerializeToString()
   compat.append(changed)
  so=ort.SessionOptions();so.intra_op_num_threads=THREADS;so.inter_op_num_threads=1
  so.enable_cpu_mem_arena=False
  if device!='cpu':
   profile_dir=DATA/'profiles';profile_dir.mkdir(exist_ok=True)
   so.enable_profiling=True;so.profile_file_prefix=str(profile_dir/f'ort_{key}_{os.getpid()}_{len(sessions)}')
  providers=['CPUExecutionProvider'] if device=='cpu' else ['CUDAExecutionProvider','CPUExecutionProvider']
  obj=factory(contents,sess_options=so,providers=providers)
  if device!='cpu' and 'CUDAExecutionProvider' not in obj.get_providers():raise RuntimeError('CUDA EP did not initialize; CPU fallback is not GPU')
  sessions.append(obj);return obj
 ort.InferenceSession=session
 model=ov.OnnxVL.from_path(str(DATA/'models/md05'/f'moondream-0_5b-{key}.mf.gz'))
 stats['actual_ort_intra_threads']=[s.get_session_options().intra_op_num_threads for s in sessions]
 stats['ort_version']=ort.__version__;stats['providers']=model.text_decoder.get_providers()
 stats['legacy_packed_shape_metadata_fixes']=compat
 decoder=model.text_decoder.run
 def dec(output_names,inputs,*a,**k):
  r=decoder(output_names,inputs,*a,**k)
  if output_names and 'logits' in output_names:
   logits=r[output_names.index('logits')];ids.append(int(logits.argmax(axis=-1).reshape(-1)[0]));stats.setdefault('first_token_at',time.perf_counter())
  return r
 model.text_decoder.run=dec
 oldpatch=ov.create_patches
 def patches(*a,**k):
  x,t=oldpatch(*a,**k);stats['crops']=len(x);return x,t
 ov.create_patches=patches
 model._bench_sessions=sessions

try:
 start=time.perf_counter()
 with contextlib.redirect_stdout(sys.stderr):
  if key in ('int4','int8'):load_onnx()
  else:load_torch()
 sync();emit({'event':'ready','load_s':time.perf_counter()-start,'metadata':stats.copy()})
except BaseException as e:
 emit({'event':'load_error','error':repr(e),'traceback':traceback.format_exc()});sys.exit(1)
last_path=None;encoded=None;last_crops=None;recover_cuda_oom=False
for line in sys.stdin:
 try:
  req=json.loads(line)
  if req.get('op')=='exit':break
  from PIL import Image
  stats.clear();ids.clear();sync();start=time.perf_counter()
  if device!='cpu' and key not in ('int4','int8'):torch.cuda.reset_peak_memory_stats()
  image=Image.open(req['image']).convert('RGB')
  with contextlib.redirect_stdout(sys.stderr):
   if req.get('fresh',True) or req['image']!=last_path or encoded is None:
    if device!='cpu' and key not in ('int4','int8'):
     # Only one image prefix is needed. Drop the previous GPU clone before
     # allocating the next image, rather than retaining both during RHS eval.
     encoded=None;last_path=None
     if recover_cuda_oom:
      import gc
      gc.collect();torch.cuda.empty_cache();recover_cuda_oom=False
    encstart=time.perf_counter();encoded=model.encode_image(image);sync();encode=time.perf_counter()-encstart;last_path=req['image'];last_crops=stats.get('crops')
   else:encode=0
   qstart=time.perf_counter()
   if req.get('op')=='detect':
    ans=model.detect(encoded,req.get('question','dog'));answer=json.dumps(ans,ensure_ascii=False)
   else:
    kw=dict(settings={'max_tokens':req.get('max_tokens',48),'temperature':0},stream=False)
    if key in ('md31_original','md2_jun'):kw['reasoning']=req.get('reasoning',False)
    ans=model.query(encoded,req['question'],**kw);answer=ans['answer']
   sync();end=time.perf_counter()
  eos=model.special_tokens['eos'] if key in ('int4','int8') else model.config.tokenizer.eos_id
  toks=ids[:req.get('max_tokens',48)];stopped=eos in toks
  if stopped:toks=toks[:toks.index(eos)]
  first=stats.get('first_token_at')
  result={'event':'answer','answer':answer,'encode_s':encode,'query_s':end-qstart,'e2e_s':end-start,'ttft_s':first-start if first else None,'prefill_s':first-qstart if first else None,'decode_s':end-first if first else None,'n_tokens':len(toks),'token_ids':toks,'eos':stopped,'truncated':not stopped and len(toks)>=req.get('max_tokens',48),'crops':stats.get('crops'),'visual_tokens':getattr(encoded,'pos',None)}
  result['crops']=last_crops;result['pixels']=list(image.size);result['prefix_tokens']=getattr(encoded,'pos',None)
  if result['prefix_tokens'] is not None:result['visual_tokens']=result['prefix_tokens']-1
  if key in ('int4','int8'):
   result['whole_token_decode_diagnostic']=model.tokenizer.decode(toks)
   result['raw_sdk_unicode_replacement_chars']=answer.count('\ufffd')
  if req.get('reasoning'):
   result['model_output']=ans;result['n_tokens']=None;result['eos']=None;result['truncated']=None
   result['ttft_method']='first answer token after reasoning; reasoning tokens not counted as answer tokens'
  if device!='cpu' and key not in ('int4','int8'):
   result['torch_peak_allocated']=torch.cuda.max_memory_allocated();result['torch_peak_reserved']=torch.cuda.max_memory_reserved()
  if key in ('int4','int8') and device!='cpu' and not getattr(model,'_bench_profile_ended',False):
   import collections
   profiles=[s.end_profiling() for s in model._bench_sessions];counts=collections.Counter()
   for path in profiles:
    for event in json.loads(Path(path).read_text()):
     provider=event.get('args',{}).get('provider')
     if provider:counts[provider]+=1
   result['provider_node_events']=dict(counts);result['profile_paths']=profiles;model._bench_profile_ended=True
  emit(result)
 except BaseException as e:
  if device!='cpu' and key not in ('int4','int8') and 'out of memory' in str(e).lower():
   encoded=None;last_path=None;recover_cuda_oom=True
  emit({'event':'error','error':repr(e),'traceback':traceback.format_exc()})
if key in ('int4','int8') and device!='cpu' and not getattr(model,'_bench_profile_ended',False):
 profiles=[s.end_profiling() for s in model._bench_sessions]
 emit({'event':'profiles','paths':profiles})
