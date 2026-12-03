"""Tiny operator conformance only, after benchmark models have exited.

Confirms packed/integer kernels are actually dispatched. Microbenchmark timings
are intentionally not reported as full-model performance.
"""
import json,torch
from pathlib import Path
from torchao.quantization import quantize_,int4_weight_only,int8_dynamic_activation_int8_weight
from torchao.dtypes import Int4CPULayout
from adapters import HERE
torch.set_num_threads(6);torch.set_num_interop_threads(1)
results=[]
for device,kind,dtype in [('cpu','int4',torch.float32),('cpu','int4',torch.bfloat16),('cpu','int8',torch.float32),('cuda:0','int4',torch.bfloat16),('cuda:0','int8',torch.float16)]:
 try:
  model=torch.nn.Linear(256,256,dtype=dtype,device=device).eval()
  q=int4_weight_only(group_size=128,layout=Int4CPULayout()) if kind=='int4' and device=='cpu' else int4_weight_only(group_size=128) if kind=='int4' else int8_dynamic_activation_int8_weight()
  quantize_(model,q);x=torch.randn(4,256,device=device,dtype=dtype)
  with torch.inference_mode():model(x)
  if device!='cpu':torch.cuda.synchronize()
  with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as p:
   with torch.inference_mode():y=model(x)
   if device!='cpu':torch.cuda.synchronize()
  ops=[x.key for x in p.key_averages()]
  results.append(dict(device=device,kind=kind,activation_dtype=str(dtype),config=str(q),forward_ops=ops,integer_or_packed_ops=[x for x in ops if any(k in x for k in ('int4pack','_int_mm','out_dtype'))],finite=bool(torch.isfinite(y).all().item())))
  del model,x,y
  if device!='cpu':torch.cuda.empty_cache()
 except Exception as e:results.append(dict(device=device,kind=kind,error=repr(e)))
(HERE/'results/runtime_kernel_audit.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
