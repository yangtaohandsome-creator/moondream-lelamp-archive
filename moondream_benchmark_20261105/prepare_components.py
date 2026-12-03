"""Unchanged FP16 vision/region components shared by native PTQ exports."""
from pathlib import Path
import json,hashlib
from safetensors import safe_open
from safetensors.torch import save_file
BASE=Path('/media/yangyue/新加卷/moondream_benchmark_20261105/models')
out=BASE/'md2_apr_ptq/vision_region_f16.safetensors'
if not out.exists():
 with safe_open(BASE/'md2_apr/model.safetensors',framework='pt') as f:
  tensors={k:f.get_tensor(k) for k in f.keys() if not k.startswith('model.text.')}
 save_file(tensors,str(out),metadata={'source_sha256':'96dce588e4a319fde7af3c70fbf27e726f4850e22522d0fdc4b165d5e6003ad5','transform':'none: copied identical FP16 tensors, original names'})
 with safe_open(out,framework='pt') as check:
  assert all(check.get_tensor(k).equal(v) for k,v in tensors.items())
 out.with_name(out.name+'.verified.json').write_text(json.dumps({'source':'md2_apr/model.safetensors','source_sha256':'96dce588e4a319fde7af3c70fbf27e726f4850e22522d0fdc4b165d5e6003ad5','size':out.stat().st_size,'sha256':hashlib.file_digest(out.open('rb'),'sha256').hexdigest(),'transformation':'identical FP16 tensor copies'},indent=2))
print(out,out.stat().st_size)
