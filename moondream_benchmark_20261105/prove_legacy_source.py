"""Prove legacy GGUF ancestry by fetching only its official header.

Hash official header + local repack's tensor payload against the official LFS
SHA256. This can establish complete payload identity without another2.8GB
download. The temporary sparse file contains no model weights and is deleted.
"""
import json,hashlib,os,urllib.request
from pathlib import Path
import gguf
from adapters import HERE,DATA
R=HERE/'results'
def main():
 meta=json.loads((R/'metadata_md2_jun.json').read_text())
 src=next(f for f in meta['siblings'] if f['rfilename']=='moondream2-text-model-f16.gguf')
 target=DATA/'models/md2_gguf/moondream2-text-model-f16_ct-vicuna.gguf';local=gguf.GGUFReader(str(target))
 size=int(local.data_offset)
 url=f"https://huggingface.co/vikhyatk/moondream2/resolve/{meta['sha']}/{src['rfilename']}?header_only=1"
 errors=[]
 for candidate in (url,url.replace('https://huggingface.co/','https://hf-mirror.com/')):
  try:
   req=urllib.request.Request(candidate,headers={'Range':f'bytes=0-{size-1}'})
   with urllib.request.urlopen(req,timeout=25) as response:
    assert response.status==206
    header=response.read(size+1);assert len(header)==size
   break
  except Exception as error:errors.append(repr(error))
 else:raise RuntimeError('Header range download failed: '+str(errors))
 (R/'legacy_official_header.bin').write_bytes(header)
 temporary=DATA/'tmp/legacy_official_header_only.sparse';temporary.parent.mkdir(exist_ok=True)
 with temporary.open('wb') as f:f.truncate(src['size']);f.seek(0);f.write(header)
 original=gguf.GGUFReader(str(temporary))
 def structure(reader):return [(t.name,t.shape.tolist(),int(t.tensor_type),int(t.data_offset)-int(reader.data_offset),int(t.n_bytes)) for t in reader.tensors]
 same_structure=structure(local)==structure(original)
 same_payload_length=target.stat().st_size-int(local.data_offset)==src['size']-int(original.data_offset)
 assert same_structure and same_payload_length
 h=hashlib.sha256();h.update(header[:int(original.data_offset)])
 with target.open('rb') as f:
  f.seek(int(local.data_offset))
  while b:=f.read(8*1024*1024):h.update(b)
 matches=h.hexdigest()==src['lfs']['sha256']
 result=dict(source_model='vikhyatk/moondream2',source_revision=meta['sha'],source_file=src['rfilename'],source_sha256=src['lfs']['sha256'],source_size=src['size'],repack_file=str(target),official_data_offset=int(original.data_offset),repack_data_offset=int(local.data_offset),same_tensor_structure=same_structure,same_payload_length=same_payload_length,virtual_original_sha256=h.hexdigest(),complete_tensor_payload_identity_proved=matches,network_payload_bytes_read=len(header),header_url=candidate,note='Official source is the prebuilt GGUF retained in the HF repository, not the current April/June safetensors checkpoint. Exact underlying floating-point release remains unspecified.')
 (R/'legacy_source_proof.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
 del original;temporary.unlink();assert matches,'Source identity not established; do not claim it'
if __name__=='__main__':main()
