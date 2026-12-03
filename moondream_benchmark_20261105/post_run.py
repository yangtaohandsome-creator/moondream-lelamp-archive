"""One-time continuation after the main serial run; never schedules another run."""
import json,time,subprocess,traceback
from pathlib import Path
from adapters import HERE,env
from benchmark import readrows,save,append
R=HERE/'results';PY=HERE/'.venv/bin/python'
def run(name,args,required=True):
 with open(R/name,'w') as log:r=subprocess.run([str(PY),'-u',*args],cwd=HERE,env=env(),stdout=log,stderr=subprocess.STDOUT)
 if r.returncode and required:raise RuntimeError(f'{name} failed with exit {r.returncode}')
 return r.returncode
def main():
 save(R/'post_status.json',dict(state='running',at=time.time()))
 run('sky_unicode_transport_retries.log',['benchmark.py','--phase','full','--only','md31_q8_cpu,md31_q4_cpu'])
 # Recheck genuine OOM configurations once with all experiment models unloaded.
 failed=['md2_apr_cuda','md2_jun_cuda','md2_apr_ptq8_cuda','md2_gguf_f16_cuda','md2_gguf_q8_cuda']
 run('gpu_final_capacity_audit.log',['benchmark.py','--phase','smoke','--only',','.join(failed),'--retry-failed'])
 # Q8 legacy loaded but its default GPU prompt graph exhausted cuBLAS
 # workspace. Try smaller internal microbatches without offloading or resizing.
 # This is a declared operating point, not a pure quantization-speed ablation.
 for ubatch in (128,32):
  current={r['id']:r for r in readrows(R/'smoke.jsonl')}
  if current.get('md2_gguf_q8_cuda',{}).get('status')=='ok':break
  overrides={'md2_gguf_q8_cuda':dict(ubatch_size=ubatch,reason='Bound GPU prompt graph activation/workspace; all transformer/output layers and vision stay CUDA, native input embedding stays CPU; input size and context unchanged')}
  save(R/'runtime_overrides.json',overrides)
  append(R/'protocol_amendments.jsonl',dict(at=time.time(),change='Legacy Q8 CUDA fit retry with ubatch='+str(ubatch),reason='Default all-GPU loading succeeded but first inference failed allocating cuBLAS workspace. This candidate has no successful formal rows yet. Microbatch override separately declared, no additional CPU fallback or image resolution reduction; native llama input embedding remains CPU.'))
  run('gpu_q8_ubatch_'+str(ubatch)+'.log',['benchmark.py','--phase','smoke','--only','md2_gguf_q8_cuda','--retry-failed'])
 smokes={r['id']:r for r in readrows(R/'smoke.jsonl')};new=[id for id in failed if smokes.get(id,{}).get('status')=='ok']
 if new:run('gpu_final_additional_full.log',['benchmark.py','--phase','full','--only',','.join(new)])
 run('supplemental.log',['supplement.py'])
 run('legacy_source_proof.log',['prove_legacy_source.py'],required=False)
 run('metadata_audit.log',['audit_metadata.py'])
 if (HERE/'audit_runtime_kernels.py').exists():run('runtime_kernel_audit.log',['audit_runtime_kernels.py'],required=False)
 run('summarize.log',['summarize.py'])
 save(R/'post_status.json',dict(state='completed_pending_review',at=time.time()))
 # Keep the temporary sleep inhibitor through final artifact review, bounded
 # so an interrupted chat cannot leave a permanent wake lock. No model remains.
 deadline=time.time()+900
 while not (R/'finalized.json').exists() and time.time()<deadline:time.sleep(5)

if __name__=='__main__':
 try:main()
 except BaseException as e:
  save(R/'post_status.json',dict(state='failed',error=repr(e),traceback=traceback.format_exc(),at=time.time()));raise
