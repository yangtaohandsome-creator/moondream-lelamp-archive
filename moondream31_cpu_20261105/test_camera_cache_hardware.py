"""Opt-in verified cache invalidation and explicit CUDA failure with public/synthetic images."""
import json
import os
import time
from PIL import Image
from camera_inference import InferenceProcess
from camera_models import HERE


def ask(engine,image,question,fresh):
    engine.submit(image,question,models=['md2_apr_qat4_cuda'],fresh=fresh)
    deadline=time.monotonic()+90
    results=[]
    while time.monotonic()<deadline:
        for event in engine.poll():
            if event['kind']=='result': results.append(event)
            elif event['kind']=='error': raise RuntimeError(event['text'])
            elif event['kind']=='done':
                assert len(results)==1,results
                return results[0]
        time.sleep(.05)
    raise TimeoutError('cache hardware smoke timed out')


def main():
    results=[]
    engine=InferenceProcess()
    try:
        with Image.open(HERE/'inputs/dog_378.jpg') as dog:
            first=ask(engine,dog,'Name the animal in one word.',True)
            assert not first.get('error'),first
            cached=ask(engine,dog,'What color is the animal?',False)
            assert cached['fresh'] is False and cached['encode_s']==0,cached
            changed=ask(engine,Image.new('RGB',(180,120),'red'),'What is the main color?',False)
            assert changed['fresh'] is True and changed['encode_s']>0,changed
            results.extend([first,cached,changed])
    finally:
        engine.close()
    # A masked GPU must fail as CUDA, never silently use CPU.
    saved=os.environ.get('CUDA_VISIBLE_DEVICES')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    engine=InferenceProcess()
    try:
        failed=ask(engine,Image.new('RGB',(32,32),'red'),'What color?',True)
        assert failed.get('error') and failed['requested_device']=='cuda' and failed['device']=='—',failed
        results.append(failed)
    finally:
        engine.close()
        if saved is None: os.environ.pop('CUDA_VISIBLE_DEVICES',None)
        else: os.environ['CUDA_VISIBLE_DEVICES']=saved
    (HERE/'results/camera_cache_hardware.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    print('Same-image reuse, changed-image invalidation, explicit CUDA failure and cleanup passed.',flush=True)


if __name__=='__main__': main()
