"""Opt-in hardware smoke: public dog image, all curated configurations, serial."""
import json
import argparse
import time
from pathlib import Path
from PIL import Image
from camera_inference import InferenceProcess
from camera_models import MODELS, HERE


def wait(engine, timeout=900):
    deadline = time.monotonic()+timeout
    results=[]
    while time.monotonic()<deadline:
        for event in engine.poll():
            if event['kind']=='status': print(event['text'],flush=True)
            elif event['kind']=='result':
                results.append(event)
                path=HERE/'results/camera_multimodel_smoke.json'
                saved=json.loads(path.read_text()) if path.exists() else []
                saved.append(event)
                path.write_text(json.dumps(saved,ensure_ascii=False,indent=2))
                print(json.dumps({k:event.get(k) for k in ('config','answer','error','load_s','infer_s','total_s','fresh','rss_bytes','vram_bytes')},ensure_ascii=False),flush=True)
            elif event['kind']=='error': raise RuntimeError(event['text'])
            elif event['kind']=='done': return results
        time.sleep(.1)
    raise TimeoutError('hardware smoke timed out')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',default=','.join(c['id'] for c in MODELS))
    parser.add_argument('--cache-model')
    args=parser.parse_args()
    selected=args.models.split(',')
    args.cache_model=args.cache_model or selected[-1]
    engine=InferenceProcess()
    results=[]
    try:
        with Image.open(HERE/'inputs/dog_378.jpg') as image:
            engine.submit(image,'Name the animal in one word.',models=selected)
            results.extend(wait(engine))
            # Original 9B remains resident: reuse its anonymous image file/cache.
            engine.submit(image,'Name the animal in one word.',models=[args.cache_model],fresh=False)
            cached=wait(engine)
            assert len(cached)==1 and cached[0].get('fresh') is False,cached
            assert cached[0].get('encode_s')==0,cached
            results.extend(cached)
        assert len(results)==len(selected)+1, len(results)
        assert all(not r.get('error') and 'dog' in r.get('answer','').lower() for r in results), 'See smoke JSON'
    finally:
        engine.close()
    print('All curated models + same-image cached inference passed; owned session released.',flush=True)


if __name__=='__main__': main()
