import argparse
import json
from pathlib import Path
import resource
import time

from PIL import Image, ImageDraw
import psutil
import torch

from cpu_reference import HERE, load_model

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model-dir',default='/media/yangyue/新加卷/moondream31_cpu_20261105/model')
    parser.add_argument('--image',type=Path,default=HERE/'inputs/dog_378.jpg')
    parser.add_argument('--threads',type=int,default=6)
    args=parser.parse_args()
    out=HERE/'results'
    out.mkdir(exist_ok=True)
    metadata={'model':'moondream/moondream3.1-9B-A2B','checkpoint':'official FP8/BF16, SHA256 verified',
              'runtime':'CPU reference adapter of official PyTorch code, FP32 compute; no extra quantization',
              'threads':args.threads,'context_limit':1536,'input':str(args.image),'cases':[]}
    started=time.monotonic()
    model=load_model(args.model_dir,args.threads)
    metadata['load_seconds']=time.monotonic()-started
    image=Image.open(args.image).convert('RGB')
    metadata['image_size']=list(image.size)
    print('Encoding image',image.size,flush=True)
    started=time.monotonic()
    encoded=model.encode_image(image)
    metadata['image_encode_seconds']=time.monotonic()-started
    print(f'Image encoded in {metadata["image_encode_seconds"]:.1f}s',flush=True)
    def save():
        metadata['peak_rss_gib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
        metadata['current_rss_gib']=psutil.Process().memory_info().rss/1024**3
        (out/'demo_results.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
    cases=[
        ('caption','caption(short)',lambda:model.caption(encoded,length='short',stream=True,settings={'max_tokens':48,'temperature':0})['caption']),
        ('question_en','What animal is in the image, and what is it doing? Answer briefly.',lambda:model.query(encoded,'What animal is in the image, and what is it doing? Answer briefly.',reasoning=False,stream=True,settings={'max_tokens':64,'temperature':0})['answer']),
        ('question_zh','请用中文简短描述这张图片。',lambda:model.query(encoded,'请用中文简短描述这张图片。',reasoning=False,stream=True,settings={'max_tokens':80,'temperature':0})['answer']),
    ]
    save()
    for name,prompt,call in cases:
        print('\nCASE',name,prompt,flush=True)
        start=time.monotonic(); first=None; chunks=[]
        for chunk in call():
            if first is None: first=time.monotonic()-start
            print(chunk,end='',flush=True);chunks.append(chunk)
        answer=''.join(chunks)
        elapsed=time.monotonic()-start
        print(f'\n{elapsed:.1f}s',flush=True)
        metadata['cases'].append({'name':name,'prompt':prompt,'answer':answer,'seconds':elapsed,'first_stream_chunk_seconds':first,
                                   'generated_text_tokens':len(model.tokenizer.encode(answer).ids)})
        save()
    print('\nCASE detect dog',flush=True)
    start=time.monotonic()
    detection=model.detect(encoded,'dog',settings={'max_objects':3})
    metadata['cases'].append({'name':'detect','prompt':'dog','output':detection,'seconds':time.monotonic()-start})
    print(json.dumps(detection),flush=True)
    overlay=image.copy();draw=ImageDraw.Draw(overlay)
    for box in detection['objects']:
        coords=[box['x_min']*image.width,box['y_min']*image.height,box['x_max']*image.width,box['y_max']*image.height]
        draw.rectangle(coords,outline='red',width=3)
    overlay.save(out/'dog_detection.jpg')
    save()
    chart_path=HERE/'inputs/inventory_chart.png'
    if chart_path.exists():
        print('\nCASE chart reasoning',flush=True)
        chart=Image.open(chart_path).convert('RGB')
        start=time.monotonic()
        chart_encoded=model.encode_image(chart)
        chart_encode_seconds=time.monotonic()-start
        prompt='How many more items are in the Blue bar than the Red bar? Give the difference.'
        start=time.monotonic()
        result=model.query(chart_encoded,prompt,reasoning=True,settings={'max_tokens':96,'temperature':0})
        print(json.dumps(result,ensure_ascii=False),flush=True)
        metadata['cases'].append({'name':'chart_reasoning','image':str(chart_path),'prompt':prompt,
                                  'expected_difference':3,'output':result,'seconds':time.monotonic()-start,
                                  'image_encode_seconds':chart_encode_seconds})
        save()
    print('DONE',out/'demo_results.json',flush=True)

if __name__=='__main__':
    main()
