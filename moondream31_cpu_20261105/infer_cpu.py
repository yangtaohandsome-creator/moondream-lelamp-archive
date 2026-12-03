"""Run a custom image or prompt through the original-checkpoint CPU reference."""
import argparse
import json
import resource
import time
from pathlib import Path

from PIL import Image
from cpu_reference import load_model

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--image',type=Path)
parser.add_argument('--task',choices=['query','caption','detect','point'],default='query')
parser.add_argument('--question',default='Describe the image briefly.')
parser.add_argument('--target',default='person')
parser.add_argument('--reasoning',action='store_true')
parser.add_argument('--max-tokens',type=int,default=96)
parser.add_argument('--threads',type=int,default=6)
parser.add_argument('--model-dir',default='/media/yangyue/新加卷/moondream31_cpu_20261105/model')
args=parser.parse_args()
if args.task!='query' and args.image is None:
    parser.error('--image is required for this task')
model=load_model(args.model_dir,args.threads)
start=time.monotonic()
image=Image.open(args.image).convert('RGB') if args.image else None
encoded=model.encode_image(image) if image else None
encode_seconds=time.monotonic()-start
start=time.monotonic()
settings={'max_tokens':args.max_tokens,'temperature':0}
if args.task=='query':
    result=model.query(encoded,args.question,reasoning=args.reasoning,settings=settings)
elif args.task=='caption':
    result=model.caption(encoded,settings=settings)
else:
    result=getattr(model,args.task)(encoded,args.target,settings={'max_objects':10})
print(json.dumps({'result':result,'encode_seconds':encode_seconds,
                  'inference_seconds':time.monotonic()-start,
                  'peak_rss_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2},ensure_ascii=False,indent=2))
