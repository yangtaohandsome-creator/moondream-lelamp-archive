#!/usr/bin/env python3
"""Generate review sheets without upgrading annotation verification automatically."""
from __future__ import annotations
import argparse, html, json, textwrap
from pathlib import Path
try:
    from .score import read_jsonl
except ImportError:
    from score import read_jsonl

def scene_path(s):
    return s.get('image_path',s.get('image'))

def people(s):
    return s.get('people',[])

def build_sheets(scenes,out,per_page=4):
    from PIL import Image,ImageDraw,ImageFont,ImageOps
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15)
    except OSError:font=ImageFont.load_default()
    thumbs=[];reviews=[]
    for start in range(0,len(scenes),per_page):
        subset=scenes[start:start+per_page];page=Image.new('RGB',(1500,500*len(subset)),'white');draw=ImageDraw.Draw(page)
        for offset,s in enumerate(subset):
            im=Image.open(scene_path(s)).convert('RGB'); w,h=im.size
            shown=ImageOps.contain(im,(680,430));ox,oy=10,offset*500+35;page.paste(shown,(ox,oy))
            sx,sy=shown.width/w,shown.height/h
            draw.text((10,offset*500+6),str(s['scene_id']),fill='black',font=font)
            ps=people(s);labels=[]
            for j,p in enumerate(ps):
                b=p['bbox_xyxy'];x1,y1,x2,y2=b
                box=(ox+x1*sx,oy+y1*sy,ox+x2*sx,oy+y2*sy)
                draw.rectangle(box,outline='red',width=2);draw.text((box[0],box[1]),str(p['id']),font=font,fill='red')
                labels.append(f"person {p['id']}: +{','.join(p.get('actions_positive',[]))}; -{','.join(p.get('actions_negative',[]))}")
            # Target crop is diagnostic for reviewing hand/face visibility only.
            target=next((p for p in ps if str(p['id'])==str(s.get('target_person_id')) or p.get('is_target')),None) or max(ps,key=lambda p:len(p.get('actions_positive',[])),default=None)
            if target:
                x1,y1,x2,y2=target['bbox_xyxy'];pad=.15*max(x2-x1,y2-y1)
                crop=im.crop((max(0,x1-pad),max(0,y1-pad),min(w,x2+pad),min(h,y2+pad)))
                crop=ImageOps.contain(crop,(300,360));page.paste(crop,(700,oy));draw.text((700,oy+365),f"review crop: {target['id']}",font=font,fill='black')
            text='\n'.join(labels) or 'No VCOCO named person labels. COCO person instances may still exist.'
            objs=s.get('objects',[]);cats=sorted({str(x.get('category',x.get('category_name','?'))) for x in objs})
            text += '\nobjects: '+', '.join(cats)+'\nSource labels are proposals. Inspect full image and crop; do not assume every action is visible.'
            yy=oy
            for line in textwrap.wrap(text,width=56,replace_whitespace=False):
                draw.text((1010,yy),line,font=font,fill='black');yy+=19
                if yy>oy+430:break
            reviews.append({'scene_id':s['scene_id'],'decision':'pending','reviewer':None,'reviewer_type':'none','reviewed_at':None,
                            'review_artifact':f'contact_{start//per_page:03d}.png','person_reviews':[],
                            'objects_verified':[],'person_count_verified':None,'notes':''})
        dest=out/f'contact_{start//per_page:03d}.png';page.save(dest);thumbs.append(dest.name)
    (out/'review_template.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in reviews))
    body=''.join(f'<h2>{html.escape(n)}</h2><a href="{n}"><img style="max-width:100%" src="{n}"></a>' for n in thumbs)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Round2 annotation review</title><h1>Annotation review sheets</h1><p>These sheets do not certify any annotation. Record each actual review separately, with reviewer type.</p>'+body)
    return {'n_scenes':len(scenes),'n_pages':len(thumbs),'out':str(out)}

def apply_reviews(questions,reviews):
    """Only accepted reviewed items can gain an explicit provenance layer.

    A whole scene is not certified from a vague 'looks good'. Each question ID must
    appear in question_reviews and record its determinability/expected labels.
    """
    lookup={r['scene_id']:r for r in reviews};result=[]
    for q in questions:
        q=json.loads(json.dumps(q));r=lookup.get(q['scene_id'])
        if not r or r.get('decision')!='accepted':result.append(q);continue
        if r.get('reviewer_type') not in ('human','assistant_visual') or not r.get('reviewer') or not r.get('reviewed_at') or not r.get('review_artifact'):
            raise ValueError('Accepted reviews require actual reviewer, type, timestamp and artifact')
        qr=next((x for x in r.get('question_reviews',[]) if x.get('question_id')==q['question_id']),None)
        if not qr:result.append(q);continue
        if qr.get('decision')!='accepted':
            q['annotation']['audit_status']='needs_review';result.append(q);continue
        if not qr.get('checked_answer_spec') or not qr.get('checked_visible_evidence'):
            raise ValueError('Question review must explicitly check answer spec and visible evidence')
        q['annotation'].update(audit_status='human_verified' if r['reviewer_type']=='human' else 'visual_verified',
             frame_verified=True,reviewer=r['reviewer'],reviewer_type=r['reviewer_type'],reviewed_at=r['reviewed_at'],review_artifact=r['review_artifact'])
        result.append(q)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('sheets');s.add_argument('scenes');s.add_argument('--out',required=True);s.add_argument('--per-page',type=int,default=4)
    a=sub.add_parser('apply');a.add_argument('questions');a.add_argument('--reviews',required=True);a.add_argument('--out',required=True)
    args=p.parse_args()
    if args.cmd=='sheets':print(json.dumps(build_sheets(read_jsonl(args.scenes),args.out,args.per_page)))
    else:Path(args.out).write_text(''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in apply_reviews(read_jsonl(args.questions),read_jsonl(args.reviews))))
if __name__=='__main__':main()
