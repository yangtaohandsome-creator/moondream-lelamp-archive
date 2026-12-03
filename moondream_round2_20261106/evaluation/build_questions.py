#!/usr/bin/env python3
"""Build three frozen English questions per independently selected scene.

Target marking is a separate diagnostic condition; it is never a localization score.
No review status is promoted by this generator.
"""
from __future__ import annotations
import argparse,copy,json,re
from pathlib import Path
try:
    from .score import read_jsonl,sha256,HERE
except ImportError:
    from score import read_jsonl,sha256,HERE

def canonical(value):return str(value).lower().strip().replace(' ','_')
def area_bin(r):return '<=1%' if r<=.01 else '1-3%' if r<=.03 else '3-10%' if r<=.1 else '>10%'
def height_bin(h):return '<16px' if h<16 else '16-31px' if h<32 else '32-63px' if h<64 else '64-127px' if h<128 else '>=128px'
def image_path(s):return s.get('image_path',s.get('image'))

def marked_image(s,person,path):
    from PIL import Image,ImageDraw,ImageFont
    im=Image.open(image_path(s)).convert('RGB');d=ImageDraw.Draw(im);w,h=im.size
    x1,y1,x2,y2=person['bbox_xyxy'];stroke=max(2,round(min(w,h)*.004))
    d.rectangle((max(0,x1-stroke),max(0,y1-stroke),min(w-1,x2+stroke),min(h-1,y2+stroke)),outline=(255,0,0),width=stroke)
    size=max(14,round(min(w,h)*.035))
    try:f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',size)
    except OSError:f=ImageFont.load_default()
    # Label outside the body where possible; no overlay inside hand/face region.
    tx,ty=max(0,x1),max(0,y1-size-4);d.rectangle((tx,ty,tx+size,ty+size+2),fill='white');d.text((tx,ty),'A',fill='red',font=f)
    Path(path).parent.mkdir(parents=True,exist_ok=True);im.save(path)

def build(scenes,output,ontology_path,marked_dir):
    ontology=json.loads(Path(ontology_path).read_text());rows=[];unmapped=[]
    for s in scenes:
        src=Path(image_path(s));assert src.is_file(),src
        sid=s['scene_id'];people=s.get('people',[]);w=s.get('width');h=s.get('height')
        if not w or not h:
            from PIL import Image
            with Image.open(src) as im:w,h=im.size
        targets=[p for p in people if str(p['id'])==str(s.get('target_person_id',''))]
        # Prefer an explicitly selected person, otherwise an annotated person with
        # non-trivial action; no selection based on model output.
        target=targets[0] if targets else max(people,key=lambda p:(len(set(p.get('actions_positive',[]))-{'stand','sit','look','smile'}),-p.get('bbox_area_ratio',1)),default=None)
        base={'scene_id':sid,'source_group_id':s['source_group_id'],'split':s['split'],'suite':'core','image_path':str(src),'image_sha256':sha256(src),'source':s.get('source',{}),
              'annotation':{'level':'source_image','source_annotation':s.get('source',{}).get('annotation_path',s.get('source',{}).get('annotation_sha256','published source annotation')),
                            'audit_status':'unreviewed','frame_verified':False,'reviewer':None,'reviewer_type':'none','reviewed_at':None,'review_artifact':None},
              'tags':{'selection_role':s.get('selection_role'),'annotation_scope':'published named actions only; no inferred negatives','input_longest_edge':378},'max_tokens':48}
        pos=sorted({a for p in people for a in p.get('actions_positive',[])})
        bad=set(pos)-set(ontology['actions'])
        if bad:unmapped.append({'scene_id':sid,'actions':sorted(bad)});continue
        q=copy.deepcopy(base);q.update(question_id=sid+'__global_actions',condition='unmarked_full_378',task='action',
             question='Describe the actions people are performing in this image. Use short English action phrases. If their actions cannot be determined, say unclear.',
             answer_spec={'ontology':'actions','positive':pos,'negative':[],'unknown':[],'exhaustive':False,'determinable':bool(pos)})
        # A scene with no VCOCO positives is missing annotation, not proof that its
        # people are unjudgeable. It must be reviewed before this uncertainty spec.
        if not pos:q['annotation']['audit_status']='needs_review';q['annotation']['issue']='No named person actions; determinability is not certified by missing labels.'
        rows.append(q)
        if target:
            x1,y1,x2,y2=target['bbox_xyxy'];ratio=(x2-x1)*(y2-y1)/(w*h);hp=(y2-y1)*378/max(w,h)
            marked=Path(marked_dir)/(sid+'__target_A.png');marked_image(s,target,marked)
            q=copy.deepcopy(base);q.update(question_id=sid+'__target_action',condition='target_marked_378',task='action',image_path=str(marked),image_sha256=sha256(marked),target_person_id=str(target['id']),target_bbox_xyxy=target['bbox_xyxy'],
                question='What is person A inside the red outline doing? Use short English action phrases. Do not infer actions that are not visible. If unclear, say unclear.',
                answer_spec={'ontology':'actions','positive':target.get('actions_positive',[]),'negative':target.get('actions_negative',[]),
                             'negative_evidence':'Explicit VCOCO 0 label for this named person and this action; no inference from absent labels.',
                             'unknown':[],'exhaustive':False,'determinable':True})
            q['tags'].update(person_area_ratio=ratio,person_area_bin=area_bin(ratio),person_pixel_height=hp,person_pixel_height_bin=height_bin(hp),target_visibility='not_locally_reviewed')
        else:
            q=copy.deepcopy(base);q.update(question_id=sid+'__person_presence',condition='unmarked_full_378',task='binary',question='Is there a person visible in this image? Answer yes or no, or unclear if the image does not provide enough evidence.',
                answer_spec={'expected':any(canonical(x.get('category',x.get('category_name','')))=='person' for x in s.get('objects',[])),'determinable':True})
            q['annotation']['audit_status']='needs_review';q['annotation']['issue']='Person presence/absence requires visual review; source object list may be incomplete.'
        rows.append(q)
        objs=sorted({canonical(x.get('category',x.get('category_name',''))) for x in s.get('objects',[])}-{'person',''})
        bad=set(objs)-set(ontology['objects'])
        if bad:
            # Before ontology freeze only: explicit category names become exact
            # lexical aliases. They are not guessed from model output.
            for obj in sorted(bad):ontology['objects'][obj]=[obj.replace('_',' '),obj.replace('_',' ')+'s']
        q=copy.deepcopy(base);q.update(question_id=sid+'__objects',condition='unmarked_full_378',task='objects',max_tokens=64,
             question='List the visible objects other than people in this image. Use a concise English list. Do not add objects that are not visible.',
             answer_spec={'ontology':'objects','positive':objs,'negative':[],'unknown':[],'exhaustive':False,'determinable':bool(objs)})
        if not objs:q['annotation']['audit_status']='needs_review';q['annotation']['issue']='Empty object annotation is not a certified empty scene.'
        rows.append(q)
    if unmapped:raise ValueError('Actions outside ontology: '+json.dumps(unmapped))
    Path(output).write_text(''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in rows))
    op=Path(output).with_name('ontology.pre_freeze.json');op.write_text(json.dumps(ontology,ensure_ascii=False,indent=2)+'\n')
    return {'n_scenes':len(scenes),'n_questions':len(rows),'questions':str(output),'ontology':str(op),'warning':'Unreviewed proposals only; no source annotations silently upgraded to visual truth.'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scenes');p.add_argument('--out',required=True);p.add_argument('--ontology',default=str(HERE/'ontology.json'));p.add_argument('--marked-dir',required=True)
    a=p.parse_args();print(json.dumps(build(read_jsonl(a.scenes),a.out,a.ontology,a.marked_dir)))
if __name__=='__main__':main()
