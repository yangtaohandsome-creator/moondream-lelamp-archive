"""Select annotated source scenes before any benchmark inference.

Source annotations are proxies until image-level human review. COCO missing
annotations never establish an exhaustive absence claim.
"""
import argparse
import collections
import hashlib
import json
import pathlib
import random

DATA = pathlib.Path('/media/yangyue/新加卷/moondream_round2_20261106')
HERE = pathlib.Path(__file__).resolve().parent

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        while b:=f.read(1024*1024):h.update(b)
    return h.hexdigest()

def box(a):
    x,y,w,h=a['bbox'];return [x,y,x+w,y+h]

def build():
    coco_path=DATA/'annotations/instances_val2014.json'
    vcoco_path=DATA/'annotations/vcoco_test.json'
    coco=json.load(open(coco_path)); vcoco=json.load(open(vcoco_path))
    images={x['id']:x for x in coco['images']}
    cats={x['id']:x['name'] for x in coco['categories']}
    licenses={x['id']:x for x in coco['licenses']}
    annotations={x['id']:x for x in coco['annotations']}
    byimage=collections.defaultdict(list)
    for a in annotations.values():byimage[a['image_id']].append(a)
    people={}
    for act in vcoco:
        n=len(act['ann_id']);roles=act['role_name'];rawroles=act['role_object_id']
        for i,ann_id in enumerate(act['ann_id']):
            if ann_id not in annotations:continue
            a=annotations[ann_id];im=images[a['image_id']]
            p=people.setdefault(ann_id,dict(id=str(ann_id), image_id=a['image_id'],
                bbox_xyxy=box(a),bbox_area_ratio=a['bbox'][2]*a['bbox'][3]/(im['width']*im['height']),
                actions_positive=[],actions_negative=[],roles={},
                annotation_scope='VCOCO explicitly labeled named actions only',
                visibility={'status':'not_manually_reviewed'}))
            label=int(act['label'][i])
            p['actions_positive' if label==1 else 'actions_negative'].append(act['action_name'])
            if label==1:
                rr=[]
                for ri,role in enumerate(roles[1:],start=1):
                    oid=rawroles[ri*n+i]
                    if oid in annotations:
                        obj=annotations[oid]
                        rr.append(dict(role=role,object_id=str(oid),object_bbox_xyxy=box(obj),
                                       object_category=cats[obj['category_id']]))
                if rr:p['roles'][act['action_name']]=rr
    pool=list(people.values())
    rng=random.Random(20261106);rng.shuffle(pool)
    priorities=['work_on_computer','talk_on_phone','drink','read','point','walk','run','jump',
                'eat','cut','carry','catch','throw','kick','hit','sit']
    chosen=[];used=set();counts=collections.Counter()
    # Small targets first; diverse classes via round-robin least-covered action.
    for small,target in [(True,210),(False,300)]:
        while len(chosen)<target:
            progress=False
            for action in sorted(priorities,key=lambda x:(counts[x],priorities.index(x))):
                options=[p for p in pool if p['image_id'] not in used and action in p['actions_positive']
                         and (p['bbox_area_ratio']<=.05 if small else True)]
                if not options:continue
                # Prefer crowded/context-rich images, but keep deterministic random tie-break.
                indoor_preference={'chair','couch','dining table','tv','laptop','refrigerator','bed','sink','oven','toilet'}
                options.sort(key=lambda p:(-sum(cats[a['category_id']] in indoor_preference for a in byimage[p['image_id']]),
                                           -min(15,len(byimage[p['image_id']]))))
                p=options[0];chosen.append((p['image_id'],'actions',p['id'],action));used.add(p['image_id']);counts[action]+=1
                progress=True
                # Recompute least-covered action after each selected independent image.
                break
            if not progress:break
    if len(chosen)<300:
        for p in pool:
            if p['image_id'] not in used:
                action=next((x for x in priorities if x in p['actions_positive']),None)
                if action:chosen.append((p['image_id'],'actions',p['id'],action));used.add(p['image_id']);counts[action]+=1
            if len(chosen)==300:break
    indoor={'chair','couch','dining table','tv','laptop','refrigerator','bed','sink','oven','toilet'}
    complexpool=[im for im in coco['images'] if im['id'] not in used]
    rng.shuffle(complexpool)
    complexpool.sort(key=lambda im:(
        -sum(cats[a['category_id']] in indoor for a in byimage[im['id']]),
        -len(set(a['category_id'] for a in byimage[im['id']])),
        -len(byimage[im['id']])))
    for im in complexpool[:60]:
        chosen.append((im['id'],'complex_scene',None,None));used.add(im['id'])
    negatives=[im for im in coco['images'] if im['id'] not in used and len(byimage[im['id']])>=5
               and not any(a['category_id']==1 for a in byimage[im['id']])]
    rng.shuffle(negatives)
    negatives.sort(key=lambda im:-sum(cats[a['category_id']] in indoor for a in byimage[im['id']]))
    for im in negatives[:20]:chosen.append((im['id'],'negative_person_candidate',None,None));used.add(im['id'])
    negativesp=[p for p in pool if p['image_id'] not in used and len(p['actions_negative'])>=20]
    negativesp.sort(key=lambda p:-min(15,len(byimage[p['image_id']])))
    for p in negativesp:
        if p['image_id'] in used:continue
        chosen.append((p['image_id'],'negative_action',p['id'],None));used.add(p['image_id'])
        if len(chosen)>=400:break
    # 20% per role, source grouping fixed and no transformed image can cross split.
    roleindexes=collections.defaultdict(list)
    for i,c in enumerate(chosen):roleindexes[c[1]].append(i)
    dev=set()
    for rr in roleindexes.values():
        rng.shuffle(rr);dev.update(rr[:round(.2*len(rr))])
    scenes=[];vsha=sha(vcoco_path);csha=sha(coco_path)
    personbyimage=collections.defaultdict(list)
    for p in people.values():personbyimage[p['image_id']].append(p)
    for i,(iid,role,target,selection_action) in enumerate(chosen):
        im=images[iid];filename=im['file_name'];url='http://images.cocodataset.org/val2014/'+filename
        pp=[]
        for p in personbyimage[iid]:
            q=dict(p);q.pop('image_id');q['is_target']=q['id']==target;pp.append(q)
        # Preserve other people, even if VCOCO did not annotate their actions.
        labeled={p['id'] for p in pp}
        for a in byimage[iid]:
            if a['category_id']==1 and str(a['id']) not in labeled:
                pp.append(dict(id=str(a['id']),bbox_xyxy=box(a),bbox_area_ratio=a['bbox'][2]*a['bbox'][3]/(im['width']*im['height']),
                    actions_positive=[],actions_negative=[],roles={},is_target=False,
                    annotation_scope='COCO instance only, no action labels',visibility={'status':'not_manually_reviewed'}))
        scene=dict(scene_id=f'coco2014_{iid:012d}',source_group_id=f'coco2014_{iid:012d}',
            split='dev' if i in dev else 'test',image_path=str(DATA/'images/coco2014'/filename),
            image_sha256=None,width=im['width'],height=im['height'],people=pp,
            objects=[dict(id=str(a['id']),category=cats[a['category_id']],category_name=cats[a['category_id']],category_id=a['category_id'],bbox_xyxy=box(a),iscrowd=a['iscrowd']) for a in byimage[iid]],
            object_coverage='COCO annotated instances; nonexhaustive, no unannotated-object absence inference',
            selection_role=role,selection_action=selection_action,target_person_id=target,
            annotation=dict(level='source_image',frame_verified=False,reviewer=None,
                source_annotation='VCOCO test + COCO val2014 instances',vcoco_sha256=vsha,coco_sha256=csha),
            source=dict(dataset='V-COCO/COCO2014',image_id=iid,url=url,flickr_url=im.get('flickr_url'),
                        license=licenses.get(im['license']),vcoco_repo='https://github.com/s-gupta/v-coco'))
        scenes.append(scene)
    out=HERE/'scenes.candidate.jsonl'
    out.write_text(''.join(json.dumps(s,ensure_ascii=False)+'\n' for s in scenes))
    report=dict(scene_count=len(scenes),split_counts=dict(collections.Counter(s['split'] for s in scenes)),
        roles=dict(collections.Counter(s['selection_role'] for s in scenes)),
        selected_action_counts=dict(counts),
        all_positive_action_counts=dict(collections.Counter(a for s in scenes if s['selection_role']=='actions'
            for p in s['people'] if p['id']==s['target_person_id'] for a in p['actions_positive'])),
        vcoco_action_names=[x['action_name'] for x in vcoco],
        available_people=len(pool),available_images=len(set(p['image_id'] for p in pool)),
        available_small_people=sum(p['bbox_area_ratio']<=.05 for p in pool),
        action_targets_small=sum(next(p['bbox_area_ratio'] for p in s['people'] if p['id']==s['target_person_id'])<=.05
                                 for s in scenes if s['selection_role']=='actions'),
        limitations=['Source-image labels are not manual visibility review',
          'No-person candidates require visual review before absence scoring',
          'VCOCO lacks stretch/rub-eyes/coat direction labels; supplement temporal suite',
          'COCO still-image source grouping cannot guarantee same photographer/scene identity'])
    (HERE/'selection_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':build()
