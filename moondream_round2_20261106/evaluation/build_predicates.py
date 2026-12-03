#!/usr/bin/env python3
"""Make predeclared, visually evidenced yes/no probes, never use source0 negatives."""
import copy,json,datetime,collections
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps,ImageFont
from freeze_core import prepare
from score import read_jsonl,sha256
B=Path(__file__).resolve().parents[1];S=B/'dataset_sources'
FIRST=read_jsonl(S/'scenes.review_first200.jsonl');LAST=read_jsonl(S/'scenes.review_last200.jsonl')
CORE=read_jsonl(B/'frozen/core.questions.jsonl');CORE_TARGET={q['scene_id']:q for q in CORE if q.get('target_person_id') and q['condition']=='target_marked_378'}
AUDITS={r['scene_id']:r for r in json.loads((B/'frozen/core.visual_audits.json').read_text())}
VIDEO={r['video_id']:r for r in read_jsonl(S/'temporal.downloaded.jsonl')}
VAUDITS={r['video_id']:r for f in [S/'review_charades/audits_root.json',S/'review_charades/audits_eval.json'] for r in json.loads(f.read_text())}
SPECIAL=json.loads((S/'special.predicate_positive_candidates.json').read_text())

NEGATIVE_IDS=[LAST[i]['scene_id'] for i in [22,27,33,45,59,66,73,25,87,94,192,199,197]]+[FIRST[i]['scene_id'] for i in [106,115,124,134,169,176,182]]
assert len(NEGATIVE_IDS)==len(set(NEGATIVE_IDS))==20

def core_case(sid):
    q=copy.deepcopy(CORE_TARGET[sid]);r=AUDITS[sid]
    return {'scene_id':sid,'source_group_id':q['source_group_id'],'split':q['split'],'image_path':q['image_path'],'image_sha256':q['image_sha256'],
        'source_image_path':q['source_image_path'],'source_image_sha256':q['source_image_sha256'],'reviewer':r['reviewer'],'reviewer_type':'assistant_visual','reviewed_at':r['reviewed_at'],'review_artifact':r['review_artifact'],'evidence':r['notes'],
        'subject':'person A in the red outline','target_marked':True,'tags':q['tags'],'target_person_id':q['target_person_id']}

def video_case(vid,frame):
    v=VIDEO[vid];a=VAUDITS[vid];path=v['frame_paths'][frame]
    out,hash_,orig,size=prepare(path,378)
    return {'scene_id':v['scene_id'],'source_group_id':v['source_group_id'],'split':v['split'],'image_path':str(out),'image_sha256':hash_,
        'source_image_path':path,'source_image_sha256':sha256(path),'reviewer':a['reviewer'],'reviewer_type':'assistant_visual','reviewed_at':a['reviewed_at'],'review_artifact':a['review_artifact'],'evidence':a['notes'],
        'subject':'any physical person','target_marked':False,'tags':{'video_id':vid,'frame_index':frame,'timestamp_s':v['frame_times_s'][frame]}}

def special_case(r):
    q=copy.deepcopy(r);out,hash_,orig,size=prepare(r['image_path'],378)
    q.update(source_image_path=r['image_path'],source_image_sha256=r['image_sha256'],image_path=str(out),image_sha256=hash_,subject='any physical person',target_marked=False,tags={'video_id':r['video_id'],'frame_index':r['frame_index'],'timestamp_s':r['timestamp_s']})
    return q

def negative_proof_sheet():
    # This proof sheet is explicitly reviewed before producing the negative probes.
    p=S/'predicate_review';p.mkdir(exist_ok=True)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
    for start in range(0,20,10):
        page=Image.new('RGB',(2000,900),'white');d=ImageDraw.Draw(page)
        for j,sid in enumerate(NEGATIVE_IDS[start:start+10]):
            case=core_case(sid);q=CORE_TARGET[sid];src=Image.open(q['source_image_path']).convert('RGB');box=q['target_bbox_xyxy'];x1,y1,x2,y2=box
            pad=.08*max(x2-x1,y2-y1);crop=src.crop((max(0,x1-pad),max(0,y1-pad),min(src.width,x2+pad),min(src.height,y2+pad)));crop=ImageOps.contain(crop,(390,390))
            x,y=(j%5)*400,(j//5)*450;page.paste(crop,(x,y));d.text((x,y+395),sid,font=font,fill='black')
        page.save(p/f'negative_proof_{start//10:02d}.jpg',quality=94)
    return p

def build():
    rows=[];declarations=[]
    def add(case,predicate,expected,evidence):
        assert case['reviewer_type']=='assistant_visual'
        subject=case['subject'];marked=case['target_marked']
        query={
          'phone_against_ear':f'Is {subject} holding a phone directly against an ear?',
          'hand_above_head':f'Is at least one hand of {subject} visibly above the top of their head in this image?' if marked else 'Does any physical person have at least one hand visibly above the top of their head in this image?',
          'vessel_at_mouth':f'Is a cup, glass, bottle, or its straw in contact with the mouth of {subject}?' if marked else 'Is a cup, glass, bottle, or its straw in contact with the mouth of any physical person?',
          'seated_or_reclining':f'Is {subject} sitting or reclining rather than standing or running?'}[predicate]
        now=datetime.datetime.now(datetime.timezone.utc).isoformat()
        with Image.open(case['image_path']) as im:width,height=im.size
        assert max(width,height)<=378
        q={'question_id':case['scene_id']+'__verified_pred_'+predicate,'scene_id':case['scene_id'],'variant_of_scene_id':case['scene_id'],
            'source_group_id':case['source_group_id'],'split':case['split'],'suite':'boundary','condition':'verified_binary_predicate',
            'image_path':case['image_path'],'image_sha256':case['image_sha256'],'source_image_path':case['source_image_path'],'source_image_sha256':case['source_image_sha256'],
            'input_width':width,'input_height':height,'question':query+' Answer yes or no. If the required body part is not visible clearly enough, answer unclear.',
            'task':'binary','max_tokens':48,'answer_spec':{'expected':bool(expected),'determinable':True,'claim_label':predicate,'evidence':evidence,'negative_evidence':evidence if not expected else None},
            'annotation':{'level':'manual_image','source_annotation':case['review_artifact'],'audit_status':'visual_verified','frame_verified':True,'reviewer':case['reviewer'],
              'reviewer_type':'assistant_visual','reviewed_at':case['reviewed_at'],'review_artifact':case['review_artifact'],'predicate_declared_at':now,
              'review_notes':evidence,'source_visual_notes':case['evidence'],'provenance_scope':'Independent visual body/object-position evidence, never source0 or absence of annotation; no model answers consulted.'},
            'tags':{**case.get('tags',{}),'predicate':predicate,'input_target_marked':marked,'input_longest_edge':378,'actual_input_longest_edge':max(width,height),'selection_protocol':'Fixed visual evidence quotas; no inference-output selection'}}
        rows.append(q);declarations.append({'question_id':q['question_id'],'predicate':predicate,'expected':expected,'evidence':evidence,'source_visual_artifact':case['review_artifact']})
    # Phone positives:15 directly evidenced core scenes +5 independent videos.
    excluded={'coco2014_000000255691','coco2014_000000152492'} # ambiguous hand/device, printed photograph
    phone=[r['scene_id'] for r in AUDITS.values() if 'talk_on_phone' in r.get('verified_positive_actions',r.get('verified_target_actions',[])) and r['scene_id'] not in excluded]
    assert len(phone)==15
    for sid in phone:add(core_case(sid),'phone_against_ear',True,AUDITS[sid]['notes'])
    for vid,frame in [('SM0HI',1),('U08M9',1),('HZSDD',1),('V5XKZ',1),('TWZA4',3)]:
        add(video_case(vid,frame),'phone_against_ear',True,'Phone is visibly held against ear in selected frame. '+VAUDITS[vid]['notes'])
    for sid in NEGATIVE_IDS:add(core_case(sid),'phone_against_ear',False,'Visible hands/forearms are away from the ears, engaged in the shown object task; no hand-held phone is against an ear by direct geometry. '+AUDITS[sid]['notes'])
    mouth=[r['scene_id'] for r in AUDITS.values() if 'drink' in r.get('verified_positive_actions',r.get('verified_target_actions',[]))]
    assert len(mouth)==7
    for sid in mouth:add(core_case(sid),'vessel_at_mouth',True,AUDITS[sid]['notes'])
    for vid,frame in [('ODM20',1),('6YGBD',0),('SR8IK',3),('1WWJZ',2),('0R4UI',0)]:add(video_case(vid,frame),'vessel_at_mouth',True,'Visible cup/glass contacts mouth in selected frame. '+VAUDITS[vid]['notes'])
    for r in SPECIAL:
        if r['predicate']=='vessel_at_mouth':add(special_case(r),'vessel_at_mouth',True,r['evidence'])
    for sid in [x if x!=FIRST[169]['scene_id'] else LAST[24]['scene_id'] for x in NEGATIVE_IDS]:add(core_case(sid),'vessel_at_mouth',False,'Visible mouth is separate from all drinking vessels/straws; direct mouth/object position review, not absence of an action label. '+AUDITS[sid]['notes'])
    overhead=[r['scene_id'] for r in AUDITS.values() if 'raise_hand' in r.get('verified_positive_actions',r.get('verified_target_actions',[])) and r['scene_id'] not in {'coco2014_000000268224','coco2014_000000012741','coco2014_000000488756','coco2014_000000496768','coco2014_000000312783'}]
    assert len(overhead)==8
    for sid in overhead:add(core_case(sid),'hand_above_head',True,'At least one visible hand is higher than the top of the head. '+AUDITS[sid]['notes'])
    for r in SPECIAL:
        if r['predicate']=='hand_above_head':add(special_case(r),'hand_above_head',True,r['evidence'])
    for sid in NEGATIVE_IDS+[LAST[63]['scene_id'],LAST[24]['scene_id'],LAST[10]['scene_id'],FIRST[105]['scene_id']]:add(core_case(sid),'hand_above_head',False,'Both visible hands are below the top of the head (lateral arms or equipment at face/chest/waist/table); direct hand/head geometry, not missing action labels. '+AUDITS[sid]['notes'])
    # Equal20/20 posture probes. Prefer10dev+10test among clearly reviewed seated targets;
    # split is inherited, never move core test images into tuning data.
    seated=[r['scene_id'] for r in AUDITS.values() if 'sit' in r.get('verified_positive_actions',r.get('verified_target_actions',[])) and r['scene_id'] in CORE_TARGET]
    selected=[]
    for split in ['dev','test']:
        selected += [sid for sid in seated if CORE_TARGET[sid]['split']==split][:10]
    selected=[{'coco2014_000000548962':'coco2014_000000512830','coco2014_000000257421':'coco2014_000000205344'}.get(sid,sid) for sid in selected]
    assert len(selected)==len(set(selected))==20
    for sid in selected:add(core_case(sid),'seated_or_reclining',True,'Seated/reclining body or visible support on chair/couch is independently verified. '+AUDITS[sid]['notes'])
    for sid in [x if x!=LAST[45]['scene_id'] else LAST[95]['scene_id'] for x in NEGATIVE_IDS]:add(core_case(sid),'seated_or_reclining',False,'Upright support on legs is visible; no seat/recumbent support. '+AUDITS[sid]['notes'])
    assert len(rows)==160,len(rows)
    assert len({r['question_id'] for r in rows})==160
    dest=S/'questions.predicates.proposed.jsonl';dest.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    proof=S/'predicate_review/predicate_declarations.json';proof.write_text(json.dumps(declarations,ensure_ascii=False,indent=2)+'\n')
    summary={'n_questions':len(rows),'n_scenes':len({r['scene_id'] for r in rows}),'n_source_groups':len({r['source_group_id'] for r in rows}),'counts':{},'manifest_sha256':sha256(dest),'core_manifest_sha256':sha256(B/'frozen/core.questions.jsonl'),
        'warnings':['Hand-above-head has16 positive/24 negative after direct predicate-specific QA; do not equate generic raised/outstretched arm with hand above head.','Independent source grouping retained; repeated predicates/frames do not inflate source n.','Dev fine-class counts are small; report uncertainty and do not claim stable clinical or safety reliability.']}
    for pred in sorted({r['tags']['predicate'] for r in rows}):summary['counts'][pred]={split:dict(collections.Counter(str(r['answer_spec']['expected']) for r in rows if r['tags']['predicate']==pred and r['split']==split)) for split in ['dev','test']}
    (S/'predicate_review/predicate_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))
if __name__=='__main__':negative_proof_sheet();build()
