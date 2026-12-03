"""Freeze paired image-boundary and ordered-frame diagnostics, without inference.

All physical PNG inputs are saved on the data partition.  Source labels remain
traceable; degradation/montage visibility is explicitly not re-certified.
"""
from __future__ import annotations
import argparse,collections,copy,hashlib,json,math,pathlib,random,sys
from PIL import Image,ImageDraw,ImageFont,ImageFilter,ImageEnhance,ImageOps

HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parent
DATA=pathlib.Path('/media/yangyue/新加卷/moondream_round2_20261106')
OUTPUT=DATA/'inputs'
BOUNDARY_CONDITIONS=['full_378','full_756','oracle_roi_378','shrink_0p5_canvas378',
    'blur_sigma1p5_378','brightness0p35_378','occlude_top0p20_378','occlude_top0p40_378']
sys.path.insert(0,str(ROOT))
from evaluation.manifest import validate

def read(p):return [json.loads(l) for l in pathlib.Path(p).read_text().splitlines() if l.strip()]
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def write(rows,p):
    p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))

NORMALIZE={'lie':'lay','recline':'lay','touch_face':'hand_near_face',
    'hand_near_head':'touch_head','raise_arm':'raise_hand','raise_arms':'raise_hand',
    'take_off_shoes':'remove_shoes','walk_upstairs':'climb_stairs',
    'take_off_hoodie':'take_off_jacket','take_off_shirt':'undress',
    'hold_phone':'hold','cover_mouth':'hand_near_face'}

ADDITIONS={
 'put_on_shoes':['putting on shoes','putting on his shoes','putting on her shoes','putting shoes on'],
 'cook':['cooking','cooks','cooking food'],
 'dance':['dancing','dances','dance'],
 'flex_arms':['flexing arms','flexing his arms','flexing her arms','flexing muscles','flexing his biceps'],
 'reach':['reaching','reaches','reaching for'],
 'open_door':['opening a door','opening the door','opens the door','opens a door'],
 'close_door':['closing a door','closing the door','closes a door','closes the door'],
 'open_closet':['opening a closet','opening the closet','opening a wardrobe','opening the wardrobe'],
 'put_on_glasses':['putting on glasses','putting on his glasses','putting on her glasses'],
 'take_photo':['taking a photo','taking photos','taking pictures','taking a picture','photographing'],
 'turn_on_light':['turning on a light','turning on the light','switching on the light'],
 'turn_off_light':['turning off a light','turning off the light','switching off the light'],
 'wipe_face':['wiping the face','wiping his face','wiping her face','wiping their face','drying his face','drying her face'],
 'wipe_table':['wiping a table','wiping the table','cleaning the table'],
 'wrap_blanket':['wrapping a blanket','wrapped in a blanket','wrapping himself in a blanket','wrapping herself in a blanket','pulling a blanket around'],
 'vacuum':['vacuuming','using a vacuum','vacuuming the floor'],
 'put_object_in_bag':['putting something in a bag','putting an object in a bag','putting a laptop in a bag','placing a laptop in a bag'],
 'put_clothes_on_table':['putting clothes on a table','placing clothes on a table','putting a jacket on a table','placing a jacket on a table'],
 'cough':['coughing','coughs','cough'],
 'crouch':['crouching','crouches','crouched','squatting','squats'],
 'raise_leg':['raising a leg','raising his leg','raising her leg','lifting one leg','leg raised'],
 'yawn':['yawning','yawns','yawn'],
}

def canonical(v):
    if v in NORMALIZE:return NORMALIZE[v]
    if v.startswith('hold_') or v=='carry_blanket':return 'hold' if v.startswith('hold_') else 'carry'
    return v

def labels(values):return sorted({canonical(v) for v in values})

def ontology():
    candidates=[ROOT/'frozen/ontology.json',HERE/'ontology.pre_freeze.json',ROOT/'evaluation/ontology.json']
    p=next(p for p in candidates if p.exists());o=json.load(open(p))
    for k,v in ADDITIONS.items():o['actions'][k]=list(dict.fromkeys(o['actions'].get(k,[])+v))
    for k,v in {'raise_hand':['raising arms','raising both arms','arms raised','raising an arm','one arm raised','both arms raised','arms overhead','raising his arms','raising her arms'],
                'take_off_jacket':['taking off a hoodie','removing a hoodie','taking off an outer layer','removing an outer layer'],
                'hand_near_face':['hand near eyes','hands near eyes','touching his face','touching her face','touching their face'],
                'touch_head':['hands behind head','hands behind the head','hand on head']}.items():
        o['actions'][k]=list(dict.fromkeys(o['actions'].get(k,[])+v))
    out=HERE/'extended.ontology.proposed.json';out.write_text(json.dumps(o,ensure_ascii=False,indent=2))
    (HERE/'temporal.ontology.additions.json').write_text(json.dumps(dict(new_actions=ADDITIONS,normalization=NORMALIZE,
       alias_additions={k:o['actions'][k] for k in ['raise_hand','take_off_jacket','hand_near_face','touch_head']}),ensure_ascii=False,indent=2))
    return o,out

def physical(src,dest,edge):
    dest=pathlib.Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    im=Image.open(src).convert('RGB');im.thumbnail((edge,edge),Image.Resampling.LANCZOS);im.save(dest)
    return im.size

def montage(paths,indices,dest,edge):
    # Three columns/two rows = five panels plus one blank; same total edge budget
    # for every clip, rather than giving every panel a full 378px encoding.
    cell=edge//3;h=2*cell
    im=Image.new('RGB',(3*cell,h),(96,96,96));draw=ImageDraw.Draw(im)
    f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',max(8,edge//70))
    content=[]
    for j,idx in enumerate(indices):
        panel=Image.open(paths[idx]).convert('RGB');panel.thumbnail((cell,cell),Image.Resampling.LANCZOS)
        x=(j%3)*cell+(cell-panel.width)//2;y=(j//3)*cell+(cell-panel.height)//2
        im.paste(panel,(x,y));draw.rectangle(((j%3)*cell,(j//3)*cell,(j%3)*cell+14,(j//3)*cell+12),fill='white')
        draw.text(((j%3)*cell+2,(j//3)*cell),str(j+1),font=f,fill='black')
        content.append(dict(source_frame_index=idx,width=panel.width,height=panel.height))
    dest=pathlib.Path(dest);dest.parent.mkdir(parents=True,exist_ok=True);im.save(dest)
    return im.size,content

def audit_annotation(a,source,mode,visibility_unknown=False):
    return dict(level='manual_frame',source_annotation=dict(
        dataset=source.get('dataset','Charades v1'),source_annotation_path=str(DATA/'annotations/charades/Charades'),
        source_frame_sha256=a['frame_sha256'],visual_audit_video_id=a['video_id'],
        source_text_is_not_ground_truth=True),audit_status='visual_verified',frame_verified=True,
        reviewer=a['reviewer'],reviewer_type='assistant_visual',reviewed_at=a['reviewed_at'],
        review_artifact=a['review_artifact'],review_scope=a.get('review_scope','ordered source frames'),
        reviewed_evidence='original source frames, not the downscaled montage',
        input_visibility_reaudited=False,determinability_degradation_unknown=visibility_unknown,
        scoring_scope='source_action_retention_and_coverage; optimal degraded-input abstention not certified' if visibility_unknown else 'reviewed_source_frame_labels')

def action_spec(pos,unknown=()):
    pos=labels(pos);unknown=sorted(set(labels(unknown))-set(pos))
    return dict(ontology='actions',positive=pos,negative=[],unknown=unknown,exhaustive=False,determinable=bool(pos))

def base_temporal(s,a,cohort):
    return dict(scene_id=s['scene_id'],source_group_id=s['source_group_id'],split=s['split'],suite='temporal',
        source=dict(s['source'],video_sha256=s['video_sha256'],video_path=s['video_path'],
                    source_manifest=str(HERE/('temporal.downloaded.jsonl' if cohort=='primary_100' else 'special_frames.downloaded.jsonl'))),
        max_tokens=48,tags=dict(cohort=cohort,video_id=s['video_id'],subject=s['subject'],
              independent_sample_unit='source_subject_group',original_split=s['source'].get('original_split'),
              raw_source_selection_action=s.get('selection_action',s.get('candidate_labels')),
              no_native_video_api=True,source_clip_id=s['video_id']))

def sequence_unknown(a):
    if a.get('sequence_target_visible') is not None:return []
    selection=a.get('selection_action','').lower()
    m={'rub_eyes':'rub_eyes','stretch':'stretch','raise_arm':'raise_hand','coat':'put_on_jacket',
       'someone is running somewhere':'run','washing their hands':'wash_hands',
       'someone is sneezing':'sneeze','someone is awakening somewhere':'wake_up',
       'someone is dressing':'dress','someone is undressing':'undress',
       'someone is going from standing to sitting':'sit_down',
       'someone is standing up from somewhere':'stand_up','fixing their hair':'fix_hair'}
    m.update({'talking on a phone/camera':'talk_on_phone',
              'drinking from a cup/glass/bottle':'drink','working/playing on a laptop':'work_on_computer'})
    if selection=='coat':return ['put_on_jacket','take_off_jacket']
    return [m[selection]] if selection in m else []

def build_temporal():
    ont,ontpath=ontology();primary=read(HERE/'temporal.downloaded.jsonl');special=read(HERE/'special_frames.downloaded.jsonl')
    audits=json.load(open(HERE/'review_charades/audits_root.json'))+json.load(open(HERE/'review_charades/audits_eval.json'))
    pa={a['video_id']:a for a in audits};sa={a['video_id']:a for a in json.load(open(HERE/'special_visual_audit.json'))}
    assert len(primary)==100 and len({s['subject'] for s in primary})==100
    completions=json.load(open(HERE/'temporal.frame_completion_audits.json')) if (HERE/'temporal.frame_completion_audits.json').exists() else []
    completion_lookup=collections.defaultdict(list)
    for f in completions:completion_lookup[f['video_id']].append(f)
    rows=[];fusion=[];index=[];ground=[]
    for cohort,scenes,lookup in [('primary_100',primary,pa),('special_supplement',special,sa)]:
        for s in scenes:
            a=dict(lookup[s['video_id']]);a.setdefault('frame_sha256',s['frame_sha256'])
            if cohort=='primary_100':
                prior={f['frame_index']:f for f in a['static_frames']}
                for f in completion_lookup[s['video_id']]:
                    assert f['frame_index'] not in prior
                    assert f['frame_sha256']==s['frame_sha256'][f['frame_index']]
                    prior[f['frame_index']]=f
                a['static_frames']=[prior[i] for i in range(5)]
            b=base_temporal(s,a,cohort);fs=a['static_frames']
            center=(len(s['frame_paths'])-1)/2
            if cohort=='primary_100':
                indices=list(range(5));key=min(fs,key=lambda f:abs(f['frame_index']-center))
                seqpos=labels(a['sequence_observed_actions'])
            else:
                chosen={0,len(s['frame_paths'])-1}|{f['frame_index'] for f in fs}
                # All documented informative static frames are retained; fill with
                # neighboring frames before arbitrary midpoints, without model output.
                if len(chosen)>5:
                    chosen={0,len(s['frame_paths'])-1}|{f['frame_index'] for f in fs[:3]}
                for idx in [max(0,fs[0]['frame_index']-1),min(15,fs[0]['frame_index']+1),7,3,11]:
                    if len(chosen)==5:break
                    chosen.add(idx)
                indices=sorted(chosen);key=fs[0]
                seqpos=labels([v for f in fs if f['frame_index'] in indices for v in f['visible_actions']])
                if a.get('sequence_target_visible') is True:
                    # Sequence targets were explicitly visually reviewed, never
                    # inferred from the raw text-match candidate alone.
                    targetset=set(s['candidate_labels']);allowed=[]
                    if 'rub_eyes' in targetset:allowed.append('rub_eyes')
                    if 'stretch' in targetset:allowed.append('stretch')
                    if 'raise_arm' in targetset:allowed.append('raise_hand')
                    if 'coat' in targetset:allowed += [x for x in a['sequence_observed_actions'] if x in ('dress','undress','put_on_jacket','take_off_jacket','take_off_shirt','take_off_hoodie')]
                    seqpos=sorted(set(seqpos)|set(labels(allowed)))
            assert len(indices)==5
            baseid=f"{s['scene_id']}__{cohort}"
            for edge in [378,756]:
                p=OUTPUT/'temporal'/f'{baseid}__montage5_{edge}.png';size,panels=montage(s['frame_paths'],indices,p,edge)
                q=copy.deepcopy(b);q.update(question_id=f'{baseid}__montage5_{edge}',condition=f'ordered_montage5_total_{edge}',
                    image_path=str(p),image_sha256=sha(p),task='action',
                    question='These are five frames from the same short clip, ordered 1 to 5 from left to right, then top to bottom. Describe the visible actions and any changes over time. Use short English action phrases. If an action cannot be determined, say unclear.',
                    answer_spec=action_spec(seqpos,sequence_unknown(a)),annotation=audit_annotation(a,s['source'],'ordered_montage5',True))
                q['tags'].update(temporal_mode='ordered_montage',montage_frames=5,n_source_frames=5,n_engine_input_images=1,
                    preprocessing_panels=5,source_frame_indices=indices,source_timestamps_s=[s['frame_times_s'][i] for i in indices],
                    source_image_paths=[s['frame_paths'][i] for i in indices],source_image_sha256=[s['frame_sha256'][i] for i in indices],
                    input_longest_edge=max(size),actual_width=size[0],actual_height=size[1],actual_pixels=size[0]*size[1],
                    panel_content_pixels=panels,determinability_degradation_unknown=True,
                    engine_crop_count='measure_at_runtime',budget_note='Total montage longest edge, not this resolution per panel',
                    sequence_target_visible_audit=a.get('sequence_target_visible'),source_text_candidate_only=cohort!='primary_100')
                rows.append(q)
            # A documented middle frame for primary clips; first documented key
            # frame for special retrieval clips. This is explicitly an oracle
            # choice of frame, not a deployed event detector.
            idx=key['frame_index'];p=OUTPUT/'temporal'/f'{baseid}__keyframe_{idx}_378.png';size=physical(s['frame_paths'][idx],p,378)
            q=copy.deepcopy(b);q.update(question_id=f'{baseid}__keyframe_378',condition='single_keyframe_378',
                image_path=str(p),image_sha256=sha(p),task='action',
                question='Describe the visible actions people are performing in this image. Use short English action phrases. Do not infer motion direction or intention without visible evidence. If unclear, say unclear.',
                answer_spec=action_spec(key['visible_actions'],key.get('unclear_actions',[])),annotation=audit_annotation(a,s['source'],'single_frame',True))
            q['tags'].update(temporal_mode='single_frame',n_source_frames=1,n_engine_input_images=1,
                frame_index=idx,frame_timestamp_s=s['frame_times_s'][idx],
                source_frame_indices=[idx],source_timestamps_s=[s['frame_times_s'][idx]],
                source_image_paths=[s['frame_paths'][idx]],source_image_sha256=[s['frame_sha256'][idx]],
                input_longest_edge=max(size),actual_width=size[0],actual_height=size[1],actual_pixels=size[0]*size[1],
                keyframe_selection='nearest reviewed midpoint' if cohort=='primary_100' else 'first documented informative frame; oracle frame selection',
                determinability_degradation_unknown=True,engine_crop_count='measure_at_runtime')
            rows.append(q)
            index.append(dict(video_id=s['video_id'],cohort=cohort,source_group_id=s['source_group_id'],split=s['split'],
                montage_indices=indices,keyframe_index=idx,sequence_target_visible=a.get('sequence_target_visible'),
                source_frame_review=a['review_artifact'],sequence_positive=seqpos,
                note='Original source labels not used as visual truth. Supplemental clips may share subjects with primary clips.'))
            if cohort=='primary_100':
                for f in fs:
                    idx=f['frame_index'];p=OUTPUT/'temporal'/f'{baseid}__independent_frame_{idx}_378.png';size=physical(s['frame_paths'][idx],p,378)
                    frameaudit=dict(a)
                    for k in ['reviewer','reviewer_type','reviewed_at','review_artifact']:
                        if k in f:frameaudit[k]=f[k]
                    fq=copy.deepcopy(b);fq.update(question_id=f'{baseid}__independent_frame_{idx}_378',condition='independent_frame_378',
                        frame_index=idx,video_id=s['video_id'],frame_timestamp_s=s['frame_times_s'][idx],
                        image_path=str(p),image_sha256=sha(p),task='action',
                        question='Describe the visible actions people are performing in this image. Use short English action phrases. If an action cannot be determined, say unclear.',
                        answer_spec=action_spec(f['visible_actions'],f.get('unclear_actions',[])),annotation=audit_annotation(frameaudit,s['source'],'independent_frame',True))
                    fq['tags'].update(temporal_mode='single_frame',for_fixed_fusion=True,fusion_group_id=baseid,
                        frame_index=idx,n_source_frames=1,n_expected_fusion_frames=5,source_timestamps_s=[s['frame_times_s'][idx]],
                        frame_timestamp_s=s['frame_times_s'][idx],
                        source_image_paths=[s['frame_paths'][idx]],source_image_sha256=[s['frame_sha256'][idx]],
                        input_longest_edge=max(size),actual_width=size[0],actual_height=size[1],actual_pixels=size[0]*size[1],
                        engine_crop_count='measure_at_runtime',determinability_degradation_unknown=True,
                        cost_note='Five separate encodings/answers; total cost must be summed, not equated to one montage')
                    fusion.append(fq)
                ground.append(dict(scene_id=s['scene_id'],video_id=s['video_id'],source_group_id=s['source_group_id'],split=s['split'],
                    fusion_group_id=baseid,sequence_ground_truth=dict(positive=labels(a['sequence_observed_actions']),
                        unknown=sequence_unknown(a),exhaustive=False,sequence_target_visible=a.get('sequence_target_visible')),
                    raw_source_selection_action=s.get('selection_action'),review_artifact=a['review_artifact'],
                    reviewer=a['reviewer'],reviewer_type='assistant_visual',reviewed_at=a['reviewed_at'],
                    frames=[dict(frame_index=i,timestamp_s=s['frame_times_s'][i],source_image_sha256=s['frame_sha256'][i],
                        actual_visible_actions=labels(a['static_frames'][i]['visible_actions']),
                        unclear_actions=labels(a['static_frames'][i].get('unclear_actions',[]))) for i in range(5)],
                    costs='Sum all five independent new-frame encodings and complete generations; no native-video or cache-speed claim'))
    assert len(fusion)==500
    rows += fusion
    destination=ROOT/'frozen/temporal.questions.jsonl';write(rows,destination)
    write(fusion,HERE/'temporal.fusion.frames.proposed.jsonl');write(index,HERE/'temporal.condition.index.jsonl')
    write(ground,HERE/'temporal.sequence_ground_truth.jsonl')
    freeze(rows,destination,'temporal',ont,ontpath,dict(primary_clips=100,primary_unique_subjects=100,
        supplemental_clips=len(special),n_conditions_per_clip=3,n_primary_independent_frame_questions=500,
        n_unique_source_videos_total=len({q['tags']['video_id'] for q in rows}),
        n_unique_subject_groups_total=len({q['source_group_id'] for q in rows}),
        supplemental_video_ids_also_in_primary=sorted({s['video_id'] for s in special}&{s['video_id'] for s in primary}),
        sequence_ground_truth_path=str(HERE/'temporal.sequence_ground_truth.jsonl'),sequence_ground_truth_sha256=sha(HERE/'temporal.sequence_ground_truth.jsonl'),
        caveats=['Source frames visually reviewed; reduced-size montage visibility not independently re-certified',
                 'Sequence source_action_retention, not optimal abstention accuracy on downscaled panels',
                 'Special supplements share subject groups with primary suite and never add independent people to N',
                 'Montage is not a native video API; five-panel resolution is a shared total pixel budget',
                 'Independent-frame fusion proposals are separate, require summing five complete costs']))
    return destination

def draw_target(im,bbox):
    im=im.copy();d=ImageDraw.Draw(im);x1,y1,x2,y2=bbox
    d.rectangle((max(0,x1-1),max(0,y1-1),min(im.width-1,x2+1),min(im.height-1,y2+1)),outline='red',width=1)
    f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',10)
    tx=max(0,math.floor(x1));ty=max(0,math.floor(y1)-12)
    d.rectangle((tx,ty,tx+10,ty+11),fill='white');d.text((tx+1,ty),'A',fill='red',font=f)
    return im

def variant(scene,person,condition):
    source=Image.open(scene['image_path']).convert('RGB');w,h=source.size;b=person['bbox_xyxy'];edge=756 if condition=='full_756' else 378
    meta=dict(source_image_path=scene['image_path'],source_image_sha256=scene['image_sha256'],source_bbox_xyxy=b,
              source_width=w,source_height=h,oracle_roi=False,resampling='PIL Lanczos')
    if condition=='oracle_roi_378':
        x1,y1,x2,y2=b;pad=.15*max(x2-x1,y2-y1)
        crop=(max(0,math.floor(x1-pad)),max(0,math.floor(y1-pad)),min(w,math.ceil(x2+pad)),min(h,math.ceil(y2+pad)))
        im=source.crop(crop);scale=378/max(im.size);im=im.resize((max(1,round(im.width*scale)),max(1,round(im.height*scale))),Image.Resampling.LANCZOS)
        bb=[(b[0]-crop[0])*scale,(b[1]-crop[1])*scale,(b[2]-crop[0])*scale,(b[3]-crop[1])*scale]
        meta.update(oracle_roi=True,roi_padding_fraction=.15,crop_xyxy=list(crop),deployment_eligible=False)
    else:
        scale=edge/max(w,h);im=source.resize((round(w*scale),round(h*scale)),Image.Resampling.LANCZOS);bb=[v*scale for v in b]
        if condition=='shrink_0p5_canvas378':
            small=im.resize((max(1,round(im.width*.5)),max(1,round(im.height*.5))),Image.Resampling.LANCZOS)
            bg=Image.new('RGB',im.size,(128,128,128));ox=(im.width-small.width)//2;oy=(im.height-small.height)//2;bg.paste(small,(ox,oy));im=bg
            bb=[bb[0]*.5+ox,bb[1]*.5+oy,bb[2]*.5+ox,bb[3]*.5+oy]
            meta.update(scene_scale=.5,padding_rgb=[128,128,128],synthetic_scale_only=True)
        elif condition=='blur_sigma1p5_378':im=im.filter(ImageFilter.GaussianBlur(1.5));meta['gaussian_radius_input_px']=1.5
        elif condition=='brightness0p35_378':im=ImageEnhance.Brightness(im).enhance(.35);meta['brightness_factor']=.35
        elif condition in ('occlude_top0p20_378','occlude_top0p40_378'):
            fraction=.2 if condition=='occlude_top0p20_378' else .4
            x1=max(0,math.floor(bb[0]));x2=min(im.width-1,math.ceil(bb[2])-1)
            y1=max(0,math.floor(bb[1]));y2=min(im.height-1,math.ceil(bb[1]+(bb[3]-bb[1])*fraction)-1)
            ImageDraw.Draw(im).rectangle((x1,y1,x2,y2),fill=(128,128,128))
            meta.update(synthetic_rectangular_occlusion=True,occlusion_anchor='image-space upper target bbox band; not anatomical face/hand mask',
                requested_bbox_height_fraction=fraction,mask_xyxy_inclusive=[x1,y1,x2,y2],mask_rgb=[128,128,128],
                actual_mask_pixels=max(0,x2-x1+1)*max(0,y2-y1+1),
                actual_mask_to_bbox_area=max(0,x2-x1+1)*max(0,y2-y1+1)/((bb[2]-bb[0])*(bb[3]-bb[1])))
    im=draw_target(im,bb);out=OUTPUT/'boundary'/f"{scene['scene_id']}__{condition}.png";out.parent.mkdir(parents=True,exist_ok=True);im.save(out)
    meta.update(input_width=im.width,input_height=im.height,input_pixels=im.width*im.height,
                input_longest_edge=max(im.size),input_bbox_xyxy=bb,person_pixel_height=bb[3]-bb[1],person_pixel_width=bb[2]-bb[0],
                cue='identical target A cue, 1px border, applied after degradation',engine_crop_count='measure_at_runtime')
    return out,meta

def build_boundary(corepath):
    ont,ontpath=ontology();scenes={s['scene_id']:s for s in read(HERE/'scenes.downloaded.jsonl')}
    core=read(corepath);candidates=[]
    for q in core:
        if q['task']!='action' or not q.get('target_person_id'):continue
        if q['annotation'].get('audit_status') not in ('visual_verified','human_verified'):continue
        s=scenes[q['scene_id']];p=next((p for p in s['people'] if p['id']==q['target_person_id']),None)
        if p:candidates.append((q,s,p))
    rng=random.Random(20261107);selected=[]
    for split,n in [('dev',16),('test',64)]:
        pool=[x for x in candidates if x[0]['split']==split];rng.shuffle(pool)
        bins=collections.defaultdict(list)
        for x in pool:
            ratio=x[2]['bbox_area_ratio'];k=0 if ratio<=.01 else 1 if ratio<=.03 else 2 if ratio<=.1 else 3;bins[k].append(x)
        choice=[]
        while len(choice)<n:
            progress=False
            for k in [0,1,2,3]:
                if bins[k]:choice.append(bins[k].pop());progress=True
                if len(choice)==n:break
            if not progress:raise RuntimeError(f'Insufficient reviewed boundary sources for {split}')
        selected+=choice
    corehash=sha(corepath);cocohash=sha(DATA/'annotations/instances_val2014.json')
    conditions=BOUNDARY_CONDITIONS;rows=[];index=[]
    for q,s,p in selected:
        for condition in conditions:
            img,meta=variant(s,p,condition);r=copy.deepcopy(q);r.update(question_id=f"{s['scene_id']}__boundary__{condition}",
                suite='boundary',condition=condition,image_path=str(img),image_sha256=sha(img),variant_of_scene_id=s['scene_id'],
                target_bbox_xyxy=meta['input_bbox_xyxy'])
            r['annotation'].update(source_core_question_id=q['question_id'],source_core_manifest=str(corepath),
                source_core_manifest_sha256=corehash,source_review_status=q['annotation']['audit_status'],
                input_visibility_reaudited=False,determinability_degradation_unknown=True,
                scoring_scope='latent source action retention + coverage; no certified optimal degraded-input abstention truth')
            r['tags'].update(meta,actual_width=meta['input_width'],actual_height=meta['input_height'],actual_pixels=meta['input_pixels'],
                paired_source_scene_id=s['scene_id'],independent_sample_unit='source_group_id',
                source_ground_truth_retained=True,determinability_degradation_unknown=True,
                target_marked_diagnostic=True,not_localization_score=True)
            rows.append(r)
        # Known-target localization is unmarked and nonexhaustive: other true
        # people are not false positives merely because only A was selected.
        unmarked=OUTPUT/'boundary'/f"{s['scene_id']}__unmarked_localization_378.png"
        size=physical(s['image_path'],unmarked,378);bb=p['bbox_xyxy']
        normalized=[bb[0]/s['width'],bb[1]/s['height'],bb[2]/s['width'],bb[3]/s['height']]
        loc=copy.deepcopy(q);loc.update(question_id=f"{s['scene_id']}__boundary__localization",
            suite='boundary',condition='unmarked_localization_378',image_path=str(unmarked),image_sha256=sha(unmarked),
            variant_of_scene_id=s['scene_id'],task='localization',question='person',
            answer_spec=dict(determinable=True,boxes=[normalized],box_format='normalized_xyxy',
                target_only=True,exhaustive=False,iou_threshold=.5),target_bbox_xyxy=normalized)
        loc['annotation'].update(source_annotation=dict(dataset='COCO val2014',annotation_id=p['id'],
            instances_sha256=cocohash),
            localization_scope='known selected target recall only; not exhaustive all-person annotations')
        loc['tags'].update(temporal_mode='single_frame',target_only=True,exhaustive=False,
            source_image_path=s['image_path'],source_image_sha256=s['image_sha256'],
            input_longest_edge=max(size),actual_width=size[0],actual_height=size[1],actual_pixels=size[0]*size[1],
            target_marked_diagnostic=False,not_localization_score=False,box_format='normalized_xyxy',
            expected_region_api_unsupported_is_failure_record=True)
        rows.append(loc)
        index.append(dict(scene_id=s['scene_id'],source_group_id=s['source_group_id'],split=q['split'],
            source_core_question_id=q['question_id'],source_image_sha256=s['image_sha256'],source_person_id=p['id'],source_ratio=p['bbox_area_ratio']))
    write(index,HERE/'boundary.sources.jsonl')
    proposed=HERE/'boundary.paired.proposed.jsonl';write(rows,proposed)
    return finalize_boundary(corepath,rows,ont,ontpath)

def finalize_boundary(corepath,rows=None,ont=None,ontpath=None):
    """Hash-validate prepared images and append independently reviewed predicates."""
    if rows is None:rows=read(HERE/'boundary.paired.proposed.jsonl')
    if ont is None:ont,ontpath=ontology()
    assert len(rows)==80*(len(BOUNDARY_CONDITIONS)+1) and len({q['scene_id'] for q in rows})==80
    corehash=sha(corepath)
    for q in rows:
        recorded=q['annotation'].get('source_core_manifest_sha256')
        if recorded:assert recorded==corehash,'Core revision changed after paired inputs prepared'
    proposed=HERE/'boundary.paired.proposed.jsonl'
    predicates=HERE/'questions.predicates.proposed.jsonl';ready_path=HERE/'predicates.ready.json'
    if not predicates.exists() or not ready_path.exists():
        print('Paired boundary inputs ready; final freeze waits for '+str(predicates),flush=True)
        return proposed
    ready=json.load(open(ready_path))
    if ready.get('status')!='ready' or not ready.get('validation',{}).get('ok') or ready.get('manifest_sha256')!=sha(predicates):
        print('Predicate QA/hash gate is not ready; boundary remains unfrozen',flush=True)
        return proposed
    extra=read(predicates)
    assert extra and all(q['suite']=='boundary' and q['condition']=='verified_binary_predicate' for q in extra)
    for q in extra:
        q.setdefault('variant_of_scene_id',q['scene_id'])
    rows+=extra
    path=ROOT/'frozen/boundary.questions.jsonl';write(rows,path)
    conditions=BOUNDARY_CONDITIONS
    freeze(rows,path,'boundary',ont,ontpath,dict(paired_source_scenes=80,paired_dev_sources=16,paired_test_sources=64,
        n_unique_source_scenes_total=len({q['scene_id'] for q in rows}),n_unique_subject_groups_total=len({q['source_group_id'] for q in rows}),
        n_predicate_questions=len(extra),predicate_manifest_path=str(predicates),predicate_manifest_sha256=sha(predicates),
        n_variants_per_paired_source=len(BOUNDARY_CONDITIONS),n_localization_tasks_per_paired_source=1,
        conditions=conditions+['unmarked_localization_378','verified_binary_predicate'],source_core_manifest_sha256=corehash,
        caveats=['Variants do not add independent samples','Ground-truth ROI is oracle and cannot count as deployment result',
                 'Degraded input determinability not re-audited: recognition retention and coverage only',
                 'Target A cue aids location in every condition, so this is action/detail diagnostic, not localization',
                 'No inference/model outputs were used in source or transform selection']))
    return path

def add_occlusion(corepath):
    """Append only the two new physical conditions to previously prepared pairs."""
    paired=HERE/'boundary.paired.proposed.jsonl';rows=read(paired)
    scenes={s['scene_id']:s for s in read(HERE/'scenes.downloaded.jsonl')}
    bases={q['scene_id']:q for q in rows if q['condition']=='full_378'}
    existing={q['question_id'] for q in rows}
    for sid,q in bases.items():
        s=scenes[sid];p=next(p for p in s['people'] if p['id']==q['target_person_id'])
        for condition in ['occlude_top0p20_378','occlude_top0p40_378']:
            qid=f'{sid}__boundary__{condition}'
            if qid in existing:continue
            image,meta=variant(s,p,condition);r=copy.deepcopy(q)
            r.update(question_id=qid,condition=condition,image_path=str(image),image_sha256=sha(image),target_bbox_xyxy=meta['input_bbox_xyxy'])
            r['tags'].update(meta,actual_width=meta['input_width'],actual_height=meta['input_height'],actual_pixels=meta['input_pixels'])
            rows.append(r)
    write(rows,paired)
    return finalize_boundary(corepath,rows)

def freeze(rows,path,stem,ont,ontpath,extra):
    result=validate(rows,ont,check_files=True,require_verified=True)
    if not result['ok']:
        (HERE/f'{stem}.validation.failed.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        raise RuntimeError(json.dumps(result['errors'][:20],ensure_ascii=False))
    # Per-suite ontology snapshot is explicit; final protocol merger can use union.
    frozenont=ROOT/'frozen'/f'{stem}.ontology.json';frozenont.write_text(json.dumps(ont,ensure_ascii=False,indent=2))
    manifest=dict(status='frozen',manifest_path=str(path),manifest_sha256=sha(path),
        ontology_path=str(frozenont),ontology_sha256=sha(frozenont),validation=result,
        generation_script=str(pathlib.Path(__file__).resolve()),generation_script_sha256=sha(__file__),**extra)
    stamp=ROOT/'frozen'/f'{stem}.freeze.json';tmp=stamp.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2));tmp.replace(stamp)
    print(stem,'frozen',len(rows),'questions',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('suite',choices=['temporal','boundary']);p.add_argument('--core',type=pathlib.Path,default=ROOT/'frozen/core.questions.jsonl');p.add_argument('--reuse-paired',action='store_true');p.add_argument('--add-occlusion',action='store_true');a=p.parse_args()
    print(build_temporal() if a.suite=='temporal' else add_occlusion(a.core) if a.add_occlusion else finalize_boundary(a.core) if a.reuse_paired else build_boundary(a.core),flush=True)
