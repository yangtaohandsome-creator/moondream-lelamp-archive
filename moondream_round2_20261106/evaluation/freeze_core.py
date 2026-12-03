#!/usr/bin/env python3
"""Merge actual pre-inference visual audits and freeze a physically prepared core.

Source labels and independent visual labels are separate answer specs. No absent
annotation becomes a negative; no automatic process certifies a human review.
"""
from __future__ import annotations
import collections,copy,datetime,json,re,argparse,shutil
from pathlib import Path
from PIL import Image
try:
    from .score import read_jsonl,sha256
    from .manifest import validate
except ImportError:
    from score import read_jsonl,sha256
    from manifest import validate
B=Path(__file__).resolve().parents[1]
D=Path('/media/yangyue/新加卷/moondream_round2_20261106')
FILES=[B/'dataset_sources/review_core_first200_grid/audits_root.json',B/'dataset_sources/review_core_first200_grid/audits_extra_eval.json',B/'dataset_sources/core_audits_eval.json',B/'dataset_sources/core_negative_audits.json']

def canon(x):return str(x).strip().lower().replace(' ','_')

def prepare(path,edge):
    path=Path(path);h=sha256(path);out=D/'images/prepared_core'/f'{h}_edge{edge}.png';out.parent.mkdir(parents=True,exist_ok=True)
    with Image.open(path) as im:
        source_size=im.size
        if not out.exists():
            im=im.convert('RGB');im.thumbnail((edge,edge),Image.Resampling.LANCZOS);im.save(out)
    with Image.open(out) as im:actual_size=im.size
    return out,sha256(out),source_size,actual_size

def main():
    dest=B/'frozen';dest.mkdir(exist_ok=True)
    marker=dest/'core.freeze.json'
    parser=argparse.ArgumentParser();parser.add_argument('--revise-unmarked-targets',action='store_true');args=parser.parse_args()
    previous=None
    if marker.exists():
        if not args.revise_unmarked_targets:raise SystemExit('Already frozen. Do not silently amend a running benchmark; create an explicit protocol revision.')
        previous=json.loads(marker.read_text())
        for name in ['core.questions.jsonl','core.freeze.json','ontology.json','core.visual_audits.json']:
            src=dest/name;backup=dest/('v1.'+name)
            if backup.exists():raise ValueError('Prior revision archive exists: do not overwrite history')
            shutil.copy2(src,backup)
        marker.unlink() # controller is explicitly stopped; marker returns only after v2 validates
    if previous is None and args.revise_unmarked_targets and (dest/'v1.core.freeze.json').exists():previous=json.loads((dest/'v1.core.freeze.json').read_text())
    revised_random_targets=[]
    scenes=read_jsonl(B/'dataset_sources/scenes.downloaded.jsonl');scene_map={s['scene_id']:s for s in scenes}
    proposed=read_jsonl(B/'dataset_sources/questions.proposed.jsonl')
    audits={}
    for file in FILES:
        for r in json.loads(file.read_text()):
            if r['scene_id'] in audits:raise ValueError('Duplicate audit '+r['scene_id'])
            r=copy.deepcopy(r);r['audit_record_file']=str(file);r['audit_record_file_sha256']=sha256(file);audits[r['scene_id']]=r
    assert set(audits)==set(scene_map),f'Audit coverage mismatch: {len(audits)}/{len(scene_map)}'
    ontology=json.loads((B/'dataset_sources/ontology.pre_freeze.json').read_text())
    ontology['actions']['clap']=['clapping','clap','claps','applauding','applause']
    extra_path=B/'dataset_sources/temporal.ontology.additions.json'
    if extra_path.exists():
        extra=json.loads(extra_path.read_text())
        for action,aliases in extra.get('new_actions',{}).items():ontology['actions'].setdefault(action,[]).extend(x for x in aliases if x not in ontology['actions'].get(action,[]))
        for action,aliases in extra.get('alias_additions',{}).items():ontology['actions'].setdefault(action,[]).extend(x for x in aliases if x not in ontology['actions'].get(action,[]))
        ontology['normalization']=extra.get('normalization',{})
        ontology['temporal_additions_sha256']=sha256(extra_path)
    ontology['objects'].update(camera=['camera','cameras'],cd=['cd','optical disc','compact disc'],tree=['tree','trees'],road=['road','street'],projection_screen=['projection screen','projector screen'])
    for a,aliases in ontology['actions'].items():
        literal=a.replace('_',' ')
        if literal not in aliases:aliases.append(literal)
    ontology['actions']['put_on_jacket']=[a for a in ontology['actions']['put_on_jacket'] if a!='getting dressed']
    rows=[];physical={};excluded=[];changes=[]
    for q in proposed:
        q=copy.deepcopy(q);r=audits[q['scene_id']];s=scene_map[q['scene_id']]
        if r.get('reviewer_type')!='assistant_visual' or not r.get('reviewer') or not r.get('reviewed_at') or not Path(r['review_artifact']).is_file():raise ValueError('Missing actual review provenance '+q['scene_id'])
        expected_hash=r.get('source_image_sha256',r.get('image_sha256'))
        if expected_hash and expected_hash!=s['image_sha256']:raise ValueError('Review/source image hash mismatch')
        q['source_task']=q['task'];q['source_question']=q['question'];q['source_answer_spec']=copy.deepcopy(q['answer_spec']);q['source_annotation']=copy.deepcopy(q['annotation'])
        q['source_proxy_eligible']=bool(q['source_answer_spec'].get('positive')) or q['source_task']=='binary' and q['source_answer_spec'].get('expected') is True
        if args.revise_unmarked_targets and q.get('target_person_id') and not s.get('target_person_id') and not any(p.get('is_target') for p in s.get('people',[])):
            revised_random_targets.append(q['question_id'])
            q.update(task='binary',condition='unmarked_full_378',question='Is a physical person visible in this image? Exclude people depicted on screens or in pictures. Answer yes or no, or unclear if the image does not provide enough evidence.',image_path=s['image_path'],image_sha256=s['image_sha256'])
            for field in ['target_person_id','target_bbox_xyxy','input_target_bbox_xyxy']:q.pop(field,None)
            q['tags']={k:v for k,v in q['tags'].items() if not k.startswith('person_') and not k.startswith('target_')}
        raw_src=Path(q['image_path']);out,imhash,original_size,actual_size=prepare(raw_src,378)
        q.update(source_image_path=s['image_path'],source_image_sha256=s['image_sha256'],source_input_path=str(raw_src),source_input_sha256=q['image_sha256'],image_path=str(out),image_sha256=imhash,
                 original_width=original_size[0],original_height=original_size[1],input_width=actual_size[0],input_height=actual_size[1])
        q['tags'].update(input_longest_edge=378,actual_input_longest_edge=max(actual_size),annotation_scope='independently reviewed visible subset; not exhaustive')
        if r.get('media_type'):q['tags']['media_type']=r['media_type']
        if 'multi' in r.get('notes','').lower() and any(w in r['notes'].lower() for w in ('panel','composite','exposure')):q['tags']['media_type']='multi_panel_or_exposure_composite'
        if 'fisheye' in r.get('notes','').lower():q['tags']['media_type']='fisheye_photo'
        if q.get('target_bbox_xyxy'):
            x1,y1,x2,y2=q['target_bbox_xyxy'];sx=actual_size[0]/original_size[0];sy=actual_size[1]/original_size[1]
            hp=(y2-y1)*sy;q['tags'].update(person_pixel_height=hp,person_pixel_width=(x2-x1)*sx,
                person_pixel_height_bin='<16px' if hp<16 else '16-31px' if hp<32 else '32-63px' if hp<64 else '64-127px' if hp<128 else '>=128px',target_visibility='assistant_visual_reviewed_on_original_and_crop')
            q['input_target_bbox_xyxy']=[x1*sx,y1*sy,x2*sx,y2*sy]
        q['annotation'].update(level='manual_image',audit_status='visual_verified',frame_verified=True,reviewer=r['reviewer'],reviewer_type='assistant_visual',reviewed_at=r['reviewed_at'],
            review_artifact=r['review_artifact'],audit_record_file=r['audit_record_file'],audit_record_file_sha256=r['audit_record_file_sha256'],
            source_annotation=q['source_annotation']['source_annotation'],review_notes=r.get('notes',''),review_scope='Independently reviewed positive visible subset. Source negatives remain separate published-annotation proxy, not promoted.')
        target_actions=r.get('verified_positive_actions',r.get('verified_target_actions',[]))
        global_actions=r.get('global_visible_actions',target_actions)
        objs=r.get('visible_objects',r.get('observed_objects',[]));objs=sorted({canon(o) for o in objs})
        present=r.get('person_present')
        if present is None and (target_actions or global_actions or q.get('target_person_id')):present=True
        known_count=r.get('person_count_visible')
        if isinstance(known_count,bool):known_count=None
        q['scoring_eligible']=True
        if q['task']=='action':
            pos=sorted(set(target_actions if q.get('target_person_id') else global_actions))
            unclear=set(r.get('unclear_source_actions',[]));old=set(q['source_answer_spec'].get('positive',[]))
            q['answer_spec']={'ontology':'actions','positive':pos,'negative':[],'unknown':sorted((old|unclear)-set(pos)),'exhaustive':False,'determinable':True,'score_scope':'verified_positive_subset_recall_only'}
            if q.get('target_person_id') and r.get('action_determinable') is False:
                q['answer_spec']['determinable']=False;q['answer_spec']['unknown']=sorted(old|unclear)
            elif not pos and present is False:
                q['answer_spec'].update(positive=[],negative=sorted(ontology['actions']),unknown=[],exhaustive=True,absence_expected=True,
                    negative_evidence='Actual assistant visual inspection confirms no physical person in this image; person action absence follows, independent of missing source labels.',score_scope='visually_confirmed_no_person_actions')
                q['question']='Describe what any physical people are doing in this image. If there are no visible physical people, answer no people. Exclude people depicted on screens or in pictures.'
            elif not pos:
                q['scoring_eligible']=False;q['evaluation_exclusion_reason']='No independently certified visible action label; person presence or action determinability is ambiguous. Preserve raw answer and source proxy separately.'
        elif q['task']=='binary':
            if known_count is not None:
                q.update(task='count',question='How many physical people are visible in this image? Exclude people depicted on screens, in mirrors, or in pictures. Answer with a single integer.',answer_spec={'expected_count':known_count,'determinable':True,'count_definition':'physical persons, exclude depictions and mirror duplicates'})
            elif present is not None:q['answer_spec']={'expected':bool(present),'determinable':True,'claim_label':'physical_person_present'}
            else:
                q.update(task='uncertainty',answer_spec={'determinable':False,'known_truth_status':'not_established','score_scope':'excluded_unresolved_presence'});q['scoring_eligible']=False;q['evaluation_exclusion_reason']='Independent review could not establish strict global person presence/absence; do not score source absence as negative.'
        elif q['task']=='objects':
            q['answer_spec']={'ontology':'objects','positive':objs,'negative':[],'unknown':[],'exhaustive':False,'determinable':True,'score_scope':'verified_object_subset_recall_only'}
            if not objs:q['scoring_eligible']=False;q['evaluation_exclusion_reason']='No verified object subset; not proof of empty scene.'
        if not q['scoring_eligible']:excluded.append({'question_id':q['question_id'],'reason':q['evaluation_exclusion_reason']})
        if q['task']!=q['source_task'] or q['answer_spec']!=q['source_answer_spec']:changes.append(q['question_id'])
        rows.append(q)
    ontpath=dest/'ontology.json';ontpath.write_text(json.dumps(ontology,ensure_ascii=False,indent=2)+'\n')
    path=dest/'core.questions.jsonl';path.write_text(''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in rows))
    report=validate(rows,ontology,require_core_targets=True,check_files=True,require_verified=True)
    if not report['ok']:
        (dest/'core.validation.failed.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));raise ValueError('Freeze validation failed: '+str(report['errors'][:10]))
    auditpath=dest/'core.visual_audits.json';auditpath.write_text(json.dumps(list(audits.values()),ensure_ascii=False,indent=2)+'\n')
    summary={'schema_version':'round2-core-freeze-v2' if args.revise_unmarked_targets else 'round2-core-freeze-v1','revision':2 if args.revise_unmarked_targets else 1,'previous_manifest_sha256':previous.get('manifest_sha256') if previous else None,'revision_reason':'Replace unsupported arbitrary COCO-person target diagnostics with independently reviewed unmarked presence/count; issue discovered by source/audit inspection, no model answers consulted. Initial smoke fully archived separately.' if args.revise_unmarked_targets else None,'revised_arbitrary_target_question_ids':revised_random_targets,'frozen_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'manifest_path':str(path),'manifest_sha256':sha256(path),
             'ontology_path':str(ontpath),'ontology_sha256':sha256(ontpath),'audit_path':str(auditpath),'audit_sha256':sha256(auditpath),'audit_source_files':{str(f):sha256(f) for f in FILES},
             'n_scenes':len(audits),'n_questions':len(rows),'n_scoring_eligible':sum(q['scoring_eligible'] for q in rows),'n_excluded_primary_questions':len(excluded),
             'primary_exclusions':excluded,'n_source_proxy_eligible':sum(q['source_proxy_eligible'] for q in rows),'n_changed_answer_specs':len(changes),
             'task_counts':dict(collections.Counter(q['task'] for q in rows)),'condition_counts':dict(collections.Counter(q['condition'] for q in rows)),
             'split_scenes':dict(collections.Counter(s['split'] for s in scenes)),'validation':report,
             'important_limits':['All400 scenes actually visually inspected by independent assistant reviewers; zero local human reviews claimed.',
               'Main open action/object scores are verified-positive subset recall, not exhaustive accuracy, precision or F1. Unknown extra claims remain unresolved.',
               'Published source26 action negatives are only in source_answer_spec and keep proxy provenance; not promoted by a scene visual check.',
               'Images are physically reduced to longestedge378 after target marking, with original/actual hashes and dimensions recorded.',
               'Target-marked diagnosis reduces localization difficulty and is not native whole-image detection accuracy.',
               'This freeze was made before examining any candidate model answers to these questions.']}
    # Completion marker is written last; durable runner must not start on partial files.
    tmp=marker.with_suffix('.tmp');tmp.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');tmp.replace(marker)
    print(json.dumps({k:summary[k] for k in ['manifest_path','manifest_sha256','n_scenes','n_questions','n_scoring_eligible','n_excluded_primary_questions','task_counts','split_scenes']}))
if __name__=='__main__':main()
