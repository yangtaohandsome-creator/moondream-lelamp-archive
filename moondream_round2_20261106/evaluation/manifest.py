#!/usr/bin/env python3
"""Validate questions, independent split groups, audit provenance, and freeze hashes."""
from __future__ import annotations
import argparse, collections, hashlib, json, re
from pathlib import Path
try:
    from .score import read_jsonl,sha256,verified,visual_verified,HERE
except ImportError:
    from score import read_jsonl,sha256,verified,visual_verified,HERE

TASKS={'action','interaction','objects','count','binary','uncertainty','localization'}
SUITES={'core','boundary','temporal','deployment'}
AUDITS={'unreviewed','human_verified','visual_verified','needs_review','rejected'}
LEVELS={'source_image','source_clip','manual_image','manual_frame','synthetic_verifiable'}

def validate(rows, ontology, require_core_targets=False, check_files=True, require_verified=False):
    errors=[];warnings=[];ids=set();groups=collections.defaultdict(set);scene_splits=collections.defaultdict(set)
    hashes=collections.defaultdict(set);scene_tags={};core=collections.defaultdict(set);counts=collections.Counter()
    required={'question_id','scene_id','source_group_id','split','suite','condition','image_path','image_sha256','question','task','answer_spec','annotation'}
    for i,q in enumerate(rows,1):
        at=f'line {i} ({q.get("question_id","?")})'
        def err(s):errors.append(f'{at}: {s}')
        missing=required-set(q)
        if missing:err('missing '+','.join(sorted(missing)));continue
        if q['question_id'] in ids:err('duplicate question_id')
        ids.add(q['question_id'])
        if q['split'] not in ('dev','test'):err('split must be dev/test')
        if q['suite'] not in SUITES:err('unknown suite')
        if q['task'] not in TASKS:err('unknown task')
        if not isinstance(q['question'],str) or not q['question'].strip():err('empty question')
        if re.search(r'[\u4e00-\u9fff]',q['question']):err('main questions must be English')
        groups[q['source_group_id']].add(q['split']);scene_splits[q['scene_id']].add(q['split'])
        if q['suite']=='core':core[q['split']].add(q['scene_id'])
        if q.get('image_sha256'):hashes[q['image_sha256']].add(q['split'])
        else:err('image hash required')
        path=Path(q['image_path'])
        if not path.is_absolute():err('image_path must be absolute')
        if check_files:
            if not path.is_file():err('image is missing')
            elif q.get('image_sha256')!=sha256(path):err('image hash mismatch')
        a=q['annotation'];s=q['answer_spec'];task=q['task'];counts[a.get('audit_status','missing')]+=1
        if a.get('level') not in LEVELS:err('unknown/missing annotation level')
        if a.get('audit_status') not in AUDITS:err('unknown/missing audit_status')
        if not a.get('source_annotation'):err('source_annotation provenance required')
        if a.get('audit_status')=='human_verified' and not verified(q):err('human_verified requires frame_verified=true, reviewer and reviewed_at')
        if a.get('audit_status')=='human_verified' and not a.get('review_artifact'):err('human_verified requires traceable review_artifact')
        if a.get('audit_status')=='visual_verified' and not visual_verified(q):err('visual_verified requires assistant_visual reviewer type, frame_verified, reviewer, time and artifact')
        if a.get('audit_status')=='rejected':err('rejected annotation cannot be in frozen manifest')
        if a.get('level')=='source_clip' and q.get('tags',{}).get('temporal_mode','single_frame')=='single_frame' and not a.get('frame_verified'):
            err('clip label cannot be used as unverified frame truth')
        if not (verified(q) or visual_verified(q)):warnings.append(f'{at}: no locally verified frame/image truth; proxy score only')
        if require_verified and not (verified(q) or visual_verified(q)):err('verification required for this freeze')
        if s.get('determinable') not in (True,False):err('explicit determinable boolean required')
        if task in ('action','objects'):
            ns=s.get('ontology')
            if ns not in ('actions','objects'):err('explicit ontology namespace required');continue
            pos=set(s.get('positive',[]));neg=set(s.get('negative',[]));unk=set(s.get('unknown',[]))
            if pos&neg or pos&unk or neg&unk:err('positive/negative/unknown label sets overlap')
            unknown=(pos|neg|unk)-set(ontology[ns])
            if unknown:err('labels outside frozen ontology: '+','.join(sorted(unknown)))
            if not isinstance(s.get('exhaustive'),bool):err('explicit exhaustive boolean required')
            if neg and not s.get('negative_evidence'):err('negative labels require evidence (explicit source zeros or visual verification), never absence of annotation')
        if task=='binary' and not isinstance(s.get('expected'),bool):err('binary expected must be boolean')
        if task=='count' and (not isinstance(s.get('expected_count'),int) or s['expected_count']<0):err('count must be nonnegative integer')
        if task=='interaction' and 'expected_triplets' not in s:err('expected_triplets required')
        if task=='localization' and not isinstance(s.get('boxes'),list):err('boxes required')
        if q['suite']=='boundary' and not q.get('variant_of_scene_id'):err('boundary variant must identify source scene; do not inflate independent n')
        if q['suite']=='temporal' and not q.get('tags',{}).get('temporal_mode'):err('temporal_mode required')
    for g,ss in groups.items():
        if len(ss)>1:errors.append(f'source group crosses split: {g}')
    for g,ss in scene_splits.items():
        if len(ss)>1:errors.append(f'scene crosses split: {g}')
    for h,ss in hashes.items():
        if len(ss)>1:errors.append(f'identical input image hash crosses split: {h}')
    if require_core_targets:
        if len(core['dev'])!=80 or len(core['test'])!=320:errors.append(f'core scene quota must be dev80/test320, got {len(core["dev"])}/{len(core["test"])}')
        n=sum(q['suite']=='core' for q in rows)
        if n!=1200:errors.append(f'core question quota expected1200, got{n}; record justified protocol amendment rather than silently underfill')
    return {'ok':not errors,'n_questions':len(rows),'n_unique_scenes':len(scene_splits),'n_source_groups':len(groups),
            'core_dev_scenes':len(core['dev']),'core_test_scenes':len(core['test']),'audit_counts':dict(counts),
            'errors':errors,'warnings':warnings}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest');p.add_argument('--ontology',default=str(HERE/'ontology.json'))
    p.add_argument('--require-core-targets',action='store_true');p.add_argument('--require-verified',action='store_true')
    p.add_argument('--no-file-check',action='store_true');p.add_argument('--out')
    a=p.parse_args();rows=read_jsonl(a.manifest);ont=json.loads(Path(a.ontology).read_text())
    result=validate(rows,ont,a.require_core_targets,not a.no_file_check,a.require_verified)
    result.update(manifest_sha256=sha256(a.manifest),ontology_sha256=sha256(a.ontology))
    if a.out:Path(a.out).write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='warnings'},indent=2,ensure_ascii=False))
    raise SystemExit(0 if result['ok'] else 2)
if __name__=='__main__':main()
