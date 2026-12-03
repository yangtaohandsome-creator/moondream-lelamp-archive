"""Fixed independent-frame union baseline, separate from ordered image montage.

This deliberately does not invent identity tracking or temporal direction from a
bag of whole-scene actions. All five fresh frame costs count toward one clip.
"""
import hashlib
import json
from pathlib import Path

from evaluation.score import parse_labels, bootstrap_groups


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fuse(group, results, ontology):
    ordered=sorted(group,key=lambda q:q['tags']['frame_index'])
    if [q['tags']['frame_index'] for q in ordered] != list(range(5)):
        raise ValueError('Fusion requires exactly five separately indexed frames')
    pred=set();costs=[];timestamps=[];statuses=[];fresh=[];evidence=[]
    for q in ordered:
        r=results.get(q['question_id'])
        statuses.append(r.get('status') if r else 'missing')
        if not r or r.get('status')!='ok':continue
        parsed=parse_labels(r.get('answer',''),ontology,'actions')
        pred.update(parsed['positive'])
        evidence.append(dict(question_id=q['question_id'],positive=parsed['positive'],answer=r.get('answer','')))
        value=r.get('outer_client_e2e_s')
        if value is not None:costs.append(value)
        fresh.append(r.get('fresh') is True)
        timestamps.append(q['tags']['frame_timestamp_s'])
    return dict(predicted_positive=sorted(pred),statuses=statuses,all_five_success=len(statuses)==5 and all(x=='ok' for x in statuses),
        total_five_frame_compute_s=sum(costs) if len(costs)==5 and all(fresh) else None,
        every_frame_reencoded=len(fresh)==5 and all(fresh),timestamps_s=timestamps,evidence=evidence,
        rule='Union of asserted action labels across five independently decoded images; no identity/order/direction inference')


def build(here):
    here=Path(here);folder=here/'results';freeze_path=here/'frozen/temporal.freeze.json'
    if not freeze_path.exists():return {'ready':False,'reason':'temporal freeze absent'}
    frozen=json.loads(freeze_path.read_text())
    manifest=Path(frozen['manifest_path']);ground=Path(frozen['sequence_ground_truth_path']);ontology=Path(frozen['ontology_path'])
    for path,key in [(manifest,'manifest_sha256'),(ground,'sequence_ground_truth_sha256'),(ontology,'ontology_sha256')]:
        if sha(path)!=frozen[key]:raise ValueError('Frozen temporal input hash differs: '+str(path))
    ont=json.loads(ontology.read_text());groups={}
    for q in rows(manifest):
        if q.get('tags',{}).get('for_fixed_fusion') is True:
            groups.setdefault(q['tags']['fusion_group_id'],[]).append(q)
    gt={g['fusion_group_id']:g for g in rows(ground)}
    matrix=json.loads((folder/'runtime_matrix.json').read_text());configs=[c['id'] for c in matrix['runnable']]
    latest={}
    for r in rows(folder/'temporal_runs.jsonl'):
        if r.get('manifest_sha256')==frozen['manifest_sha256']:latest[(r['config_id'],r['question_id'])]=r
    output=[]
    for c in configs:
        for gid,qs in groups.items():
            rs={q['question_id']:latest[(c,q['question_id'])] for q in qs if (c,q['question_id']) in latest}
            result=fuse(qs,rs,ont);g=gt[gid];truth=set(g['sequence_ground_truth']['positive'])
            result.update(config_id=c,source_group_id=g['source_group_id'],scene_id=g['scene_id'],video_id=g['video_id'],split=g['split'],
                known_positive=sorted(truth),positive_recall=len(truth & set(result['predicted_positive']))/len(truth) if truth and result['all_five_success'] else None,
                unknown_claims=sorted(set(result['predicted_positive'])-truth),manifest_sha256=frozen['manifest_sha256'])
            output.append(result)
    with (folder/'temporal_fusion_runs.jsonl').open('w') as f:
        for r in output:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    summary={'ready':True,'complete':all(r['all_five_success'] for r in output) and len(output)==len(groups)*len(configs),
        'n_primary_videos':len(groups),'n_expected_config_clips':len(groups)*len(configs),'n_complete_config_clips':sum(r['all_five_success'] for r in output),
        'configs':{},'limitations':['Union only tests retention of verified sequence actions; unknown extra labels are not certified hallucinations.',
            'No identity tracking: sitting and standing by two people cannot establish one person standing up.',
            'Five complete encodings/generations are summed. Clip compute is not single-new-frame latency or first-action detection delay.',
            'Ordered montage is scored separately; neither route is native video inference.']}
    for c in configs:
        rs=[r for r in output if r['config_id']==c and r['split']=='test'];cost=sorted(r['total_five_frame_compute_s'] for r in rs if r['total_five_frame_compute_s'] is not None)
        summary['configs'][c]=dict(verified_sequence_action_recall=bootstrap_groups(rs,'positive_recall',repeats=2000),
            n_test_clips=len(rs),n_complete_test_clips=sum(r['all_five_success'] for r in rs),median_five_frame_compute_s=cost[len(cost)//2] if cost else None)
    (folder/'temporal_fusion_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    return summary


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',default=str(Path(__file__).resolve().parent));args=p.parse_args()
    result=build(args.root);print(json.dumps({k:v for k,v in result.items() if k!='configs'},ensure_ascii=False))
