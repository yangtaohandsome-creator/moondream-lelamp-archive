"""Frozen same-prompt red-cue removal pairs, with separate attribution scoring.

All 80 sources come from the pre-existing boundary freeze; no model answer is
used to select examples or truth. This supplement never edits an older freeze.
"""
import argparse
import copy
import hashlib
import html
import json
import math
from pathlib import Path
import statistics
import time

HERE = Path(__file__).resolve().parent
DATA = Path('/media/yangyue/新加卷/moondream_round2_20261106')
GLOBAL_PROMPT = ('Describe the visible actions people are performing in this image. '
                 'Use short English action phrases. Do not infer actions that are not visible. '
                 'If unclear, say unclear.')
GROUNDED_PROMPT = ('List up to 5 visible people and their visible actions. For each person give a '
                   'bounding box [x1,y1,x2,y2] normalized to 0..1 and short English action phrases. '
                   'Return only JSON with this structure: {"people":[{"box":[0.1,0.2,0.3,0.9],'
                   '"actions":["standing"]}]}. If actions are unclear use ["unclear"].')


def read(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()] if Path(path).exists() else []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(path)


def prepare():
    from PIL import Image
    from dataset_sources.build_extended_suites import draw_target
    from evaluation.manifest import validate
    stamp = HERE/'frozen/cue_ablation.freeze.json'
    manifest = HERE/'frozen/cue_ablation.questions.jsonl'
    if stamp.exists():
        freeze = read(stamp)
        assert freeze['manifest_sha256'] == sha(manifest), 'Existing cue freeze changed'
        assert freeze['ontology_sha256'] == sha(freeze['ontology_path'])
        for q in rows(manifest):
            assert q['image_sha256'] == sha(q['image_path']), q['question_id']
        return freeze
    boundary = HERE/'frozen/boundary.questions.jsonl'
    old = read(HERE/'frozen/boundary.freeze.json')
    assert old['manifest_sha256'] == sha(boundary)
    sources = [q for q in rows(boundary) if q['condition'] == 'full_378']
    assert len(sources) == 80 and len({q['scene_id'] for q in sources}) == 80
    output = []; pixel_checks = []
    for source in sources:
        marked = Image.open(source['image_path']).convert('RGB')
        original = Path(source['tags']['source_image_path'])
        assert sha(original) == source['tags']['source_image_sha256']
        # Start from the original pixels: erasing a border would leave holes or
        # synthetic inpainting over a tiny person's body and confound the pair.
        clean = Image.open(original).convert('RGB').resize(marked.size, Image.Resampling.LANCZOS)
        bbox = source['tags']['input_bbox_xyxy']
        reconstructed = draw_target(clean, bbox)
        assert reconstructed.size == marked.size and reconstructed.tobytes() == marked.tobytes(), source['scene_id']
        clean_path = DATA/'inputs/cue_ablation'/f"{source['scene_id']}__clean_378.png"
        clean_path.parent.mkdir(parents=True, exist_ok=True)
        clean.save(clean_path)
        normalized = [bbox[0]/clean.width, bbox[1]/clean.height, bbox[2]/clean.width, bbox[3]/clean.height]
        pixel_checks.append(dict(scene_id=source['scene_id'],source_sha256=sha(original),
            reconstructed_marked_pixels_identical=True,dimensions=list(clean.size),
            marked_sha256=sha(source['image_path']),unmarked_sha256=sha(clean_path)))
        for mode, prompt, cap in [('global',GLOBAL_PROMPT,48),('grounded',GROUNDED_PROMPT,192)]:
            for cue, path in [('marked',Path(source['image_path'])),('unmarked',clean_path)]:
                q = copy.deepcopy(source)
                q.update(question_id=f"{source['scene_id']}__cue_ablation__{cue}__{mode}",
                    suite='boundary',condition='cue_'+cue,task='action',question=prompt,
                    image_path=str(path),image_sha256=sha(path),max_tokens=cap)
                q['tags'].update(supplement='cue_ablation',cue=cue,probe_mode=mode,
                    target_marked_diagnostic=cue=='marked',same_prompt_with_and_without_cue=True,
                    target_normalized_box=normalized,attribution_iou_threshold=.5,
                    source_boundary_question_id=source['question_id'],
                    output_schema='person_box_actions_v1' if mode=='grounded' else 'free_action_phrases',
                    cue_rendering_description='red target A' if cue=='marked' else 'none; original pixels restored from source',
                    person_area_ratio=(bbox[2]-bbox[0])*(bbox[3]-bbox[1])/(clean.width*clean.height))
                q['annotation'].update(scoring_scope='known target action mention without attribution' if mode=='global'
                    else 'known target IoU>=0.5 AND actions attached to that matched person; nonexhaustive positives only',
                    visibility_change='Only the exact rendered red border/A label differs; no crop, blur or new truth')
                output.append(q)
    ontology_path = Path(old['ontology_path'])
    validation = validate(output, read(ontology_path), check_files=True, require_verified=True)
    assert validation['ok'], validation
    manifest.write_text(''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in output))
    checks = HERE/'dataset_sources/cue_ablation.pixel_checks.json'
    save(checks,pixel_checks)
    freeze = dict(status='frozen',at=time.time(),manifest_path=str(manifest),manifest_sha256=sha(manifest),
        ontology_path=str(ontology_path),ontology_sha256=sha(ontology_path),validation=validation,
        source_boundary_manifest_sha256=sha(boundary),n_source_scenes=80,
        n_dev_sources=sum(q['split']=='dev' for q in sources),n_test_sources=sum(q['split']=='test' for q in sources),
        conditions=['cue_marked','cue_unmarked'],probe_modes=['global','grounded'],
        max_tokens_by_probe=dict(global_action_phrases=48,grounded_person_json=192),
        pixel_checks_path=str(checks),pixel_checks_sha256=sha(checks),
        generator_path=str(Path(__file__)),generator_sha256=sha(__file__),
        user_authorization='对于红框题目，应该也做一下取消红框的对比，看看没有红框模型还能不能认出来。',
        scheduled='Before temporal main suite, under the same serial heavy.lock; no active worker restart',
        caveats=['80 paired sources, not320 independent images; same people/dev-test split as prior freeze',
            'Global action mention cannot establish which person performed it',
            'Grounded JSON separates schema compliance, selected-target IoU hit and action recall',
            'Only selected known target is scored; no exhaustive all-person precision claim',
            'Up to5 output people/192-token cap is a separate diagnostic, not the48-token main table',
            'Model-free pixels/labels frozen before any supplement inference; prior freezes and results unchanged'])
    save(stamp,freeze)
    return freeze


def parse_people(answer):
    """Accept surrounding prose/fences, never repair boxes or rescale pixel units."""
    decoder = json.JSONDecoder()
    for pos, char in enumerate(answer):
        if char != '{':
            continue
        try:
            value, _ = decoder.raw_decode(answer[pos:])
        except (ValueError, TypeError):
            continue
        if not isinstance(value,dict) or not isinstance(value.get('people'),list):
            continue
        people = []
        for person in value['people']:
            if not isinstance(person,dict):return False, []
            box = person.get('box'); actions = person.get('actions')
            if (not isinstance(box,list) or len(box)!=4 or
                any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or not 0<=x<=1 for x in box) or
                box[0]>=box[2] or box[1]>=box[3]):return False, []
            if isinstance(actions,list) and all(isinstance(a,str) for a in actions):
                actions = '; '.join(actions)
            if not isinstance(actions,str):return False, []
            people.append(dict(box=box,actions=actions))
        return True, people
    return False, []


def score_question(q, run, ontology):
    from evaluation.score import parse_labels, label_ancestors, iou
    tags = q['tags']; known = set(q['answer_spec']['positive'])
    result = dict(question_id=q['question_id'],config_id=run['config_id'],scene_id=q['scene_id'],
        source_group_id=q['source_group_id'],split=q['split'],cue=tags['cue'],probe_mode=tags['probe_mode'],
        status=run.get('status'),answer=run.get('answer',''),known_labels=sorted(known),
        recall=0.0,format_ok=False,target_hit=False,best_iou=0.0,
        fresh=run.get('fresh'),outer_client_e2e_s=run.get('outer_client_e2e_s'),
        truncated=run.get('metrics',{}).get('truncated',False))
    if run.get('status') != 'ok':return result
    if tags['probe_mode']=='global':
        text=run.get('answer','');result['format_ok']=True
    else:
        valid, people=parse_people(run.get('answer',''));result['format_ok']=valid
        if not valid:return result
        matched=max(people,key=lambda p:iou(p['box'],tags['target_normalized_box']),default=None)
        if matched is None:return result
        result['best_iou']=iou(matched['box'],tags['target_normalized_box'])
        result['target_hit']=result['best_iou']>=.5
        if not result['target_hit']:return result
        # Only actions attached to the matched box count, even if another person
        # elsewhere in JSON states every correct keyword.
        text=matched['actions']
    predicted=label_ancestors(parse_labels(text,ontology,'actions')['positive'],ontology)
    result['predicted_positive']=sorted(predicted)
    result['recall']=len(known & predicted)/len(known) if known else None
    return result


def build_report(root=HERE):
    from evaluation.score import bootstrap_groups
    root=Path(root);results=root/'results'
    freeze=read(root/'frozen/cue_ablation.freeze.json',{})
    qs=rows(root/'frozen/cue_ablation.questions.jsonl')
    matrix=read(results/'runtime_matrix.json',{'runnable':[]})
    configs=[c['id'] for c in matrix['runnable']]
    latest={(r['config_id'],r['question_id']):r for r in rows(results/'cue_ablation_runs.jsonl')
            if r.get('manifest_sha256')==freeze.get('manifest_sha256')}
    expected={(c,q['question_id']) for c in configs for q in qs}
    missing=expected-set(latest)
    scored=[score_question(q,latest[c,q['question_id']],read(freeze['ontology_path']))
            for c in configs for q in qs if (c,q['question_id']) in latest]
    (results/'cue_ablation_scored.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in scored))
    summaries=[];paired=[]
    for config in configs:
        for mode in ('global','grounded'):
            bycue={}
            for cue in ('marked','unmarked'):
                subset=[x for x in scored if x['config_id']==config and x['split']=='test' and x['probe_mode']==mode and x['cue']==cue]
                bycue[cue]={x['scene_id']:x for x in subset}
                n=len(subset)
                summaries.append(dict(config_id=config,probe_mode=mode,cue=cue,n_test_observed=n,n_test_expected=64,
                    format_rate=statistics.mean(x['format_ok'] for x in subset) if n else None,
                    target_hit_rate=statistics.mean(x['target_hit'] for x in subset) if n and mode=='grounded' else None,
                    known_target_action_recall=statistics.mean(x['recall'] for x in subset if x['recall'] is not None) if n else None,
                    n_truncated=sum(x['truncated'] for x in subset)))
            common=set(bycue['marked'])&set(bycue['unmarked'])
            pairs=[dict(source_group_id=bycue['marked'][s]['source_group_id'],
                        delta=bycue['unmarked'][s]['recall']-bycue['marked'][s]['recall']) for s in common
                   if bycue['marked'][s]['recall'] is not None and bycue['unmarked'][s]['recall'] is not None]
            paired.append(dict(config_id=config,probe_mode=mode,n_test_pairs=len(pairs),n_test_expected=64,
                unmarked_minus_marked=bootstrap_groups(pairs,'delta',repeats=2000) if pairs else None))
    retry_errors=sum(r.get('status')=='error' for k,r in latest.items() if k in expected)
    complete=bool(qs) and not missing and not retry_errors
    summary=dict(complete=complete,at=time.time(),n_expected=len(expected),n_observed=len(set(latest)&expected),
        n_missing=len(missing),n_retry_errors=retry_errors,summaries=summaries,paired=paired,
        freeze_sha256=sha(root/'frozen/cue_ablation.freeze.json') if freeze else None,
        interpretation='Global recall=known target action mentioned anywhere; grounded recall=IoU>=.5 matched target action only. Not exhaustive accuracy.')
    save(results/'cue_ablation_summary.json',summary)
    from report_analysis import table, NAMES
    def pct(value):return '—' if value is None else f'{100*value:.1f}%'
    visible=[x for x in summaries if x['n_test_observed']]
    body='<h2>新增：同图红框与无框对照</h2><p>80个原有场景（16开发、64测试），两种提示各测有框与无框，共320题/配置。两侧分辨率、提问、解码和输出上限相同；无框图从原始照片重建，不用涂抹修补。不是320个独立场景。</p>'
    body+='<p>全景问答只表示目标动作是否被提到，不能证明认对了人；结构化组要求输出人物框与动作，并仅给IoU≥0.5匹配到目标人物的动作计分，格式失败、目标未找到与动作错误分列。结构化组192-token上限独立于主横评48-token组。新增结果不会混入原有核心排名。</p>'
    body+=f'<p>当前已尝试{summary["n_observed"]}/{summary["n_expected"]}。'+('全部已尝试。' if complete else '尚未完成，不提前得出红框收益结论。')+'</p>'
    if visible:
        body+=table(['配置','探针','有框/无框','测试已测/64','格式有效率','目标框命中率','已知目标动作召回','截断数'],
            [[NAMES.get(x['config_id'],x['config_id']),x['probe_mode'],x['cue'],x['n_test_observed'],pct(x['format_rate']),pct(x['target_hit_rate']),pct(x['known_target_action_recall']),x['n_truncated']] for x in visible])
    body+='<p><a href="frozen/cue_ablation.freeze.json">新增冻结协议</a> · <a href="results/cue_ablation_summary.json">成对差值、置信区间与完整汇总</a> · <a href="sample_gallery/gallery.html">典型样本与红框/无框图片</a></p>'
    return summary, body


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    if args.prepare:print(json.dumps(prepare()['validation'],ensure_ascii=False))
    else:print(json.dumps(build_report()[0],ensure_ascii=False))


if __name__=='__main__':main()
