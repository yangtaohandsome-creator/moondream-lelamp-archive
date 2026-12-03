#!/usr/bin/env python3
"""Deterministic, audit-visible scoring. No learned judge and no inferred negatives."""
from __future__ import annotations
import argparse, collections, hashlib, itertools, json, math, random, re, statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(s) for s in f if s.strip()]

def normalize(text):
    return re.sub(r'\s+', ' ', str(text).lower().replace('’', "'").replace('_', ' ')).strip()

def contains_phrase(text, phrase):
    return re.search(r'(?<!\w)' + re.escape(normalize(phrase)) + r'(?!\w)', text) is not None

def parse_labels(answer, ontology, namespace):
    """Bounded phrases in assertion clauses; never let a negated keyword earn credit.

    Conservative lexical extraction is intentionally not semantic equivalence. Clauses,
    negated/hedged labels, unmatched tokens and exact spans are retained for review.
    """
    raw = normalize(answer)
    abstained = any(contains_phrase(raw, p) for p in ontology['abstention_phrases'])
    positives, negatives, uncertain, evidence, unmatched = set(), set(), set(), [], []
    entries = [(label, alias) for label, aliases in ontology[namespace].items() for alias in aliases]
    entries.sort(key=lambda x: len(x[1]), reverse=True)
    clauses = re.split(r'[.;\n]|\bbut\b|\bhowever\b', raw)
    for clause in clauses:
        clause = clause.strip()
        if not clause: continue
        occupied = []
        matches = []
        for label, alias in entries:
            for m in re.finditer(r'(?<!\w)' + re.escape(normalize(alias)) + r'(?!\w)', clause):
                if any(m.start() < b and m.end() > a for a,b in occupied): continue
                # Scope within a clause is conservative: preceding negation, up to a
                # contrasting conjunction, negates the mention. Never match "not run".
                prefix = clause[:m.start()]
                previous_assertion = re.split(r'\band\s+(?:he|she|they|the person|a person|is|are)\b', prefix)[-1]
                negated = any(contains_phrase(previous_assertion, n) for n in ontology['negators'])
                hedged = any(contains_phrase(previous_assertion, h) for h in ontology['hedges'] + ontology['abstention_phrases'])
                bucket = negatives if negated else uncertain if hedged else positives
                bucket.add(label)
                occupied.append((m.start(),m.end()))
                matches.append((m.start(),m.end()))
                evidence.append({'label':label,'alias':alias,'clause':clause,
                                 'polarity':'negative' if negated else 'uncertain' if hedged else 'positive'})
        leftover = list(clause)
        for a,b in matches:
            leftover[a:b] = ' ' * (b-a)
        unmatched.append(''.join(leftover).strip())
    conflicts = positives & negatives
    positives -= conflicts
    negatives -= conflicts
    return {'positive':sorted(positives),'negative':sorted(negatives),'uncertain':sorted(uncertain),
            'conflicts':sorted(conflicts),'abstained':abstained,'evidence':evidence,
            'unmatched_text':unmatched,'parser':'frozen_bounded_phrase_v1'}

def label_ancestors(labels,ontology):
    """Only follow declared child->parent edges; never infer a child from a parent."""
    expanded=set(labels);pending=list(labels)
    while pending:
        child=pending.pop()
        for parent in ontology.get('hierarchy',{}).get(child,[]):
            if parent not in expanded:expanded.add(parent);pending.append(parent)
    return expanded

def parse_count(answer):
    s=normalize(answer)
    words={'zero':0,'one':1,'two':2,'three':3,'four':4,'five':5,'six':6,'seven':7,'eight':8,'nine':9,'ten':10,'eleven':11,'twelve':12}
    numbers=[int(x) for x in re.findall(r'(?<![\w.])-?\d+(?![\w.])',s)]
    numbers += [v for w,v in words.items() if contains_phrase(s,w)]
    # Multiple inconsistent counts must not be cherry-picked.
    return next(iter(set(numbers))) if len(set(numbers))==1 else None

def parse_binary(answer):
    s=normalize(answer).strip(' .!:')
    # Require a direct leading answer, not any occurrence of yes/no in a sentence.
    if re.match(r'^yes(?:\b|$)',s): return True
    if re.match(r'^no(?:\b|$)',s): return False
    return None

def iou(a,b):
    x1,y1=max(a[0],b[0]),max(a[1],b[1]); x2,y2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    union=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-inter
    return inter/union if union else 0.0

def verified(q):
    a=q.get('annotation',{})
    return a.get('audit_status')=='human_verified' and a.get('reviewer_type')=='human' and a.get('frame_verified') is True and bool(a.get('reviewer')) and bool(a.get('reviewed_at')) and bool(a.get('review_artifact'))

def visual_verified(q):
    a=q.get('annotation',{})
    return a.get('audit_status')=='visual_verified' and a.get('reviewer_type')=='assistant_visual' and a.get('frame_verified') is True and bool(a.get('reviewer')) and bool(a.get('reviewed_at')) and bool(a.get('review_artifact'))

def score_tier(q):
    return 'human_verified' if verified(q) else 'assistant_visual_verified' if visual_verified(q) else 'published_annotation_proxy'

def derived_input_tags(q):
    """Compute variant bins from frozen numeric geometry, preserving source bins.

    The transform manifest stores the correct transformed pixel height/box, but
    some categorical bins were copied from the source. Do not rewrite inputs or
    let a12px transformed person enter its source24px bin in analysis.
    """
    tags=dict(q.get('tags',{}))
    if q.get('suite')!='boundary' or not tags.get('paired_source_scene_id'):return tags
    height=tags.get('person_pixel_height')
    if isinstance(height,(int,float)):
        tags['source_person_pixel_height_bin']=tags.get('person_pixel_height_bin')
        tags['person_pixel_height_bin']='<16px' if height<16 else '16-31px' if height<32 else '32-63px' if height<64 else '64-127px' if height<128 else '>=128px'
    box=tags.get('input_bbox_xyxy');w=tags.get('input_width');h=tags.get('input_height')
    if box and w and h:
        ratio=max(0,box[2]-box[0])*max(0,box[3]-box[1])/(w*h)
        tags['source_person_area_bin']=tags.get('person_area_bin')
        tags['source_person_area_ratio']=tags.get('person_area_ratio')
        tags['person_area_ratio']=ratio
        tags['person_area_bin']='<=1%' if ratio<=.01 else '1-3%' if ratio<=.03 else '3-10%' if ratio<=.1 else '>10%'
    tags['geometry_bins_derived_from_frozen_numeric_measurements']=True
    return tags

def score_one(q, result, ontology):
    out={'question_id':q['question_id'],'scene_id':q['scene_id'],'source_group_id':q['source_group_id'],
         'split':q['split'],'suite':q['suite'],'condition':q['condition'],'task':q['task'],
         'tags':derived_input_tags(q),'config_id':result['config_id'],'status':result.get('status','ok'),
         'answer':result.get('answer',''),'annotation':q['annotation'],
         'score_tier':score_tier(q),
         'runtime_metrics':result.get('metrics',{}),'exact':None,'covered':False}
    if q['task']=='binary':
        out.update(expected=q['answer_spec']['expected'],
            predicate=q['answer_spec'].get('claim_label',q.get('tags',{}).get('predicate',q.get('tags',{}).get('predicate_id','unspecified'))),
            prediction=None,exact=0.0)
    if q['task']=='binary':
        out['expected']=q.get('answer_spec',{}).get('expected');out['predicate']=q.get('answer_spec',{}).get('claim_label',q.get('tags',{}).get('predicate','unspecified'))
    if q.get('scoring_eligible') is False:
        out['failure']=q.get('evaluation_exclusion_reason','independently_unresolved_annotation');out['scoring_eligible']=False;return out
    if q.get('annotation',{}).get('audit_status') in ('needs_review','rejected'):
        out['failure']='annotation_pending_or_rejected';out['scoring_eligible']=False;return out
    out['scoring_eligible']=True
    if out['status'] not in ('ok','success'):
        out['failure']=out['status']; return out
    spec=q['answer_spec']; answer=out['answer']; task=q['task']
    abstained=any(contains_phrase(normalize(answer),p) for p in ontology['abstention_phrases'])
    determinable=spec.get('determinable',True)
    out.update(abstained=abstained, determinable=determinable)
    if not determinable:
        out.update(correct_abstention=abstained, confident_claim=not abstained and bool(answer.strip()),exact=float(abstained),covered=not abstained)
        return out
    out['covered']=not abstained and bool(answer.strip())
    if task in ('action','objects'):
        ns=spec.get('ontology','actions' if task=='action' else 'objects')
        parsed=parse_labels(answer,ontology,ns); out['parsed']=parsed
        direct_pred=set(parsed['positive']); pred=label_ancestors(direct_pred,ontology) if ns=='actions' else direct_pred
        pos=set(spec.get('positive',[])); neg=set(spec.get('negative',[]))
        unknown=direct_pred-pos-neg
        if spec.get('exhaustive',False):
            neg |= set(ontology[ns])-pos
            unknown=set()
        tp,fp,fn=len(pred&pos),len(pred&neg),len(pos-pred)
        out.update(tp=tp,fp=fp,fn=fn,known_positive=sorted(pos),known_negative=sorted(neg),
                   predicted_positive=sorted(pred),direct_predicted_positive=sorted(direct_pred),hierarchy_implied_positive=sorted(pred-direct_pred),unknown_claims=sorted(unknown),
                   positive_recall=tp/len(pos) if pos else None,
                   explicit_negative_false_claims=sorted(pred&neg),
                   matched_negative_claims=sorted(set(parsed['negative'])&neg),
                   missed_positive=sorted(pos-pred),parse_conflict=bool(parsed['conflicts']))
        # A non-exhaustive annotation cannot certify that no extra hallucinations occurred.
        if spec.get('exhaustive',False): out['exact']=float(pred==pos and not parsed['conflicts'] and not abstained)
        if spec.get('absence_expected'):
            raw=normalize(answer)
            absence=bool(re.search(r'\bno (?:visible )?(?:people|persons?|humans?)\b|\bnobody (?:is )?(?:visible|present|shown|in (?:the|this))\b|\bno one (?:is )?(?:visible|present|shown|in (?:the|this))\b|\bunoccupied\b|\bempty (?:room|scene|area)\b|\b(?:people|persons?) are not visible\b',raw)) or raw.strip(' .') in ('nobody','no one','none')
            out['person_absence_claimed']=absence
            out['exact']=float(absence and not pred and not parsed['conflicts'])
            out['covered']=absence or out['covered']
        out['compatible_with_known_labels']=not fp and not parsed['conflicts'] and not fn
        coarse_only=sorted(label for label in pos-pred if set(ontology.get('hierarchy',{}).get(label,[])) & pred)
        out['coarse_parent_only']=coarse_only
        out['fine_grained_level']='precise' if not fn and not fp and pos else 'coarse_or_partial' if tp or coarse_only else 'wrong_or_abstained'
    elif task=='binary':
        pred=parse_binary(answer); out.update(expected=spec['expected'],
            predicate=spec.get('claim_label',q.get('tags',{}).get('predicate',q.get('tags',{}).get('predicate_id','unspecified'))),
            prediction=pred,exact=float(pred==spec['expected']) if pred is not None else 0.0,covered=pred is not None,unparsed_binary=pred is None and not abstained)
    elif task=='count':
        pred=parse_count(answer); out.update(prediction=pred,exact=float(pred==spec['expected_count']),
                                           absolute_error=abs(pred-spec['expected_count']) if pred is not None else None)
    elif task=='uncertainty':
        out['exact']=float(not abstained) # determinate uncertainty probes ask if evidence suffices
    elif task=='interaction':
        # Prompt asks for concise JSON triples. Do not infer person assignment from a
        # bag of words; malformed natural-language answers are explicitly unparsed.
        try:
            parsed=json.loads(answer)
            triples=parsed.get('triplets',[]) if isinstance(parsed,dict) else parsed
            predicted={tuple(normalize(x[k]) for k in ('person','action','object')) for x in triples}
            expected={tuple(normalize(x[k]) for k in ('person','action','object')) for x in spec['expected_triplets']}
            out.update(predicted_triplets=sorted(predicted),tp=len(predicted&expected),fp=len(predicted-expected),fn=len(expected-predicted))
            out['exact']=float(predicted==expected) if spec.get('exhaustive',False) else None
        except (ValueError,TypeError,KeyError):
            out.update(parse_error='structured_triplet_not_parseable',tp=0,fp=0,fn=len(spec['expected_triplets']),exact=0.0 if spec.get('exhaustive') else None)
    elif task=='localization':
        boxes=result.get('boxes',[])
        truth=spec['boxes']; pairs=sorted(((iou(a,b),i,j) for i,a in enumerate(boxes) for j,b in enumerate(truth)),reverse=True)
        used_p,used_t=set(),set(); matched=[]
        for score,i,j in pairs:
            if score>=spec.get('iou_threshold',0.5) and i not in used_p and j not in used_t:
                used_p.add(i);used_t.add(j);matched.append(score)
        out.update(tp=len(matched),fp=0 if spec.get('target_only') else len(boxes)-len(matched),fn=len(truth)-len(matched),matched_ious=matched,target_only=bool(spec.get('target_only')))
        out['exact']=float(len(matched)==len(truth)) if spec.get('target_only') else float(len(matched)==len(boxes)==len(truth))
    return out

def mean(values):
    xs=[x for x in values if x is not None]
    return sum(xs)/len(xs) if xs else None

def f1(tp,fp,fn):
    return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None

def bootstrap_groups(rows, metric='exact', repeats=2000, seed=20261106):
    groups=collections.defaultdict(list)
    for r in rows:
        if r.get(metric) is not None: groups[r['source_group_id']].append(r[metric])
    vals=[sum(v)/len(v) for v in groups.values()]
    if not vals: return {'estimate':None,'ci95':None,'n_source_groups':0}
    if len(vals)<2: return {'estimate':mean(vals),'ci95':None,'n_source_groups':len(vals),'warning':'one_source_group_no_interval'}
    rng=random.Random(seed)
    draws=sorted(mean(rng.choices(vals,k=len(vals))) for _ in range(repeats))
    return {'estimate':mean(vals),'ci95':[draws[int(.025*(repeats-1))],draws[int(.975*(repeats-1))]],
            'n_source_groups':len(vals),'bootstrap_repeats':repeats,'weighting':'equal_source_group_then_equal_question'}

def label_summary(rows):
    counts=collections.defaultdict(lambda:collections.Counter())
    for r in rows:
        pred=set(r.get('predicted_positive',[]))
        for label in r.get('known_positive',[]): counts[label]['tp' if label in pred else 'fn']+=1
        for label in r.get('known_negative',[]): counts[label]['fp' if label in pred else 'tn']+=1
    per={}
    for label,c in sorted(counts.items()):
        # Precision is identifiable only within the documented annotated/known states.
        per[label]={**c,'precision_known_states':c['tp']/(c['tp']+c['fp']) if c['tp']+c['fp'] else None,
                    'recall':c['tp']/(c['tp']+c['fn']) if c['tp']+c['fn'] else None,
                    'f1_known_states':f1(c['tp'],c['fp'],c['fn']),
                    'false_positive_rate_known_negatives':c['fp']/(c['fp']+c['tn']) if c['fp']+c['tn'] else None}
    # A label without negative trials has no credible precision estimate; do not
    # silently include it in an apparently complete macro-F1 leaderboard.
    eligible=[v['f1_known_states'] for v in per.values() if v.get('tn',0)+v.get('fp',0)>0 and v.get('tp',0)+v.get('fn',0)>0]
    return {'per_label':per,'macro_f1_known_states_with_positive_and_negative_trials':mean(eligible),
            'n_labels_with_both_states':len(eligible),'unknown_claim_count':sum(len(r.get('unknown_claims',[])) for r in rows)}

def binary_summary(rows):
    """Known-positive/known-negative action probes only, with abstentions explicit.

    macro_f1 is positive-class F1 averaged over predicates having both ground-truth
    states. It cannot be computed from positive-only open action/object questions.
    Abstention or runtime failure is a miss for its true class, never a true negative.
    """
    rows=[r for r in rows if r.get('task')=='binary' and r.get('scoring_eligible',True) and isinstance(r.get('expected'),bool)]
    by=collections.defaultdict(list)
    for r in rows:by[r.get('predicate',r.get('tags',{}).get('predicate','unspecified'))].append(r)
    per={}
    for predicate,rs in sorted(by.items()):
        tp=fp=tn=fn=un_pos=un_neg=errors=0
        for r in rs:
            expected=r['expected'];pred=r.get('prediction') if r.get('status') in ('ok','success') else None
            if r.get('status') not in ('ok','success'):errors+=1
            if pred is None:
                if expected:un_pos+=1
                else:un_neg+=1
            elif expected and pred:tp+=1
            elif expected and not pred:fn+=1
            elif not expected and pred:fp+=1
            else:tn+=1
        npos=tp+fn+un_pos;nneg=tn+fp+un_neg
        posf=f1(tp,fp,fn+un_pos)
        negf=f1(tn,fn,fp+un_neg)
        per[predicate]={'n':len(rs),'n_positive':npos,'n_negative':nneg,'n_source_groups':len({r['source_group_id'] for r in rs}),
            'tp':tp,'fp':fp,'tn':tn,'fn_answered':fn,'abstained_or_failed_positive':un_pos,'abstained_or_failed_negative':un_neg,'runtime_errors':errors,
            'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/npos if npos else None,'f1_positive':posf,
            'f1_negative':negf,'two_class_macro_f1':mean([posf,negf]),'fpr':fp/nneg if nneg else None,
            'fpr_answered_negatives':fp/(fp+tn) if fp+tn else None,'negative_recall':tn/nneg if nneg else None,
            'accuracy':(tp+tn)/len(rs) if rs else None,'coverage':(tp+fp+tn+fn)/len(rs) if rs else None,
            'unparsed_non_abstention_responses':sum(bool(r.get('unparsed_binary')) for r in rs),
            'explicit_abstention_responses':sum(bool(r.get('abstained')) for r in rs),
            'eligible_for_macro':npos>0 and nneg>0}
    eligible=[r for r in per.values() if r['eligible_for_macro']]
    return {'n_questions':len(rows),'n_source_groups':len({r['source_group_id'] for r in rows}),'per_predicate':per,
        'macro_f1':mean(r['f1_positive'] for r in eligible),'macro_f1_definition':'positive-class F1 equally averaged over audited predicates with both ground-truth states',
        'macro_f1_two_class':mean(r['two_class_macro_f1'] for r in eligible),'mean_fpr':mean(r['fpr'] for r in eligible),
        'max_fpr':max((r['fpr'] for r in eligible if r['fpr'] is not None),default=None),
        'coverage':mean(r.get('prediction') is not None and r.get('status') in ('ok','success') for r in rows),
        'accuracy':mean(r.get('exact') for r in rows),'n_macro_eligible_predicates':len(eligible),
        'limitations':'FPR over all known negatives must be read with coverage; abstentions/failures are not TN and cannot win by refusing every question. Sparse dev class counts remain underpowered.'}

def binary_group_bootstrap(rows,repeats=2000,seed=20261106,metric='macro_f1'):
    """Resample independent source groups, keeping all their correlated predicates."""
    relevant=[r for r in rows if r.get('task')=='binary' and r.get('scoring_eligible',True) and isinstance(r.get('expected'),bool)]
    groups=collections.defaultdict(list)
    for r in relevant:groups[r['source_group_id']].append(r)
    base=binary_summary(relevant);n=len(groups);keys=list(groups);rng=random.Random(seed);draws=[];invalid=0
    expected_predicates={p for p,m in base['per_predicate'].items() if m['eligible_for_macro']}
    if metric not in ('macro_f1','macro_f1_two_class'):raise ValueError('Unknown binary bootstrap metric')
    if n<2:return {'estimate':base[metric],'metric':metric,'ci95':None,'n_source_groups':n,'warning':'fewer_than_two_independent_groups'}
    for _ in range(repeats):
        sample=[r for key in rng.choices(keys,k=n) for r in groups[key]];stat=binary_summary(sample)
        present={p for p,m in stat['per_predicate'].items() if m['eligible_for_macro']}
        if present!=expected_predicates or stat[metric] is None:invalid+=1;continue
        draws.append(stat[metric])
    draws.sort()
    return {'estimate':base[metric],'metric':metric,'ci95':[draws[int(.025*(len(draws)-1))],draws[int(.975*(len(draws)-1))]] if draws else None,
        'n_source_groups':n,'bootstrap_repeats':repeats,'invalid_draws_missing_ground_truth_state':invalid,'valid_draws':len(draws),
        'warning':'Intervals conditional on draws containing both states for every original predicate; rare dev labels make this uncertain. No question or frame is resampled as an independent person.'}

def aggregate(rows,repeats=2000):
    result={}
    for config in sorted({r['config_id'] for r in rows}):
        cr=[r for r in rows if r['config_id']==config]
        tiers={}
        for tier in ('human_verified','assistant_visual_verified','published_annotation_proxy'):
            tr=[r for r in cr if r['score_tier']==tier]
            groups={}
            for key in ('task','suite','condition','split'):
                groups[key]={str(value):{'n':len(rs),'exact':bootstrap_groups(rs,repeats=repeats),'positive_recall':bootstrap_groups(rs,'positive_recall',repeats=repeats)}
                             for value in sorted({r[key] for r in tr})
                             for rs in [[r for r in tr if r[key]==value]]}
            for tag in ('person_area_bin','person_pixel_height_bin','occlusion','quality','action_family','target_visibility','temporal_mode','degradation'):
                values=sorted({str(r.get('tags',{}).get(tag)) for r in tr if r.get('tags',{}).get(tag) is not None})
                if values: groups[tag]={v:{'n':len(rs),'exact':bootstrap_groups(rs,repeats=repeats),'positive_recall':bootstrap_groups(rs,'positive_recall',repeats=repeats)} for v in values for rs in [[r for r in tr if str(r.get('tags',{}).get(tag))==v]]}
            tiers[tier]={'n_questions':len(tr),'n_scenes':len({r['scene_id'] for r in tr}),
                         'status_counts':dict(collections.Counter(r['status'] for r in tr)),
                         'exact':bootstrap_groups(tr,repeats=repeats),'positive_recall':bootstrap_groups(tr,'positive_recall',repeats=repeats),
                         'coverage':mean(r.get('covered',False) for r in tr),
                         'selective_exact':mean(r['exact'] for r in tr if r.get('covered')),
                         'correct_abstention_rate_undeterminable':mean(r.get('correct_abstention') for r in tr if r.get('determinable') is False),
                         'count_mae_parseable_only':mean(r.get('absolute_error') for r in tr),
                         'label_metrics':label_summary(tr),'binary_metrics':binary_summary(tr),'groups':groups}
        result[config]={'tiers':tiers,'headline_human':tiers['human_verified'],'headline_assistant_visual':tiers['assistant_visual_verified'],
                        'warning':'Human, assistant-visual, and unreviewed/source-only results stay separate; proxy rows never enter reviewed headlines.'}
    return result

def paired_comparisons(rows,repeats=2000):
    out=[]
    configs=sorted({r['config_id'] for r in rows})
    indexed={(r['config_id'],r['question_id'],r['score_tier']):r for r in rows}
    for a,b in itertools.combinations(configs,2):
        for tier in ('human_verified','assistant_visual_verified','published_annotation_proxy'):
            for metric in ('exact','positive_recall'):
                pairs=[]; cases={'a_only_correct':[],'b_only_correct':[],'both_wrong':[]}
                for (config,qid,row_tier),ra in indexed.items():
                    if config!=a or ra['score_tier']!=tier: continue
                    rb=indexed.get((b,qid,tier))
                    if not rb or rb['score_tier']!=tier or ra.get(metric) is None or rb.get(metric) is None:continue
                    pairs.append({'source_group_id':ra['source_group_id'],'difference':ra[metric]-rb[metric]})
                    if metric=='exact':
                        key='a_only_correct' if ra[metric]==1 and rb[metric]==0 else 'b_only_correct' if ra[metric]==0 and rb[metric]==1 else 'both_wrong' if ra[metric]==rb[metric]==0 else None
                        if key: cases[key].append(qid)
                out.append({'a':a,'b':b,'tier':tier,'metric':metric,'n_paired_questions':len(pairs),
                            'a_minus_b':bootstrap_groups(pairs,'difference',repeats=repeats),'cases':cases})
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--runs',nargs='+',required=True)
    p.add_argument('--ontology',default=str(HERE/'ontology.json'));p.add_argument('--out',required=True)
    p.add_argument('--bootstrap-repeats',type=int,default=2000)
    p.add_argument('--attempt-policy',choices=['strict','latest-chronological'],default='strict',help='Latest means last in declared input file/line order; never choose by score or success.')
    args=p.parse_args(); qs=read_jsonl(args.manifest);questions={q['question_id']:q for q in qs}
    ontology=json.loads(Path(args.ontology).read_text());scored=[];proxy_scored=[];seen={};skipped=[];attempts=[]
    manifest_hash=sha256(args.manifest)
    for file in args.runs:
        for line_number,r in enumerate(read_jsonl(file),1):
            key=(r['config_id'],r['question_id'])
            if key in seen and args.attempt_policy=='strict':
                raise ValueError(f'Duplicate run result {key}; use explicit --attempt-policy latest-chronological for resume attempts.')
            attempts.append({'config_id':key[0],'question_id':key[1],'file':str(Path(file).resolve()),'line':line_number,'sequence':len(attempts),'status':r.get('status'),'record_sha256':hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()})
            seen[key]=(r,len(attempts)-1)
    selected={idx for _,idx in seen.values()}
    for attempt in attempts:attempt['selected']=attempt['sequence'] in selected
    for r,idx in seen.values():
        if r['question_id'] not in questions:skipped.append(r['question_id']);continue
        if r.get('manifest_sha256') and r['manifest_sha256']!=manifest_hash:raise ValueError('Run uses different manifest hash')
        q=questions[r['question_id']]
        row=score_one(q,r,ontology);row['attempt_sequence']=idx;scored.append(row)
        if q.get('source_answer_spec') and q.get('source_proxy_eligible'):
            sq=json.loads(json.dumps(q));sq['answer_spec']=q['source_answer_spec'];sq['task']=q.get('source_task',q['task']);sq['scoring_eligible']=True
            sq['annotation']=q.get('source_annotation',q['annotation']).copy();sq['annotation'].update(audit_status='unreviewed',frame_verified=False,reviewer_type='none')
            pr=score_one(sq,r,ontology);pr.update(attempt_sequence=idx,answer_spec_type='published_source_proxy');proxy_scored.append(pr)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    with (out/'scored.jsonl').open('w') as f:
        for r in scored:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    with (out/'source_proxy.scored.jsonl').open('w') as f:
        for r in proxy_scored:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    with (out/'attempt_selection.jsonl').open('w') as f:
        for r in attempts:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    summary={'schema_version':'round2-evaluation-v2-hierarchy','manifest_sha256':manifest_hash,'ontology_sha256':sha256(args.ontology),
             'n_manifest_questions':len(qs),'n_scored_runs':len(scored),'n_source_proxy_scores':len(proxy_scored),'n_raw_attempts':len(attempts),'attempt_policy':args.attempt_policy,'attempt_order':'declared input files then JSONL line order; raw attempts preserved','unknown_question_ids':skipped,
             'configs':aggregate(scored+proxy_scored,args.bootstrap_repeats),'paired':paired_comparisons(scored+proxy_scored,args.bootstrap_repeats),
             'limitations':['Lexical extraction is conservative, not a semantic judge. Unmatched natural-language claims require review.',
                             'Declared fine action labels match only themselves or declared ancestors; coarse labels never establish finer actions. Direct unsupported fine claims remain visible in unknown_claims.',
                             'Published annotations are not silently upgraded to local visual verification.',
                             'Unknown/unannotated labels never become negative ground truth.',
                             'Confidence intervals resample independent source groups, not repeated questions or image variants.']}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'out':str(out),'n':len(scored),'manifest_sha256':manifest_hash}))
if __name__=='__main__':main()
