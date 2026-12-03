"""Count frozen, independently grouped data coverage; never inspect model outputs."""
import collections,json,pathlib
from build_extended_suites import labels,read,HERE,ROOT,sha

FAMILIES={
 'stretch':['stretch'],'raise_hand':['raise_hand'],'rub_eyes':['rub_eyes'],
 'touch_head_or_fix_hair':['touch_head','fix_hair'],
 'talk_on_phone':['talk_on_phone'],'use_phone_in_hand':['use_phone'],
 'work_on_computer':['work_on_computer'],'drink':['drink'],
 'sit_stand_transitions':['sit_down','stand_up','sit_up'],
 'bend':['bend'],'walk_or_run':['walk','run'],'exercise':['exercise'],
 'dress_or_undress':['dress','undress','put_on_jacket','take_off_jacket'],
}
SOURCE_TARGET={'Someone is undressing':'undress','Someone is dressing':'dress',
 'Someone is standing up from somewhere':'stand_up','Someone is going from standing to sitting':'sit_down',
 'Someone is running somewhere':'run','rub_eyes':'rub_eyes','stretch':'stretch'}

def coverage():
    core=read(ROOT/'frozen/core.questions.jsonl');temporal=read(ROOT/'frozen/temporal.questions.jsonl')
    cohorts={'core_image_groups':[q for q in core if q['task']=='action' and q['answer_spec'].get('determinable')],
        'primary_100_subject_groups':[q for q in temporal if q['condition']=='ordered_montage5_total_378' and q['tags']['cohort']=='primary_100'],
        'special_supplement_subject_groups':[q for q in temporal if q['condition']=='ordered_montage5_total_378' and q['tags']['cohort']=='special_supplement']}
    report={'families':{},'cohort_scopes':{'core_image_groups':'COCO image source groups; cross-photo person identity unknown, not a count of independently identified people',
        'primary_100_subject_groups':'100 different Charades subject IDs, one selected clip per subject',
        'special_supplement_subject_groups':'Supplementary Charades subject IDs; repeated actor/room and overlap with primary are merged within group'},
        'limitations':['Positive coverage is nonexhaustive visual-label recall coverage, not an action-complete negative list',
            'Unknown/unclear source actions never become negatives',
            'Sports labels do not count as stretch, eye-rubbing or generic exercise',
            'Sequence negative candidates apply only to the reviewed sampled frames, not the whole raw video',
            'Source text matches are candidate retrieval, never positive truth',
            'Predicate negatives test exact hand/object/posture claims, not all broader action meanings'],
        'sources':{'core_manifest_sha256':sha(ROOT/'frozen/core.questions.jsonl'),'temporal_manifest_sha256':sha(ROOT/'frozen/temporal.questions.jsonl')}}
    negative_candidates=[]
    for name,cohort in [('review_charades/audits_root.json','primary_100_subject_groups'),('review_charades/audits_eval.json','primary_100_subject_groups'),('special_visual_audit.json','special_supplement_subject_groups')]:
        scenes=read(HERE/('temporal.downloaded.jsonl' if cohort.startswith('primary') else 'special_frames.downloaded.jsonl'));lookup={s['video_id']:s for s in scenes}
        for a in json.load(open(HERE/name)):
            target=SOURCE_TARGET.get(a['selection_action'])
            if a.get('sequence_target_visible') is False and target:
                s=lookup[a['video_id']];negative_candidates.append(dict(cohort=cohort,video_id=s['video_id'],source_group_id=s['source_group_id'],
                    action=target,review_artifact=a['review_artifact'],notes=a['notes'],
                    status='explicit visual negative candidate for sampled window; not a frozen closed negative question'))
    for family,acts in FAMILIES.items():
        row={'canonical_actions':acts,'cohorts':{}}
        for cohort,questions in cohorts.items():
            groups={q['source_group_id'] for q in questions if set(q['answer_spec'].get('positive',[]))&set(acts)}
            vids={q.get('tags',{}).get('video_id') for q in questions if set(q['answer_spec'].get('positive',[]))&set(acts)}-{None}
            negatives={c['source_group_id'] for c in negative_candidates if c['cohort']==cohort and c['action'] in acts}
            row['cohorts'][cohort]=dict(positive_source_groups=len(groups),positive_source_group_ids=sorted(groups),
                positive_clips=len(vids) if vids else None,reviewed_negative_candidate_groups=len(negatives),
                frozen_closed_negative_questions=0,gap_to_20_positive=max(0,20-len(groups)),
                gap_to_20_scored_action_negatives=20)
        temporal_groups={q['source_group_id'] for cohort,qs in cohorts.items() if cohort!='core_image_groups' for q in qs if set(q['answer_spec'].get('positive',[]))&set(acts)}
        row['temporal_combined_unique_subjects']=len(temporal_groups)
        row['temporal_combined_gap_to_20_positives']=max(0,20-len(temporal_groups))
        report['families'][family]=row
    report['explicit_negative_candidates']=negative_candidates
    predicates=read(HERE/'questions.predicates.proposed.jsonl');pred={}
    for name in sorted({q['tags']['predicate'] for q in predicates}):
        qq=[q for q in predicates if q['tags']['predicate']==name];pos=[q for q in qq if q['answer_spec']['expected']];neg=[q for q in qq if not q['answer_spec']['expected']]
        pred[name]=dict(positive_questions=len(pos),negative_questions=len(neg),positive_source_groups=len({q['source_group_id'] for q in pos}),
            negative_source_groups=len({q['source_group_id'] for q in neg}),positive_images=len({q['scene_id'] for q in pos}),negative_images=len({q['scene_id'] for q in neg}),
            scope='Exact frozen body/object-position predicate, not an exhaustive broader action negative')
    report['scored_closed_predicates']=pred
    report['known_errata_path']=str(HERE/'core.errata.json')
    report['qb52_special_video_ids']=[s['video_id'] for s in read(HERE/'special_frames.downloaded.jsonl') if s['subject']=='QB52']
    (HERE/'DATA_COVERAGE_AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    lines=['第二轮冻结题库覆盖审计（不读取任何模型答案）','',
        'Core的独立单位是COCO源照片，不是已识别跨照片人物；Charades用subject合组。',
        '以下阳性是冻结的可见动作标签覆盖；unknown不转阴性。动作序列阴性候选未自动变闭集评分题。','',
        '动作 | Core源照片组 | 主100主体 | 补充主体(与主组可能重合) | 时序合并主体 | 距20阳性缺口']
    for family,r in report['families'].items():
        c=r['cohorts'];lines.append(f"{family} | {c['core_image_groups']['positive_source_groups']} | {c['primary_100_subject_groups']['positive_source_groups']} | {c['special_supplement_subject_groups']['positive_source_groups']} | {r['temporal_combined_unique_subjects']} | {r['temporal_combined_gap_to_20_positives']}")
    lines += ['', '闭集视觉谓词（独立于宽泛动作，不把这些阴性转成stretch等动作阴性）：']
    for name,p in pred.items():lines.append(f"{name}: {p['positive_questions']}阳/{p['negative_questions']}阴；独立源组{p['positive_source_groups']}阳/{p['negative_source_groups']}阴")
    lines += ['', '严格20阳+20难阴并未对所有优先细动作达到；尤其揉眼、伸展、运动、穿脱细类的闭集阴性仍不足，必须据实报告，不能凭source0、未标或重复QB52补足。',
        '当前已显式审成False的序列negative候选有 '+str(len(negative_candidates))+' 个；仅对应所审采样窗口，未自动用于整段动作误报/小时评分。',
        'source clip原始标签可错；有core.errata.json保留独立源图复核纠错，现有core冻结不改。']
    (HERE/'DATA_COVERAGE_AUDIT.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))

if __name__=='__main__':coverage()
