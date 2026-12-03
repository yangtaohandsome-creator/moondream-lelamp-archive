"""Analyze saved answers only. Never launches a model or expands execution scope.

Post-hoc semantic sensitivity is explicitly separate from the frozen lexical
scorer. All source images, truths, raw attempts and original scores stay intact.
"""
import collections
import csv
import datetime
import hashlib
import html
import json
from pathlib import Path
import re
import statistics as st

from evaluation.score import bootstrap_groups, score_one, mean, binary_summary
from report_analysis import NAMES, ORDER, table, model_inventory, answer_viewer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/analysis_20261111'
CASES = ['49QXY', '95HQC', 'LU3SU', 'EDXBD', 'ITJIY']
MODES = ['forward', 'reverse', 'repeat_first', 'repeat_last']


def rows(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]


def read(p):
    return json.loads(Path(p).read_text())


def save(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pc(x):
    return '—' if x is None else f'{100*x:.1f}%'


def sec(x):
    return '—' if x is None else f'{x:.2f}'


def ci(m):
    if m.get('estimate') is None:
        return '—'
    bounds = m.get('ci95')
    return pc(m['estimate']) + (f" [{100*bounds[0]:.1f}, {100*bounds[1]:.1f}]" if bounds else '')


def quantile(values, q):
    a = sorted(values)
    if not a:
        return None
    pos = (len(a)-1)*q
    lo = int(pos)
    return a[lo] + (a[min(lo+1, len(a)-1)]-a[lo])*(pos-lo)


def dump_csv(name, data):
    if not data:
        return
    with (OUT/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def plot_states(semantic):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    cs=['md2_apr_cpu','md2_apr_ptq4_cuda','md2_apr_qat4_cuda','md2_jun_cpu','md31_q4_cpu','md31_q6_cpu','md31_q8_cpu','md2_gguf_q4_cuda','md2_gguf_q8_cuda']
    predicates=['hand_above_head','phone_against_ear','seated_or_reclining','vessel_at_mouth']
    data=[[100*semantic[c]['per_predicate'][p]['accuracy'] for p in predicates] for c in cs]
    fig,ax=plt.subplots(figsize=(10,6.5))
    ax.imshow(data,vmin=0,vmax=100,cmap='YlGnBu',aspect='auto')
    ax.set_xticks(range(4),['手高过头','手机贴耳','坐卧姿态','容器在嘴边'],fontproperties=font)
    ax.set_yticks(range(len(cs)),[NAMES[c].replace(' · ',' ') for c in cs],fontproperties=font)
    for i,row in enumerate(data):
        for j,value in enumerate(row):
            ax.text(j,i,f'{value:.0f}%',ha='center',va='center',color='white' if value>65 else '#132b45',fontsize=11)
    ax.set_title('同一个模型也会“有的动作好，有的动作差”\n封存题：按意思接受明确姿态词后的正确率',fontproperties=font,pad=15)
    fig.tight_layout();fig.savefig(OUT/'state_accuracy_heatmap.png',dpi=150);plt.close(fig)


def pilot_review(qs, latest):
    """All 140 sequence answers inspected by the assistant, not an LLM judge API.

    Natural language may pass without the requested label. Contradictory labels,
    false end states, or just naming a static garment do not pass. A correct label
    with only a static explanation is counted as a correct direction claim, but
    is not evidence of order understanding (the pair/control checks test that).
    """
    good = {
        'md2_apr_cpu': {'49QXY:reverse', '95HQC:reverse', 'LU3SU:forward', 'EDXBD:forward', 'ITJIY:forward'},
        'md2_jun_cpu': {'49QXY:reverse', '95HQC:reverse', 'LU3SU:forward', 'EDXBD:forward', 'ITJIY:forward'},
        'md2_apr_qat4_cuda': {'49QXY:reverse', '95HQC:reverse', 'LU3SU:forward', 'EDXBD:forward', 'ITJIY:forward'},
        'md2_apr_ptq4_cuda': {'49QXY:reverse', '95HQC:reverse', 'LU3SU:forward', 'EDXBD:forward', 'EDXBD:repeat_first', 'ITJIY:repeat_first', 'ITJIY:repeat_last'},
        'md31_q4_cpu': {'LU3SU:reverse', 'EDXBD:forward', 'ITJIY:forward'},
        'md2_gguf_q4_cuda': {'EDXBD:forward', 'ITJIY:forward', 'ITJIY:reverse'},
        'md2_gguf_q8_cuda': {'EDXBD:forward', 'EDXBD:reverse', 'ITJIY:forward', 'ITJIY:reverse'},
    }
    conflicts = {'49QXY:forward', '49QXY:reverse', '49QXY:repeat_first', '49QXY:repeat_last',
                 '95HQC:forward', '95HQC:repeat_first', '95HQC:repeat_last', 'LU3SU:repeat_first'}
    result = []
    for c in read(ROOT/'frozen/temporal_pilot.freeze.json')['configs']:
        for vid in CASES:
            for mode in MODES:
                qid = f'{vid}__temporal_pilot__{mode}'
                q, r = qs[qid], latest[c, qid]
                answer = r.get('answer', '').strip()
                key = vid + ':' + mode
                exact = re.match(r'^(putting_on|taking_off|standing_up|sitting_down|no_change|unclear)(?=\s|[.,:;]|$)', answer)
                correct = key in good[c]
                verdict = '正确方向或无变化' if correct else '错误／未清楚回答变化'
                if c == 'md31_q4_cpu' and key in conflicts:
                    verdict = '变化标签互相冲突（同时声称变化与无变化）'
                if c == 'md2_gguf_q4_cuda' and key == 'EDXBD:reverse':
                    verdict = '起止判断错误：说先坐下再起身，末态不符'
                if c == 'md2_gguf_q8_cuda' and key == 'ITJIY:repeat_last':
                    verdict = '互相冲突：同时说站到坐与姿态没有变化'
                result.append(dict(config_id=c, question_id=qid, scene_id=q['scene_id'],
                    source_group_id=q['source_group_id'], condition=mode,
                    expected=q['answer_spec']['expected_label'], answer=r['answer'],
                    strict_start_label=exact.group(1) if exact else None,
                    strict_label_correct=bool(exact and exact.group(1)==q['answer_spec']['expected_label']),
                    semantic_correct=correct, verdict=verdict,
                    image_path=q['image_path'], answer_sha256=hashlib.sha256(r['answer'].encode()).hexdigest(),
                    review_type='assistant_semantic_review_posthoc_not_independent_human',
                    rule='Ignore style/label spelling; require unambiguous correct change or no_change; incompatible claims fail.'))
    summaries = []
    for c in good:
        cr = [r for r in result if r['config_id']==c]
        by = {(r['scene_id'], r['condition']):r for r in cr}
        summaries.append(dict(config_id=c, sequence_correct=sum(r['semantic_correct'] for r in cr), n_sequence=20,
            direction_correct=sum(r['semantic_correct'] for r in cr if r['condition'] in ('forward','reverse')), n_direction=10,
            no_change_correct=sum(r['semantic_correct'] for r in cr if r['condition'].startswith('repeat')), n_no_change=10,
            both_directions_correct=sum(by['charades_'+v,'forward']['semantic_correct'] and by['charades_'+v,'reverse']['semantic_correct'] for v in CASES), n_pairs=5,
            same_exact_forward_reverse=sum(by['charades_'+v,'forward']['answer'].strip()==by['charades_'+v,'reverse']['answer'].strip() for v in CASES),
            strict_label_correct=sum(r['strict_label_correct'] for r in cr),
            incompatible_claims=sum('冲突' in r['verdict'] for r in cr)))
    (OUT/'pilot_semantic_review.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in result))
    save('pilot_summary.json',dict(summary=summaries,review_scope='All140 sequence answers; five development-only source groups. Counts, not stable accuracy ranking.',
        source_review='Forward montages visually inspected again during analysis; frozen ground truth unchanged.',
        no_new_inference=True, posthoc_review=True, review_is_not_blinded=True))
    dump_csv('pilot_summary.csv', summaries)
    return summaries, result


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    suites = ['core', 'boundary', 'cue_ablation', 'temporal_pilot']
    matrix = read(ROOT/'results/runtime_matrix.json')
    configs = [c['id'] for c in matrix.get('historical_runnable', matrix['runnable'])]
    questions, latest, coverage, fingerprints = {}, {}, [], {}
    image_hashes = {}
    allq, allr = [], []
    for suite in suites:
        f = read(ROOT/f'frozen/{suite}.freeze.json')
        manifest, runfile = ROOT/f'frozen/{suite}.questions.jsonl', ROOT/f'results/{suite}_runs.jsonl'
        assert digest(manifest)==f['manifest_sha256']
        assert digest(f['ontology_path'])==f['ontology_sha256']
        qs, raw = rows(manifest), rows(runfile)
        qindex = {q['question_id']:q for q in qs}
        cr = {}
        for r in raw:
            assert r['manifest_sha256']==f['manifest_sha256']
            assert r['question_id'] in qindex
            cr[r['config_id'], r['question_id']] = r
        expected_configs = configs if suite=='core' else f['configs'] if suite=='temporal_pilot' else [c['id'] for c in matrix['runnable']]
        expected = {(c,q['question_id']) for c in expected_configs for q in qs}
        assert set(cr)==expected, (suite, len(expected-set(cr)))
        for q in qs:
            if q['image_path'] not in image_hashes:
                image_hashes[q['image_path']] = digest(q['image_path'])
            assert image_hashes[q['image_path']]==q['image_sha256']
        counts = collections.Counter(r['status'] for r in cr.values())
        coverage.append(dict(suite=suite,n_questions=len(qs),source_groups=len({q['source_group_id'] for q in qs}),
            n_configs=len(expected_configs),expected=len(expected),successful=counts['ok'],unsupported=counts['unsupported'],
            other_latest_failures=sum(n for status,n in counts.items() if status not in ('ok','unsupported')),
            n_raw_attempts=len(raw),earlier_attempts=len(raw)-len(cr)))
        fingerprints[suite] = dict(manifest_sha256=digest(manifest),raw_sha256=digest(runfile),ontology_sha256=digest(f['ontology_path']))
        questions[suite],latest[suite] = qindex,cr
        allq += qs
        allr += list(cr.values())
    save('coverage_and_integrity.json',dict(suites=coverage,verified_unique_input_files=len(image_hashes),fingerprints=fingerprints,
        selection='Last JSONL file-order attempt per config/question, never highest score; all prior attempts retained.'))

    # The frozen scorer remains canonical. Semantic sensitivity accepts only two
    # unambiguous posture words; an answer "Glass", "1" or "Relying" proves no
    # yes/no relation and is deliberately not guessed from the expected answer.
    bscore = rows(ROOT/'results/scores_boundary/scored.jsonl')
    btest = [r for r in bscore if r['split']=='test' and r.get('scoring_eligible') is not False and r['score_tier']=='assistant_visual_verified']
    binary = [dict(r) for r in btest if r['task']=='binary']
    changed = []
    for r in binary:
        if r.get('prediction') is None and r['predicate']=='seated_or_reclining' and r['answer'].strip().lower() in ('sitting','reclining'):
            changed.append(dict(config_id=r['config_id'],question_id=r['question_id'],raw_answer=r['answer'],expected=r['expected'],semantic_prediction=True))
            r.update(prediction=True, exact=float(r['expected'] is True), covered=True, unparsed_binary=False, abstained=False)
    semantic = {c:binary_summary([r for r in binary if r['config_id']==c]) for c in configs if any(r['config_id']==c for r in binary)}
    plot_states(semantic)
    save('binary_semantic_sensitivity.json',dict(posthoc=True,truth_unchanged=True,changed_rows=changed,summaries=semantic,
        rule='Only sitting/reclining for seated_or_reclining maps to yes, regardless of model or ground truth; no other repairs. Original strict results remain primary.'))
    pilot, pilotrows = pilot_review(questions['temporal_pilot'],latest['temporal_pilot'])
    single_scores=[]
    pilot_ontology=read(read(ROOT/'frozen/temporal_pilot.freeze.json')['ontology_path'])
    for (c,qid),r in latest['temporal_pilot'].items():
        q=questions['temporal_pilot'][qid]
        if q['task']=='action':
            single_scores.append(score_one(q,r,pilot_ontology))
    assert len(single_scores)==70
    (OUT/'pilot_single_frames.scored.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in single_scores))
    save('pilot_single_frame_summary.json',{
        c:{condition:dict(n=len(rs),known_action_recall=mean(r.get('positive_recall') for r in rs))
           for condition in ('single_first','single_last')
           for rs in [[r for r in single_scores if r['config_id']==c and r['condition']==condition]]}
        for c in read(ROOT/'frozen/temporal_pilot.freeze.json')['configs']})

    # Comparable new-image group: 720 action calls per config, all48-token cap,
    # 378px long edge. Separate cached calls, output lengths, and launch costs.
    performance = []
    loads = rows(ROOT/'results/loads.jsonl')
    for c in ORDER:
        cr = [r for r in latest['core'].values() if r['config_id']==c and r['status']=='ok']
        if not cr:
            continue
        fresh = [r for r in cr if r.get('fresh')]
        cached = [r for r in cr if not r.get('fresh')]
        for r in fresh:
            q = questions['core'][r['question_id']]
            assert q['task']=='action' and q['max_tokens']==48
        def values(key, subset=fresh, namespace='metrics'):
            return [r.get(namespace,{}).get(key) for r in subset if r.get(namespace,{}).get(key) is not None]
        seconds = [r['outer_client_e2e_s'] for r in fresh]
        times = lambda key: st.mean(values(key)) if values(key) else None
        lr = [r for r in loads if r['config_id']==c and r.get('phase')=='core']
        def peak(key):
            v=values(key,cr,'resources')
            return max(v)/2**30 if v else None
        perf = dict(config_id=c, n_fresh=len(fresh), mean_new_image_s=st.mean(seconds),
            median_new_image_s=st.median(seconds),p95_across_different_questions_s=quantile(seconds,.95),
            mean_encode_s=times('encode_s'),mean_query_s=times('query_s'),mean_ttft_s=times('ttft_s'),
            mean_output_tokens=times('n_tokens'), mean_answer_characters=st.mean(len(r['answer']) for r in fresh),
            n_observed_output_token_counts=len(values('n_tokens')),n_observed_ttft=len(values('ttft_s')),
            mean_cached_qa_s=st.mean(r['outer_client_e2e_s'] for r in cached) if cached else None,
            sampled_peak_pss_gib=peak('pss_peak'),sampled_peak_rss_gib=peak('rss_peak'),sampled_peak_model_vram_gib=peak('gpu_own_peak'),
            sampled_peak_swap_gib=peak('system_swap_peak'),truncated_n=sum(bool(r['metrics'].get('truncated')) for r in cr),
            core_qa_n=len(cr),literal_none_n=sum(r['answer'].strip()=='None' for r in cr),
            load_time_observations_s=[r.get('ready',{}).get('load_s',r.get('load_s')) for r in lr])
        performance.append(perf)
    save('performance.json',performance)
    dump_csv('performance.csv',[{k:v for k,v in p.items() if not isinstance(v,list)} for p in performance])

    # Pair comparisons use source-group bootstrap, including same-image model
    # deltas. The boundary and core samples overlap, never pool as independent.
    pair_results = []
    pairids = [('md31_q4_cpu','md31_q8_cpu'),('md31_q6_cpu','md31_q8_cpu'),('md31_original_cpu','md31_q8_cpu'),
               ('md2_jun_cpu','md31_q4_cpu'),('md2_apr_qat4_cuda','md2_apr_ptq4_cuda')]
    for a,b in pairids:
        for condition in sorted({r['condition'] for r in btest}):
            index={(r['config_id'],r['question_id']):r for r in btest if r['condition']==condition}
            pairs=[]
            for (c,qid),r in index.items():
                other=index.get((b,qid))
                if c!=a or other is None:
                    continue
                key='positive_recall' if r['task']=='action' else 'exact'
                if r.get(key) is not None and other.get(key) is not None:
                    pairs.append(dict(source_group_id=r['source_group_id'],delta=r[key]-other[key]))
            if pairs:
                pair_results.append(dict(a=a,b=b,condition=condition,a_minus_b=bootstrap_groups(pairs,'delta',repeats=2000)))
    save('boundary_paired_deltas.json',pair_results)
    boundary=[]
    for c in configs:
        for condition in sorted({r['condition'] for r in btest}):
            subset=[r for r in btest if r['config_id']==c and r['condition']==condition]
            if not subset:
                continue
            key='positive_recall' if subset[0]['task']=='action' else 'exact'
            m=bootstrap_groups(subset,key,repeats=2000)
            boundary.append(dict(config_id=c,condition=condition,task=subset[0]['task'],n=len(subset),metric=key,**m,
                unsupported_n=sum(r['status']=='unsupported' for r in subset)))
    save('boundary_conditions.json',boundary)

    # Save a complete local answer viewer; phase is explicit even though both
    # cue and boundary share suite=boundary in the frozen manifests.
    viewerq=[]
    for suite in suites:
        for q in questions[suite].values():
            item=dict(q);item['suite']=suite;viewerq.append(item)
    answer_viewer(ROOT,viewerq,allr)
    viewer=ROOT/'results/answers.html'
    v=viewer.read_text().replace('<option>temporal</option>','<option>cue_ablation</option><option>temporal_pilot</option>')
    viewer.write_text(v)
    core=read(ROOT/'results/core_test_readable_metrics.json')
    closed=read(ROOT/'results/boundary_binary_test_metrics.json')
    cue=read(ROOT/'results/cue_ablation_summary.json')
    inventory=model_inventory(ROOT,matrix.get('historical_runnable',matrix['runnable']))
    names=lambda c:NAMES.get(c,c)
    text=[]
    body=[]
    def section(title, paragraphs=()):
        number=len([s for s in body if s.startswith('<section')])+1
        if number>1:
            body.append('</section>')
        anchor='part'+str(number)
        body.append(f'<section id="{anchor}"><h2>{html.escape(title)}</h2>')
        text.extend(['',title,''])
        for p in paragraphs:
            body.append('<p>'+html.escape(p)+'</p>');text.append(p+'\n')
    def tab(headers,data):
        body.append(table(headers,data));text.append(' | '.join(headers))
        text.extend(' | '.join(map(str,row)) for row in data)
        text.append('')

    title='Moondream 第二轮：已完成测试的完整中文分析'
    overview=[
        '结论：9B有部分动作要点覆盖优势，但没有全面战胜2B；9B Q4/Q6/Q8的平均表现很接近，暂没有证据证明更高位宽值得明显增加成本。',
        '本机低延迟演示优先保留April 2B PTQ4独显；官方QAT4可作对照，但这组题没有显示它更准。复杂动作离线参考保留9B Q4。June 2B原版在闭集视觉状态判断上值得保留；这些都是本机已测配置的取舍，不是16GB无独显盒子的最终部署结论。',
        '连续动作：此次5个片段的拼图验证没有证明可靠时序能力。多数模型把倒放、重复静止帧也当成正在穿衣或起身；目前不值得直接扩大全量同类拼图测试。',
        '红框并没有显示普遍、稳定的增益。去框后全景描述仍能提到部分动作，但这不证明认对了那个小人物；一次生成所有人的框与动作的JSON接口在当前设置下基本不可用。',
        '此次只分析已经执行的数据，没有启动新模型推理。全量时序和盒子优化仍暂缓。以下“完整”指本次已授权、已执行范围，不代表最初全部项目均完成。'
    ]
    body.append('<h1>'+title+'</h1><p class="stamp">生成时间：'+datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S 北京时间')+' · 所有数据保存在数据分区 · 无云端判分</p>')
    text.extend([title,*overview])
    body.append('<div class="lead">'+''.join('<p>'+html.escape(s)+'</p>' for s in overview)+'</div>')
    body.append('<nav>'+''.join(f'<a href="#part{i}">{label}</a>' for i,label in enumerate(['数据范围','核心理解','明确状态判断','小人物边界','红框对照','连续动作','速度资源','推荐与缺口','复现与明细'],1))+'</nav>')

    section('1. 做了多少，哪些数据能支持结论',[
        '核心题库400幅源照片、1200题，13个配置，共15600次回答；320幅封存测试图用于主要能力比较，80幅开发图不混入。边界题880题×12配置，共10560项，其中240项为历史GGUF引擎没有检测接口，不是识别错误。',
        '新增红框对照80个既有来源、每个4题、12配置，共3840次回答；连续动作仅5个开发片段×6输入×7配置=210次最终成功回答。共30210个配置×题目项，29970项成功、240项接口不支持。小样本另有18次中途失败，最终重试成功；加载阶段OOM不计入这18次问答错误。',
        '同一照片的红框、缩小、模糊、遮挡等不算新的独立场景。边界与红框也复用核心场景；这些组不能相加声称测了更多独立人物。静态核心按照片分组，没有证明跨照片人物身份互不重复。',
        '本次复核所有4份题库与词表哈希，并核对全部独立输入文件像素文件哈希；原始题库、标签、权重及回答未改。评分沿用冻结的层级词表，细动作可满足声明的粗动作，反向不成立。'
    ])
    tab(['测试组','题/配置','配置数','配置×题','最终成功','接口不支持','额外重试记录'],[[x['suite'],x['n_questions'],x['n_configs'],x['expected'],x['successful'],x['unsupported'],x['earlier_attempts']] for x in coverage])
    body.append('<p>输入与记录完整性：<a href="results/analysis_20261111/coverage_and_integrity.json">哈希与覆盖清单</a>。</p>')

    section('2. 9B与2B到底有什么区别',[
        '下面动作和物体分数是“已知正确要点的覆盖率”：例如已知站着并看屏幕，回答只提看屏幕就漏掉站着。它不是整句正确率，也不能测出未标注细节的全部幻觉。不同模型回答长度不同，长答案更容易覆盖词表，也更容易夹带无依据内容；不能只按一列排总体名次。',
        '在289个有可评分动作标签的封存来源组上，9B Q4比June 2B高7.80个百分点，成对95%区间为[4.84,10.58]个百分点。这是本集合的要点覆盖优势，不足以证明所有细动作都更准确。April 2B的物体要点覆盖54.6%，则高于9B Q4的48.5%。',
        '9B Q4与Q8动作覆盖仅差+0.19个百分点，成对95%区间[-1.08,+1.36]；Q6减Q8为-0.14个百分点，区间[-1.14,+0.75]。目前没有稳定区分出这三种位宽，不能把它解释成严格数值等价或所有难例都相同。',
        'April PTQ4比原版低1.08个百分点，区间[-2.66,+0.36]；官方QAT4比原版低2.60个百分点，区间[-4.44,-0.80]。CPU原版与独显量化同时改变算术精度和设备，因此速度收益不能全部归给量化。QAT还有额外训练，属于方案比较。',
        '历史GGUF 2B动作列较高，但物体列较低、回答更长且截断多；它的浮点基座未证明与当前April官方权重一致（此前文本张量对照0/245相等）。不能把它和April官方版的差异解释成同一模型的纯Q4/Q8差异。',
        '核心计数30题中24题答案是0，仅6题为1或2人；人物存在28题全部是阳性。因此接近100%的计数/存在分数主要反映简单样例，不能证明拥挤场景计数、无人时不误报都很好。'
    ])
    tab(['配置','动作要点覆盖','指定人物动作覆盖','物体要点覆盖','计数正确（30题）','存在正确（全为阳性28题）'],[
        [names(c),pc(m['action_recall']['estimate']),pc(m['target_action_recall']['estimate']),pc(m['object_recall']['estimate']),pc(m['count_exact']['estimate']),pc(m['presence_exact']['estimate'])] for c,m in core.items()])
    body.append('<img src="results/figures/core_action_recall.png" alt="已知动作要点召回与来源分组区间">')
    body.append('<p>9B“原版”是官方混合FP8/BF16发布文件的CPU参考适配，专家按需展开FP32，未完成与完整GPU原生路径的数值对齐；它不是本次研究已验证的绝对精度上限。Q8/Q6/Q4使用SkyVision，和原版适配的差异含引擎实现。9B这里主要量化专家，视觉塔等仍F16，不能把整模型简称全INT4。</p>')

    section('3. 明确的是／否判断，比平均分更有用',[
        '边界封存组有109题、69个来源组，围绕4种可见状态：手高过头、手机贴耳、坐卧、容器在嘴边。它们不是完整的伸懒腰、打电话意图或喝水过程。下表严格列要求yes/no起始；语义复核列额外接受明确的sitting/reclining为坐卧“是”，不要求表达自然或格式漂亮。',
        f'此次逐一检查105条未解析答案，共{len(changed)}条sitting/reclining可明确补充为肯定；“Glass”“1”“Relying”“A”无法确定关系，Unknown/unclear仍算未给出确定答案。这个事后敏感性分析不改真值、不覆盖原冻结分数，完整映射可审计。',
        'June 2B严格正确86/109（78.9%）；9B Q4为80/109（73.4%）。按来源组等权的成对正确率差为+8.45个百分点，95%区间[+1.33,+16.18]，与按109题等权的6.42个百分点口径不同。本集合支持June占优，但不应把四个谓词扩展为总体视觉排名，且不同谓词结果相反。',
        '“手机贴耳”相对容易：June 2B和9B Q4均29/30；但“手高过头”困难阴性误报突出，June把15个阴性中的14个判成是，April PTQ4和QAT4更是15/15误报。9B Q4这项为7/15误报，仍不适合作为可靠告警。',
        '9B Q4对坐卧则把13个阴性中的12个判成是，June仅1/13。这说明9B并非简单更细致；模型选择应该按具体业务动作判断，并同时看漏检与误报。'
    ])
    tab(['配置','严格yes/no正确率','允许明确姿态词后的正确率','两类F1（严格）','严格可解析覆盖'],[
        [names(c),pc(v['summary']['accuracy']),pc(semantic[c]['accuracy']),pc(v['summary']['macro_f1_two_class']),pc(v['summary']['coverage'])] for c,v in closed.items()])
    predrows=[]
    for c in ['md2_jun_cpu','md2_apr_cpu','md2_apr_ptq4_cuda','md2_apr_qat4_cuda','md31_q4_cpu','md31_q6_cpu','md31_q8_cpu']:
        for label,s in semantic[c]['per_predicate'].items():
            predrows.append([names(c),label,f"{s['tp']}/{s['n_positive']}",f"{s['fp']}/{s['n_negative']}",pc(s['accuracy']),pc(s['coverage'])])
    tab(['配置','可见谓词','阳性检出','阴性误报（越少越好）','语义正确率','明确回答覆盖'],predrows)
    body.append('<img src="results/analysis_20261111/state_accuracy_heatmap.png" alt="不同视觉状态的语义正确率热图">')
    exampleids=['coco2014_000000001180__verified_pred_hand_above_head','coco2014_000000370591__verified_pred_seated_or_reclining']
    body.append('<details><summary>两个直观的共同误判：手没举过头、人物没有坐下</summary>')
    for qid in exampleids:
        q=questions['boundary'][qid]
        body.append('<p>'+html.escape(q['question'])+'；审核答案：否。</p><img loading="lazy" src="'+html.escape(q['image_path'])+'">')
        body.append(table(['配置','完整原始回答'],[[names(c),latest['boundary'][c,qid]['answer']] for c in ['md2_jun_cpu','md2_apr_ptq4_cuda','md31_q4_cpu']]))
    body.append('</details>')

    section('4. 小人物与图像退化：能力边界在哪里',[
        '同源64个封存目标分别测试全图378/756px、真值裁剪、缩小、模糊、暗光及两级上方遮挡。下表是已知目标动作标签的来源组等权覆盖；每个变体没有重新逐图确认剩余可见性，因此它衡量信息保留，不能把合理拒答全解释为模型理解错误。',
        '9B各量化在这些条件下大多相近；某些条件涨分并不证明模糊或遮挡有益，也可能是回答长度、标签命中波动。更高分辨率或真值ROI没有普遍改善，本组不足以确定最低人物像素阈值。ROI是已知目标位置的上界，不是已经可部署的自动裁剪方案。',
        '单独调用检测头、允许多个预测框，只要求其中一个框IoU≥0.5覆盖选中目标，9B Q4/Q6/Q8为60/64，June为59/64，April PTQ4/QAT4为57/64，April原版55/64。这是目标命中，不是所有人的precision，也不证明动作归属正确。历史GGUF3条路径没有区域检测接口，64题/配置记为不支持，不能填0分后与其他模型比检测能力。',
        '细动作题库仍不完整：伸懒腰、揉眼、运动的独立阳性及困难阴性未达到原计划；核心静态图没有明确运动的审核样本。时序大题库虽已准备，但按你的要求没有运行，因此也不能借它的标注覆盖声称模型已经通过这些动作测试。'
    ])
    conditions=['full_378','full_756','oracle_roi_378','shrink_0p5_canvas378','blur_sigma1p5_378','brightness0p35_378','occlude_top0p20_378','occlude_top0p40_378']
    bidx={(x['config_id'],x['condition']):x for x in boundary}
    tab(['配置',*conditions],[[names(c),*[pc(bidx[c,k]['estimate']) for k in conditions]] for c in ORDER if (c,'full_378') in bidx])
    body.append('<img src="results/figures/core_person_height.png" alt="不同自然人物尺寸组，非因果像素阈值">')

    section('5. 去掉红框之后，还认得出来吗',[
        '全景探针的问题完全相同，输入只有红框有无之差，统一378px、48-token上限。64对封存图按来源成对比较；分数只表示是否提到了那个目标的已知动作，描述别人的同类动作也可能命中，不能当作无框目标人物识别率。',
        '没有普遍红框收益：9B Q4无框36.5%、有框33.6%，差+2.86个百分点，区间[-1.17,+6.77]；June 2B无框27.1%、有框29.9%，差-2.86个百分点，区间[-6.77,+1.04]。多数差值区间跨0。历史2B Q4去框下降6.25个百分点是一个未校正的探索性差异，跨12配置比较不能当作普遍规律。',
        '结构化探针要求一次生成最多5人的框和动作，192-token上限。它几乎失败：多数配置JSON有效率0%，少数也仅1.6%—7.8%；原版9B与Q4无框目标命中各2/64。大量输出截断，且不少答案根本不按JSON回答。这证明当前“长JSON一步到位”方案不可用，不能据此说独立检测头没能力。',
        '红框不是这个方案当前最主要的瓶颈；人物动作本身漏识、目标归属、问题形式和结构化输出的可靠性都更值得关注。最终能否在无框自然画面中正确识别某个小人物，仍需检测+目标动作归属的匹配评价，现有全景关键词结果不能替代。'
    ])
    cueidx={(x['config_id'],x['probe_mode'],x['cue']):x for x in cue['summaries']}
    cuepair={(x['config_id'],x['probe_mode']):x for x in cue['paired']}
    tab(['配置','有框动作要点','无框动作要点','无框减有框（95%区间）','无框JSON有效','无框目标命中','无框JSON截断/64'],[
        [names(c),pc(cueidx[c,'global','marked']['known_target_action_recall']),pc(cueidx[c,'global','unmarked']['known_target_action_recall']),ci(cuepair[c,'global']['unmarked_minus_marked']),pc(cueidx[c,'grounded','unmarked']['format_rate']),pc(cueidx[c,'grounded','unmarked']['target_hit_rate']),cueidx[c,'grounded','unmarked']['n_truncated']] for c in [x['id'] for x in matrix['runnable']]])

    section('6. 连续动作小样本：目前不支持继续直接扩大',[
        '仅5个开发片段：两段脱上衣、一段穿外套、两段坐着起身走开。每段做正序、倒序、重复首帧、重复末帧4张五格拼图，再加首末单帧，共30题/配置。拼图仍是一张图输入，不是原生视频或多图时序接口。',
        '我重新看了5张正序拼图，并读完140条拼图回答。语义检查允许不用指定标签、允许自然语言；但“taking off, no change”这类互相矛盾的说法不算正确，错误的起止状态也不计分。所有逐题判断及原文都保存，属于事后助理复核，不是独立盲审人类评测。',
        '最关键的对照是静止重复帧：7配置×10题共70次，仅PTQ4有3次明确答对无变化，其余配置均0/10。也就是说模型常把单帧姿态、题目先验或某件衣服误当成变化发生，不能靠几个正序答案就认定它理解了动作。',
        'April原版、June原版和April QAT4在每个片段的正序与倒序回答完全相同，均5/5对不变，且重复帧也几乎照答。可能有选项或提示偏置，但没有换提示或重新推理验证，不能断言唯一原因。历史Q8在两段起坐片段上能随倒序改变方向，却仍在重复帧声称变化；它显示局部顺序敏感性，远未达到可靠时序能力。',
        '9B Q4没有解决这个问题：5对正反序没有一对同时正确，10个静止对照0个明确正确，并多次同时说脱衣和无变化。更大的参数量没有在这个探索性任务中带来可靠优势。',
        '以下是5个片段的计数，不能用20个拼图变体当20个独立片段来做稳定排名。单帧378px与拼图总756px、单格至多252px并不等分辨率；单帧题还是开放动作问答，不是同一闭集方向题，因此不计算拼图相对单帧的净提升。'
    ])
    tab(['配置','方向题明确正确/10','静止无变化正确/10','正反序都正确/5对','所有拼图语义正确/20','正反序原文相同/5对'],[
        [names(x['config_id']),f"{x['direction_correct']}/10",f"{x['no_change_correct']}/10",f"{x['both_directions_correct']}/5",f"{x['sequence_correct']}/20",f"{x['same_exact_forward_reverse']}/5"] for x in pilot])
    body.append('<p>例如49QXY重复末帧五次时，图中根本没有时间变化：April、June和QAT4仍回答“putting_on”；9B Q4回答“taking off, no_change, The person removes their underwear completely.”。这是静止对照失败与内部矛盾，不是英文表达不自然。EDXBD倒序应为坐下，April、June、QAT4和9B Q4仍回答起身。</p>')
    body.append('<details><summary>全部140条拼图原文、预期与逐题判断</summary>')
    body.append(table(['配置','题ID','预期','原始回答','语义判断'],[[names(r['config_id']),r['question_id'],r['expected'],r['answer'],r['verdict']] for r in pilotrows]))
    body.append('</details>')
    for vid in CASES:
        q=questions['temporal_pilot'][f'{vid}__temporal_pilot__forward']
        body.append('<details><summary>查看原始正序拼图 '+vid+'</summary><img loading="lazy" src="'+html.escape(q['image_path'])+'"></details>')
    body.append('<p><a href="results/analysis_20261111/pilot_semantic_review.jsonl">逐条语义复核</a>；70条首末单帧回答也全部保留在<a href="answers.html">逐题查看器</a>，不把它们拼成未经验证的动作融合结果。</p>')
    single_summary=read(OUT/'pilot_single_frame_summary.json')
    body.append('<details><summary>70条首末单帧的已知动作要点覆盖（非方向正确率）</summary><p>每格仅5张图；例如回答“typing”可能没提已标注的“sit”，不代表整句错误。标签非穷尽，此表不评价所有额外描述，也不能与闭集拼图方向分数相减。</p>')
    body.append(table(['配置','首帧已知动作覆盖（5题）','末帧已知动作覆盖（5题）'],[[names(c),pc(s['single_first']['known_action_recall']),pc(s['single_last']['known_action_recall'])] for c,s in single_summary.items()]))
    body.append('</details>')

    section('7. 速度、输出长度和内存：哪些方案值得保留',[
        '主速度组每配置720次真正的新输入动作问答，长边378px、最多48 tokens、temperature=0、关推理，包含图像编码和完整回答，不含模型加载。400张无框全图与320张带框图不是720个独立场景。同图追加问答单列，不冒充新帧速度。',
        '平均数是这批不同题目的平均；p95也是跨不同题目的尾部，不是同一题预热后三次重复的稳定p95。此次不补跑时延试验。答案长度差异很大，因此它反映实际问答成本，也混有表达长短，不是纯硬件吞吐排名。',
        'Q4相对Q8，9B本机新图平均耗时减少约16.6%，核心采样PSS峰值从11.24GiB降到7.48GiB，而平均质量未显示稳定下降；但它仍需约12.85秒。原版9B采样PSS达17.29GiB，单推理进程树就已超过16GiB，不适合直接按原CPU适配塞进16GB整机预算。',
        '所有CPU性能均来自约32GB物理内存的这台宿主，不是16GB盒子实测。内存为每秒采样的进程树RSS/PSS和NVML计算进程显存；短问答没采到新样本时会借最近样本，峰值可能漏采。显存不含桌面占用，PSS不是16GB整机预算；不能凭本表保证盒子能装下。',
        '历史GGUF标为“独显”时，主体计算在CUDA，输入嵌入等仍按引擎放CPU，属于独显加速混合路径。不能称所有模型张量全在GPU。核显没有本轮实测，不能承诺几秒实时。',
        '先前2B PTQ8 CPU平均97.4秒、约为原版10.6倍，核心动作覆盖改善区间跨0，已按你的要求取消后续。0.5B虽然看似快，但核心1200条里456条直接回答None，无框补充80条全部None，不能当作可用的低延迟方案，也不能据此断言0.5B架构本身的精度上限。'
    ])
    tab(['配置','新图平均秒','中位秒','跨题p95秒','平均输出tokens','缓存追加问答平均秒','采样PSS峰GiB','采样模型显存峰GiB','核心截断/1200'],[
        [names(p['config_id']),sec(p['mean_new_image_s']),sec(p['median_new_image_s']),sec(p['p95_across_different_questions_s']),sec(p['mean_output_tokens']),sec(p['mean_cached_qa_s']),sec(p['sampled_peak_pss_gib']),sec(p['sampled_peak_model_vram_gib']),p['truncated_n']] for p in performance])
    body.append('<p>完整编码、首token、缓存、RSS、PSS、swap与原始加载记录见<a href="results/analysis_20261111/performance.json">performance.json</a>和<a href="results/loads.jsonl">loads.jsonl</a>。llama路径未分离编码时间时保留未知，不拿首个可打印词块冒充真首token。当前遥测没有完整CPU温度、GPU利用率与功耗曲线，也没有把所有其他任务资源争用隔离复测；不足以给出持续运行热稳定性结论。</p>')
    body.append('<p>9B SkyVision的720次新图中，输出token计数仅Q4有190条、Q6有193条、Q8有146条（异步诊断日志采集不完整）；上表这些token均值只基于有记录的子集，不能据其比较整体生成速度。完整端到端计时720条均在，与这些缺失无关。没有输出tokens/s伪精确排名。</p>')

    section('8. 对你的场景，我建议怎么取舍',[
        '本机有独显、想低延迟看单帧：优先April 2B PTQ4 CUDA，约0.90秒/新图；保留官方QAT4约0.91秒作为对照。本集合PTQ4的动作/物体要点及明确判断一般更好，QAT没有表现出质量优势；这些速度不意味着所有复杂动作已可靠。',
        '关注复杂静态动作、允许十几秒：保留9B Q4 CPU作为较慢参考，约12.85秒/新图。Q6约13.38秒、Q8约15.42秒，本组没有稳定质量收益；无需仅为平均效果把Q4换成Q8。原版CPU约33.08秒，适合作为适配实现研究参考，当前不值得扩大慢路径。',
        '关注“手机贴耳／坐卧／容器在嘴边”等明确视觉状态：June 2B原版值得保留为质量对照，当前CPU约9.39秒。它对手高过头仍有很高误报，不能把整体78.9%正确率当作所有动作都可靠。',
        '历史GGUF Q4/Q8 CUDA约0.98/1.04秒，是快的独立候选，某些开放动作回答较丰富；但基座溯源、tokenizer一致性、截断及检测头缺失限制较多。它们可以保留对照，不替代当前官方2B与9B的同基座量化结论。',
        '连续动作暂不采用“把几帧拼起来直接问”作为可用方案。本次正确路线是把失败当作边界证据，先停下；如果未来继续，先区分选项顺序偏置、单格尺寸、清晰起止状态与真实动作时间方向，使用全新留出片段和静止困难阴性，小量验证通过后才扩大。这里只给建议，没有执行新题。',
        '16GB、同款CPU+AMD核显盒子的最终模型尚不能选定：未跑限额、核显、持续新帧回放和优化，单条/双条内存、系统和功耗也未知。按现有本机CPU数据，9B Q4十几秒与2B原版约9秒都尚未达到你希望的几秒；2B优化有探索价值，9B也不能仅凭参数量宣布绝对不可行，但本轮没有实测优化证据。'
    ])

    section('9. 文件、复现、可审计限制与后续状态',[
        '完整报告和分析数据保存在既有results数据分区，模型没有重新下载，未改生产配置。本轮测试进程已退出。本次只授权分析，不解除run_scope.json对全量时序和盒子优化的执行限制。',
        '原始9B CPU适配尚未GPU数值对齐；开放答案评分是保守词表法；已知正例清单不穷尽；少数源标签已有勘误；困难动作覆盖不足；静态照片可能共享人物；红框与边界来自同源；pilot仅5个开发片段。这些限制决定了现在不能给一个笼统“总体正确率”或部署可靠性承诺。',
        '原冻结分数、词表v1/v2记录、勘误敏感性分析和全部原始尝试均保留。结构化失败、格式未解析、检测接口不支持、模型判断错误分别展示，不用静默翻译、补JSON或CPU回退掩盖问题。'
    ])
    body.append('<ul><li><a href="answers.html">全部已执行组逐题图片、真值和原始回答</a></li><li><a href="results/analysis_20261111/中文分析报告.txt">中文纯文本版</a></li><li><a href="results/analysis_20261111/performance.csv">速度资源CSV</a> · <a href="results/analysis_20261111/pilot_summary.csv">小样本CSV</a></li><li><a href="results/analysis_20261111/binary_semantic_sensitivity.json">明确姿态词语义敏感性</a> · <a href="results/analysis_20261111/boundary_paired_deltas.json">边界成对差值区间</a></li><li><a href="results/cue_ablation_summary.json">红框完整汇总</a> · <a href="results/core_test_paired_cases.json">核心差异与共同失败原文</a></li><li><a href="dataset_sources/core.errata.json">源标签勘误</a> · <a href="dataset_sources/DATA_COVERAGE_AUDIT.txt">动作覆盖审计</a> · <a href="execution_manifest.json">环境与执行溯源</a></li></ul>')
    body.append('<p>复现分析：在实验目录用既有benchmark虚拟环境Python运行analyze_completed_scope.py。边界完整评分命令保存在RUN_COMMANDS.txt。本分析脚本只读取答案、校验文件和写报告，不加载模型。</p>')
    body.append('<details><summary>全部核心/边界分层结果、置信区间与原文差异（较长）</summary>'+(OUT/'core_boundary_detail.html').read_text()+'</details>')
    body.append('<details><summary>红框完整分层结果</summary>'+(OUT/'cue_detail.html').read_text()+'</details>')
    body.append('<details><summary>模型ID、修订SHA、量化范围与资产</summary>'+inventory+'</details>')
    style='body{max-width:1400px;margin:28px auto;padding:0 22px;background:#f7f9fc;color:#192d42;font:16px/1.8 system-ui}h1{font-size:30px}h2{font-size:24px;margin-top:36px}p{max-width:1150px}.lead{background:#e6f0fa;border-left:5px solid #316b9e;padding:12px 22px}.stamp{color:#526779}nav{display:flex;flex-wrap:wrap;gap:16px;padding:14px;background:white;position:sticky;top:0;z-index:2}a{color:#155a96}.scroll{overflow:auto}table{border-collapse:collapse;background:white;font-size:14px}th,td{border:1px solid #ccd8e2;padding:8px 10px;vertical-align:top}th{background:#e8eff6}img{max-width:100%;height:auto}details{background:white;border:1px solid #d2dce6;padding:14px;margin:16px 0}summary{cursor:pointer;font-weight:bold}pre{white-space:pre-wrap;overflow-wrap:anywhere}section{scroll-margin-top:80px}'
    body.append('</section>')
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><base href="'+(ROOT/'report.html').as_uri()+'"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>'+style+'</style>'+''.join(body)+'</html>'
    (OUT/'report.html').write_text(page)
    # The stable root entry resolves relative links correctly. Large content stays
    # on the data partition; no giant cached model/file writes to the system disk.
    root_report=ROOT/'report.html'
    if root_report.is_file() and not root_report.is_symlink():
        old=OUT/'report_before_full_analysis.html'
        if not old.exists():
            old.write_bytes(root_report.read_bytes())
    (OUT/'report_root_links.html').write_text(page)
    if root_report.is_symlink():
        root_report.unlink()
    else:
        root_report.unlink(missing_ok=True)
    root_report.symlink_to(OUT/'report_root_links.html')
    (OUT/'中文分析报告.txt').write_text('\n'.join(text)+'\n')
    # Mark the canonical saved score fingerprint only after checking the current
    # summary corresponds to all latest answers; scoring itself is a separate,
    # explicit model-free command retained in RUN_COMMANDS.txt.
    for suite in ('core','boundary'):
        summary=read(ROOT/f'results/scores_{suite}/summary.json')
        assert summary['manifest_sha256']==fingerprints[suite]['manifest_sha256']
        assert summary['n_scored_runs']==len(latest[suite])
        fingerprint=dict(manifest=fingerprints[suite]['manifest_sha256'],ontology=fingerprints[suite]['ontology_sha256'],
            runs=fingerprints[suite]['raw_sha256'],scorer=digest(ROOT/'evaluation/score.py'),attempt_policy='latest-chronological')
        (ROOT/f'results/scores_{suite}/input_fingerprint.json').write_text(json.dumps(fingerprint,indent=2)+'\n')
    save('analysis_manifest.json',dict(at=datetime.datetime.now().isoformat(),scope='all completed core/boundary/cue/pilot only',
        no_new_inference=True,box_not_run=True,full_temporal_not_run=True,scorer_sha256=digest(ROOT/'evaluation/score.py'),
        analysis_code_sha256=digest(__file__),fingerprints=fingerprints,report=str(ROOT/'report.html'),
        pilot_semantic_review='assistant posthoc, all140 sequence answers; not blinded; no new model judge calls'))
    print(json.dumps(dict(report=str(ROOT/'report.html'),analysis=str(OUT),pilot=pilot,
        binary_semantic_correctness={c:v['accuracy'] for c,v in semantic.items()}),ensure_ascii=False))


if __name__=='__main__':
    main()
