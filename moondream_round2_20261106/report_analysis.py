"""Readable, provenance-aware analysis for the frozen round-two results.

Open answers with non-exhaustive truth measure verified-label recall, never a
fictional complete precision. Development and sealed-test answers stay separate.
"""
import collections
import csv
import html
import json
import math
from pathlib import Path

from evaluation.score import bootstrap_groups, mean, score_tier, binary_summary, binary_group_bootstrap

ORDER = [
    'md2_apr_cpu','md2_apr_ptq8_cpu','md2_apr_ptq4_cuda','md2_apr_qat4_cuda',
    'md2_jun_cpu','md31_original_cpu','md31_q8_cpu','md31_q6_cpu','md31_q4_cpu',
    'md2_gguf_f16_cpu','md2_gguf_q8_cuda','md2_gguf_q4_cuda','md05_int8_cpu']
NAMES = {
    'md2_apr_cpu':'April 2B · 原版 CPU',
    'md2_apr_ptq8_cpu':'April 2B · PTQ8 CPU',
    'md2_apr_ptq4_cuda':'April 2B · PTQ4 CUDA',
    'md2_apr_qat4_cuda':'April 2B · 官方 QAT4 CUDA',
    'md2_jun_cpu':'June 2B · 原版 CPU',
    'md31_original_cpu':'3.1 9B · 发布原版 CPU适配',
    'md31_q8_cpu':'3.1 9B · SkyVision Q8 CPU',
    'md31_q6_cpu':'3.1 9B · SkyVision Q6 CPU',
    'md31_q4_cpu':'3.1 9B · SkyVision Q4 CPU',
    'md2_gguf_f16_cpu':'历史2B · GGUF F16 CPU',
    'md2_gguf_q8_cuda':'历史2B · GGUF Q8 CUDA',
    'md2_gguf_q4_cuda':'历史2B · GGUF Q4 CUDA',
    'md05_int8_cpu':'0.5B · INT8 CPU'}


def read_rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def write_json(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2))


def table(headers, data):
    esc=lambda x: html.escape(str(x))
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in row)+'</tr>' for row in data)+'</tbody></table></div>'


def fmt(metric, ci=True):
    if metric.get('estimate') is None: return '—'
    value=f"{metric['estimate']*100:.1f}%"
    if ci and metric.get('ci95'):value+=f" [{metric['ci95'][0]*100:.1f}, {metric['ci95'][1]*100:.1f}]"
    return value+f" (n={metric.get('n_source_groups',0)})"


def eligible(rows):
    return [r for r in rows if r.get('scoring_eligible') is not False and r.get('score_tier')=='assistant_visual_verified']


def metric(rows, key):
    return bootstrap_groups(rows,key,repeats=2000)


def short_name(config):
    return config.replace('md31','3.1-9B').replace('md2_gguf','old-2B').replace('md2_apr','Apr-2B').replace('md2_jun','Jun-2B').replace('md05','0.5B').replace('_cuda','').replace('_cpu','')


def figures(here, metrics, scores):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=here/'results/figures';out.mkdir(exist_ok=True)
    configs=[c for c in ORDER if metrics.get(c,{}).get('action_recall',{}).get('estimate') is not None]
    if configs:
        vals=[metrics[c]['action_recall']['estimate']*100 for c in configs]
        cis=[metrics[c]['action_recall']['ci95'] for c in configs]
        fig,ax=plt.subplots(figsize=(11,6.5))
        ax.barh([short_name(c) for c in configs],vals,color=['#cc754c' if 'md31' in c else '#386c9b' for c in configs])
        ax.errorbar(vals,range(len(configs)),xerr=[[v-ci[0]*100 for v,ci in zip(vals,cis)], [ci[1]*100-v for v,ci in zip(vals,cis)]],fmt='none',ecolor='#27343e',capsize=3)
        ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Verified visible-action recall (%) — sealed test only')
        ax.set_title('Core 320 source scenes; 95% source-group bootstrap intervals')
        ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(out/'core_action_recall.png',dpi=150);plt.close(fig)
    bins=['<16px','16-31px','32-63px','64-127px','128px+']
    found=sorted({r.get('tags',{}).get('person_pixel_height_bin') for r in scores if r.get('tags',{}).get('person_pixel_height_bin')})
    if found:
        bins=[b for b in bins if b in found]+[b for b in found if b not in bins]
        fig,ax=plt.subplots(figsize=(10,5))
        ns={b:len({r['source_group_id'] for r in scores if r['condition']=='target_marked_378' and r.get('tags',{}).get('person_pixel_height_bin')==b}) for b in bins}
        for c in ['md2_jun_cpu','md31_q8_cpu','md31_q4_cpu','md05_int8_cpu']:
            vals=[];low=[];high=[]
            for b in bins:
                rs=[r for r in scores if r['config_id']==c and r['condition']=='target_marked_378' and r.get('tags',{}).get('person_pixel_height_bin')==b]
                m=metric(rs,'positive_recall');v=m['estimate']*100 if m['estimate'] is not None else math.nan;ci=m.get('ci95')
                vals.append(v);low.append(v-100*ci[0] if ci else math.nan);high.append(100*ci[1]-v if ci else math.nan)
            if any(math.isfinite(x) for x in vals):ax.errorbar(range(len(bins)),vals,yerr=[low,high],fmt='o-',capsize=2,label=short_name(c))
        ax.set_xticks(range(len(bins)),[b+'\nn='+str(ns[b]) for b in bins])
        ax.set_ylim(0,100);ax.set_ylabel('Verified target-action recall (%)');ax.set_xlabel('Target person height in actual input')
        ax.set_title('Natural-size groups: different scenes, not a causal size threshold');ax.legend();ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(out/'core_person_height.png',dpi=150);plt.close(fig)


def build(here):
    here=Path(here);out=here/'results'
    core=eligible([r for r in read_rows(out/'scores_core/scored.jsonl') if r['split']=='test'])
    metrics={};data=[]
    for c in ORDER:
        rs=[r for r in core if r['config_id']==c]
        if not rs:continue
        obj=[r for r in rs if r['task']=='objects'];action=[r for r in rs if r['task']=='action']
        target=[r for r in action if r['condition']=='target_marked_378']
        m=dict(n_source_groups=len({r['source_group_id'] for r in rs}),
            action_recall=metric(action,'positive_recall'),target_action_recall=metric(target,'positive_recall'),
            object_recall=metric(obj,'positive_recall'),count_exact=metric([r for r in rs if r['task']=='count'],'exact'),
            presence_exact=metric([r for r in rs if r['task']=='binary'],'exact'))
        metrics[c]=m
        data.append([NAMES[c],m['n_source_groups'],fmt(m['action_recall']),fmt(m['target_action_recall']),fmt(m['object_recall']),fmt(m['count_exact']),fmt(m['presence_exact'])])
    write_json(out/'core_test_readable_metrics.json',metrics)
    with (out/'core_test_readable_metrics.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['config','metric','estimate','ci95_low','ci95_high','independent_source_groups'])
        for c,ms in metrics.items():
            for k,m in ms.items():
                if not isinstance(m,dict):continue
                ci=m.get('ci95') or [None,None];w.writerow([c,k,m['estimate'],*ci,m['n_source_groups']])
    body=['<h2>核心封存测试集：视觉理解结果</h2>',
        '<p>仅下表的320个测试来源场景进入此节，80个开发场景未合并。动作与物体清单不穷尽，因此这里报告“独立视觉复核的已知正例标签召回”，不能把它叫完整准确率或无幻觉率。目标动作列使用红框指定人物的问题；全景动作列与其合并的均值按来源场景等权。方括号为按独立来源场景重采样的95%区间；n为该指标的独立来源数。</p>',
        '<p>开放回答仍由冻结词表做保守解析：正确但未覆盖词表的替代表达可能漏计；更长回答也可能提到更多已知标签。提到动作关键词并不能独立证明把动作归给了正确的人，未知额外主张也未穷尽核验。因此该指标只回答已知要点覆盖，不等于整句语义正确、主体归属准确率或总体能力排名；闭集视觉谓词和逐题原文必须一起看。</p>',
        table(['模型/精度/能力测试设备','测试场景','动作标签召回','指定人物动作召回','物体标签召回','计数精确正确率','人物存在判断'],data)]
    audit=here/'dataset_sources/DATA_COVERAGE_AUDIT.txt'
    if audit.exists():
        body.insert(0,'<h2>业务动作覆盖及尚不能得出的结论</h2><p>400幅核心照片中包含大量自然小人物，但各细动作覆盖不均。伸展、揉眼、摸头、运动等不足以达到原计划每类20个独立阳性和20个困难阴性的目标；“明确运动”甚至尚无已验证样本。不能用跑步、抬手等粗动作替代，也不能据当前平均分宣称这些业务动作已可靠可用。</p><details><summary>按来源与独立主体统计的完整覆盖审计</summary><pre>'+html.escape(audit.read_text())+'</pre></details>')
    amendments=here/'evaluation/scoring_amendments.json'
    if amendments.exists():
        body.insert(0,'<p>评分采用可审计的v2层级修正：更细动作可满足冻结词表中明确声明的祖先标签，粗动作不会反推细动作；未核验的额外细节仍作为未知主张保留。修正规则由未读模型答案的审核者提出，旧v1代码与评分全部保留。<a href="evaluation/scoring_amendments.json">规则修订依据</a> · <a href="results/score_versions/v1/scores_core/summary.json">原v1评分</a>。</p>')
    if metrics:
        figures(here,metrics,core)
        body+=['<p><img src="results/figures/core_action_recall.png" alt="核心测试集已知动作召回与置信区间"></p>',
            '<p><img src="results/figures/core_person_height.png" alt="自然人物尺寸组动作召回"></p>',
            '<p>自然尺寸组使用不同场景，动作分布、遮挡等同时变化，曲线不能推断单一像素阈值。成对边界组才保持同源场景比较退化因素。</p>']
    comparisons=[('md2_jun_cpu','md31_q4_cpu'),('md2_apr_cpu','md31_q8_cpu'),('md31_q4_cpu','md31_q8_cpu'),('md31_q6_cpu','md31_q8_cpu'),('md2_apr_ptq4_cuda','md2_apr_cpu'),('md2_apr_ptq8_cpu','md2_apr_cpu'),('md2_apr_qat4_cuda','md2_apr_cpu'),('md2_gguf_q4_cuda','md2_gguf_f16_cpu')]
    index={(r['config_id'],r['question_id']):r for r in core};paired=[];allcases=[]
    for a,b in comparisons:
        pairs=[];cases=collections.defaultdict(list)
        for (c,qid),ra in index.items():
            rb=index.get((b,qid))
            if c!=a or ra['task']!='action' or not rb:continue
            va,vb=ra.get('positive_recall'),rb.get('positive_recall')
            if va is None or vb is None:continue
            pairs.append(dict(source_group_id=ra['source_group_id'],difference=va-vb))
            key='a_only_all_known_actions_recalled' if va==1 and vb<1 else 'b_only_all_known_actions_recalled' if vb==1 and va<1 else 'neither_all_known_actions_recalled' if va<1 and vb<1 else 'both_all_known_actions_recalled'
            cases[key].append(dict(question_id=qid,a_answer=ra['answer'],b_answer=rb['answer'],a_recall=va,b_recall=vb,known_positive=ra.get('known_positive',[])))
        if not pairs:continue
        diff=metric(pairs,'difference');ci=diff.get('ci95');conclusion='差异方向尚不稳定' if ci and ci[0]<=0<=ci[1] else '本集合差异区间未跨0；仍须结合评分与引擎限制'
        paired.append([NAMES.get(a,a)+' vs '+NAMES.get(b,b),fmt(diff),conclusion])
        allcases.append(dict(a=a,b=b,a_minus_b_verified_action_recall=diff,cases=cases))
    write_json(out/'core_test_paired_cases.json',allcases)
    by_pair={(p['a'],p['b']):p for p in allcases}
    lead=[]
    p=by_pair.get(('md2_jun_cpu','md31_q4_cpu'))
    if p:
        d=p['a_minus_b_verified_action_recall'];ci=d.get('ci95')
        if ci and ci[1]<0:
            lead.append(f"核心测试集已经区分出部分能力差异：3.1 Q4的已知动作标签召回比June 2B高{-100*d['estimate']:.1f}个百分点，成对95%区间为[{-100*ci[1]:.1f}, {-100*ci[0]:.1f}]个百分点。")
        else:lead.append('核心测试集尚不能稳定确定3.1 Q4与June 2B在已知动作标签召回上的差异方向。')
    p=by_pair.get(('md31_q4_cpu','md31_q8_cpu'))
    if p:
        d=p['a_minus_b_verified_action_recall'];ci=d.get('ci95')
        lead.append(f"3.1 Q4减Q8为{100*d['estimate']:.2f}个百分点"+(f"，成对95%区间[{100*ci[0]:.2f}, {100*ci[1]:.2f}]个百分点。" if ci else '。'))
        if ci and ci[0]<=0<=ci[1]:lead.append('该核心集合尚未稳定区分这两种位宽；这不是等价证明，细节退化与时序结果仍需补全。')
    if 'md2_apr_cpu' in metrics and 'md31_q4_cpu' in metrics:
        a,b=metrics['md2_apr_cpu']['object_recall']['estimate'],metrics['md31_q4_cpu']['object_recall']['estimate']
        if a is not None and b is not None and a>b:
            lead.append(f"物体标签召回则是April 2B {100*a:.1f}%、3.1 Q4 {100*b:.1f}%，因此不能给出9B在所有图像理解任务上都更强的结论。")
    if lead:body.insert(1,'<p class="finding">'+html.escape(''.join(lead))+'</p>')
    errata_path=here/'dataset_sources/core.errata.json'
    if errata_path.exists():
        errata=json.loads(errata_path.read_text());ids={qid for e in errata.get('entries',[]) for qid in e.get('question_ids',[])}
        sensitivity=[]
        for c in ORDER:
            if c not in metrics:continue
            rs=[r for r in core if r['config_id']==c and r['task']=='action' and r['question_id'] not in ids]
            sensitivity.append([NAMES[c],fmt(metrics[c]['action_recall']),fmt(metric(rs,'positive_recall'))])
        body+=['<h2>标注勘误与敏感性分析</h2>',
            '<p>追加二元题的独立视觉审核发现：389256中切蛋糕女孩坐在沙发上，原核心标签stand有误；301305仅有局部身体，不能可靠证明某些姿态的否定。审核者未接触模型输出。原核心冻结文件和原始评分均保留；下表单列剔除勘误涉及动作题后的敏感性，避免用已知问题掩盖或夸大模型差异。它不替代原始预注册结果。</p>',
            table(['配置','原冻结动作标签召回','排除勘误涉及题后的敏感性'],sensitivity),
            '<p><a href="dataset_sources/core.errata.json">完整勘误、独立审核时间和图片证据</a></p>']
    examples=[]
    for p in allcases:
        if (p['a'],p['b']) not in comparisons[:1]+comparisons[2:3]:continue
        for category,zh in [('a_only_all_known_actions_recalled','仅前者覆盖全部已知动作'),('b_only_all_known_actions_recalled','仅后者覆盖全部已知动作'),('neither_all_known_actions_recalled','双方都遗漏已知动作')]:
            for case in sorted(p['cases'].get(category,[]),key=lambda x:x['question_id'])[:2]:
                examples.append([NAMES[p['a']]+' vs '+NAMES[p['b']],zh,case['question_id'],', '.join(case['known_positive']),case['a_answer'],case['b_answer']])
    if examples:body+=['<h3>差异与共同失败原文</h3><p>每类按题目ID排序展示前2例，未按回答好坏挑选。这里只比较冻结的已知动作要点，不判定未标注额外描述是否正确；复制题目ID到逐题查看器可看原图。</p>',table(['对照','类别','题目ID','已知可见动作','前者完整回答','后者完整回答'],examples)]
    # Dedicated task/group tables do not turn repeated variants into extra scenes.
    for suite in ('boundary','temporal'):
        ss=eligible([r for r in read_rows(out/f'scores_{suite}/scored.jsonl') if r['split']=='test'])
        if not ss:continue
        detail=[]
        for c in ORDER:
            cr=[r for r in ss if r['config_id']==c]
            for condition in sorted({r['condition'] for r in cr}):
                for task in sorted({r['task'] for r in cr if r['condition']==condition}):
                    rs=[r for r in cr if r['condition']==condition and r['task']==task]
                    key='positive_recall' if task in ('action','objects') else 'exact'
                    detail.append([NAMES.get(c,c),condition,task,len(rs),fmt(metric(rs,key)),round(mean(r.get('covered',False) for r in rs) or 0,3)])
        body+=['<h2>'+('边界组' if suite=='boundary' else '时序输入组')+'：按条件与任务分开</h2>',
            '<p>原始场景证据投射到缩小/弱光/拼图后，输入是否仍可判定没有逐变体重新认证。动作列只评价原有证据标签的保留，不评价最优拒答；视频单帧与有序拼图也不代表原生视频API。</p>',
            table(['配置','条件','任务','题数','召回或该封闭任务正确率 [95%区间]','回答覆盖'],detail)]
        if suite=='boundary':
            binary=[];by_label=[];paired_retention=[];all_binary={}
            for c in ORDER:
                cr=[r for r in ss if r['config_id']==c]
                br=[r for r in cr if r['task']=='binary' and r['condition']=='verified_binary_predicate']
                if br:
                    stat=binary_summary(br);ci=binary_group_bootstrap(br,repeats=2000,metric='macro_f1_two_class')
                    all_binary[c]=dict(summary=stat,two_class_macro_ci=ci)
                    binary.append([NAMES[c],stat['n_questions'],stat['n_source_groups'],fmt(ci),pc(stat['accuracy']),pc(stat['mean_fpr']),pc(stat['coverage'])])
                    for label,m in stat['per_predicate'].items():
                        by_label.append([NAMES[c],label,m['n_positive'],m['n_negative'],m['tp'],m['fp'],m['tn'],m['fn_answered'],m['abstained_or_failed_positive']+m['abstained_or_failed_negative'],m.get('unparsed_non_abstention_responses',0),pc(m['precision']),pc(m['recall']),pc(m['two_class_macro_f1']),pc(m['fpr'])])
                baseline={r['scene_id']:r for r in cr if r['task']=='action' and r['condition']=='full_378'}
                for condition in sorted({r['condition'] for r in cr if r['task']=='action'}-{'full_378'}):
                    comparisons=[]
                    for r in cr:
                        if r['task']!='action' or r['condition']!=condition:continue
                        b=baseline.get(r['scene_id']);a=r.get('positive_recall');v=b.get('positive_recall') if b else None
                        if a is not None and v is not None:comparisons.append(dict(source_group_id=r['source_group_id'],difference=a-v))
                    if comparisons:paired_retention.append([NAMES[c],condition,fmt(metric(comparisons,'difference'))])
            write_json(out/'boundary_binary_test_metrics.json',all_binary)
            body+=['<h3>可核验正负例的动作辨析</h3><p>这四类视觉谓词分别是手机贴耳、手高于头、容器在嘴边、坐卧姿态；它们不能替代“打电话意图”“伸懒腰”“喝水过程”等完整动作语义。每类均有明确审核阳性和阴性，未标注动作没有被当作阴性；拒答与运行失败都不算真阴性。F1同时考虑两类，跨谓词等权；FPR需结合覆盖率阅读。</p>',
                table(['配置','测试题','独立源','两类macro-F1 [95%区间]','正确率','平均FPR','覆盖率'],binary),
                '<p>二元解析要求明确的yes/no起始回答，未遵循格式的自然语言另计“未解析”，不能直接解释为看错图像。该闭集接口指标含格式遵循因素；原文和未解析数量保留，不以它单独概括模型视觉能力。</p>',
                '<details><summary>按视觉谓词的混淆计数、precision/recall/F1与FPR</summary>'+table(['配置','谓词','阳性n','阴性n','TP','FP','TN','回答FN','拒答/未解析/失败','其中非拒答未解析','Precision','Recall','两类F1','FPR'],by_label)+'</details>',
                '<h3>相同源场景的条件变化</h3><p>差值为该条件减全景378px的已知标签召回，按源场景成对。变体未逐一重新判定可见性，因此只衡量识别保留，不能把严重遮挡后的合理拒答判成不懂图像。真值ROI是带位置答案的上界，不能冒充实际检测方案。</p>',
                table(['配置','条件','相对全景378的成对召回差值 [95%区间]'],paired_retention)]
    return ''.join(body)


def pc(value):return f'{100*value:.1f}%' if value is not None else '—'


def answer_viewer(here, questions, runs):
    """Local standalone pagination; no server, network upload, or file-fetch CORS."""
    here=Path(here);qindex={q['question_id']:q for q in questions}
    latest={}
    for r in runs:latest[(r['config_id'],r['question_id'])]=r
    data=[]
    for (c,qid),r in latest.items():
        q=qindex.get(qid,{})
        data.append(dict(config=c,qid=qid,suite=q.get('suite',''),split=q.get('split',''),condition=q.get('condition',''),
            image=q.get('image_path',''),question=q.get('question',''),truth=q.get('answer_spec',{}),
            status=r.get('status'),answer=r.get('answer',r.get('error','')),metrics=r.get('metrics',{})))
    dest=here/'results/answers.html'
    payload=json.dumps(data,ensure_ascii=False).replace('<',chr(92)+'u003c')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Moondream 第二轮逐题回答</title>
<style>body{font:15px/1.6 system-ui;max-width:1100px;margin:24px auto;background:#f7f9fc;padding:0 15px}input,select,button{padding:8px;margin:4px}article{background:white;border:1px solid #ccd7e5;margin:18px 0;padding:16px}img{max-width:756px;max-height:450px;display:block}pre{white-space:pre-wrap;overflow-wrap:anywhere}#controls{position:sticky;top:0;background:#e8eff7;padding:8px}</style>
<h1>逐题图片、冻结评分依据与原始回答</h1><p>每页10条。保留全部尝试的原始JSONL另存；这里固定展示最后一次时间顺序记录，不按好坏挑选。图片仅本地读取。</p>
<div id="controls"><select id="model"><option value="">全部配置</option></select><select id="suite"><option value="">全部组</option><option>core</option><option>boundary</option><option>temporal</option></select><select id="split"><option value="">开发+测试</option><option>test</option><option>dev</option></select><input id="search" placeholder="题目ID、问题、回答或条件"><button id="prev">上一页</button><button id="next">下一页</button><span id="count"></span></div><main id="answers"></main>
<script>const data=PAYLOAD;let page=0;const byId=x=>document.getElementById(x);for(const c of [...new Set(data.map(r=>r.config))].sort()){const o=document.createElement('option');o.value=c;o.textContent=c;byId('model').append(o)}
function el(t,s){const e=document.createElement(t);e.textContent=s;return e}function render(){const search=byId('search').value.toLowerCase();const rs=data.filter(r=>(!byId('model').value||r.config===byId('model').value)&&(!byId('suite').value||r.suite===byId('suite').value)&&(!byId('split').value||r.split===byId('split').value)&&(!search||[r.qid,r.question,r.answer,r.condition].join(' ').toLowerCase().includes(search)));page=Math.max(0,Math.min(page,Math.ceil(rs.length/10)-1));byId('answers').replaceChildren();byId('count').textContent=`${rs.length}条 · 第${page+1}/${Math.max(1,Math.ceil(rs.length/10))}页`;for(const r of rs.slice(page*10,page*10+10)){const a=document.createElement('article');a.append(el('h3',`${r.config} · ${r.qid}`),el('p',`${r.suite} / ${r.split} / ${r.condition} / ${r.status}`));if(r.image){const i=document.createElement('img');i.src=r.image;i.loading='lazy';i.alt='公开测试图片';a.append(i)}a.append(el('p',r.question),el('pre','原始回答：'+r.answer));const d=document.createElement('details');d.append(el('summary','冻结评分依据与运行指标'),el('pre',JSON.stringify({truth:r.truth,metrics:r.metrics},null,2)));a.append(d);byId('answers').append(a)}}
for(const x of ['model','suite','split','search'])byId(x).addEventListener(x==='search'?'input':'change',()=>{page=0;render()});byId('prev').onclick=()=>{page--;render()};byId('next').onclick=()=>{page++;render()};render();</script></html>'''.replace('PAYLOAD',payload)
    dest.write_text(page)
    link=here/'answers.html'
    if not link.exists():link.symlink_to(dest)
    return len(data)


def model_inventory(here, configs):
    here=Path(here);path=here.parent/'moondream_benchmark_20261105/results/manifest.json'
    manifest=json.loads(path.read_text());index={m['id']:m for m in manifest['models']}
    data=[];selected=[]
    for config in configs:
        c=config['id'];m=index.get(c)
        if not m:continue
        selected.append(m);s=m.get('source',{})
        data.append([NAMES.get(c,c),s.get('model_id','未确定'),s.get('revision','未确定'),m.get('precision',''),
            round(m.get('total_asset_bytes',0)/2**30,3),s.get('architecture_parameter_count','未核定')])
    common={k:manifest[k] for k in ['tokenizers','gpt2_tokenizer','starmie_revision','git_revisions','python_versions','executables','runtime_overrides','tokenizer_conformance','legacy_tokenizer_conformance','reference_adapter_snapshot_note','external_reference_code','llama_version_output','final_inference_code_hashes'] if k in manifest}
    write_json(here/'results/reused_model_manifest.json',dict(source_manifest=str(path),models=selected,shared_tokenizers_and_runtime=common))
    return '<h2>模型来源与真实精度范围</h2><p>模型与权重均复用现有资产。以下大小包含该配置声明的视觉/投影等组件，参数量依据浮点架构核查，不使用打包量化张量元素数。“原版9B”是发布时FP8专家与BF16其余权重的CPU参考适配，运行时有FP32展开，不是全BF16检查点，也不是原生FP8 CPU加速。</p>'+table(['配置','模型ID','修订SHA','量化范围/精度','资产GiB','架构参数量'],data)+'<p><a href="results/reused_model_manifest.json">完整资产哈希、基座、校准、分组粒度、tokenizer与运行时信息</a>。未公开的信息保留未知，不补写推测值。</p>'
