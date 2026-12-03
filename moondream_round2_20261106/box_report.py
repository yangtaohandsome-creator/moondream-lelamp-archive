"""Interpret guarded box runs without equating capability cache timing to video."""
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import html

from report_analysis import table, fmt


def rows(path):
    if not Path(path).exists():return []
    output=[]
    for x in Path(path).read_text().splitlines():
        try:output.append(json.loads(x))
        except ValueError:pass
    return output


def read(path,default=None):return json.loads(Path(path).read_text()) if Path(path).exists() else default


def percentile(values,p):
    xs=sorted(values)
    return xs[min(len(xs)-1,max(0,math.ceil(p*len(xs))-1))] if xs else None


def num(v,digits=3):return round(v,digits) if v is not None else '—'


def pc(v):return f'{100*v:.1f}%' if v is not None else '—'


def placement(config):
    return 'CPU文本＋AMD核显视觉（实验适配）' if config.get('engine')=='box_sky' and config.get('profile')=='amd-vulkan' else 'AMD核显文本与视觉＋CPU辅助' if config.get('profile')=='amd-vulkan' else 'CPU'


def speed_summary(records,repeats=2000):
    measured=[r for r in records if not r.get('warmup') and r.get('status')=='ok' and r.get('fresh') is True]
    groups={}
    for r in measured:groups.setdefault(r['question']['source_group_id'],[]).append(r['outer_client_e2e_s'])
    values=[x for g in groups.values() for x in g]
    group_values=list(groups.values());rng=random.Random(20261106)
    draws=[]
    if len(group_values)>=2:
        for _ in range(repeats):
            sample=[v for g in rng.choices(group_values,k=len(group_values)) for v in g]
            draws.append([statistics.median(sample),percentile(sample,.95)])
    ci=[]
    for i in range(2):
        xs=sorted(r[i] for r in draws)
        ci.append([percentile(xs,.025),percentile(xs,.975)] if xs else None)
    return dict(n=len(values),n_independent_images=len(groups),p50_s=statistics.median(values) if values else None,p95_s=percentile(values,.95),
        p50_ci95=ci[0],p95_ci95=ci[1],bootstrap_unit='independent source scene, retain all five correlated repetitions',
        by_scene={g:dict(n=len(v),median_s=statistics.median(v),min_s=min(v),max_s=max(v)) for g,v in groups.items()})


def telemetry(directory):
    samples=[];guards=[]
    for p in Path(directory).glob('guard-*/run.json'):
        g=read(p,{});guards.append(g)
        samples+=rows(p.parent/'telemetry.jsonl')
    peaks={}
    for k in ['process_tree_pss_bytes','pss_plus_amd_resident_conservative_bytes','amd_unique_client_resident_bytes','memory_current_bytes','memory_swap_current_bytes','amd_system_gpu_busy_percent']:
        vals=[s[k] for s in samples if isinstance(s.get(k),(int,float))]
        peaks[k]=max(vals) if vals else None
    peaks['n_samples']=len(samples)
    peaks['nvidia_violation']=any(g.get('nvidia_device_violation') for g in guards)
    peaks['oom']=any(g.get('oom_kill_detected') for g in guards)
    peaks['resident_budget_violation']=any(g.get('resident_budget_violation') for g in guards)
    temps={};powers={}
    for sample in samples:
        for k,v in sample.get('temperatures_millicelsius',{}).items():
            if v is not None:temps[k]=max(temps.get(k,v),v)
        for k,v in sample.get('power_microwatts',{}).items():
            if v is not None:powers[k]=max(powers.get(k,v),v)
    peaks.update(temperatures_peak_millicelsius=temps,power_peak_microwatts=powers)
    return peaks


def build(here):
    here=Path(here);root=here/'box_runtime/results';out=here/'results'
    completion=read(root/'completion.json',{});freeze=read(root/'winners.freeze.json',{})
    from importlib.util import spec_from_file_location,module_from_spec
    import sys
    sys.path.insert(0,str(here/'box_runtime'))
    spec=spec_from_file_location('_box_report_controller',here/'box_runtime/benchmark_box.py');controller=module_from_spec(spec);spec.loader.exec_module(controller)
    jobs=[]
    for directory in sorted((root/'jobs').glob('*')):
        job=read(directory/'job.json',{});done=read(directory/'done.json',{});c=job.get('config',{})
        if not job:continue
        records=controller.accepted_records(directory,c,stream=bool(job.get('stream')))
        item=dict(name=directory.name,path=str(directory),phase=job.get('phase'),config=c,status=done.get('status','running_or_interrupted'),
            done=done,resources=telemetry(directory),valid_records=len(records),attempts=rows(directory/'attempts.jsonl'))
        if done.get('status')=='complete':item['audit_errors']=controller.audit_job(directory)
        if job.get('phase')=='new_image_speed':item['fresh_speed']=speed_summary(records)
        jobs.append(item)
    (out/'box_readable_summary.json').write_text(json.dumps(dict(completion=completion,winner_freeze=freeze,jobs=jobs),ensure_ascii=False,indent=2))
    if not jobs:return '<p>盒子组尚未进入实际模型测量。引擎、资源限制和冻结题库已准备，控制器将按序启动；当前不能给出已通过16GB验证的最终推荐。</p>'
    main=[];detail=[];continuous=[];ablation=[]
    lookup={j['name']:j for j in jobs}
    recommendations=[]
    for c in freeze.get('configs',[]):
        test=lookup.get('test320-'+c['id'],{});speed=lookup.get('speed30x5-'+c['id'],{});stream=lookup.get('stream30min-'+c['id'],{})
        dev=lookup.get('dev80-'+c['id'],{});qs=test.get('done',{}).get('summary',{});bi=qs.get('binary_action_predicates',{})
        timing=speed.get('fresh_speed',{});res=test.get('resources',{});st=stream.get('done',{})
        p50,p95=timing.get('p50_s'),timing.get('p95_s')
        tier='尚未完成计时' if p50 is None or p95 is None else '优选延迟档' if p50<=3 and p95<=5 else '备选延迟档' if p50<=5 and p95<=8 else '未达到几秒延迟目标'
        accepted=completion.get('complete') and all(j.get('status')=='complete' and not j.get('audit_errors') for j in [test,speed,stream])
        pss=res.get('pss_plus_amd_resident_conservative_bytes')
        main.append([c['id'],placement(c),c.get('threads'),c.get('input_edge',378),c.get('max_tokens',48),c.get('image_strategy','full'),
            pc(bi.get('macro_f1_two_class')),pc(bi.get('mean_fpr')),pc(qs.get('open_action_positive_recall')),
            num(p50),num(p95),str(timing.get('n'))+'/'+str(timing.get('n_independent_images')),
            num(pss/2**30 if pss is not None else None),tier,'通过' if accepted else '待验收'])
        recommendations.append(dict(config=c,tier=tier,accepted=bool(accepted),dev_selection_summary=dev.get('done',{}).get('summary'),test_summary=qs,fresh_speed=timing,stream_summary=st))
    for j in jobs:
        d=j['done'];s=d.get('summary',{});b=s.get('binary_action_predicates',{});r=j['resources']
        pss=r.get('pss_plus_amd_resident_conservative_bytes')
        detail.append([j['phase'],j['name'],j['status'],j['valid_records'],num(s.get('p50_s')),pc(b.get('macro_f1_two_class')),pc(b.get('mean_fpr')),pc(s.get('open_action_positive_recall')),
            num(pss/2**30 if pss is not None else None),r.get('oom'),r.get('resident_budget_violation'),r.get('nvidia_violation')])
        if j['phase']=='continuous_real_video':
            continuous.append([j['name'],j['status'],num(d.get('wall_runtime_s'),1),d.get('n_fresh_frame_results'),d.get('n_unique_frame_hashes'),
                num(d.get('p50_result_age_s')),num(d.get('p95_result_age_s')),d.get('n_test_videos_observed'),num(d.get('available_unique_public_video_duration_s'),1)])
        if j['phase'] in ('thread_tune','batch_tune','output_and_roi_tune','full_dev_quality'):
            c=j['config'];ablation.append([c['id'],j['phase'],c.get('threads'),c.get('ubatch'),c.get('input_edge',378),c.get('max_tokens',48),c.get('image_strategy','full'),
                j['status'],pc(b.get('macro_f1_two_class')),pc(s.get('open_action_positive_recall')),num(s.get('p50_s'))])
    (out/'box_recommendations.json').write_text(json.dumps(recommendations,ensure_ascii=False,indent=2))
    with (out/'box_jobs.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['phase','job','status','valid_records','mixed_question_median_s','binary_two_class_macro_f1','mean_fpr','open_action_recall','pss_plus_drm_peak_gib','oom','resident_violation','nvidia_violation']);w.writerows(detail)
    plot=''
    points=[r for r in recommendations if r['fresh_speed'].get('p50_s') is not None and r['test_summary'].get('binary_action_predicates',{}).get('macro_f1_two_class') is not None]
    if points:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        (out/'figures').mkdir(exist_ok=True)
        fig,ax=plt.subplots(figsize=(10,6))
        for i,r in enumerate(points):
            x=r['fresh_speed']['p50_s'];y=100*r['test_summary']['binary_action_predicates']['macro_f1_two_class'];ci=r['fresh_speed'].get('p50_ci95')
            ax.errorbar(x,y,xerr=[[x-ci[0]],[ci[1]-x]] if ci else None,fmt='o',capsize=4,color='#d47a48' if r['config'].get('profile')=='cpu' else '#357ba2',label=str(i+1)+': '+r['config']['id'])
            ax.annotate(str(i+1),(x,y),xytext=(6,5),textcoords='offset points')
        ax.axvline(3,color='#6a8c70',ls='--',alpha=.6);ax.axvline(5,color='#bd9c43',ls='--',alpha=.6)
        ax.set_xlabel('Fresh full-result latency p50 (s), including preprocessing');ax.set_ylabel('Audited binary-predicate two-class macro-F1 (%)')
        ax.set_ylim(0,100);ax.grid(alpha=.2);ax.legend(fontsize=7);fig.tight_layout();fig.savefig(out/'figures/box_latency_quality.png',dpi=160);plt.close(fig)
        plot='<p><img src="results/figures/box_latency_quality.png" alt="盒子候选新帧延迟与已审谓词F1权衡"></p>'
    body=['<h3>按开发集冻结的候选与最终测试</h3><p>候选由开发集选定，封存测试成绩仅用于检验，不按测试集重选更好看的配置。F1是四种已审核视觉谓词的两类macro-F1，不能当全部细动作准确率。表中PSS与AMD驻留内存之和采用保守上界，可能包含CPU映射重复页，仍受采样峰值遗漏限制。</p>',
        table(['配置','设备','线程','输入边长','输出token上限','输入策略','测试谓词macro-F1','已知负例平均误报率','动作正例召回','新帧p50秒','新帧p95秒','问答数/独立图片数','PSS+核显峰GiB','延迟档','总验收'],main),plot,
        '<p>新帧计时采用30幅代表画面各重复5次，首次预热排除，每次都重新编码；推理常驻但不复用旧画面前缀。逐场景重复分布、按场景重采样的p50/p95区间保存在完整JSON。普通筛选表混合了不同问题长度，不作速度推荐。</p>',
        '<h3>持续真实视频回放</h3>',table(['配置','状态','持续墙钟秒','新帧回答数','不同帧哈希数','结果年龄p50秒','结果年龄p95秒','经过片段数','可用唯一视频总秒'],continuous),
        '<p>按墙钟读取最新帧，慢时丢弃过期帧，队列不累积。源片段重复只能证明热稳定性，不能增加独立能力样本。三次结果多数平滑在每段视频开始时清空，原始与平滑结果、证据窗口及最早证据到输出年龄均保留。源视频只有稀疏帧复核，尚不能严格计算整段无动作误报/小时、所有短动作漏检率或首次正确识别延迟，未用source未标注区间伪造负例。</p>',
        '<h3>逐项开发优化及其质量代价</h3>',table(['配置','阶段','线程','ubatch','边长','token上限','输入策略','状态','谓词macro-F1','动作正例召回','问答中位秒'],ablation),
        '<p>HOG检测是真实CPU检测器，所有检测、ROI裁剪与串行多人推理成本均计入；它对室内小人物可能漏检，漏检产生的unclear计入覆盖与质量损失。真值ROI仅在独立边界诊断中使用，未作为部署成绩。</p>',
        '<details><summary>全部候选、OOM、失败与资源审计</summary>'+table(['阶段','任务','状态','有效记录','混合题中位秒','谓词macro-F1','误报率','动作正例召回','PSS+DRM峰GiB','OOM','驻留超预算','NVIDIA违规'],detail)+'</details>',
        '<p><a href="results/box_readable_summary.json">完整测量、置信区间、温度/功耗传感器与失败记录</a> · <a href="results/box_jobs.csv">盒子组汇总CSV</a> · <a href="results/box_recommendations.json">冻结候选与推荐验收依据</a>。</p>']
    links=[]
    for j in jobs:
        name=html.escape(j['name'],quote=True)
        for file,label in [('runs.jsonl','逐题原始输出'),('stream.jsonl','持续视频逐帧原始输出'),('job.json','固定输入与参数'),('load.json','真实加载命令')]:
            if (Path(j['path'])/file).is_file():
                links.append('<li><a href="box_runtime/results/jobs/'+name+'/'+file+'">'+name+' · '+label+'</a></li>')
    body.append('<details><summary>所有盒子子实验的完整原文、参数和可复现命令</summary><ul>'+''.join(links)+'</ul></details>')
    return ''.join(body)
