"""Build an honest local Chinese report and audit all required work before completion."""
import argparse
import collections
import csv
import hashlib
import html
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
R=HERE/'results'


def read(path,default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def rows(path):
    if not Path(path).exists():return []
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def save(path,obj):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(path)


def esc(value):return html.escape(str(value))

def table(headers,items):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in row)+'</tr>' for row in items)+'</tbody></table></div>'


def asset_audit(configs,full_hash=False):
    manifest=read(HERE.parent/'moondream_benchmark_20261105/results/manifest.json',{})
    index={m['id']:m for m in manifest.get('models',[])}
    assets={a['path']:a for c in configs for a in index.get(c,{}).get('assets',[])}
    for tokenizer in manifest.get('tokenizers',[]):assets[tokenizer['path']]=tokenizer
    previous={a['path']:a for a in read(R/'round2_asset_integrity.json',[])}
    output=[]
    for path,a in assets.items():
        p=Path(path);row=dict(path=path,expected_sha256=a.get('sha256'))
        if p.is_file():
            st=p.stat();row.update(size=st.st_size,mtime_ns=st.st_mtime_ns,
                unchanged_size_and_mtime=st.st_size==a['size'] and st.st_mtime_ns==a['mtime_ns'])
            old=previous.get(path,{})
            if old.get('actual_sha256') and old.get('size')==st.st_size and old.get('mtime_ns')==st.st_mtime_ns:
                row['actual_sha256']=old['actual_sha256']
            elif full_hash:
                with p.open('rb') as f:row['actual_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
            row['ok']=row.get('actual_sha256')==a.get('sha256') if row.get('actual_sha256') else row['unchanged_size_and_mtime']
        else:row.update(ok=False,error='missing immutable asset')
        output.append(row)
    save(R/'round2_asset_integrity.json',output)
    return output


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true');args=ap.parse_args()
    matrix=read(R/'runtime_matrix.json',dict(runnable=[],unavailable=[]))
    from execution_policy import expected_configs, policy
    historical = matrix.get('historical_runnable', matrix['runnable'])
    configs=[c['id'] for c in historical]
    allq=[];allruns=[];coverage=[];problems=[]
    for suite in ('core','boundary','temporal','cue_ablation'):
        manifest=HERE/f'frozen/{suite}.questions.jsonl'
        freeze=read(HERE/f'frozen/{suite}.freeze.json',{})
        questions=rows(manifest);runs=rows(R/f'{suite}_runs.jsonl');allq+=questions;allruns+=runs
        digest=hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else None
        if not freeze.get('validation',{}).get('ok') or freeze.get('manifest_sha256')!=digest:
            problems.append(suite+':题库未冻结或哈希不一致')
        qids={q['question_id'] for q in questions}
        latest={(r['config_id'],r['question_id']):r for r in runs if r.get('manifest_sha256')==digest}
        observed=set(latest)
        expected={(c['id'],q) for c in expected_configs(matrix,suite) for q in qids}
        missing=expected-observed
        coverage.append([suite,len(questions),len({q['scene_id'] for q in questions}),len(expected),len(observed&expected),len(missing)])
        if missing:problems.append(f'{suite}: {len(missing)} 模型×题目尚未尝试')
        errors=[key for key,r in latest.items() if r.get('status')=='error']
        if errors:problems.append(f'{suite}: {len(errors)} 最后一次尝试仍错误，需修复或审计为不支持')
        if not questions:problems.append(suite+': 无题库')
        save(R/f'{suite}_missing.json',sorted([list(x) for x in missing]))
        if questions and runs and suite != 'cue_ablation':
            ontology=Path(freeze.get('ontology_path',str(HERE/'frozen/ontology.json')))
            if not ontology.is_file() or (freeze.get('ontology_sha256') and hashlib.sha256(ontology.read_bytes()).hexdigest()!=freeze['ontology_sha256']):
                problems.append(suite+': 冻结词表不存在或哈希不一致')
                continue
            cmd=[sys.executable,str(HERE/'evaluation/score.py'),'--manifest',str(manifest),'--runs',str(R/f'{suite}_runs.jsonl'),
                 '--ontology',str(ontology),'--out',str(R/f'scores_{suite}'),
                 '--attempt-policy','latest-chronological']
            fingerprint=dict(manifest=digest,ontology=hashlib.sha256(ontology.read_bytes()).hexdigest(),
                runs=hashlib.sha256((R/f'{suite}_runs.jsonl').read_bytes()).hexdigest(),
                scorer=hashlib.sha256((HERE/'evaluation/score.py').read_bytes()).hexdigest(),attempt_policy='latest-chronological')
            cached=read(R/f'scores_{suite}/input_fingerprint.json')
            if cached!=fingerprint or not (R/f'scores_{suite}/summary.json').is_file():
                # Persist diagnostics. A scorer failure prevents a completion claim.
                with (R/f'score_{suite}.log').open('w') as log:
                    done=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
                if done.returncode:problems.append(suite+': 评分失败，见日志')
                else:save(R/f'scores_{suite}/input_fingerprint.json',fingerprint)
    if not configs:problems.append('没有通过冒烟并冻结的运行矩阵')
    from temporal_fusion import build as build_fusion
    try:
        fusion=build_fusion(HERE)
        if not fusion.get('complete'):problems.append('100段主视频的5帧固定融合尚未全部完成')
    except Exception as exc:
        fusion=dict(error=repr(exc));problems.append('时序融合校验失败：'+repr(exc))
    box=read(HERE/'box_runtime/results/completion.json',{})
    if not box.get('complete'):problems.append('16GB部署筛选/优化/持续回放未全部验收')
    integrity=asset_audit(configs,full_hash=not args.partial)
    if any(not a.get('ok') for a in integrity):problems.append('复用模型资产校验失败')
    if not args.partial:
        import psutil
        leftovers=[]
        for p in psutil.process_iter(['pid','cmdline']):
            try:
                cmd=' '.join(p.info['cmdline'] or [])
                if str(HERE) in cmd and any(s in cmd for s in ('runtime/native_worker.py','runner.py --worker','box_runtime/benchmark_box.py --worker')):
                    leftovers.append(dict(pid=p.pid,command=cmd))
            except psutil.Error:pass
        save(R/'final_process_audit.json',dict(leftover_model_workers=leftovers,at=time.time()))
        if leftovers:problems.append('本次模型子进程尚未全部释放')
    body=['<h1>Moondream 第二轮：人物动作与盒子部署</h1>',
        '<p class="status">'+('阶段结果，尚未完成全部任务' if problems else '所有已授权阶段已完成并通过完整性核验')+'</p>',
        '<p>来源为公开数据的原始人工标注，加上本次独立助理视觉复核；本次未新增真人标注。未复核代理标签、已视觉核验子集分开统计。主测试仅英文，不以文风评优。</p>',
        '<p>核心题库按80开发/320测试源场景划分；变体不增加独立场景数。小人物与易混动作的可见证据不足时保留不确定，不强制用源视频的整段标签当帧真值。历史2B GGUF与当前2B分属不同基座，原始9B CPU参考与SkyVision的差异包含引擎/算术，QAT额外训练不等于纯位宽消融。</p>',
        '<h2>覆盖与未完成项</h2>',table(['组','题数','场景数（变体未去重）','预期模型×题','已尝试','尚缺'],coverage)]
    if problems:body.append('<ul>'+''.join('<li>'+esc(x)+'</li>' for x in problems)+'</ul>')
    amendment=policy()
    if amendment:
        body.append('<h2>用户批准的范围调整</h2><p>2026年11月9日取消 April 2B torchao PTQ8 CPU 路径的后续边界、时序与盒子测试：新图约97秒，而同基座原版约9秒，核心测试未显示稳定效果收益。已完成的1200条核心答案完整保留；取消项目不计为已测试、OOM或不支持。其他量化路径（包括GGUF Q8）继续执行。覆盖表按调整后的范围计算：核心13个配置，边界与时序各12个配置。</p><p><a href="execution_scope_amendment.json">范围调整、证据与原始矩阵记录</a></p>')
    body.append('<h2>模型运行状态</h2>')
    counter=collections.Counter((r['config_id'],r.get('status')) for r in allruns)
    body.append(table(['模型配置','成功原始尝试','运行失败原始尝试（含OOM）','接口不支持'],[[c,counter[c,'ok'],sum(v for (cfg,status),v in counter.items() if cfg==c and status not in ('ok','unsupported')),counter[c,'unsupported']] for c in configs]))
    if matrix['unavailable']:body.append('<h3>加载/冒烟不可运行组合</h3><pre>'+esc(json.dumps(matrix['unavailable'],ensure_ascii=False,indent=2))+'</pre>')
    stats=[]
    for c in configs:
        rs=[r for r in allruns if r['config_id']==c and r.get('status')=='ok']
        latency=sorted(r.get('outer_client_e2e_s',r.get('metrics',{}).get('e2e_s',0)) for r in rs)
        stats.append([c,len(rs),round(latency[len(latency)//2],3) if latency else None,
            round(max((r.get('resources',{}).get('pss_peak',0) for r in rs),default=0)/2**30,2),
            sum(bool(r.get('metrics',{}).get('truncated')) for r in rs)])
    body+=['<h2>能力组运行成本</h2><p>以下混合了不同题长、分辨率及同图编码复用，仅用于审计工作量，不能作为盒子新帧速度推荐。盒子正式计时另见后文。</p>',
        table(['配置','成功问答数','能力组问答中位秒（非新帧基准）','采样PSS峰值GiB','达到输出上限'],stats)]
    from report_analysis import build, answer_viewer, model_inventory
    body.append(build(HERE))
    from cue_ablation import build_report as build_cue
    cue_summary, cue_body = build_cue(HERE)
    body.append(cue_body)
    if not cue_summary['complete']:
        problems.append('新增红框/无框成对对照尚未完成')
    body.append(model_inventory(HERE,historical))
    answer_viewer(HERE,allq,allruns)
    if fusion.get('configs'):
        from report_analysis import fmt, NAMES
        body+=['<h2>五帧独立推理后的固定融合</h2>',
            '<p>每段主视频的5帧分别编码、独立回答，使用冻结动作词表解析后取并集。这是动作存在的简单融合基线，没有人物跟踪，不能把多人分别坐着与站着解释为同一人起身；穿/脱方向仅依赖单帧本身表达，不凭并集推断。</p>',
            table(['配置','测试视频数','五帧均成功','片段已知动作召回 [95%区间]','五次完整新帧成本中位秒'],
                [[NAMES.get(c,c),s['n_test_clips'],s['n_complete_test_clips'],fmt(s['verified_sequence_action_recall']),round(s['median_five_frame_compute_s'],3) if s['median_five_frame_compute_s'] is not None else '—'] for c,s in fusion['configs'].items()]),
            '<p>以上成本合计五次新帧完整计算；不是单帧延迟、首次动作识别延迟，也不含等待未来帧到来的时间。逐帧证据及失败保存在results/temporal_fusion_runs.jsonl。</p>']
    direction=read(HERE/'dataset_sources/directional_evidence.verified.json')
    if direction:
        body+=['<h2>穿脱方向：独立证据与样本限制</h2>',
            '<p>另外仅有7段经复核确认同一人物服装前后变化的方向证据。它们不认证具体外套材质/类别，也不能支持稳定的模型排名。固定五帧并集未推断人物身份和动作方向；把dressing关键词当作“正在穿外套”的正确答案会夸大能力，故未这样计分。</p>',
            table(['视频','划分','已审方向','之前帧','之后帧','视觉证据'],[[e['video_id'],e['split'],e['observed_direction'],e['before_frames'],e['after_frames'],e['direction_evidence']] for e in direction['entries']]),
            '<p><a href="dataset_sources/directional_evidence.verified.json">每帧时间、原图路径、同人依据与审核记录</a>；逐题回答可在分页查看器按视频ID检索。</p>']
    for suite in ('core','boundary','temporal'):
        summary=read(R/f'scores_{suite}/summary.json')
        if summary is not None:
            body+=['<h2>'+esc(suite)+' 评分明细</h2>',
                '<p>非穷尽的动作/物体标注只能给已知标签上的召回或已知状态F1，不能冒称完整准确率；拒答同时报告覆盖率。</p>',
                '<details><summary>完整分层指标与置信区间</summary><pre>'+esc(json.dumps(summary,ensure_ascii=False,indent=2))+'</pre></details>']
    body+=['<h2>16GB无独显部署与优化</h2>',
        '<p>CPU与AMD核显共用内存，目标12GiB推理预算并另测10GiB，禁止NVIDIA参与。32GiB物理宿主的cgroup模拟不完全等价实际16GiB盒子，尤其UMA驱动页不一定进入cgroup计费，需PSS与DRM去重核对。速度必须包括新图编码、检测/裁剪、生成、排队及传输，不能用同图缓存冒充新帧理解。</p>',
        '<pre>'+esc(json.dumps(box,ensure_ascii=False,indent=2))+'</pre>',
        '<h2>逐题原始答案与复现</h2><p><a href="answers.html">打开本地分页查看器：可按模型、测试组、开发/测试划分和题目搜索</a>。坏答案、失败和截断均保留；所有尝试原文位于results/*_runs.jsonl，时间顺序选择依据位于scores_*/attempt_selection.jsonl。视频仅本机研究使用，不打包再分发。</p>']
    from box_report import build as build_box
    body.insert(-1,build_box(HERE))
    body.append('<p><a href="results/round2_asset_integrity.json">复用模型文件完整性审计</a> · <a href="execution_manifest.json">执行环境与代码指纹</a> · <a href="APPROVED_PLAN.txt">批准的完整方案</a>。'+('阶段报告目前只检查资产大小/修改时间，最终结案另核SHA256。' if args.partial else '最终资产审计核对SHA256，原始发布9B权重未重下或改写。')+'</p>')
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Moondream第二轮</title><style>body{max-width:1450px;margin:30px auto;padding:0 20px;background:#f7f9fc;color:#172b43;font:15px/1.7 system-ui}h1,h2{color:#183d68}.status{padding:14px;background:#fff1cc;font-weight:bold}table{border-collapse:collapse;background:white}td,th{border:1px solid #ccd7e5;padding:8px}.scroll{overflow:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#edf1f6;padding:10px}details{border-bottom:1px solid #cbd4e0;padding:8px}img{max-width:100%;height:auto}</style>'+''.join(body)+'</html>'
    (HERE/'report.html').write_text(page)
    with (R/'runtime_summary.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['config','successful_qa','ability_qa_median_s_not_new_frame','peak_pss_gib','truncated_n']);writer.writerows(stats)
    save(R/'completion.json',dict(complete=not problems,problems=problems,coverage=coverage,at=time.time(),report=str(HERE/'report.html'),box_complete=box.get('complete',False),user_scope_amendment=amendment))
    print(json.dumps(dict(complete=not problems,problems=problems),ensure_ascii=False))
    if problems and not args.partial:raise SystemExit(2)


if __name__=='__main__':main()
