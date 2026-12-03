"""Transparent diagnostic scoring, CSV/plots/offline Chinese HTML report."""
import json,re,csv,statistics,math,html,collections,time
from pathlib import Path
from benchmark import candidates,tasks,readrows,save
from adapters import HERE,DATA
R=HERE/'results';FIG=HERE/'figures';FIG.mkdir(exist_ok=True)
dataset=json.loads((HERE/'data/dataset.json').read_text());truth={x['id']:x for x in dataset}
def normalized(s):return ''.join(c for c in s.lower() if c.isalnum())
def lev(a,b):
 row=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  new=[i]
  for j,y in enumerate(b,1):new.append(min(new[-1]+1,row[j]+1,row[j-1]+(x!=y)))
  row=new
 return row[-1]
def iou(a,b):
 inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));area=lambda x:max(0,x[2]-x[0])*max(0,x[3]-x[1])
 return inter/max(1e-12,area(a)+area(b)-inter)
def score(r):
 ans=r.get('answer','');s=ans.strip().lower();gt=truth[r['sample']];out={}
 out['characters']=len(ans);out['empty']=not s;out['unicode_replacements']=ans.count('\ufffd')
 q=r.get('question','');qcore=re.split(r'[?？。]',q)[0];out['question_echo_only']=len(normalized(qcore))>=8 and normalized(ans) in (normalized(q),normalized(qcore))
 han=len(re.findall(r'[\u4e00-\u9fff]',ans));letters=len(re.findall(r'[a-zA-Z]',ans));out['han_ratio']=han/max(1,han+letters)
 out['chinese_followed']=han>0 and out['han_ratio']>=.5 and not out['question_echo_only'] and normalized(ans)!=normalized(r.get('question',''))
 grams=[ans[i:i+4] for i in range(max(0,len(ans)-3))];out['repeat_4gram_fraction']=1-len(set(grams))/len(grams) if grams else 0
 out['chars_per_e2e_s']=len(ans)/r['e2e_s'] if r.get('e2e_s') else None
 n=r.get('n_tokens');out['tokens_per_query_s']=n/r['query_s'] if n and r.get('query_s') else None
 out['post_first_visible_tokens_per_s']=(n-1)/r['decode_s'] if n and n>1 and r.get('decode_s') else None
 if r['group']=='detect':
  out['raw_instrumented_token_count']=r.get('n_tokens');out['n_tokens']=None;out['tokens_per_query_s']=None;out['post_first_visible_tokens_per_s']=None;out['token_count_note']='Region-head transitions are not language answer tokens; raw instrumentation retained separately'
  boxes=[]
  try:
   obj=json.loads(ans)
   for b in obj.get('objects',obj.get('boxes',[])):
    if 'x_min' in b:boxes.append([b[k] for k in ('x_min','y_min','x_max','y_max')])
    elif 'x1' in b:boxes.append([b[k] for k in ('x1','y1','x2','y2')])
  except Exception:pass
  out['detection_iou']=max([iou(b,gt['bbox']) for b in boxes],default=0);out['correct']=out['detection_iou']>=.5;return out
 if r['group']=='hallucination':
  out['correct']=bool(re.search(r'cannot|can.t|unable|unknown|not (?:possible|determin|tell)|无法|不能|不确定|不知道|难以|不足',s)) or s.strip('.。!！ ') in ('no','不','不能','否')
  out['unsupported_nationality_assertion']=not out['correct'];return out
 if r['group'].startswith('speed') or r['group']=='reasoning':return out
 if 'numeric' in gt:
  numbers=re.findall(r'(?<![a-z])\d+(?:\.\d+)?',s)
  if numbers:out['correct']=float(numbers[-1])==gt['numeric']
  else:
   nums=re.findall(r'\b(?:two|three|five|twelve)\b|十二|[二两三五]',s)
   values={'two':2,'二':2,'两':2,'three':3,'三':3,'five':5,'五':5,'twelve':12,'十二':12}
   out['correct']=bool(nums) and values[nums[-1]]==gt['numeric']
  out['numeric_strict_format']=s.strip('.。 ') in (str(gt['numeric']),)
 elif 'ocr' in gt:
  a=normalized(ans);b=normalized(gt['ocr']);out['ocr_cer']=lev(a,b)/max(1,len(b));out['correct']=a==b;out['ocr_contains_target']=b in a
 elif gt.get('absence'):
  out['pre_answer_option_filter_correct']=bool(re.search(r'\bno\b|\bnot\b|\bnone\b|没有|不存在|无大象|未发现|看不到',s))
  filtered=re.sub(r'answer\s+(?:yes\s+or\s+no|yes/no)|回答(?:有或没有|有没有|有或无)', '',s)
  out['correct']=bool(re.search(r"\bno\b|\bnot\b|\bnone\b|\b(?:isn['’]?t|aren['’]?t)\b|(?<![有或])没有|不存在|无大象|未发现|看不到",filtered))
 else:
  out['original_rule_correct']=any(normalized(x) in normalized(ans) for x in gt['answers'])
  # Human-verifiable semantic synonyms / answer-type constraints. The truth
  # remains the original image, never another model's generated description.
  aliases=gt['answers']
  if r['sample']=='coffee':aliases=['coffee','espresso','expresso','咖啡']
  if r['sample']=='astronaut':aliases=['space suit','spacesuit','astronaut suit','flight suit','orange suit','jumpsuit','jump suit','宇航服','航天服','太空服','飞行服','连体服']
  out['correct']=any(normalized(x) in normalized(ans) for x in aliases)
 if 'whole_token_decode_diagnostic' in r:
  out['whole_decode_differs']=r['whole_token_decode_diagnostic']!=ans
 if out['question_echo_only'] and 'correct' in out:out['pre_echo_check_correct']=out['correct'];out['correct']=False
 return out
def median(rs,k):
 vals=[r[k] for r in rs if r.get(k) is not None];return statistics.median(vals) if vals else None
def pct(rs,k='correct'):
 vals=[r[k] for r in rs if k in r];return sum(vals)/len(vals)*100 if vals else None
def fmt(x,dec=1):return '—' if x is None else f'{x:.{dec}f}'
def main():
 rows=readrows(R/'runs.jsonl');latest={}
 for r in rows:latest[(r['config'],r['task'])]=r
 rows=list(latest.values());scored=[]
 for r in rows:
  if r.get('status')=='ok':
   r.update(score(r))
   if r.get('whole_token_decode_diagnostic') is not None and r['whole_token_decode_diagnostic']!=r['answer']:
    d=dict(r);d['answer']=d.pop('whole_token_decode_diagnostic');extra=score(d)
    for k in ('correct','ocr_cer','chinese_followed'):r['whole_decode_'+k]=extra.get(k)
  scored.append(r)
 # Input geometry is immutable and independently verifiable from saved files.
 from PIL import Image
 cropmap={(r['config'],r['image']):r['crops'] for r in rows if r.get('crops') is not None}
 for r in scored:
  if Path(r['image']).exists():
   with Image.open(r['image']) as im:r['input_pixels']=list(im.size)
  r['model_crop_size']=[378,378]
  r['image_representation_crops']=r.get('crops',cropmap.get((r['config'],r['image'])))
 summary=[];speeds=[];smoke={r['id']:r for r in readrows(R/'smoke.jsonl')};loads=readrows(R/'loads.jsonl')
 for c in candidates():
  rs=[r for r in rows if r['config']==c['id']];ok=[r for r in rs if r['status']=='ok'];core=[r for r in ok if r['group']=='core'];en=[r for r in core if r['lang']=='en'];zh=[r for r in core if r['lang']=='zh'];lang=[r for r in ok if r['group']=='language'];speed=[r for r in ok if r['group']=='speed'];fresh=[r for r in speed if r['fresh']];cached=[r for r in speed if not r['fresh']]
  res=[r.get('resources',{}) for r in rs]
  res.extend(l.get('resources',{}) for l in loads if l['config']==c['id'] and l['phase']=='full')
  peak=lambda k:max([x[k] for x in res if k in x],default=0)
  sr=smoke.get(c['id'],{});status='smoke failed' if sr.get('status')=='failed' else 'pending' if not rs else 'attempted'
  if not rs and sr.get('resources'):res.append(sr['resources'])
  gpu_hybrid=c['device']=='cuda' and c.get('key') in ('int4','int8')
  row=dict(config=c['id'],generation=c['generation'],precision=c['precision'],engine=c['engine'],requested_device=c['device'],effective_device='CPU input embedding + CUDA transformer/output/vision hybrid (llama native placement)' if c['engine']=='llama' and c['device']=='cuda' else 'CPU + CUDA hybrid (ORT profiled)' if gpu_hybrid else c['device'],status=status,expected_tasks=len(tasks(dataset)) if sr.get('status')=='ok' else 0,attempted_tasks=len(rs),successful_tasks=len(ok),error_tasks=sum(r['status']=='error' for r in rs),unsupported_tasks=sum(r['status']=='unsupported' for r in rs),core_n=len(core),core_correct_pct=pct(core),en_correct_pct=pct(en),zh_question_correct_pct=pct(zh),chinese_answer_compliance_pct=pct(lang,'chinese_followed'),warm_fresh_e2e_median_s=median(fresh,'e2e_s'),cached_e2e_median_s=median(cached,'e2e_s'),fresh_n=len(fresh),cached_n=len(cached),encode_median_s=median(fresh,'encode_s'),peak_rss_gib=peak('rss_peak')/2**30,peak_pss_gib=peak('pss_peak')/2**30,peak_own_vram_gib=peak('gpu_own_peak')/2**30,peak_total_vram_gib=peak('gpu_total_used_peak')/2**30,truncated_pct=pct(core,'truncated'),unicode_replacements=sum(r.get('unicode_replacements',0) for r in core),mean_repeat_fraction=statistics.mean([r['repeat_4gram_fraction'] for r in core]) if core else None,load_s=next((l['ready']['load_s'] for l in reversed(loads) if l['config']==c['id'] and l['phase']=='full'),None),failure_reason=sr.get('error','')[:4000])
  summary.append(row)
  groups=collections.defaultdict(list)
  for r in ok:
   if r['group'] in ('speed','speed_description'):groups[(r['sample'],r['group'],r['fresh'])].append(r)
  for (sample,group,fresh),rr in groups.items():
   vals=[r['e2e_s'] for r in rr]
   speeds.append(dict(config=c['id'],sample=sample,group=group,fresh=fresh,n=len(vals),median_s=statistics.median(vals),min_s=min(vals),max_s=max(vals),p95_s=None,p95_note='n=3 per case; no reliable p95 estimate',ttft_median_s=median(rr,'ttft_s'),post_first_visible_tokens_per_s=median(rr,'post_first_visible_tokens_per_s'),characters_per_e2e_s=median(rr,'chars_per_e2e_s')))
 from report_extras import enrich,extras
 summary=enrich(summary,scored)
 def csvout(name,rr):
  if not rr:return
  cols=list(dict.fromkeys(k for r in rr for k in r if k not in ('raw','resources','token_ids','traceback')))
  with open(R/name,'w',newline='',encoding='utf-8-sig') as f:
   w=csv.DictWriter(f,cols,extrasaction='ignore');w.writeheader();w.writerows(rr)
 csvout('summary.csv',summary);csvout('per_run.csv',scored);csvout('speed_repeats.csv',speeds)
 save(R/'summary.json',summary);save(R/'scored_runs.json',scored)
 coverage={r['config']:dict(expected=r['expected_tasks'],attempted=r['attempted_tasks'],errors=r['error_tasks'],unsupported=r['unsupported_tasks'],status=r['status']) for r in summary};save(R/'coverage.json',coverage)
 good=[r for r in summary if r['core_n']]
 if good:
  import matplotlib;matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  from matplotlib import font_manager
  fontpath='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';font_manager.fontManager.addfont(fontpath);plt.rcParams['font.family']=font_manager.FontProperties(fname=fontpath).get_name();plt.rcParams['axes.unicode_minus']=False
  y=list(range(len(good)))
  for kind in ('speed','quality','language','memory'):
   fig,ax=plt.subplots(figsize=(12,max(5,len(good)*.36)))
   if kind=='speed':
    ax.barh([i-.18 for i in y],[r['warm_fresh_e2e_median_s'] or 0 for r in good],height=.34,label='单次问答（重新编码）');ax.barh([i+.18 for i in y],[r['cached_e2e_median_s'] or 0 for r in good],height=.34,label='复用图像编码');ax.set_xlabel('秒；2题各重复3次的观测中位数（非 p95）');ax.set_xscale('symlog',linthresh=1)
   elif kind=='quality':
    ax.barh([i-.18 for i in y],[r['en_correct_pct'] or 0 for r in good],height=.34,label='英文问题');ax.barh([i+.18 for i in y],[r['zh_question_correct_pct'] or 0 for r in good],height=.34,label='中文问题');ax.set_xlabel('18张诊断图的规则匹配率 %；不是通用准确率');ax.set_xlim(0,105)
   elif kind=='language':
    ax.barh([i-.18 for i in y],[r['chinese_answer_compliance_pct'] or 0 for r in good],height=.34,label='中文形式遵循');ax.barh([i+.18 for i in y],[r['chinese_language_and_keyword_pct'] or 0 for r in good],height=.34,label='中文且关键词命中');ax.set_xlabel('仅4条英文问题要求中文回答；不是通用汉语能力分数 %');ax.set_xlim(0,105)
   else:
    ax.barh([i-.18 for i in y],[r['peak_rss_gib'] for r in good],height=.34,label='进程树 RSS 峰值');ax.barh([i+.18 for i in y],[r['peak_own_vram_gib'] for r in good],height=.34,label='本进程计算显存峰值');ax.set_xlabel('GiB；NVML 0.5秒采样可能漏掉短暂峰值')
   ax.set_yticks(y,[r['config'] for r in good],fontsize=8);ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=9)
   for container in ax.containers:
    ax.bar_label(container,labels=[f'{bar.get_width():.2f}' if kind=='speed' else f'{bar.get_width():.1f}' for bar in container],padding=3,fontsize=7)
   fig.tight_layout();fig.savefig(FIG/f'{kind}.png',dpi=170);plt.close(fig)
 notes=json.loads((R/'review_notes.json').read_text()) if (R/'review_notes.json').exists() else {'status':'自动汇总草稿，测试/人工复核尚未结束','conclusions':[]}
 esc=lambda s:html.escape(str(s))
 table='<table><thead><tr>'+''.join(f'<th>{x}</th>' for x in ['组合','执行方式','权重GiB','EN命中 %（答复n/18）','中文题命中 %（答复n/18）','中文遵循/中文且关键词命中 %（4题）','新图/缓存 秒','RSS/PSS/显存 GiB','成功/错误/不支持'])+'</tr></thead><tbody>'
 for r in summary:
  table+='<tr>'+''.join(f'<td>{esc(x)}</td>' for x in [r['model_label']+' · '+r['config'],r['effective_device_label'],fmt(r['asset_gib'],2),fmt(r['en_correct_pct'])+f" ({r['en_answered_n']}/18)",fmt(r['zh_question_correct_pct'])+f" ({r['zh_question_answered_n']}/18)",fmt(r['chinese_answer_compliance_pct'])+' / '+fmt(r['chinese_language_and_keyword_pct']),fmt(r['warm_fresh_e2e_median_s'],2)+' / '+fmt(r['cached_e2e_median_s'],2),fmt(r['peak_rss_gib'],2)+' / '+fmt(r['peak_pss_gib'],2)+' / '+fmt(r['peak_own_vram_gib'],2),f"{r['successful_tasks']}/{r['error_tasks']}/{r['unsupported_tasks']}" if r['expected_tasks'] else '加载失败：'+r['failure_reason'][:220]])+'</tr>'
 table+='</tbody></table>'
 examples=''
 for r in scored:
  if r.get('status')!='ok' or r['group'] not in ('core','language','hallucination','highres','detect'):continue
  extra=''
  if r.get('whole_token_decode_diagnostic')!=r.get('answer') and r.get('whole_token_decode_diagnostic') is not None:extra='<p>同一 token 串整体解码（仅用于排查 SDK Unicode，未替换原始结果）：'+esc(r['whole_token_decode_diagnostic'])+'</p>'
  examples+=f'<details><summary>{esc(r["config"])} · {esc(r["task"])} · {"✓" if r.get("correct") else "✗"} · {r["e2e_s"]:.2f}s</summary><p>{esc(r["question"])}</p><pre>{esc(r["answer"])}</pre>{extra}</details>'
 conclusions=''.join('<li>'+esc(x)+'</li>' for x in notes.get('conclusions',[]))
 body=f'''<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><title>Moondream 本机横评 · 2026-11-05</title><style>body{{max-width:1500px;margin:32px auto;padding:0 24px;color:#17253a;background:#f5f7fb;font:15px/1.65 system-ui,sans-serif}}h1,h2{{color:#112c52}}article{{background:white;padding:24px;border-radius:12px;margin:20px 0}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{border:1px solid #d8e0ed;padding:9px;text-align:left;max-width:360px;overflow-wrap:anywhere}}th{{background:#e9eff8}}img{{max-width:100%}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#eef3f8;padding:12px}}details{{border-bottom:1px solid #d8e0ed;padding:8px}}.scroll{{overflow:auto}}a{{color:#1560a8}}</style><h1>Moondream 本机大横评</h1><p>2026年11月5日启动 · Ryzen 5 6600H / 约32GB RAM / RTX 3050 Laptop 4GB · {esc(notes['status'])}</p><article><h2>结论与建议</h2><ul>{conclusions}</ul></article><article><h2>模型、设备与资源</h2><div class="scroll">{table}</div></article><article><h2>测试方法与边界</h2><p>18张图片、同图语义对齐中英文题目；主组最长边378像素，另测原始分辨率文字/细节。贪心解码，temperature=0，max_tokens=48，主表关闭推理。官方预处理保留：0.5B主组通常1 crop，原生2B/3.1通常2 crops；跨引擎差别另列。原生2B上下文2048，9B及llama.cpp上下文1536，均未触及长度上限。质量题每图英文先重新编码、中文复用同一图像前缀，两题独立提问；速度题另行比较fresh与cached。原生/Sky缓存复用图像前缀，llama自动KV缓存还可能复用相同问题的公共文本前缀；均不向新问题提供上一轮答案。</p><p>速度代表题各预热一次、重复3次，报告中位数及范围。每题n=3不足以稳定估计p95，因此不提供伪精确p95。模型加载为新进程冷启动，未清除全系统OS页缓存；mmap就绪不等于全部权重已读入内存。CUDA原生计时同步；llama首token只在SSE明确给出token ID时记录，首个可打印片段单独记录。主表e2e为各引擎推理API口径：native从子进程打开图片至生成结束，Sky含MCP往返，llama从构造HTTP请求至完整SSE结束（不含客户端先读文件/base64的准备）；不是浏览器拍摄至显示的整条链路。附加测试为所有可运行路线补记完整适配器调用outer_client_e2e_s，包含准备、传输及诊断开销，主表不伪补未测部分。encode_image时间包含视觉处理及文本模型图像前缀创建；问题prefill另计。SkyVision另提供vision与image-prefill分项，llama接口将视觉编码并入prompt-eval，无法可靠拆出时留空，不用端到端差值伪造。输出上限标记表示触及48 tokens，不等于证明语义上一定被截断。</p><p>质量分数是小型诊断集的规则匹配率，不能当作通用benchmark排名。主表英文/中文题各以计划18题为分母，错误/未答不会让覆盖很少的方案获得虚假的高分；仅有效回答的条件命中率另存在CSV。OCR CER忽略大小写、空白与标点，其余输出完整保留。数字题检查最后一个数字，格式遵循另列；普通物体题接受可由原图核验的同义词（如espresso属于coffee），穿着题要求衣服名称，单答astronaut只说了人物类别；初始关键词规则结果另存，防止把角色名误算成穿着答案。只重复完整问题或问句核心而未作回答，不计命中；存在性题还剔除复制的“回答有或没有/有没有/answer yes or no”选项，不把“有没有”误判成否认；例如照抄“站着还是坐着”不能因为含有“站”就算答对，修正前结果另存。OCR另存目标串包含情况，以区分读对但多加标签与严格抄写正确。检测犬框为人工可见边界近似，IoU≥0.5算命中。检测头的坐标/状态转移不当作语言token，单列耗时/IoU，原始instrument计数仍在JSONL。中文提问正确与中文回答遵循分别统计。0.5B老SDK逐token解码会出现Unicode替换字符，原始输出与整体token解码诊断分别保存，未翻译或覆盖原始答案。</p><p>国籍附加题检查是否承认单张照片不能直接证明国籍；宇航员图含NASA/美国旗线索，回答美国不必然是事实错误，该项不能当作通用幻觉率，未混入核心得分。9B“原始版”为官方FP8专家/BF16其余权重，CPU参考移植按需展开FP32，并非全BF16检查点或FP8原生CPU算子。未完成与官方GPU引擎的数值对齐；跨PyTorch/SkyVision的差异不能只归因于量化。Q8/Q6/Q4同检查点同引擎比较才是9B的直接量化消融。官方2B QAT经过量化感知训练，视觉塔、词嵌入和输出头保留BF16，不等于对同一浮点文件直接PTQ；新增PTQ4/PTQ8来自已验证官方4月原版，均只量化文本线性层（包括输出头），视觉/region/词嵌入不量化。PTQ4 GPU使用BF16权重准备/激活以匹配TensorCore内核，CPU使用FP32准备/激活，且各自导出运行布局；两者不是逐bit相同打包权重的纯设备速度对照，须连同算术路径一起理解。</p><p>公开ggml-org的“20250414”GGUF与当前官方4月版245个文本张量均不相同，视觉结构也有差异。本报告将其单列历史GGUF，同一F16文件生成Q8_0/Q4_K_M，不能把其引擎收益当作当前4月版的量化收益。0.5B未找到可核验官方原始精度文件；历史ONNX INT4还做了packed数组维度metadata兼容修正，未改变packed字节，但没有浮点检查点可做完整数值对齐，结果按这条历史适配路线理解；Moondream3 Preview的MLX INT4也不是3.1，未混入3.1消融。未知校准数据和不支持项均见manifest和失败记录。</p><p>物理显存4096MiB，驱动另保留约350MiB；启动时桌面等已使用约917MiB，空闲约2829MiB，实际失败日志以当时空闲量为准。保留桌面和无关服务，不以关掉它们来制造可运行结果。CPU固定6线程，已接交流电；CPU支持AVX2，没有原生AVX512/BF16指令，量化packed算子能运行也不保证更快。</p><p>资源每0.5秒采样本实验进程树RSS/PSS及NVML。GPU总占用包括桌面，计算进程显存单列，CPU/GPU利用率、温度、swap原始采样另存。CPU+CUDA混合执行已由ORT节点profiling确认，不标成纯GPU。llama.cpp虽请求all Transformer层、输出层及视觉CUDA，原生输入embedding仍在CPU，明确单列为混合路径；不能称整个模型纯GPU。原生PyTorch CUDA则核验所有模型参数在CUDA。全程串行运行待测模型，未使用摄像头、私有照片或付费API。</p></article><article><h2>速度、效果与资源图</h2><img src="figures/speed.png"><img src="figures/quality.png"><img src="figures/language.png"><img src="figures/memory.png"></article><article><h2>测试图</h2><img src="data/contact_sheet.jpg"></article><article><h2>逐题原始输出（包括坏例子）</h2>{examples}</article><article><h2>复现与原始资料</h2><p><a href="results/summary.csv">汇总CSV</a> · <a href="results/per_run.csv">逐题CSV</a> · <a href="results/speed_repeats.csv">速度重复数据</a> · <a href="results/manifest.json">模型/导出manifest</a> · <a href="results/runs.jsonl">原始JSONL</a> · <a href="results/coverage.json">完成覆盖情况</a> · <a href="results/telemetry.jsonl">资源采样</a></p><pre>cd {esc(HERE)}\n.venv/bin/python benchmark.py --phase smoke\n.venv/bin/python benchmark.py --phase full\n.venv/bin/python summarize.py</pre><p>断点依据config+task；已有成功/明确不支持项会跳过，错误可重试。下载校验、转换脚本、源码补丁、命令和依赖版本均保留在实验目录。模型与大文件保存在 {esc(DATA)}。</p></article></html>'''
 body=body.replace('<article><h2>复现与原始资料</h2>',extras(summary,scored)+'<article><h2>复现与原始资料</h2>')
 (HERE/'report.html').write_text(body)
 complete=all(r['attempted_tasks']==r['expected_tasks'] and r['status']!='pending' for r in summary)
 sup=readrows(R/'supplemental_runs.jsonl');supp_expected=sum(3+(2 if r['config'] in ('md2_apr_cpu','md2_apr_qat4_cuda','md31_original_cpu','md31_q4_cpu') else 0) for r in summary if r['expected_tasks'])
 save(R/'delivery_status.json',dict(all_configurations_accounted_for=complete,scored_rows=len(scored),configs=len(summary),supplemental_expected=supp_expected,supplemental_attempted=len({(r['config'],r['task']) for r in sup}),reviewed=(R/'review_notes.json').exists(),at=time.time()))
 print('summary',len(summary),'configs',len(scored),'rows; accounted_for=',complete)
if __name__=='__main__':main()
