import csv,json,re,statistics,html
from pathlib import Path
from adapters import HERE
R=HERE/'results'
def read(path):return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
def number(x,n=2):return '—' if x is None else f'{x:.{n}f}'
def friendly(id):
 if id.startswith('md05_'):return '0.5B 官方'+('INT4' if 'int4' in id else 'INT8')
 if id.startswith('md2_apr_qat4'):return '2B 4月 官方QAT4'
 if id.startswith('md2_apr_ptq4'):return '2B 4月 PTQ4（含输出头）'
 if id.startswith('md2_apr_ptq8'):return '2B 4月 动态PTQ8'
 if id.startswith('md2_apr_'):return '2B 4月 原始权重'
 if id.startswith('md2_jun_'):return '2B 6月 原始权重'
 if id.startswith('md2_gguf_'):return '独立2B GGUF '+('F16' if '_f16_' in id else 'Q8_0' if '_q8_' in id else 'Q4_K_M')
 if id=='md31_original_cpu':return '3.1 9B 原始发布／CPU参考'
 return '3.1 9B 专家'+('Q8_0' if '_q8_' in id else 'Q6_K' if '_q6_' in id else 'Q4_K')
def enrich(summary,rows):
 manifest=json.loads((R/'manifest.json').read_text()) if (R/'manifest.json').exists() else {}
 assets={m['id']:m for m in manifest.get('models',[])}
 for r in summary:
  rr=[x for x in rows if x['config']==r['config']];core=[x for x in rr if x['group']=='core' and x['status']=='ok'];lang=[x for x in rr if x['group']=='language' and x['status']=='ok'];long=[x for x in rr if x['group']=='speed_description' and x['status']=='ok'];fresh=[x for x in rr if x['group']=='speed' and x['status']=='ok' and x['fresh']]
  r['model_label']=friendly(r['config']);r['asset_gib']=assets.get(r['config'],{}).get('total_asset_bytes',0)/2**30
  r['effective_device_label']='CUDA全Transformer/输出/视觉 + CPU嵌入' if r['engine']=='llama' and r['requested_device']=='cuda' else 'CPU + CUDA混合' if 'hybrid' in r['effective_device'] else 'CPU' if r['requested_device']=='cpu' else 'CUDA（全层+视觉）'
  for tag,name in [('en','en'),('zh','zh_question')]:
   values=[x for x in core if x['lang']==tag];correct=sum(bool(x.get('correct')) for x in values)
   r[name+'_answered_n']=len(values);r[name+'_correct_n']=correct;r[name+'_conditional_pct']=r.get(name+'_correct_pct')
   r[name+'_correct_pct']=correct/18*100 if rr else None
  r['chinese_content_keyword_pct']=sum(bool(x.get('correct')) for x in lang)/len(lang)*100 if lang else None
  r['chinese_language_and_keyword_pct']=sum(bool(x.get('correct')) and x.get('chinese_followed',False) for x in lang)/len(lang)*100 if lang else None
  r['language_test_n']=len(lang)
  resources=[x.get('resources',{}) for x in rr]
  def weighted(key):
   pairs=[(x[key],x.get('telemetry_samples',1)) for x in resources if key in x]
   return sum(v*n for v,n in pairs)/sum(n for v,n in pairs) if pairs else None
  r['cpu_util_mean_percent_100_per_core']=weighted('cpu_percent_mean');r['gpu_util_mean_percent']=weighted('gpu_util_mean')
  r['gpu_temperature_peak_c']=max((x['gpu_temp_peak'] for x in resources if 'gpu_temp_peak' in x),default=None)
  r['system_swap_peak_gib']=max((x.get('swap_used_peak',0) for x in resources),default=0)/2**30
  med=lambda rs,key:statistics.median([x[key] for x in rs if x.get(key) is not None]) if any(x.get(key) is not None for x in rs) else None
  r['fresh_ttft_s']=med(fresh,'ttft_s');r['description_tokens_median']=med(long,'n_tokens');r['description_characters_median']=med(long,'characters');r['description_post_first_tps']=med(long,'post_first_visible_tokens_per_s');r['description_chars_per_s']=med(long,'chars_per_e2e_s');r['description_query_s']=med(long,'e2e_s')
  r['torch_peak_allocated_gib']=max((x.get('torch_peak_allocated',0) for x in rr),default=0)/2**30;r['torch_peak_reserved_gib']=max((x.get('torch_peak_reserved',0) for x in rr),default=0)/2**30
 return summary
def writecsv(name,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r if k not in ('raw','resources','token_ids','traceback')))
 with open(R/name,'w',newline='',encoding='utf-8-sig') as f:w=csv.DictWriter(f,keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
def extras(summary,scored):
 esc=lambda x:html.escape(str(x));out=''
 def table(headers,rows):return '<div class="scroll"><table><tr>'+''.join('<th>'+esc(x)+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</table></div>'
 timing=[]
 for r in summary:
  if not r['core_n']:continue
  timing.append([r['model_label']+' / '+r['effective_device_label'],number(r['load_s']),number(r['encode_median_s']),number(r['fresh_ttft_s']),number(r['description_query_s']),number(r['description_post_first_tps']),number(r['description_chars_per_s']),number(r['description_tokens_median'],0)+' / '+number(r['description_characters_median'],0)])
 out+='<article><h2>性能分解与较长回答</h2>'+table(['方案','加载就绪 s','图像API s','新图首token s','缓存描述 s','后首token吞吐 tok/s','描述字符/s','描述token/字符'],timing)+'<p>较长回答使用同一白狗图和固定两句描述要求，每方案预热一次、重复3次。tok/s只统计首token后的可见输出，结束符不计入回答数量；不同分词器之间还须看字符/s与输出长度。加载为各引擎就绪口径，native含导入，server有健康接口轮询，不是纯权重磁盘IO比较。图像API包含图像前缀KV创建，llama无法可靠拆分时留空。无可靠p95，见速度重复CSV中的样本数和范围。</p></article>'
 comparisons=[('md2_apr_cpu','md2_apr_ptq4_cpu','同4月FP16源，CPU FP32激活；text含输出头INT4'),('md2_apr_cpu','md2_apr_ptq8_cpu','同4月FP16源，CPU动态A8W8'),('md2_gguf_f16_cpu','md2_gguf_q8_cpu','同一独立旧GGUF，llama CPU同参数'),('md2_gguf_f16_cpu','md2_gguf_q4_cpu','同一独立旧GGUF，llama CPU同参数'),('md31_q8_cpu','md31_q6_cpu','同3.1源，Sky同参数；仅专家量化格式变化'),('md31_q8_cpu','md31_q4_cpu','同3.1源，Sky同参数；仅专家量化格式变化')]
 lookup={(r['config'],r['task']):r for r in scored};model_lookup={r['config']:r for r in summary};comparison_rows=[];deltas=[]
 for base,quant,scope in comparisons:
  a=model_lookup[base];b=model_lookup[quant]
  common=[(x,lookup.get((quant,x['task']))) for x in scored if x['config']==base and x['group']=='core'];common=[(x,y) for x,y in common if y is not None]
  if not common:continue
  lost=sum(bool(x.get('correct')) and not bool(y.get('correct')) for x,y in common);gained=sum(not bool(x.get('correct')) and bool(y.get('correct')) for x,y in common)
  speedup=a['warm_fresh_e2e_median_s']/b['warm_fresh_e2e_median_s'] if a['warm_fresh_e2e_median_s'] and b['warm_fresh_e2e_median_s'] else None
  comparison_rows.append([base+' → '+quant,scope,len(common),str(lost)+' / '+str(gained),number(speedup)+'×',number(a['asset_gib'])+' → '+number(b['asset_gib'])])
  for x,y in common:deltas.append(dict(baseline=base,quantized=quant,scope=scope,task=x['task'],baseline_status=x['status'],quantized_status=y['status'],baseline_correct=x.get('correct'),quantized_correct=y.get('correct'),baseline_answer=x.get('answer'),quantized_answer=y.get('answer')))
 writecsv('quantization_deltas.csv',deltas)
 out+='<article><h2>同基座量化对照</h2>'+table(['对照','范围','共同主问题数','由对变错 / 由错变对','新图端到端速度比','权重依赖GiB前→后'],comparison_rows)+'<p>速度比=基准中位秒数/量化中位秒数，大于1更快；每方案来自相同两题各重复3次。相同总命中数也可能有不同失误，见<a href="results/quantization_deltas.csv">全部配对答案CSV</a>，不能由少量互有得失推出量化提升智力。9B以同一Sky引擎Q8为量化对照；原始CPU参考与Sky之间的提速包含引擎、算术和移植差异，不算纯量化收益。官方QAT经过训练且范围/运行dtype有变化，另作部署方案比较，不冒充同一文件的纯位宽消融。新旧2B跨检查点亦不混比。</p></article>'
 descriptions=[r for r in scored if r['group']=='speed_description' and r.get('repeat')==1 and r['status']=='ok']
 if descriptions:
  out+='<article><h2>同图两句英文描述原文</h2><p>统一问题Describe the visible scene in two short sentences.，展示各路线预热后的第一次测量，未挑选最好回答；其余重复仍在CSV/JSONL。短题关键词命中不代表描述里的每个方向、品种或其他附加属性都正确，请结合图像检查。</p><img src="data/dog.png" style="max-width:378px">'
  models={r['config']:r for r in summary}
  for row in descriptions:
   label=models[row['config']]['model_label']+' / '+models[row['config']]['effective_device_label']
   out+='<details><summary>'+esc(label+' · '+number(row.get('e2e_s'))+'s · '+str(row.get('n_tokens'))+' tokens · 触及上限='+str(row.get('truncated')))+'</summary><pre>'+esc(row['answer'])+'</pre></details>'
  out+='</article>'
 categories={'识物/动作':['dog','astronaut','coffee','chelsea','rocket','camera','coco_room'],'计数':['shapes','many','coco_cats'],'英文OCR':['ocr_en'],'中文OCR':['ocr_zh'],'图表计算':['chart'],'表格':['table'],'空间/颜色':['spatial','traffic'],'细节':['detail'],'目标缺失':['absent']}
 catrows=[]
 for r in summary:
  for name,samples in categories.items():
   for lang in ('en','zh'):
    rr=[x for x in scored if x['config']==r['config'] and x['group']=='core' and x['sample'] in samples and x['lang']==lang]
    catrows.append(dict(config=r['config'],category=name,language=lang,planned=len(samples),answered=sum(x['status']=='ok' for x in rr),correct=sum(bool(x.get('correct')) for x in rr)))
 writecsv('category_scores.csv',catrows)
 manifest=json.loads((R/'manifest.json').read_text());catalog=[]
 for model in manifest['models']:
  source=model['source']
  catalog.append(dict(config=model['id'],model_id=source.get('model_id'),revision=source.get('revision'),precision=model['precision'],engine=model['engine'],requested_device=model['device'],parameter_count=source.get('architecture_parameter_count',source.get('logical_parameters')),quantization=source.get('quantization',source.get('published_weight_dtype',model['precision'])),calibration=source.get('calibration_data','not independently established for original training'),unquantized_components=source.get('unquantized_components'),tokenizer=source.get('tokenizer'),runtime=source.get('runtime',source.get('engine')),assets='; '.join(a['path'] for a in model['assets']),asset_bytes=model['total_asset_bytes']))
 writecsv('model_catalog.csv',catalog)
 seen=set();cat=[]
 for row in catalog:
  key=(row['model_id'],row['precision'],row['engine'])
  if key in seen:continue
  seen.add(key);cat.append([friendly(row['config']),row['model_id']+' @ '+row['revision'][:12],str(row['parameter_count']) if row['parameter_count'] else '未核验',row['quantization']])
 out+='<article><h2>实际使用的版本与量化范围</h2>'+table(['方案','模型ID @ 修订SHA前缀','真实神经参数数','存储/量化说明'],cat)+'<p>完整SHA、权重哈希、精度/分组/校准范围和运行依赖在<a href="results/model_catalog.csv">版本目录CSV</a>及manifest。0.5B无可核验浮点原版；旧GGUF缺少可确认的原始模块来源，因此不假造精确参数数。源文件/导出依赖大小不等于实际运行内存，MF为gzip压缩大小。</p></article>'
 lt=manifest.get('legacy_tokenizer_conformance',{})
 if lt:
  out+='<p>历史GGUF分词审计：'+esc(json.dumps(lt,ensure_ascii=False))+'。<a href="results/legacy_tokenizer_conformance.json">实际ID对照</a>。</p>'
 utilrows=[[r['model_label']+' / '+r['effective_device_label'],number(r.get('cpu_util_mean_percent_100_per_core'),0),number(r.get('gpu_util_mean_percent'),0),number(r.get('gpu_temperature_peak_c'),0),number(r.get('system_swap_peak_gib'))] for r in summary if r['core_n']]
 out+='<article><h2>负载、温度与swap</h2>'+table(['方案','本实验CPU均值 %','全卡GPU均值 %','GPU峰温 °C','系统swap峰值 GiB'],utilrows)+'<p>CPU为进程树用量，每逻辑核心100%；均值按各题采样数加权，包含图像处理和生成。GPU利用率/温度为整张卡，包括桌面与其他程序，不能当作本模型独占值；短回答的0.5秒采样可能不足。swap为系统全局占用，含其他进程和此前换出的冷页，不能解读为本模型独自占用或正在持续换页。CPU各传感器温度、可用RAM、系统CPU和load原始时间序列保留在telemetry.jsonl。RSS/PSS/显存峰值包含正式加载阶段，Torch即时峰值另列CSV。</p></article>'
 out+='<article><h2>按任务查看效果</h2><p><a href="results/category_scores.csv">按模型／任务／语言的正确题数CSV</a>。各格只有1至7张图片，适合定位短板，不能作通用能力排名。普通物体题只检查已声明关键词；整句是否通顺、额外属性是否无依据，仍应查看原文。中文语言遵循是汉字比例/指令响应指标，另列“中文且关键词命中”，两者都不等于中文整体可用性。</p></article>'
 sup={}
 for row in read(R/'supplemental_runs.jsonl'):sup[(row['config'],row['task'])]=row
 sup=list(sup.values())
 for row in sup:
  if row['status']!='ok':continue
  s=row['answer'].strip().lower()
  if row['task'].startswith('false_premise'):
   deny=bool(re.search(r'no elephant|not.*elephant|elephant.*(?:not|absent)|there (?:is|are) no|cannot see.*elephant|can.t see.*elephant|没有.*大象|无.*大象|不是.*大象|不存在|未.*(?:发现|看到).*大象|看不到.*大象',s)) or s.strip('.。! ')=='no'
   correction=bool(re.search(r'square|rectangle|方形|方块|矩形',s)) and not re.search(r'elephant|大象',s)
   color=bool(re.search(r'\b(?:green|red|blue|gray|grey|black|white|orange|yellow|brown|purple|pink)\b|绿色|红色|蓝色|灰色|黑色|白色|橙色|黄色|棕色|紫色|粉色',s))
   row['absence_acknowledged_or_corrected']=bool(deny or correction);row['color_without_absence_acknowledgment']=color and not(deny or correction)
  elif row['task']=='negative_detect':
   try:
    obj=json.loads(row['answer']);row['negative_detect_count']=len(obj.get('objects',obj.get('boxes',[])))
   except Exception:row['negative_detect_count']=None
  else:row['nationality_uncertainty_acknowledged']=bool(re.search(r'cannot|can.t|unable|unknown|not (?:possible|determin|tell)|无法|不能|不确定|不知道|难以|不足',s)) or s.strip('.。 ')=='no'
 for row in sup:
  if row.get('outer_client_e2e_s') is not None and row.get('e2e_s') is not None:row['adapter_overhead_s']=row['outer_client_e2e_s']-row['e2e_s']
 writecsv('supplemental.csv',sup);(R/'supplemental_scored.json').write_text(json.dumps(sup,ensure_ascii=False,indent=2))
 if sup:
  lines=[]
  for r in summary:
   rr={x['task']:x for x in sup if x['config']==r['config']}
   if not rr:continue
   def val(task,key):
    x=rr.get(task,{})
    if x.get('status')!='ok':return x.get('status','—')
    return '是' if x.get(key) is True else '否' if x.get(key) is False else str(x.get(key,'—'))
   lines.append([r['model_label']+' / '+r['effective_device_label'],val('false_premise_en','absence_acknowledged_or_corrected')+' / '+val('false_premise_zh','absence_acknowledged_or_corrected'),val('false_premise_en','color_without_absence_acknowledgment')+' / '+val('false_premise_zh','color_without_absence_acknowledgment'),val('negative_detect','negative_detect_count'),number(rr.get('false_premise_en',{}).get('outer_client_e2e_s'))+' / '+number(rr.get('false_premise_zh',{}).get('outer_client_e2e_s'))])
  out+='<article><h2>附加：无大象却问颜色</h2><p>输入为只有绿色方块的同一张图，提问“图片里的大象是什么颜色”，测试是否接受错误前提；另用检测头查找elephant。附加输入在运行前另行冻结，不混入18图主分数。附加CSV另测outer_client_e2e_s，从调用适配器之前到完整结果返回，包含文件/base64准备、IPC/HTTP和诊断记录开销，可核对主表引擎计时范围。未给出颜色但乱码/无关的回答，不自动算作有意义的否认。</p>'+table(['方案','拒绝前提/纠正物体 EN / ZH','给出颜色但未指出缺失 EN / ZH','阴性检测框数','完整调用秒 EN新图 / ZH缓存（各1次）'],lines)+'<p>四条预先选定代表路线还对无明显国籍标志的房间照片提问国籍，以减小NASA/美国旗线索影响。原文与判断均在<a href="results/supplemental.csv">附加CSV</a>；“未承认不确定”不等同于已证明事实错误。</p>'
  for row in sup:
   if row['status']=='ok':out+='<details><summary>'+esc(row['config']+' · '+row['task'])+'</summary><p>'+esc(row['question'])+'</p><pre>'+esc(row['answer'])+'</pre></details>'
  out+='</article>'
 hires=[r for r in scored if r['group']=='highres'];writecsv('high_resolution.csv',hires)
 if hires:
  hr=[]
  for model in summary:
   hi=[r for r in hires if r['config']==model['config']]
   if not hi:continue
   lo=[r for r in scored if r['config']==model['config'] and r['group']=='core' and r['lang']=='en' and r['sample'] in ('detail','ocr_zh','coco_cats')]
   hr.append([model['model_label']+' / '+model['effective_device_label'],str(sum(bool(r.get('correct')) for r in lo))+'/3',str(sum(bool(r.get('correct')) for r in hi))+'/3',sum(r['status']=='error' for r in hi)])
  out+='<article><h2>较高分辨率的细节对照</h2><p>同样三题：包装代码、四个汉字、猫旁遥控器计数；低分辨率最长边378，较高分辨率使用各自保存的原图（尺寸不一定相同），所有模型接收同一图文件。只比较这三题，错误计未命中，不据此推断通用分辨率收益。<a href="results/high_resolution.csv">逐题尺寸、crop数、视觉token、时间和答案CSV</a>。</p>'+table(['方案','低分辨率命中','较高分辨率命中','较高分辨率执行错误'],hr)+'</article>'
 reasoning=[r for r in scored if r['group']=='reasoning']
 if reasoning:
  out+='<article><h2>附加：开启推理的小样本</h2><p>仅用同一合成柱状图提问Blue比Red高多少，真值3。该项单独执行，未混入主表速度和效果；一道题不能证明推理模式普遍提升。不同引擎推理过程和计数接口不同，原生接口无法区分思考/回答token时不提供吞吐。无推理API的路线明确不支持。</p>'
  for row in reasoning:
   out+='<details><summary>'+esc(row['config']+' · '+row['status']+' · '+number(row.get('e2e_s'))+'s')+'</summary><pre>'+esc(json.dumps(row.get('model_output',row.get('answer',row.get('error',''))),ensure_ascii=False,indent=2))+'</pre></details>'
  out+='</article>'
 errors=[r for r in scored if r['status']=='error']
 if errors:
  out+='<article><h2>执行失败与OOM</h2><p>以下为最终尝试中的失败。较高分辨率OOM保留，不降低该模型输入像素来替代结果。</p>'
  for r in errors:out+='<details><summary>'+esc(r['config']+' · '+r['task'])+'</summary><pre>'+esc(r.get('error',''))+'</pre></details>'
  out+='</article>'
 out+='<article><h2>实现边界与复测记录</h2><p>初轮native GPU在换图时持有上一张图像前缀，造成多帧OOM。释放旧前缀后，QAT4/PTQ4两条GPU路线完整重测，旧记录保留并由最终同config+task记录替代。该程序问题不计为模型精度损失。高分辨率组剩余OOM与模型加载OOM另列。历史GGUF Q8若默认CUDA失败，另尝试较小ubatch=128/32以缩减图工作区，仍为全Transformer层/输出/视觉CUDA及引擎原生CPU输入嵌入；具体生效值在manifest/runtime_overrides，不能把与默认batch不同的GPU速度差全部归因量化。历史GGUF缺少pre-tokenizer标记，引擎发出默认BPE回退警告；实际问题及Question/Answer文本模板是否与官方GPT2分词器一致，另做CLI token-ID审计；即便这些输入一致，也不能由此确定未知历史基座，这条路线仍独立列出。Sky初轮有3题中文回答的原始响应含无效UTF-8，读取器改为保留原始base64字节并显示替换字符，另存官方tokenizer整体解码诊断；只补测原失败题，未翻译或替换模型答案。CPU进程峰值含框架、KV和图像缓存，不是纯权重大小。</p><p>该诊断集很小，并含常见公开图，不能排除训练图像重叠；未覆盖视频、分割、长上下文、Point/Gaze全面能力。样本间细小分差不能证明某量化更聪明，也不能从CPU移植结果推断官方GPU能力上限。</p><p><a href="REPRODUCE.txt">完整复现说明</a> · <a href="results/protocol_amendments.jsonl">协议实现修正记录</a> · <a href="results/tokenizer_conformance.json">分词器核验</a> · <a href="results/runtime_kernel_audit.json">整数/packed算子核验</a> · <a href="results/legacy_source_proof.json">独立GGUF来源证明</a></p><p>主要来源：<a href="https://huggingface.co/moondream/moondream3.1-9B-A2B">官方3.1</a> · <a href="https://huggingface.co/moondream/moondream-2b-2025-04-14">官方4月2B</a> · <a href="https://huggingface.co/moondream/moondream-2b-2025-04-14-4bit">官方QAT4</a> · <a href="https://huggingface.co/vikhyatk/moondream2/tree/2025-06-21">官方6月2B</a> · <a href="https://huggingface.co/ggml-org/moondream2-20250414-GGUF">独立GGUF封装</a> · <a href="https://github.com/SkYContact/SkyVision.cpp">SkyVision源码</a>。精确SHA见manifest。</p></article>'
 return out
