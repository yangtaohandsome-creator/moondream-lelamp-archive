#!/usr/bin/env python3
"""Small stdlib-only monitor. P gates supervisors; in-flight measurements finish."""
import argparse
import collections
import curses
import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT/'results'
CONTROL = RESULTS/'terminal_control.json'
PHASES = ('core', 'boundary', 'cue_ablation', 'temporal', 'temporal_pilot')
NAMES = dict(core='核心题库', boundary='边界测试', cue_ablation='有框/无框',
             temporal='连续动作', temporal_pilot='连续动作小样本', box='盒子筛选/优化', report='最终报告')
DONE = {'ok', 'unsupported', 'oom', 'failed_after_retry'}
MODELS = {
    'md2_apr_qat4_cuda':'2B 4月版 QAT4（独显）',
    'md2_apr_ptq4_cuda':'2B 4月版 PTQ4（独显）',
    'md31_q4_cpu':'3.1版 9B Q4（CPU）',
    'md31_q6_cpu':'3.1版 9B Q6（CPU）',
    'md31_q8_cpu':'3.1版 9B Q8（CPU）',
    'md2_apr_cpu':'2B 4月原版（CPU）',
    'md2_jun_cpu':'2B 6月原版（CPU）',
    'md2_gguf_q8_cuda':'2B 较早版 Q8（独显）',
    'md2_gguf_q4_cuda':'2B 较早版 Q4（独显）',
    'md2_gguf_f16_cpu':'2B 较早版 F16（CPU）',
    'md05_int8_cpu':'0.5B INT8（CPU）',
    'md31_original_cpu':'3.1版 9B 原版（CPU）',
    'md2_apr_ptq8_cpu':'2B 4月版 PTQ8（CPU）',
}
DESCRIPTIONS = dict(core='人物动作和画面物体',boundary='小人物、模糊、暗光和遮挡',
    cue_ablation='同图有红框 / 无红框对比',temporal='单帧和连续动作',
    temporal_pilot='正序、倒序、重复帧与单帧验证',
    box='16GB内存下的CPU / 核显选型与优化',report='汇总结果，生成中文报告')
ORDER = PHASES+('box','report')
KEYS = 'P 暂停  R 继续  Q 关闭面板  ↑↓ 滚动'


def model_name(cfg):
    if cfg in MODELS:return MODELS[cfg]
    if cfg.startswith('box_md31_'):
        return '3.1版 9B '+cfg.split('_')[2].upper()+('（CPU+核显）' if 'amd-vulkan' in cfg else '（CPU）')
    if cfg.startswith('box_md2_legacy_'):
        return '2B 较早版 '+cfg.split('_')[3].upper()+('（核显）' if 'amd-vulkan' in cfg else '（CPU）')
    if cfg.startswith('box_native_'):
        for key,name in sorted(MODELS.items(),key=lambda pair:-len(pair[0])):
            if cfg.startswith('box_native_'+key.rsplit('_',1)[0]+'_'):
                return name.replace('（独显）','（CPU）')
        if cfg.startswith('box_native_int8_'):return MODELS['md05_int8_cpu']
    return cfg


def long_duration(seconds):
    days,remainder=divmod(max(0,int(seconds)),86400)
    return f'{days}天'+duration(remainder) if days else duration(seconds)


def estimated_duration(seconds):
    if seconds<3600:return f'{max(1,math.ceil(seconds/60))}分钟'
    if seconds<86400:
        minutes=math.ceil(seconds/60);hours,remainder=divmod(minutes,60)
        return f'{hours}小时'+(f'{remainder}分' if remainder else '')
    hours=math.ceil(seconds/3600);days,remainder=divmod(hours,24)
    return f'{days}天'+(f'{remainder}小时' if remainder else '')


def model_list(label,names,width):
    prefix=f'{label}（{len(names)}个）：'
    if not names:return [prefix+'无']
    output=[];line=prefix
    for name in names:
        candidate=line+('、' if line not in (prefix,'  ') else '')+name
        if len(clip(candidate,max(20,width)))<len(candidate):
            output.append(line);line='  '+name
        else:line=candidate
    return output+[line]


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {} if default is None else default


def save(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def duration(seconds):
    seconds = max(0, int(seconds))
    h, remainder = divmod(seconds, 3600)
    return f'{h}小时{remainder//60:02d}分' if h else f'{remainder//60}分{remainder%60:02d}秒'


def proc(pid):
    try:
        p = Path('/proc')/str(int(pid))
        fields = (p/'stat').read_text().rsplit(')', 1)[1].split()
        return dict(pid=int(pid), state=fields[0], parent=int(fields[1]),
                    start=fields[19], uid=p.stat().st_uid,
                    cmd=(p/'cmdline').read_bytes().decode(errors='replace').split('\0'))
    except (OSError, ValueError, IndexError):
        return None


def same(identity):
    current = proc(identity['pid'])
    return current if current and current['start'] == identity['start'] and current['uid'] == os.getuid() else None


def process_tree(root_pid):
    # Only used for pause controls; ordinary refresh reads a few small files.
    processes = {}
    for entry in Path('/proc').iterdir():
        if entry.name.isdigit():
            p = proc(entry.name)
            if p and p['uid'] == os.getuid():
                processes[p['pid']] = p
    owned = {root_pid}
    while True:
        added = {pid for pid,p in processes.items() if p['parent'] in owned} - owned
        if not added:
            return [p for pid,p in processes.items() if pid in owned and p['state'] not in ('Z','X')]
        owned.update(added)


class Control:
    def legacy_question_pause(self):
        active=read(RESULTS/'active.json')
        if active.get('pause_protocol') or active.get('phase') not in PHASES:return
        with (RESULTS/'pause_after_question.log').open('a') as log:
            subprocess.Popen([sys.executable,'-u',str(ROOT/'pause_after_question.py')],
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)

    def pipeline(self):
        p = proc(read(RESULTS/'pipeline_pid.json').get('pid', 0))
        if not p or p['uid'] != os.getuid() or str(ROOT/'pipeline.py') not in p['cmd'] or p['state'] in ('Z','X'):
            raise RuntimeError('未找到本次测试的有效控制器；未操作任何进程')
        return p

    def pause(self):
        with (RESULTS/'terminal_control.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            previous = read(CONTROL)
            if previous.get('pending') and any(same(p) for p in previous.get('gates', [])):
                self.legacy_question_pause()
                return '已请求暂停，等待当前题保存'
            root = self.pipeline()
            state = dict(pending=True, requested_at=time.time(), gates=[root],
                         paused_total_s=previous.get('paused_total_s', 0))
            save(CONTROL, state)  # recoverable even if this panel exits
            try:
                if same(root):os.kill(root['pid'], signal.SIGSTOP)
                # Gate only the pipeline's direct supervisor. Its current worker,
                # model, memory watchdog and GPU job keep running to completion.
                allowed = {str(ROOT/p) for p in ('runner.py', 'box_runtime/benchmark_box.py', 'finalize_round2.py')}
                for p in process_tree(root['pid']):
                    if p['parent'] == root['pid'] and allowed.intersection(p['cmd']):
                        state['gates'].append(p);save(CONTROL,state)
                        if same(p):os.kill(p['pid'],signal.SIGSTOP)
                self.legacy_question_pause()
                self.update(state)
            except BaseException:
                self._resume(state)
                raise
        return '已请求暂停：当前题保存后生效'

    def _resume(self, state):
        for identity in reversed(state.get('gates', [])):
            if same(identity):
                try:os.kill(identity['pid'],signal.SIGCONT)
                except ProcessLookupError:pass
        if state.get('paused_at'):
            state['paused_total_s'] = state.get('paused_total_s',0)+time.time()-state['paused_at']
        state.update(pending=False,resumed_at=time.time())
        state.pop('paused_at',None)
        save(CONTROL,state)

    def resume(self):
        with (RESULTS/'terminal_control.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            state=read(CONTROL)
            if not state.get('pending'):return '没有本面板发起的暂停'
            self._resume(state)
        return '已继续测试'

    def update(self, state=None):
        if state is None:
            with (RESULTS/'terminal_control.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                return self.update(read(CONTROL))
        if not state.get('pending'):return state
        gates=[p for p in state.get('gates',[]) if same(p)]
        if not gates:return state
        owned=process_tree(gates[0]['pid'])
        gate_ids={p['pid'] for p in gates}
        running=[p for p in owned if p['pid'] not in gate_ids]
        ready=read(RESULTS/'pause_ready.json')
        if (ready.get('at',0)>=state.get('requested_at',0) and
                ready.get('pid') in {p['pid'] for p in owned} and ready.get('start') and same(ready)):
            running=[]
        state['finishing_processes']=len(running)
        if not running and not state.get('paused_at'):
            # This is observation time, not an invented historical pause time.
            state['paused_at']=time.time()
            save(CONTROL,state)
        return state


class Tail:
    """Read new complete JSONL lines only; retain counters, never answer text."""
    def __init__(self, phase):
        self.phase=phase
        self.path=RESULTS/f'{phase}_runs.jsonl'
        self.digest=read(ROOT/f'frozen/{phase}.freeze.json').get('manifest_sha256')
        self.position=0;self.inode=None;self.latest={};self.stats=collections.defaultdict(collections.Counter)
        self.last_at=0

    def refresh(self):
        try:info=self.path.stat()
        except OSError:return
        if self.inode != info.st_ino or info.st_size < self.position:
            self.position=0;self.latest.clear();self.stats.clear()
        self.inode=info.st_ino
        if self.position==info.st_size:return
        with self.path.open('rb') as stream:
            stream.seek(self.position)
            while True:
                start=stream.tell();line=stream.readline()
                if not line or not line.endswith(b'\n'):
                    self.position=start;break
                try:r=json.loads(line)
                except ValueError:continue
                if r.get('manifest_sha256')!=self.digest:continue
                cfg=sys.intern(r.get('config_id',''));qid=r.get('question_id','')
                probe=qid.rsplit('__',1)[-1] if self.phase=='cue_ablation' else ''
                metrics=r.get('metrics',{})
                value=(r.get('status'),float(r.get('outer_client_e2e_s',0)),bool(r.get('fresh')),
                       float(metrics.get('n_tokens',0) or 0),float(metrics.get('query_s',0) or 0))
                key=(cfg,qid);old=self.latest.get(key)
                for bucket in {(cfg,''),(cfg,probe)}:
                    counter=self.stats[bucket]
                    for v,sign in [(old,-1),(value,1)]:
                        if v is None:continue
                        status,secs,fresh,tokens,query=v
                        counter['done']+=sign*(status in DONE)
                        counter['error']+=sign*(status=='error')
                        if status=='ok':
                            counter['ok']+=sign;counter['seconds']+=sign*secs
                            counter['fresh_n']+=sign*fresh;counter['fresh_s']+=sign*secs*fresh
                            if tokens and query:
                                counter['tokens']+=sign*tokens;counter['query_s']+=sign*query
                self.latest[key]=value
                self.last_at=max(self.last_at,r.get('at',0))

    def stat(self,cfg,probe=''):
        return self.stats[cfg,probe]


class Monitor:
    def __init__(self):
        self.logs={phase:Tail(phase) for phase in PHASES}
        matrix=read(RESULTS/'runtime_matrix.json')
        self.configs=[c['id'] for c in matrix.get('runnable',[])]
        self.scope=read(ROOT/'run_scope.json')
        self.limited=self.scope.get('mode')=='pilot_then_stop'
        self.pilot_configs=read(ROOT/'frozen/temporal_pilot.freeze.json').get('configs',[])
        self.order=('core','boundary','cue_ablation','temporal_pilot') if self.limited else ('core','boundary','cue_ablation','temporal','box','report')
        self.historical=[c['id'] for c in matrix.get('historical_runnable',matrix.get('runnable',[]))]
        self.totals={phase:read(ROOT/f'frozen/{phase}.freeze.json').get('validation',{}).get('n_questions',0) for phase in PHASES}
        self.old_eta={x['config']:x for x in read(RESULTS/'eta_after_user_pruning_20261109.json').get('models',[])}
        self.control=Control()
        self.boot=time.monotonic();self.last_cpu=time.process_time();self.last_wall=self.boot

    def remaining(self,phase,cfg):
        return max(0,self.totals[phase]-self.logs[phase].stat(cfg)['done'])

    def phase_configs(self,phase):
        if phase=='core':return self.historical
        return self.pilot_configs if phase=='temporal_pilot' else self.configs

    def eta(self):
        if read(ROOT/'progress.json').get('current_scope_complete'):return 0,0
        hours=0
        for phase in (('boundary',) if self.limited else ('boundary','temporal')):
            for cfg in self.configs:
                left=self.remaining(phase,cfg);s=self.logs[phase].stat(cfg)
                if not left:continue
                if s['ok']>=20:
                    hours+=left*s['seconds']/s['ok']/3600
                else:
                    prior=self.old_eta.get(cfg,{}).get(phase,{})
                    count=prior.get('remaining_questions',0)
                    if count:hours+=left*prior.get('estimated_compute_h',0)/count
                    else:
                        base=self.logs['core'].stat(cfg)
                        hours+=left*(base['fresh_s']/base['fresh_n'] if base['fresh_n'] else 15)*1.1/3600
        # The added structured probe uses a different output cap; estimate it
        # separately instead of pretending its answers cost the main48-token rate.
        cue_low=cue_high=0
        for cfg in self.configs:
            core=self.logs['core'].stat(cfg)
            fresh=core['fresh_s']/core['fresh_n'] if core['fresh_n'] else 15
            for probe in ('global','grounded'):
                s=self.logs['cue_ablation'].stat(cfg,probe)
                left=max(0,self.totals['cue_ablation']//2-s['done'])
                if s['ok']>=10:
                    value=left*s['seconds']/s['ok']/3600
                    cue_low+=value*.85;cue_high+=value*1.25
                elif probe=='global':
                    cue_low+=left*fresh*.85/3600;cue_high+=left*fresh*1.25/3600
                else:
                    per_token=core['query_s']/core['tokens'] if core['tokens'] else .1
                    cue_low+=left*80*per_token/3600;cue_high+=left*160*per_token/3600
        if self.limited:
            for cfg in self.pilot_configs:
                left=self.remaining('temporal_pilot',cfg)
                stats=self.logs['temporal_pilot'].stat(cfg)
                core=self.logs['core'].stat(cfg)
                rate=stats['seconds']/stats['ok'] if stats['ok']>=5 else (core['fresh_s']/core['fresh_n'] if core['fresh_n'] else 15)*2
                hours+=left*rate/3600
        box=read(ROOT/'box_runtime/results/completion.json')
        reserve=(0,0) if self.limited or box.get('complete') else (12,48)
        return hours*.85+cue_low+reserve[0],hours*1.25+cue_high+reserve[1]

    def lines(self, width=90):
        for log in self.logs.values():log.refresh()
        now=time.time();progress=read(ROOT/'progress.json')
        child=read(RESULTS/'pipeline_child.json');active=read(RESULTS/'active.json')
        pipeline=read(RESULTS/'pipeline_pid.json');root=proc(pipeline.get('pid',0))
        control=self.control.update()
        complete=progress.get('current_scope_complete') or progress.get('completed') or read(RESULTS/'completion.json').get('complete')
        if progress.get('state')=='awaiting_user_analysis':state='本轮已结束，结果分析已完成' if progress.get('result_analysis',{}).get('complete') else '本轮已结束，等待你要求分析'
        elif complete:state='全部完成'
        elif not root or root['state'] in ('Z','X'):state='已停止，需要查看后台日志'
        elif control.get('pending'):state='等待当前题保存后暂停' if control.get('finishing_processes') else '已暂停'
        else:state='正在运行' if root['state']!='T' else '已被外部暂停'
        stage=child.get('stage',progress.get('phase','未知'))
        phase=active.get('phase',stage) if stage not in ('box','report') else stage
        cfg=active.get('config_id','—')
        stage_number=self.order.index(phase)+1 if phase in self.order else '?'
        lines=[f'Moondream 测评进度   |   {state}', '', '【当前测试】',
            f'阶段：第{stage_number}/{len(self.order)}阶段 · {NAMES.get(phase,phase)}（{DESCRIPTIONS.get(phase,"")}）']
        if phase in self.logs:
            total=self.totals[phase];stats=self.logs[phase].stat(cfg)
            remaining=self.remaining(phase,cfg)
            worker=proc(active.get('pid',0));spent='暂不可用'
            if worker:
                uptime=float(Path('/proc/uptime').read_text().split()[0])
                spent=duration(uptime-int(worker['start'])/os.sysconf('SC_CLK_TCK'))
            seconds_per_question=stats['seconds']/stats['ok'] if stats['ok'] else 0
            if remaining and seconds_per_question:
                left=seconds_per_question*remaining
                eta=f'约{estimated_duration(left*.85)}～{estimated_duration(left*1.25)}'
            else:eta='0（本模型已测完）' if not remaining else '数据还不足，暂不能估算'
            lines += [f'模型：Moondream {model_name(cfg)}',
                f'进度：已测 {stats["done"]} / {total} 题（{100*stats["done"]/total if total else 0:.1f}%），还剩 {remaining} 题',
                f'时间：这个模型已用 {spent}；预计还需 {eta}']
            if stats['error']:lines.append(f'注意：另有{stats["error"]}题等待重试')
        elif stage=='box':
            box=read(ROOT/'box_runtime/results/active.json');config=box.get('config',{})
            cfg=config.get('id','—')
            folder=ROOT/'box_runtime/results/jobs'/box.get('job','')
            checkpoint=read(folder/'progress.json');job=read(folder/'job.json')
            total=len(job.get('tasks',[]))*job.get('repeats',1)
            lines += [f'模型：Moondream {model_name(cfg)}',
                f'进度：当前步骤最近保存 {checkpoint.get("n",0)} / {total or "持续回放"}',
                f'时间：这个步骤已用 {duration(now-box.get("at",now))}；剩余时间待实测']
        else:lines.append('正在整理测试结果和报告。')

        started=progress.get('started_at',pipeline.get('started_at',now))
        lo,hi=self.eta()
        lines += ['', '【整个任务】',f'总用时：{long_duration(now-started)}（从任务启动算起，包含等待和中断）']
        if complete:lines.append(('剩余时间：0，当前测试与结果分析已完成' if progress.get('result_analysis',{}).get('complete') else '剩余时间：0，当前范围已跑完，等待你要求分析') if self.limited else '剩余时间：0，全部测试和报告已完成')
        else:
            lines.append(f'预计还需：约{estimated_duration(lo*3600)}～{estimated_duration(hi*3600)}')
            if control.get('pending'):lines.append('预计完成时间：恢复运行后再计算')
            else:
                finish=lambda hours:datetime.datetime.fromtimestamp(now+hours*3600).strftime('%m月%d日 %H:%M')
                lines.append(f'预计完成：{finish(lo)} ～ {finish(hi)}')
        completed_stages=[];future=[]
        for name in self.order:
            if name in self.logs:
                ids=self.phase_configs(name)
                done=all(self.logs[name].stat(c)['done']>=self.totals[name] for c in ids)
            elif name=='box':done=read(ROOT/'box_runtime/results/completion.json').get('complete',False)
            else:done=complete
            if done:completed_stages.append(NAMES[name])
            elif name!=phase:future.append(NAMES[name])
        lines.append('已完成阶段：'+('、'.join(completed_stages) or '尚无'))
        lines.append('后续待做：'+(' → '.join(future) or '无'))
        lines.append('小样本跑完即停止；全量连续动作、盒子优化和自动分析已暂缓。' if self.limited else '时间为估算；盒子优化尚未结束时，包含为它预留的12～48小时。')

        if phase in self.logs:
            ids=self.phase_configs(phase)
            finished=[];waiting=[];unfinished=[]
            for model in ids:
                stats=self.logs[phase].stat(model)
                name=model_name(model)
                if stats['done']>=self.totals[phase]:
                    if stats['ok']<stats['done']:name+='〔含失败/不支持〕'
                    finished.append(name)
                elif model!=cfg:
                    (unfinished if stats['done'] else waiting).append(name)
            lines += ['', '【本阶段的模型名单】']
            lines += model_list('已经测完',finished,width)
            if unfinished:lines += model_list('尚未测完',unfinished,width)
            lines += model_list('还没开始',waiting,width)
        elif stage=='box':
            jobs=ROOT/'box_runtime/results/jobs'
            finished=[];others=[]
            for path in sorted(jobs.glob('screen-*/job.json')):
                config=read(path).get('config',{});name=model_name(config.get('id','—'))
                checkpoint=read(path.parent/'done.json')
                (finished if checkpoint else others).append(name)
            lines += ['', '【盒子模型筛选】']+model_list('已结束筛选',finished,width)
            lines += model_list('正在进行/未结束',others,width)
            lines.append('后续优化对象会根据筛选结果决定。')
        return lines


def clip(text,width):
    result=[];used=0
    for char in text:
        size=2 if unicodedata.east_asian_width(char) in ('W','F') else 1
        if used+size>width:break
        result.append(char);used+=size
    return ''.join(result)


def tui(screen,monitor,interval):
    try:curses.curs_set(0)
    except curses.error:pass
    screen.timeout(250);next_refresh=0;message='';lines=[];offset=0
    while True:
        if time.monotonic()>=next_refresh:
            screen.erase();h,w=screen.getmaxyx()
            lines=monitor.lines(max(20,w-2));next_refresh=time.monotonic()+interval
            room=max(1,h-3);offset=max(0,min(offset,len(lines)-room))
            for i,line in enumerate(lines[offset:offset+room]):
                try:screen.addstr(i,0,clip(line,max(1,w-1)))
                except curses.error:pass
            for row,text in [(h-2,KEYS),(h-1,message or '图片横评按题暂停；盒子优化按步骤暂停。Q只关闭面板。')]:
                try:screen.addstr(row,0,clip(text,max(1,w-1)))
                except curses.error:pass
            screen.refresh()
        key=screen.getch()
        if key in (ord('q'),ord('Q'),27):return
        if key in (ord('p'),ord('P'),ord('r'),ord('R')):
            try:message=monitor.control.pause() if key in (ord('p'),ord('P')) else monitor.control.resume()
            except (OSError,RuntimeError) as exc:message=str(exc)
            next_refresh=0
        elif key in (curses.KEY_DOWN,curses.KEY_NPAGE,ord(' ')):
            offset+=1 if key==curses.KEY_DOWN else max(1,screen.getmaxyx()[0]-4)
            next_refresh=0
        elif key in (curses.KEY_UP,curses.KEY_PPAGE):
            offset-=1 if key==curses.KEY_UP else max(1,screen.getmaxyx()[0]-4)
            next_refresh=0
        elif key==curses.KEY_RESIZE:next_refresh=0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once',action='store_true',help='只打印一次，不操作测试')
    parser.add_argument('--pause',action='store_true',help='请求当前题目保存后暂停')
    parser.add_argument('--resume',action='store_true',help='恢复本面板发起的暂停')
    parser.add_argument('--interval',type=float,default=3)
    args=parser.parse_args()
    if args.pause:print(Control().pause());return
    if args.resume:print(Control().resume());return
    monitor=Monitor()
    if args.once or not sys.stdin.isatty():print('\n'.join(monitor.lines()+['',KEYS]));return
    try:curses.wrapper(tui,monitor,max(2,args.interval))
    except KeyboardInterrupt:pass


if __name__=='__main__':main()
