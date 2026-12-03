"""Local photo comparison and latest-frame, serial real-time inference."""
import argparse
import json
import time
import threading
from pathlib import Path
from PIL import Image, ImageOps, ImageTk
import tkinter as tk
from tkinter import ttk, filedialog
from tkinter.scrolledtext import ScrolledText
from camera_models import MODELS, BY_ID, DEFAULT_COMPARE, HERE
from camera_inference import InferenceProcess

REALTIME_MODEL = 'md2_apr_ptq4_cuda'
REALTIME_HISTORY = 200

class CameraFeed:
    def __init__(self, index=0):
        self.index = index
        self.frame = None
        self.error = ''
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        import cv2
        cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        first_frame = True
        try:
            if not cap.isOpened():
                self.error = f'无法打开摄像头 {self.index}。请关闭其他占用摄像头的程序后重启。'
                return
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            while not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    with self.lock:
                        self.frame = None
                        self.error = '摄像头读取失败。请检查设备连接后重启程序。'
                    return
                rgb = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if first_frame:
                    print(f'Camera {self.index} ready: {rgb.width}x{rgb.height}', flush=True)
                    first_frame = False
                with self.lock:
                    self.frame = rgb
                    self.error = ''
                self.stop.wait(0.02)
        except Exception as exc:
            self.error = f'摄像头错误：{exc}'
        finally:
            cap.release()

    def snapshot(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1)



class NoCamera:
    error = '摄像头未启动，可打开本地图片。'
    def snapshot(self): return None
    def close(self): pass


def seconds(value):
    return '—' if value is None else f'{value:.2f}'


def gib(value):
    return '—' if value is None else f'{value / 2**30:.2f}'


class CameraApp:
    def __init__(self, root, camera, inference, max_edge=378):
        self.root, self.camera, self.inference = root, camera, inference
        self.max_edge = max_edge
        self.snapshot_image = self.original_image = None
        self.busy = self.closed = False
        self.started = 0
        self.photo_refs = {}
        self.records = []
        self.frame_number = 0
        self.run_number = 0
        self.realtime = self.active_realtime = False
        self.realtime_completed = 0
        self.realtime_error = ''
        self.record_serial = 0
        self.record_rows = {}
        root.title('Moondream · 拍照对比与实时检测')
        root.geometry(f'{min(1320, root.winfo_screenwidth()-60)}x{min(960, root.winfo_screenheight()-80)}')
        root.minsize(980, 760)
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('TLabel', font=('sans', 10))
        style.configure('TButton', font=('sans', 10), padding=(9, 5))
        style.configure('Accent.TButton', foreground='white', background='#315fce')
        body = ttk.Frame(root, padding=14)
        body.pack(fill='both', expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(2, weight=2)
        body.rowconfigure(9, weight=2)
        body.rowconfigure(11, weight=2)
        ttk.Label(body, text='Moondream · 拍照对比 / 实时检测', font=('sans', 18, 'bold')).grid(row=0, column=0, sticky='w')
        ttk.Label(body, text='拍照确认后识别，或开启实时模式：上一帧完成后取最新画面。建议用英文问题，回答保留原文。').grid(row=1, column=0, sticky='w', pady=(5, 8))
        panels = ttk.Frame(body)
        panels.grid(row=2, column=0, sticky='nsew')
        panels.columnconfigure((0, 1), weight=1, uniform='image')
        panels.rowconfigure(1, weight=1)
        ttk.Label(panels, text='电脑摄像头 · 实时预览').grid(row=0, column=0, sticky='w')
        self.photo_label = ttk.Label(panels, text='待确认的照片')
        self.photo_label.grid(row=0, column=1, sticky='w', padx=(12, 0))
        self.live = tk.Label(panels, bg='#182232', fg='#c4cddc', text='等待摄像头…', height=7)
        self.live.grid(row=1, column=0, sticky='nsew')
        self.frozen = tk.Label(panels, bg='#e3e7ed', fg='#5b6778', text='拍照或打开图片后，在这里确认', height=7)
        self.frozen.grid(row=1, column=1, sticky='nsew', padx=(12, 0))
        controls = ttk.Frame(body)
        controls.grid(row=3, column=0, sticky='ew', pady=8)
        self.capture_button = ttk.Button(controls, text='① 拍照', command=self.capture, state='disabled')
        self.capture_button.pack(side='left')
        self.open_button = ttk.Button(controls, text='打开图片', command=self.open_image)
        self.open_button.pack(side='left', padx=5)
        self.retake_button = ttk.Button(controls, text='重拍 / 清除照片', command=self.retake, state='disabled')
        self.retake_button.pack(side='left')
        ttk.Label(controls, text='  最长边').pack(side='left')
        self.resolution = tk.StringVar(value=str(max_edge))
        self.resolution_box = ttk.Combobox(controls, values=['378', '756'], width=5, textvariable=self.resolution, state='readonly')
        self.resolution_box.pack(side='left')
        self.resolution_box.bind('<<ComboboxSelected>>', self.resize_photo)
        self.realtime_button = ttk.Button(controls, text='开始实时检测 · PTQ4 独显', command=self.toggle_realtime, state='disabled')
        self.realtime_button.pack(side='left', padx=8)
        self.camera_status = ttk.Label(controls, text='')
        self.camera_status.pack(side='right')
        modelrow = ttk.Frame(body)
        modelrow.grid(row=4, column=0, sticky='ew')
        modelrow.columnconfigure(1, weight=1)
        ttk.Label(modelrow, text='单模型方案').grid(row=0, column=0, padx=(0, 8))
        self.model_choice = tk.StringVar(value=MODELS[0]['label'])
        self.model_box = ttk.Combobox(modelrow, values=[c['label'] for c in MODELS], textvariable=self.model_choice, state='readonly')
        self.model_box.grid(row=0, column=1, sticky='ew')
        self.model_box.bind('<<ComboboxSelected>>', self.update_model_note)
        self.confirm_button = ttk.Button(modelrow, text='② 确认并识别', style='Accent.TButton', command=self.confirm, state='disabled')
        self.confirm_button.grid(row=0, column=2, padx=(8, 0))
        self.model_note = ttk.Label(body, text=MODELS[0]['note'], foreground='#566478', wraplength=1150)
        self.model_note.grid(row=5, column=0, sticky='w', pady=(4, 6))
        questions = ttk.Frame(body)
        questions.grid(row=6, column=0, sticky='ew')
        questions.columnconfigure(1, weight=1)
        ttk.Label(questions, text='问题（实时可修改）').grid(row=0, column=0, padx=(0, 8))
        self.question = tk.StringVar(value='Describe the main objects and what is happening in this image. Keep it brief.')
        self.question_entry = ttk.Entry(questions, textvariable=self.question, font=('sans', 11))
        self.question_entry.grid(row=0, column=1, sticky='ew', ipady=4)
        self.reasoning = tk.BooleanVar(value=False)
        self.reasoning_check = ttk.Checkbutton(questions, text='启用推理（仅支持方案）', variable=self.reasoning, state='disabled')
        self.reasoning_check.grid(row=0, column=2, padx=(8, 0))
        self.reuse = tk.BooleanVar(value=False)
        self.reuse_check = ttk.Checkbutton(questions, text='同图复用编码', variable=self.reuse)
        self.reuse_check.grid(row=0, column=3)
        compare = ttk.Frame(body)
        compare.grid(row=7, column=0, sticky='ew', pady=(8, 0))
        self.compare_vars = {c['id']: tk.BooleanVar(value=c['id'] in DEFAULT_COMPARE) for c in MODELS}
        self.menu_button = ttk.Menubutton(compare, text='选择对比方案 ▾')
        menu = tk.Menu(self.menu_button, tearoff=False)
        for c in MODELS:
            menu.add_checkbutton(label=c['label'], variable=self.compare_vars[c['id']])
        self.menu_button.configure(menu=menu)
        self.menu_button.pack(side='left')
        self.compare_button = ttk.Button(compare, text='② 确认并对比（串行）', command=self.compare, state='disabled')
        self.compare_button.pack(side='left', padx=5)
        self.cancel_button = ttk.Button(compare, text='取消 / 释放模型', command=self.release)
        self.cancel_button.pack(side='left')
        ttk.Button(compare, text='汇总本轮回答', command=self.show_round).pack(side='left', padx=5)
        self.export_button = ttk.Button(compare, text='导出结果 JSON', command=self.export_results)
        self.export_button.pack(side='left', padx=5)
        self.clear_button = ttk.Button(compare, text='清空结果', command=self.clear_results)
        self.clear_button.pack(side='left')
        self.status = ttk.Label(body, text='实时固定 April 2B PTQ4 独显、378px；点击开始之前不会加载模型或推理。', foreground='#315fce', wraplength=1150)
        self.status.grid(row=8, column=0, sticky='w', pady=(8, 5))
        tableframe = ttk.Frame(body)
        tableframe.grid(row=9, column=0, sticky='nsew')
        tableframe.rowconfigure(0, weight=1)
        tableframe.columnconfigure(0, weight=1)
        columns = ['model', 'device', 'load', 'encode', 'infer', 'total', 'tokens', 'rss', 'vram', 'state']
        self.table = ttk.Treeview(tableframe, columns=columns, show='headings', height=4, selectmode='browse')
        labels = ['方案 / 照片', '实际设备', '加载 s', '编码 s', '推理 s', '总计 s', '输出 tokens', '峰值 RSS GiB', '显存 GiB', '状态 / 缓存']
        for col, label, width in zip(columns, labels, [300, 110, 70, 70, 70, 70, 85, 95, 80, 155]):
            self.table.heading(col, text=label)
            self.table.column(col, width=width, minwidth=55, stretch=col in ('model', 'state'))
        self.table.grid(row=0, column=0, sticky='nsew')
        scroll = ttk.Scrollbar(tableframe, orient='horizontal', command=self.table.xview)
        scroll.grid(row=1, column=0, sticky='ew')
        self.table.configure(xscrollcommand=scroll.set)
        self.table.bind('<<TreeviewSelect>>', self.show_selected)
        ttk.Label(body, text='原始回答与测量详情 · 点击表格切换；历史照片仅保留编号，不保存画面').grid(row=10, column=0, sticky='w', pady=(6, 3))
        self.output = ScrolledText(body, wrap='word', height=6, font=('sans', 11), relief='flat', padx=10, pady=8)
        self.output.grid(row=11, column=0, sticky='nsew')
        self.output.configure(state='disabled')
        ttk.Label(body, text='实时不排队、不复用旧帧编码，保留最近200条实时文字结果。固定 temperature=0 / 上限48 tokens。照片只在本机内存，不上传、不自动保存。', font=('sans', 9), wraplength=1150).grid(row=12, column=0, sticky='w', pady=(6, 0))
        self.edit_widgets = [self.capture_button, self.open_button, self.retake_button, self.confirm_button,
                             self.compare_button, self.question_entry, self.reasoning_check, self.reuse_check,
                             self.resolution_box, self.model_box, self.menu_button, self.clear_button]
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(80, self.tick)

    def selected_model(self):
        return next(c for c in MODELS if c['label'] == self.model_choice.get())

    def update_model_note(self, event=None):
        model = self.selected_model()
        self.model_note.configure(text=model['note'])
        if not model['reasoning']:
            self.reasoning.set(False)
        self.reasoning_check.configure(state='normal' if model['reasoning'] and not self.busy else 'disabled')

    def _show(self, widget, image, key):
        size = (max(widget.winfo_width()-8, 20), max(widget.winfo_height()-8, 20))
        photo = ImageTk.PhotoImage(ImageOps.contain(image, size))
        self.photo_refs[key] = photo
        widget.configure(image=photo, text='')

    def _text(self, text):
        self.output.configure(state='normal')
        self.output.delete('1.0', 'end')
        self.output.insert('end', text)
        self.output.configure(state='disabled')

    def set_photo(self, image):
        if self.busy or self.realtime: return
        self.original_image = ImageOps.exif_transpose(image).convert('RGB').copy()
        self.frame_number += 1
        self.resize_photo()

    def resize_photo(self, event=None):
        if self.busy or self.realtime or self.original_image is None: return
        self.max_edge = int(self.resolution.get())
        self.snapshot_image = self.original_image.copy()
        self.snapshot_image.thumbnail((self.max_edge, self.max_edge), Image.Resampling.LANCZOS)
        image = self.snapshot_image
        self.photo_label.configure(text=f'待确认 · 原图 {self.original_image.width}×{self.original_image.height} → 送入 {image.width}×{image.height}')
        self._show(self.frozen, image, 'frozen')
        for widget in (self.confirm_button, self.compare_button, self.retake_button): widget.configure(state='normal')
        self.status.configure(text='确认右侧画面后识别或对比。756px 可能显存不足，失败会如实显示。')

    def capture(self):
        if self.busy or self.realtime: return
        image = self.camera.snapshot()
        if image is None:
            self.status.configure(text='没有可用摄像头画面，也可打开本地图片。')
            return
        self.set_photo(image)

    def open_image(self):
        if self.busy or self.realtime: return
        path = filedialog.askopenfilename(filetypes=[('图片', '*.png *.jpg *.jpeg *.webp *.bmp'), ('所有文件', '*')])
        if path:
            try:
                with Image.open(path) as image: self.set_photo(image)
            except Exception as exc:
                self.status.configure(text=f'无法打开图片：{exc}')

    def retake(self):
        if self.busy or self.realtime: return
        self.snapshot_image = self.original_image = None
        # Clear the resident image encoding as well as the displayed photograph.
        self.inference.close()
        self.frozen.configure(image='', text='重新取景后拍照，或打开图片')
        self.photo_refs.pop('frozen', None)
        self.photo_label.configure(text='待确认的照片')
        for widget in (self.confirm_button, self.compare_button, self.retake_button): widget.configure(state='disabled')
        self.status.configure(text='已清除照片与模型缓存；文字结果可单独清空。')

    def confirm(self):
        self._submit([self.selected_model()['id']])

    def compare(self):
        self._submit([c['id'] for c in MODELS if self.compare_vars[c['id']].get()])

    def toggle_realtime(self):
        if self.realtime:
            self.stop_realtime()
            return
        if self.busy:
            return
        if self.camera.snapshot() is None:
            self.status.configure(text='没有可用摄像头画面，无法开始实时检测。')
            return
        question = self.question.get().strip()
        if not question or len(question)>400:
            self.status.configure(text='请先填写问题（1—400个字符），再开始实时检测。')
            return
        self.realtime = True
        self.realtime_completed = 0
        self.realtime_error = ''
        self.model_choice.set(BY_ID[REALTIME_MODEL]['label'])
        self.resolution.set('378')
        self.max_edge = 378
        self.reasoning.set(False)
        self.reuse.set(False)
        self.update_model_note()
        self.realtime_button.configure(text='停止实时检测', state='normal')
        self._submit_realtime()

    def stop_realtime(self, error=''):
        self.realtime = False
        self.realtime_error = error
        self.realtime_button.configure(text='开始实时检测 · PTQ4 独显')
        if not self.busy:
            self._finish()
        self.status.configure(text=error or ('已停止连续取帧；当前推理结束后不再继续。' if self.busy else f'实时检测已停止 · 已完成 {self.realtime_completed} 帧。'))

    def _submit_realtime(self):
        if not self.realtime or self.busy or self.closed:
            return
        # Read the entry and the camera at the submission boundary. There is no
        # frame queue and no question captured at stream-start to become stale.
        question = self.question.get().strip()
        if not question or len(question)>400:
            self.status.configure(text='实时等待：问题须为1—400个字符，修改后自动继续。')
            return
        image = self.camera.snapshot()
        if image is None:
            self.stop_realtime('摄像头没有可用画面，实时检测已停止。')
            return
        self.original_image = image
        self.snapshot_image = image.copy()
        self.snapshot_image.thumbnail((378,378), Image.Resampling.LANCZOS)
        self.frame_number += 1
        self.photo_label.configure(text=f'本次送入模型 · #{self.frame_number} · {self.snapshot_image.width}×{self.snapshot_image.height}')
        self._show(self.frozen,self.snapshot_image,'frozen')
        if not self._submit([REALTIME_MODEL], realtime=True):
            self.stop_realtime('实时推理启动失败，已停止；可重新开始。')

    def _submit(self, models, realtime=False):
        if self.busy or self.snapshot_image is None or (self.realtime and not realtime): return False
        if not models:
            self.status.configure(text='请先在“选择对比方案”里勾选模型。')
            return False
        question = self.question.get().strip() or 'Describe this image briefly.'
        if len(question) > 400:
            self.status.configure(text='问题请控制在 400 个字符以内。')
            return False
        if self.reasoning.get() and any(not BY_ID[m]['reasoning'] for m in models):
            self.status.configure(text='部分方案没有原生推理模式，请关闭“启用推理”后对比。')
            return False
        try:
            self.inference.submit(self.snapshot_image.copy(), question, False if realtime else self.reasoning.get(), models=models,
                                  fresh=realtime or len(models)>1 or not self.reuse.get())
        except Exception as exc:
            self.status.configure(text=f'启动失败：{exc}')
            return False
        self.busy = True
        self.active_realtime = realtime
        self.run_number += 1
        self.active_run = self.run_number
        self.started = time.monotonic()
        self.active_frame = self.frame_number
        for widget in self.edit_widgets: widget.configure(state='disabled')
        if realtime:
            self.question_entry.configure(state='normal')
        self.phase = '正在启动模型…'
        self.status.configure(text=self.phase)
        return True

    def _finish(self):
        self.busy = False
        if self.realtime:
            for widget in self.edit_widgets: widget.configure(state='disabled')
            self.question_entry.configure(state='normal')
            return
        for widget in self.edit_widgets: widget.configure(state='normal')
        self.model_box.configure(state='readonly')
        self.resolution_box.configure(state='readonly')
        self.update_model_note()
        for widget in (self.retake_button, self.confirm_button, self.compare_button):
            widget.configure(state='normal' if self.snapshot_image is not None else 'disabled')

    def add_result(self, event):
        event['photo_number'] = self.active_frame
        event['round'] = self.active_run
        event['mode'] = 'realtime' if self.active_realtime else 'confirmed_photo'
        self.records.append(event)
        error = event.get('error')
        state = '失败（未回退）' if error else ('达到输出上限' if event.get('truncated') else '完成')
        if not error: state += ' / 新编码' if event.get('fresh') else ' / 同图缓存'
        values = [f'{event["label"]} / #{self.active_frame}', event.get('device', '—'),
                  seconds(event.get('load_s')), seconds(event.get('encode_s')), seconds(event.get('infer_s')),
                  seconds(event.get('total_s')), event.get('n_tokens') if event.get('n_tokens') is not None else '—',
                  gib(event.get('rss_bytes')), gib(event.get('vram_bytes')), state]
        self.record_serial += 1
        iid = str(self.record_serial)
        self.record_rows[iid] = event
        self.table.insert('', 'end', iid=iid, values=values)
        # Bound a long-running live session; keep manual comparison history.
        live_ids = [key for key,row in self.record_rows.items() if row.get('mode')=='realtime']
        for old in live_ids[:-REALTIME_HISTORY]:
            removed = self.record_rows.pop(old)
            self.records = [row for row in self.records if row is not removed]
            self.table.delete(old)
        self.table.selection_set(iid)
        self.table.see(iid)
        self.show_selected()

    def show_selected(self, event=None):
        selected = self.table.selection()
        if not selected: return
        row = self.record_rows[selected[0]]
        if row.get('error'):
            self._text(f'{row["label"]}\n\n运行失败（不会自动切换设备）：\n{row["error"]}')
            return
        caveats = []
        if row.get('truncated'): caveats.append('回答达到48 token上限，可能尚未说完。')
        if row.get('invalid_utf8_response'): caveats.append('引擎返回了无效UTF-8；原始字节保留在导出结果中。')
        if row['engine'] == 'llama': caveats.append('该引擎无法拆分图片编码时间；prefill含视觉处理。同图缓存也可能复用问题前缀。')
        if row.get('reasoning'): caveats.append('已启用推理，与主对比结果分开看；token计数不可直接比较。')
        details = f'问题：{row["question"]}\n照片 #{row["photo_number"]} · {row["pixels"]} · {row["device"]} · 首token {seconds(row.get("ttft_s"))} s · crops {row.get("crops", "—")} · 视觉tokens {row.get("visual_tokens", "—")}\n'
        self._text(row['answer'] + '\n\n' + '\n'.join(caveats) + '\n\n' + details +
                   '显存为本次进程组采样峰值；推理不含加载，总计含切换/加载。跨引擎 tokens/s 不直接代表速度或质量。')

    def show_round(self):
        rows = [row for row in self.records if row['round'] == self.run_number]
        if not rows:
            self.status.configure(text='本轮还没有返回结果。')
            return
        sections = [f'第 {self.run_number} 轮 · 照片 #{rows[0]["photo_number"]}\n问题：{rows[0]["question"]}\n']
        for row in rows:
            title = f'{row["label"]} · 推理 {seconds(row.get("infer_s"))}s · 总计 {seconds(row.get("total_s"))}s'
            if row.get('truncated'):
                title += ' · 达到输出上限'
            sections.append(title + '\n' + row.get('error', row.get('answer', '')))
        self._text('\n\n'.join(sections) + '\n\n以上保留原始输出；速度不能代表回答正确率。')

    def release(self):
        self.realtime = False
        self.realtime_button.configure(text='开始实时检测 · PTQ4 独显')
        self.inference.close()
        self._finish()
        self.status.configure(text='已取消剩余任务并释放本程序的模型；已完成结果保留。')

    def clear_results(self):
        if self.busy or self.realtime: return
        self.table.delete(*self.table.get_children())
        self.records.clear()
        self.record_rows.clear()
        self._text('')

    def export_results(self):
        if not self.records:
            self.status.configure(text='暂无可导出的结果。')
            return
        path = filedialog.asksaveasfilename(defaultextension='.json', initialfile='moondream_comparison.json', filetypes=[('JSON', '*.json')])
        if path:
            try:
                Path(path).write_text(json.dumps(dict(protocol='Confirmed photos or explicitly started serial realtime; latest frame after completion; realtime PTQ4 CUDA378px, no image reuse; no image bytes saved; latest200 realtime text results; greedy; max_tokens=48; sampled resources; not a statistical benchmark', models=MODELS, results=self.records), ensure_ascii=False, indent=2), encoding='utf-8')
                self.status.configure(text=f'结果已导出（含问题与原始回答，不含照片）：{path}')
            except Exception as exc:
                self.status.configure(text=f'导出失败：{exc}')

    def tick(self):
        if self.closed: return
        frame = self.camera.snapshot()
        if frame is not None:
            self._show(self.live, frame, 'live')
            self.camera_status.configure(text='摄像头已连接')
        else:
            self.camera_status.configure(text=self.camera.error or '等待摄像头画面…')
        self.capture_button.configure(state='normal' if frame is not None and not self.busy and not self.realtime else 'disabled')
        self.realtime_button.configure(state='normal' if self.realtime or (frame is not None and not self.busy) else 'disabled')
        if self.snapshot_image is not None: self._show(self.frozen, self.snapshot_image, 'frozen')
        for event in self.inference.poll():
            if event['kind'] == 'status': self.phase = event['text']
            elif event['kind'] == 'result':
                self.add_result(event)
                if self.active_realtime:
                    if event.get('error'):
                        message = ('独显显存不足，实时检测已停止；关闭其他占用显存的应用后可重新开始。'
                                   if 'out of memory' in str(event['error']).lower() else
                                   '实时推理失败，已停止（未切换CPU）；详情见原始回答区。')
                        self.stop_realtime(message)
                    else:
                        self.realtime_completed += 1
            elif event['kind'] == 'done':
                if event.get('fatal') and self.realtime:
                    self.stop_realtime('模型启动失败，实时检测已停止。')
                self._finish()
                if self.active_realtime:
                    self.status.configure(text=self.realtime_error or (f'实时已完成 {self.realtime_completed} 帧 · 正在取最新画面…' if self.realtime else f'实时检测已停止 · 已完成 {self.realtime_completed} 帧。'))
                else:
                    self.status.configure(text='模型启动失败，已取消本轮剩余方案；可换方案重试。' if event.get('fatal') else f'本轮结束 · {time.monotonic()-self.started:.1f} 秒；点击表格比较原始回答，需要时可释放模型。')
            elif event['kind'] == 'error':
                if self.realtime:
                    self.stop_realtime('模型通信失败，实时检测已停止。')
                self._finish()
                self.status.configure(text='模型通信失败，可释放后重新尝试。')
                self._text(event['text'])
        if self.busy:
            prefix = (f'实时已完成 {self.realtime_completed} 帧 · ' if self.realtime else
                      '正在停止，当前帧完成后结束 · ' if self.active_realtime else '')
            self.status.configure(text=f'{prefix}{self.phase} · 当前已用 {time.monotonic()-self.started:.1f} 秒')
        if self.realtime and not self.busy:
            self._submit_realtime()
        self.root.after(40 if self.realtime else 100, self.tick)

    def close(self):
        if self.closed: return
        self.closed = True
        self.realtime = False
        self.camera.close()
        self.inference.close()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--max-edge', type=int, choices=[378, 756], default=378)
    parser.add_argument('--no-camera', action='store_true')
    parser.add_argument('--image', type=Path, help='打开本地图片，仍须点击确认才推理')
    args = parser.parse_args()
    root = tk.Tk()
    app = CameraApp(root, NoCamera() if args.no_camera else CameraFeed(args.camera), InferenceProcess(), args.max_edge)
    if args.image:
        with Image.open(args.image) as image: app.set_photo(image)
    root.after(500, lambda: print(f'Camera comparison window ready: {len(MODELS)} model options; waiting for user confirmation', flush=True))
    root.mainloop()


if __name__ == '__main__':
    main()
