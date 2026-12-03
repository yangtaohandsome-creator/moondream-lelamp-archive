"""One coordinator/session, one resident model; photos use anonymous RAM file descriptors."""
import base64
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

from camera_models import BY_ID, HERE
sys.path.insert(0, str(HERE / 'camera_runtime'))
from adapters import create
import psutil


def emit(event):
    print(json.dumps(event, ensure_ascii=False), flush=True)


class Resources:
    def __init__(self):
        self.stop = threading.Event()
        self.peak_rss = 0
        self.peak_vram = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self.nv = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def sample(self):
        procs = [psutil.Process()] + psutil.Process().children(recursive=True)
        rss, pids = 0, set()
        for proc in procs:
            try:
                rss += proc.memory_info().rss
                pids.add(proc.pid)
            except psutil.Error:
                pass
        self.peak_rss = max(self.peak_rss, rss)
        if self.nv:
            try:
                usage = sum(p.usedGpuMemory for p in self.nv.nvmlDeviceGetComputeRunningProcesses(self.gpu)
                            if p.pid in pids and p.usedGpuMemory < 2**60)
                self.peak_vram = max(self.peak_vram or 0, usage)
            except Exception:
                pass

    def run(self):
        while not self.stop.is_set():
            try:
                self.sample()
            except psutil.Error:
                pass
            self.stop.wait(.2)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1)


def main():
    backend = None
    resident = digest = None
    fd = None
    try:
        for line in sys.stdin:
            req = json.loads(line)
            if req.get('op') == 'exit':
                break
            data = base64.b64decode(req['png'])
            new_digest = hashlib.sha256(data).hexdigest()
            changed = new_digest != digest
            if changed:
                if fd is not None:
                    os.close(fd)
                fd = os.memfd_create('moondream-confirmed-photo', os.MFD_CLOEXEC)
                os.write(fd, data)
                digest = new_digest
            image_path = f'/proc/{os.getpid()}/fd/{fd}'
            for model_id in req['models']:
                cfg = BY_ID[model_id]
                began = time.perf_counter()
                monitor = None
                try:
                    if req.get('reasoning') and not cfg['reasoning']:
                        raise ValueError('这个检查点没有原生推理模式，请关闭“启用推理”。')
                    switched = resident != model_id or backend is None
                    load_s = 0
                    if switched:
                        if backend is not None:
                            backend.close()
                            backend = None
                        resident = None
                    monitor = Resources()
                    if switched:
                        emit(dict(kind='status', text=f'正在加载 {cfg["label"]}…'))
                        start = time.perf_counter()
                        backend = create(cfg)
                        load_s = time.perf_counter() - start
                        resident = model_id
                    fresh = bool(req.get('fresh', True) or changed or switched or len(req['models']) > 1)
                    emit(dict(kind='status', text=f'{cfg["label"]}：正在识别（{"重新编码" if fresh else "复用图像编码"}）…'))
                    start = time.perf_counter()
                    result = backend.query(image_path, req['question'], fresh=fresh,
                                           reasoning=req.get('reasoning', False))
                    infer_s = time.perf_counter() - start
                    monitor.sample()
                    result.update(kind='result', config=model_id, label=cfg['label'],
                                  device='CPU/GPU 混合' if cfg['engine']=='llama' else cfg['device'].upper(),
                                  engine=cfg['engine'], load_s=load_s, infer_s=infer_s,
                                  total_s=time.perf_counter()-began, fresh=fresh,
                                  rss_bytes=monitor.peak_rss, vram_bytes=monitor.peak_vram,
                                  question=req['question'], pixels=req['pixels'],
                                  max_tokens=48, temperature=0, reasoning=req.get('reasoning', False))
                    emit(result)
                except Exception as exc:
                    emit(dict(kind='result', config=model_id, label=cfg['label'], error=str(exc),
                              total_s=time.perf_counter()-began, question=req['question'],
                              pixels=req['pixels'], device='—', requested_device=cfg['device']))
                    # A failed inference may leave caches invalid. Recreate on next use.
                    if backend is not None:
                        backend.close()
                    backend = None
                    resident = None
                    # Constructor failure can orphan an engine. End this owned session;
                    # the UI client kills its process group before the next request.
                    if psutil.Process().children(recursive=True):
                        emit(dict(kind='done', fatal=True))
                        return
                finally:
                    if monitor is not None:
                        monitor.close()
            emit(dict(kind='done'))
    finally:
        if backend is not None:
            backend.close()
        if fd is not None:
            os.close(fd)


if __name__ == '__main__':
    main()
