"""Nonblocking UI client. Cancels only the subprocess session it created."""
import base64
import io
import json
import os
import queue
import signal
import subprocess
import threading

from camera_models import HERE, PYTHON


class InferenceProcess:
    def __init__(self):
        self.process = None
        self.events = queue.Queue()
        self.lock = threading.Lock()
        self.generation = 0
        self.thread = None
        self.running = False

    def submit(self, image, question, reasoning=False, models=None, fresh=True):
        from camera_models import MODELS
        buf = io.BytesIO()
        image.convert('RGB').save(buf, format='PNG')
        request = dict(png=base64.b64encode(buf.getvalue()).decode(), pixels=list(image.size),
                       question=question, reasoning=reasoning, fresh=fresh,
                       models=models or [MODELS[0]['id']])
        with self.lock:
            if self.running:
                raise RuntimeError('上一次推理仍在进行。')
            generation = self.generation
            self.running = True
        self.thread = threading.Thread(target=self._run, args=(request, generation), daemon=True)
        self.thread.start()

    def _run(self, request, generation):
        def emit(event):
            self.events.put((generation, event))
        try:
            with self.lock:
                if generation != self.generation:
                    return
                if self.process is None or self.process.poll() is not None:
                    launch = os.environ.copy()
                    self.process = subprocess.Popen(
                        [str(PYTHON), '-u', str(HERE/'camera_model_worker.py')],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                        text=True, bufsize=1, start_new_session=True, env=launch)
                proc = self.process
            proc.stdin.write(json.dumps(request, ensure_ascii=False)+'\n')
            proc.stdin.flush()
            for line in proc.stdout:
                event = json.loads(line)
                if event['kind'] == 'done':
                    if event.get('fatal'):
                        self._kill(proc)
                    # Publish readiness before done: the UI may immediately
                    # submit the next latest frame while this thread returns.
                    with self.lock:
                        if generation == self.generation:
                            self.running = False
                    emit(event)
                    return
                emit(event)
            raise RuntimeError('模型进程已退出。可释放模型后重试；GPU 错误不会回退到 CPU。')
        except Exception as exc:
            with self.lock:
                proc = self.process if generation == self.generation else None
            if proc is not None:
                self._kill(proc)
            with self.lock:
                if generation == self.generation:
                    self.running = False
            emit(dict(kind='error', text=str(exc)))

    @staticmethod
    def _kill(proc):
        # Children share the coordinator's newly created session/process group.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        for stream in (proc.stdin, proc.stdout):
            if stream:
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass

    def poll(self):
        result = []
        while True:
            try:
                generation, event = self.events.get_nowait()
                if generation == self.generation:
                    result.append(event)
            except queue.Empty:
                return result

    def failed(self):
        return False  # EOF and failures are reported once through the event queue.

    def close(self):
        with self.lock:
            self.generation += 1
            proc, self.process = self.process, None
            self.running = False
        if proc is not None:
            self._kill(proc)
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=2)
        self.thread = None
