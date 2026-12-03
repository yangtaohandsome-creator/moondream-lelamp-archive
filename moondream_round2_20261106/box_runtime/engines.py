"""Guarded box engines for the second-round controller/main-runner integration.

Caller must hold round2/heavy.lock around model lifetime. These wrappers do not
acquire the same lock recursively. Actual model processes live under a systemd
user unit, so use its telemetry paths rather than parent.children() RSS alone.
"""
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import uuid

try:
    from .llama_command import command as llama_command
except ImportError:
    from llama_command import command as llama_command

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = Path("/media/yangyue/新加卷/moondream_benchmark_20261105")
NEW_DATA = Path("/media/yangyue/新加卷/moondream_round2_20261106/box_runtime")
PYTHON = ROOT.parent / "moondream_benchmark_20261105/.venv/bin/python"
spec = importlib.util.spec_from_file_location("_r2_box_adapter_base", ROOT / "runtime/adapters.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def setup(config):
    profile = config.get("profile", "cpu")
    if os.getenv("BOX_WORKER_INSIDE_GUARD") == "1":
        group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1].lstrip("/")
        if (group / "memory.max").read_text().strip() != str(config.get("memory_gib", 12) * 1024**3) or (group / "memory.swap.max").read_text().strip() != "0":
            raise RuntimeError("Box worker asked to bypass model guard without matching outer cgroup")
        directory = Path(os.environ["BOX_RUN_OUTPUT_DIR"])
        directory.mkdir(parents=True, exist_ok=True)
        return [], directory, (directory / "engine.log").open("a", buffering=1)
    run_id = f"{config['id'][:45]}-{uuid.uuid4().hex[:8]}"
    directory = HERE / "runs" / run_id
    directory.mkdir(parents=True)
    log = (directory / "engine.log").open("a", buffering=1)
    prefix = [str(PYTHON), str(HERE / "box_run.py"), "--profile", profile, "--memory-gib", str(config.get("memory_gib", 12)),
              "--threads", str(config.get("threads", 6)), "--sample-interval", "0.1", "--run-id", run_id,
              "--output-dir", str(directory), "--"]
    return prefix, directory, log


def annotate(engine):
    engine.ready.update(box_telemetry=str(engine.directory / "telemetry.jsonl"), box_run=str(engine.directory / "run.json"),
                        device_profile=engine.c.get("profile", "cpu"), memory_gib=engine.c.get("memory_gib", 12),
                        memory_simulation="cgroup+PSS+conservative AMD unique DRM resident watchdog; GPU cap sampled and approximate")


class BoxLlama(base.Llama):
    def __init__(self, config):
        self.c = config
        prefix, self.directory, self.log = setup(config)
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.command = prefix + llama_command(config.get("profile", "cpu"), config.get("quant", "q4"), config.get("threads", 6),
                                              config.get("batch_threads"), config.get("ubatch", 128), config.get("gpu_layers", "all"), port,
                                              config.get("vision_gpu", True))
        started = time.perf_counter()
        self.p = subprocess.Popen(self.command, stdout=self.log, stderr=self.log, text=True)
        try:
            for _ in range(1200):
                if self.p.poll() is not None:
                    raise RuntimeError(f"box llama-server exited {self.p.returncode}: {self.directory}")
                try:
                    if self.http("/health").get("status") == "ok":
                        break
                except Exception:
                    pass
                time.sleep(0.25)
            else:
                raise TimeoutError("box llama-server load timeout")
            self.props = self.http("/props")
            self.marker = self.props.get("media_marker", "<__media__>")
            self.ready = {"event": "ready", "load_s": time.perf_counter() - started, "metadata": self.props}
            annotate(self)
        except Exception:
            self.close()
            raise


class BoxSky(base.Sky):
    def __init__(self, config):
        self.c, self.metrics, self.serial = config, [], 0
        prefix, self.directory, self.log = setup(config)
        hybrid = config.get("profile", "cpu") == "amd-vulkan"
        if hybrid:
            manifest = json.loads((HERE / "sky-vulkan-experimental.json").read_text())
            if manifest.get("status") not in ("validated_screen_and_compat", "validated_screen_not_full_equivalence"):
                self.log.close()
                raise RuntimeError("9B AMD vision path is not numerically validated; refusing a silent CPU replacement")
        binary = NEW_DATA / "build-sky-vision-vulkan/vqa-cli" if hybrid else DATA / "sources/SkyVision.cpp/build-cpu/vqa-cli"
        model = DATA / "models/md31_gguf" / config.get("file", "moondream3.1-q4k.gguf")
        self.command = prefix + ["/usr/bin/env", "MD_CPU=1", f"MD_THREADS={config.get('threads', 6)}", f"MD_VISION_VULKAN={int(hybrid)}",
                                 f"MD_VISION_FORCE_F32_PREC={int(hybrid)}", "MD_VISION_CHUNK=1", str(binary), "--mcp", "--model", str(model),
                                 "--tokenizer", "/media/yangyue/新加卷/moondream31_cpu_20261105/model/tokenizer.json", "--threads", str(config.get("threads", 6)), "--cpu", "--n-ctx", "1536"]
        self.p = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        self.t = threading.Thread(target=self.logs, daemon=True)
        self.t.start()
        try:
            self.rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "round2-box-benchmark", "version": "1"}})
            started = time.perf_counter()
            response = self.call("load_model", {"model": str(model), "gpu": False, "threads": config.get("threads", 6), "n_ctx": 1536})
            if response.get("isError"):
                raise RuntimeError(str(response))
            self.ready = {"event": "ready", "load_s": time.perf_counter() - started, "metadata": response,
                          "placement": "CPU text + explicit AMD Vulkan vision" if hybrid else "CPU text and vision"}
            annotate(self)
        except Exception:
            self.close()
            raise


class BoxNative(base.Native):
    def __init__(self, config):
        if config.get("profile", "cpu") != "cpu":
            raise NotImplementedError("Native PyTorch/ONNX worker has no verified AMD backend; no hidden CPU fallback")
        self.c = config
        prefix, self.directory, self.log = setup(config)
        self.command = prefix + ["/usr/bin/env", f"MOONDREAM_THREADS={config.get('threads', 6)}", str(PYTHON), "-u", str(ROOT / "runtime/native_worker.py"), config["key"], "cpu"]
        self.p = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        try:
            self.ready = base.readline_timeout(self.p)
            if self.ready.get("event") != "ready":
                raise RuntimeError(str(self.ready))
            metadata = self.ready.get("metadata", {})
            actual = [metadata["actual_torch_threads"]] if "actual_torch_threads" in metadata else metadata.get("actual_ort_intra_threads", [])
            if not actual or any(value != config.get("threads", 6) for value in actual):
                raise RuntimeError(f"Requested native CPU threads not confirmed by runtime: {config.get('threads', 6)} vs {actual}")
            annotate(self)
        except Exception:
            self.close()
            raise


def create(config):
    return {"box_llama": BoxLlama, "box_sky": BoxSky, "box_native": BoxNative}[config["engine"]](config)


def candidates(memory_gib=12):
    from execution_policy import exclusion
    output = []
    for quant in ("f16", "q8", "q4"):
        for profile in ("cpu", "amd-vulkan"):
            output.append(dict(id=f"box_md2_legacy_{quant}_{profile}_{memory_gib}g", engine="box_llama", quant=quant, profile=profile, threads=6, memory_gib=memory_gib,
                               cohort="legacy Moondream2 GGUF; distinct base from April/June native 2B"))
    for quant, file in (("q4", "moondream3.1-q4k.gguf"), ("q6", "moondream3.1-q6k.gguf"), ("q8", "moondream3.1-q8_0.gguf")):
        for profile in ("cpu", "amd-vulkan"):
            output.append(dict(id=f"box_md31_{quant}_{profile}_{memory_gib}g", engine="box_sky", file=file, profile=profile, threads=6, memory_gib=memory_gib))
    for key in ("int8", "md2_apr", "md2_jun", "md2_apr_qat4", "md2_apr_ptq4", "md2_apr_ptq8"):
        output.append(dict(id=f"box_native_{key}_cpu_{memory_gib}g", engine="box_native", key=key, profile="cpu", threads=6, memory_gib=memory_gib))
    return [config for config in output if not exclusion(config)]
