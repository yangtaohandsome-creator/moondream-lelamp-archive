#!/usr/bin/env python3
"""One compatibility-only query on the old public dog; not round-2 capability data.

Run under box_run.py and the shared heavy.lock. No camera, downloads, or private
photos. Device placement is retained in the server log and DRM telemetry.
"""
import argparse
import base64
import datetime as dt
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.request

from llama_command import command

DOG = Path("/home/yangyue/LeLamp/experiments/moondream_benchmark_20261105/data/dog.png")
QUESTION = "What animal is shown in this image?"


def http(url, path, data=None):
    request = urllib.request.Request(url + path, data=None if data is None else json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("cpu", "amd-vulkan"), required=True)
    parser.add_argument("--quant", choices=("f16", "q8", "q4"), default="q4")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    expected = "/usr/share/vulkan/icd.d/radeon_icd.json" if args.profile == "amd-vulkan" else "/nonexistent/moondream-cpu-no-vulkan.json"
    if os.getenv("CUDA_VISIBLE_DEVICES") != "" or os.getenv("VK_DRIVER_FILES") != expected:
        raise RuntimeError("Run only under the matching box_run.py profile")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    cmd = command(args.profile, args.quant, args.threads, port=port)
    url = f"http://127.0.0.1:{port}"
    result = {"started_at": dt.datetime.now(dt.timezone.utc).isoformat(), "purpose": "v1 public dog engine compatibility only; excluded from round-2 scores",
              "image": str(DOG), "question": QUESTION, "profile": args.profile, "quant": args.quant, "command": cmd,
              "device_claim": "CPU only" if args.profile == "cpu" else "AMD Vulkan offload requested; inspect server log + DRM for actual module placement; CPU preprocessing/embedding remains possible"}
    log_path = args.output.with_suffix(".engine.log")
    with log_path.open("w") as log:
        start = time.monotonic()
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(1200):
                if server.poll() is not None:
                    raise RuntimeError(f"server exited {server.returncode}; see {log_path}")
                try:
                    if http(url, "/health").get("status") == "ok":
                        break
                except Exception:
                    pass
                time.sleep(0.25)
            else:
                raise TimeoutError("server load timeout")
            result["load_s"] = time.monotonic() - start
            props = http(url, "/props")
            marker = props.get("media_marker", "<__media__>")
            payload = {"prompt": {"prompt_string": marker + "\n\nQuestion: " + QUESTION + "\n\nAnswer:", "multimodal_data": [base64.b64encode(DOG.read_bytes()).decode()]},
                       "n_predict": 48, "temperature": 0, "top_k": 1, "repeat_penalty": 1, "cache_prompt": False, "seed": 42, "stream": True, "return_tokens": True}
            request = urllib.request.Request(url + "/completion", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
            events, pieces, token_ids = [], [], []
            first = None
            start = time.monotonic()
            with urllib.request.urlopen(request, timeout=600) as response:
                for line in response:
                    if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                        continue
                    event = json.loads(line[6:])
                    events.append(event)
                    if event.get("tokens"):
                        if first is None:
                            first = time.monotonic()
                        token_ids.extend(event["tokens"])
                    pieces.append(event.get("content", ""))
            result.update(status="ok", e2e_s=time.monotonic() - start, ttft_s=first - start if first else None,
                          ttft_method="first SSE event carrying explicit token IDs", answer="".join(pieces), token_ids=token_ids, raw_events=events,
                          props=props, engine_log=str(log_path))
            print(json.dumps({k: result[k] for k in ("status", "profile", "quant", "load_s", "e2e_s", "answer")}, ensure_ascii=False))
            # Let the external telemetry sampler observe final cumulative DRM
            # engine counters before the server closes its DRM client. This
            # pause is outside the measured inference interval.
            time.sleep(0.3)
        except Exception as error:
            result.update(status="failed", error=f"{type(error).__name__}: {error}", engine_log=str(log_path))
            raise
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
            result["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
