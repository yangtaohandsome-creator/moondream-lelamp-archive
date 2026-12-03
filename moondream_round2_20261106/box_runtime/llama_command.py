#!/usr/bin/env python3
"""Construct an explicit CPU or AMD-Vulkan legacy Moondream2 server command."""
import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = Path("/media/yangyue/新加卷/moondream_round2_20261106/box_runtime")
MODELS = Path("/media/yangyue/新加卷/moondream_benchmark_20261105/models/md2_gguf")
FILES = {"f16": "moondream2-text-model-f16_ct-vicuna.gguf", "q8": "moondream2-text-q8_0.gguf", "q4": "moondream2-text-q4_k_m.gguf"}


def command(profile, quant="q4", threads=6, batch_threads=None, ubatch=128, gpu_layers="all", port=18965, vision_gpu=True):
    backend = "vulkan" if profile == "amd-vulkan" else "cpu"
    binary = BUILD / f"build-b11756-{backend}/bin/llama-server"
    result = [str(binary), "--model", str(MODELS / FILES[quant]),
              "--mmproj", str(MODELS / "moondream2-mmproj-f16-20250414.gguf"),
              "--host", "127.0.0.1", "--port", str(port), "--ctx-size", "1536", "--parallel", "1",
              "--threads", str(threads), "--threads-batch", str(batch_threads or threads),
              "--batch-size", "512", "--ubatch-size", str(ubatch),
              "--fit", "off", "--flash-attn", "off", "--no-warmup", "--no-webui", "--log-timestamps"]
    if profile == "cpu":
        result += ["--device", "none", "--gpu-layers", "0", "--no-mmproj-offload"]
    else:
        result += ["--device", "Vulkan0", "--gpu-layers", str(gpu_layers)]
        result += ["--mmproj-device", "Vulkan0"] if vision_gpu else ["--no-mmproj-offload"]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("cpu", "amd-vulkan"), required=True)
    parser.add_argument("--quant", choices=FILES, default="q4")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-threads", type=int)
    parser.add_argument("--ubatch", type=int, default=128)
    parser.add_argument("--gpu-layers", default="all")
    parser.add_argument("--port", type=int, default=18965)
    parser.add_argument("--vision-cpu", action="store_true")
    parser.add_argument("--exec", action="store_true", dest="execute")
    args = parser.parse_args()
    result = command(args.profile, args.quant, args.threads, args.batch_threads, args.ubatch, args.gpu_layers, args.port, not args.vision_cpu)
    if args.execute:
        # This program itself is intended to run under box_run.py; fail if the
        # caller tries to bypass the profile's ICD and CUDA isolation.
        expected = "/usr/share/vulkan/icd.d/radeon_icd.json" if args.profile == "amd-vulkan" else "/nonexistent/moondream-cpu-no-vulkan.json"
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("VK_DRIVER_FILES") != expected:
            parser.error("Execute only under box_run.py with the matching profile")
        os.execv(result[0], result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
