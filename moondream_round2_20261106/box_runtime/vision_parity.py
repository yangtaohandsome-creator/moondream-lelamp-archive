#!/usr/bin/env python3
"""Compatibility-only staged CPU/Vulkan parity on identical public-image crops.

Uses the existing benchmark Python environment (Pillow/numpy). This is not a
second-round accuracy test and must run under the shared heavy-resource lock.
"""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = Path("/media/yangyue/新加卷/moondream_round2_20261106/box_runtime")
BUILD = DATA / "build-sky-vision-vulkan"
VISION = Path("/media/yangyue/新加卷/moondream_benchmark_20261105/models/md31_gguf/moondream3.1-vision.gguf")
DOG = Path("/home/yangyue/LeLamp/experiments/moondream_benchmark_20261105/data/dog.png")


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def compare(first, second):
    a, b = np.fromfile(first, dtype="<f4"), np.fromfile(second, dtype="<f4")
    result = {"shape_a": list(a.shape), "shape_b": list(b.shape)}
    if a.size == 0 or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        return {**result, "valid": False, "passes_predeclared_screen": False}
    a, b = a.astype(np.float64), b.astype(np.float64)
    diff = np.abs(a - b)
    relative_l2 = float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-15))
    cosine = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-15))
    return {**result, "valid": True, "max_abs_error": float(diff.max()), "mean_abs_error": float(diff.mean()),
            "rmse": float(np.sqrt(np.mean(diff**2))), "relative_l2": relative_l2, "cosine": cosine,
            "passes_predeclared_screen": bool(relative_l2 <= 0.02 and cosine >= 0.999)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=DOG)
    parser.add_argument("--run-id", default="vision-dog-compat")
    parser.add_argument("--layers", nargs="+", type=int, default=[0, 1, 27])
    parser.add_argument("--full-layer-dumps", action="store_true")
    parser.add_argument("--force-f32-precision", action="store_true")
    args = parser.parse_args()
    output = DATA / "parity" / args.run_id
    if output.exists():
        parser.error("output exists; use another run ID")
    output.mkdir(parents=True)
    result = {"created_at": dt.datetime.now(dt.timezone.utc).isoformat(), "purpose": "v1 public-image engine/vision arithmetic compatibility, excluded from round-2 capability scores",
              "image": str(args.image), "image_sha256": digest(args.image), "vision": str(VISION), "vision_sha256": digest(VISION),
              "predeclared_screen": {"relative_l2_max": 0.02, "cosine_min": 0.999, "note": "screening only; passing does not prove full-model semantic equivalence"},
              "runs": [], "comparisons": []}
    result["force_f32_arithmetic"] = args.force_f32_precision
    # RGB decoding and crops are produced once, then the same float32 bytes are
    # used for both arithmetic paths. No model is involved in choosing inputs.
    image = Image.open(args.image).convert("RGB")
    raw = output / "rgb.bin"
    raw.write_bytes(image.tobytes())
    prep = output / "preprocess.bin"
    subprocess.run([str(BUILD / "moondream-preprocess-test"), "--img", str(raw), "--w", str(image.width), "--h", str(image.height), "--out", str(prep)], check=True)
    content = prep.read_bytes()
    count, th, tw = struct.unpack("<iii", content[:12])
    crops = output / "crops.bin"
    crops.write_bytes(content[:4] + content[12:])
    result.update(pixels=list(image.size), crops=count, tiling=[th, tw], crops_sha256=digest(crops))
    with (HERE.parent / "heavy.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for layer in args.layers:
            paths = {}
            for profile in ("cpu", "amd-vulkan"):
                key = f"{args.run_id}-l{layer}-{profile}"
                binary_output = output / f"{profile}-l{layer}.f32"
                paths[profile] = binary_output
                cmd = [sys.executable, str(HERE / "box_run.py"), "--profile", profile, "--memory-gib", "12", "--threads", "6", "--sample-interval", "0.1", "--run-id", key,
                       "--output-dir", str(output / f"guard-{profile}-l{layer}"), "--", "/usr/bin/env", "MD_CPU=1", "MD_THREADS=6", "MD_VISION_BATCH=0",
                       f"MD_VISION_VULKAN={1 if profile == 'amd-vulkan' else 0}", str(BUILD / "moondream-vision-test"),
                       "-m", str(VISION), "--crops", str(crops), "--out", str(binary_output), "--max-layer", str(layer)]
                if args.force_f32_precision:
                    cmd.insert(cmd.index(str(BUILD / "moondream-vision-test")), "MD_VISION_FORCE_F32_PREC=1")
                if layer == 27:
                    cmd += ["--tiling", str(th), str(tw)]
                    if args.full_layer_dumps:
                        dump_dir = output / f"layers-{profile}"
                        dump_dir.mkdir()
                        cmd += ["--dump-dir", str(dump_dir)]
                log = output / f"{profile}-l{layer}.log"
                started = time.monotonic()
                with log.open("w") as handle:
                    process = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT)
                entry = {"profile": profile, "max_layer": layer, "returncode": process.returncode, "wall_s": time.monotonic() - started,
                         "command": cmd, "log": str(log), "output": str(binary_output)}
                result["runs"].append(entry)
                print(json.dumps({k: entry[k] for k in ("profile", "max_layer", "returncode", "wall_s")}), flush=True)
                if process.returncode:
                    result["status"] = "unsupported_or_failed"
                    (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
                    print(f"Stopping parity after failed stage; inspect {log}", flush=True)
                    return
            stats = compare(paths["cpu"], paths["amd-vulkan"])
            result["comparisons"].append({"max_layer": layer, **stats})
            if not stats["passes_predeclared_screen"]:
                result["status"] = "numerical_screen_failed"
                break
        if args.full_layer_dumps and (output / "layers-cpu").exists() and (output / "layers-amd-vulkan").exists():
            result["per_layer_comparisons"] = [{"file": p.name, **compare(p, output / "layers-amd-vulkan" / p.name)}
                                                for p in sorted((output / "layers-cpu").glob("*.bin"))
                                                if (output / "layers-amd-vulkan" / p.name).exists()]
    result.setdefault("status", "screen_passed_not_full_model_equivalence")
    (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "summary": str(output / "summary.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
