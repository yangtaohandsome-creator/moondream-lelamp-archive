#!/usr/bin/env python3
"""Private pinned llama.cpp build. Never installs packages or changes existing engines."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import urllib.request

HERE = Path(__file__).resolve().parent
DATA = Path("/media/yangyue/新加卷/moondream_round2_20261106/box_runtime")
COMMIT = "d80619397c2ba5cf1366c29f7d43699ca3a159b9"
TAG = "b11756"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cpu", "vulkan"), required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--fetch-only", action="store_true")
    parser.add_argument("--configure-only", action="store_true")
    parser.add_argument("--vulkan-prefix", type=Path)
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    archive = DATA / f"llama-{COMMIT}.tar.gz"
    source = DATA / f"llama.cpp-{COMMIT}"
    build = DATA / f"build-{TAG}-{args.backend}"
    manifest_path = HERE / f"build-{args.backend}.json"
    manifest = {"created_at": dt.datetime.now(dt.timezone.utc).isoformat(), "tag": TAG, "commit": COMMIT,
                "tag_verified_from": f"https://api.github.com/repos/ggml-org/llama.cpp/git/ref/tags/{TAG}",
                "archive_url": f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{COMMIT}",
                "source": str(source), "build": str(build), "backend": args.backend, "jobs": args.jobs,
                "private_only": True, "commands": []}
    if not archive.exists():
        temporary = archive.with_suffix(".partial")
        request = urllib.request.Request(manifest["archive_url"], headers={"User-Agent": "moondream-round2-benchmark"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
            while data := response.read(1024 * 1024):
                output.write(data)
        temporary.rename(archive)
    manifest.update(archive_bytes=archive.stat().st_size, archive_sha256=hashlib.file_digest(archive.open("rb"), "sha256").hexdigest())
    if not (source / "CMakeLists.txt").is_file():
        with tarfile.open(archive) as handle:
            handle.extractall(DATA, filter="data")
    if args.fetch_only:
        manifest["status"] = "source_ready"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(manifest, ensure_ascii=False))
        return
    configure = ["cmake", "-S", str(source), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
                 "-DGGML_NATIVE=ON", "-DGGML_CUDA=OFF", "-DGGML_HIP=OFF", "-DGGML_METAL=OFF",
                 f"-DGGML_VULKAN={'ON' if args.backend == 'vulkan' else 'OFF'}", "-DGGML_BLAS=OFF",
                 "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
                 "-DLLAMA_BUILD_SERVER=ON", "-DLLAMA_BUILD_TOOLS=ON"]
    if args.vulkan_prefix:
        configure += [f"-DCMAKE_PREFIX_PATH={args.vulkan_prefix}", f"-DVulkan_INCLUDE_DIR={args.vulkan_prefix / 'include'}"]
    commands = [configure]
    if not args.configure_only:
        commands.append(["cmake", "--build", str(build), "--target", "llama-server", "--parallel", str(args.jobs)])
    environment = os.environ.copy()
    environment.update(TMPDIR=str(DATA.parent / "tmp"), CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    (DATA.parent / "tmp").mkdir(exist_ok=True)
    log = HERE / f"build-{args.backend}.log"
    with (HERE.parent / "heavy.lock").open("a") as lock, log.open("a") as output:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for command in commands:
            manifest["commands"].append(command)
            manifest["status"] = "running"
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
            print(json.dumps({"command": command, "log": str(log)}, ensure_ascii=False), flush=True)
            result = subprocess.run(command, env=environment, stdout=output, stderr=subprocess.STDOUT)
            output.flush()
            if result.returncode:
                manifest.update(status="failed", returncode=result.returncode)
                manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
                raise SystemExit(result.returncode)
    manifest["status"] = "configured" if args.configure_only else "built"
    binary = build / "bin/llama-server"
    if binary.exists():
        manifest["binary"] = str(binary)
        manifest["binary_sha256"] = hashlib.file_digest(binary.open("rb"), "sha256").hexdigest()
        manifest["runtime_files"] = {str(path.relative_to(build)): {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(path.open("rb"), "sha256").hexdigest()}
                                     for path in sorted((build / "bin").glob("*"))
                                     if path.is_file() and not path.is_symlink() and (path.name == "llama-server" or ".so" in path.name)}
    manifest["completed_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": manifest["status"], "manifest": str(manifest_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
