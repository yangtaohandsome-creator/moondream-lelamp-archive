#!/usr/bin/env python3
"""Snapshot hardware and verify only experiment-owned cgroup limits, without a model."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DATA = Path("/media/yangyue/新加卷/moondream_round2_20261106")
RADV = Path("/usr/share/vulkan/icd.d/radeon_icd.json")


def run(command, env=None):
    try:
        p = subprocess.run(command, env=env, capture_output=True, text=True, timeout=45)
        return {"command": command, "returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except Exception as error:
        return {"command": command, "error": str(error)}


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def cgroup_probe(gib):
    code = ('import pathlib,json; c=pathlib.Path("/sys/fs/cgroup")/pathlib.Path("/proc/self/cgroup").read_text().strip().split("::",1)[1].lstrip("/"); '
            'd={k:(c/k).read_text().strip() for k in ("memory.max","memory.swap.max","memory.current","memory.peak","memory.events")}; '
            'print(json.dumps({"cgroup":str(c),"limits":d})); '
            f'assert d["memory.max"]==str({gib}*1024**3) and d["memory.swap.max"]=="0"')
    return run(["systemd-run", "--user", "--wait", "--pipe", "--collect", f"--unit=moondream-r2-box-preflight-{gib}g-{os.getpid()}",
                "-p", "MemoryAccounting=yes", "-p", f"MemoryMax={gib}G", "-p", "MemorySwapMax=0", "-p", "TasksMax=128", "-p", "OOMPolicy=stop", "/usr/bin/python3", "-c", code])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "hardware.json")
    args = parser.parse_args()
    result = {"created_at": dt.datetime.now(dt.timezone.utc).isoformat(), "no_model_loaded": True,
              "uname": list(os.uname()), "lscpu": run(["lscpu", "-J"]),
              "meminfo": read("/proc/meminfo"), "self_cgroup": read("/proc/self/cgroup"),
              "controllers": read("/sys/fs/cgroup/cgroup.controllers"), "drm": [],
              "disk": {str(p): dict(zip(("total", "used", "free"), shutil.disk_usage(p))) for p in (HERE, DATA)},
              "tools": {tool: shutil.which(tool) for tool in ("cmake", "g++", "glslc", "ninja", "vulkaninfo", "systemd-run")},
              "cgroup_probes": {str(gib): cgroup_probe(gib) for gib in (12, 10)}}
    for render in sorted(Path("/sys/class/drm").glob("renderD*")):
        dev = (render / "device").resolve()
        result["drm"].append({"render_node": f"/dev/dri/{render.name}", "pci_path": str(dev),
                              "vendor": read(dev / "vendor"), "device": read(dev / "device"),
                              "driver": str((dev / "driver").resolve()),
                              "accessible": os.access(f"/dev/dri/{render.name}", os.R_OK | os.W_OK),
                              "vram_total_bytes": read(dev / "mem_info_vram_total"),
                              "gtt_total_bytes": read(dev / "mem_info_gtt_total"),
                              "gpu_busy_percent": read(dev / "gpu_busy_percent")})
    env = os.environ.copy()
    env.update(VK_DRIVER_FILES=str(RADV), VK_ICD_FILENAMES=str(RADV), CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    result["amd_only_vulkan"] = run([sys.executable, str(HERE / "vulkan_probe.py")], env)
    if result["amd_only_vulkan"].get("returncode") == 0:
        devices = json.loads(result["amd_only_vulkan"]["stdout"])["devices"]
        result["amd_only_vulkan"]["validated_amd_only"] = bool(devices) and all(d["vendor_id"] == "0x1002" for d in devices)
    result["limits_of_simulation"] = [
        "12/10 GiB bounds the experiment cgroup; 32 GiB physical RAM, existing cache and memory channels still differ from a 16 GiB box.",
        "AMD VRAM/GTT are not additive to a 16 GiB UMA budget. Driver GEM page charging requires process DRM-fdinfo cross-check.",
        "Existing host swap is not disabled globally. Only experiment cgroups set memory.swap.max=0.",
        "No Vulkan logical device, model, or workload was created during preflight.",
    ]
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "cgroup_ok": {k: v.get("returncode") == 0 for k, v in result["cgroup_probes"].items()},
                      "amd_vulkan_ok": result["amd_only_vulkan"].get("validated_amd_only", False)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
