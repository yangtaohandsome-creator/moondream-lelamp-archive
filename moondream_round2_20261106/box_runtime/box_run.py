#!/usr/bin/env python3
"""Run one owned process tree with 10/12 GiB + zero swap and strict GPU selection.

This is process-cgroup simulation, not a physical-RAM/firmware emulator. AMD DRM
fdinfo is reported separately because driver allocations may not all be charged
by memory.current on every kernel; do not add it blindly to RSS or cgroup usage.
"""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
DATA = Path("/media/yangyue/新加卷/moondream_round2_20261106")
RADV = "/usr/share/vulkan/icd.d/radeon_icd.json"


def read(path):
    try:
        return Path(path).read_text().strip()
    except (OSError, PermissionError):
        return None


def cgroup_path():
    return Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1].lstrip("/")


def numeric_file(path):
    value = read(path)
    return int(value) if value and value.isdigit() else value


def kv_file(path):
    return {line.split()[0]: int(line.split()[1]) for line in (read(path) or "").splitlines() if len(line.split()) == 2}


def snapshot(group, start):
    pids = set()
    for path in [group / "cgroup.procs", *group.glob("**/cgroup.procs")]:
        pids.update(int(p) for p in (read(path) or "").split())
    processes, clients, forbidden = [], {}, []
    for pid in sorted(pids):
        base = Path(f"/proc/{pid}")
        status = {}
        for line in (read(base / "smaps_rollup") or "").splitlines():
            if line.startswith(("Rss:", "Pss:", "Swap:", "SwapPss:")):
                status[line.split(":", 1)[0].lower() + "_bytes"] = int(line.split()[1]) * 1024
        proc = {"pid": pid, **status, "comm": read(base / "comm")}
        try:
            # Strip the parenthesized command before indexing the stat fields.
            stat = (base / "stat").read_text().rsplit(")", 1)[1].split()
            proc["cpu_ticks"] = int(stat[11]) + int(stat[12])
        except (OSError, ValueError, IndexError):
            pass
        processes.append(proc)
        try:
            fds = list((base / "fd").iterdir())
        except OSError:
            fds = []
        for fd in fds:
            try:
                target = str(fd.resolve())
            except OSError:
                continue
            if target.startswith("/dev/nvidia"):
                forbidden.append({"pid": pid, "fd": fd.name, "target": target})
            if not target.startswith("/dev/dri/"):
                continue
            render_vendor = read(Path("/sys/class/drm") / Path(target).name / "device/vendor")
            if render_vendor == "0x10de":
                forbidden.append({"pid": pid, "fd": fd.name, "target": target, "vendor": render_vendor})
            details = {}
            for line in (read(base / "fdinfo" / fd.name) or "").splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    if key.startswith("drm-"):
                        details[key] = value.strip()
            # Multiple fd entries may point to the same GEM client. Keep one
            # record per device/client ID instead of summing shared descriptors.
            key = f"{details.get('drm-pdev', target)}:{details.get('drm-client-id', f'{pid}:{fd.name}')}"
            memory_bytes = {}
            engine_ns = {}
            for field, value in details.items():
                match = re.fullmatch(r"(\d+)\s*(KiB|kB|MiB|B|ns)?", value)
                if match and field.startswith(("drm-memory-", "drm-resident-", "drm-shared-", "drm-total-")):
                    memory_bytes[field] = int(match[1]) * {"KiB": 1024, "kB": 1024, "MiB": 1024**2, "B": 1, None: 1}.get(match[2], 1)
                if match and field.startswith("drm-engine-") and match[2] == "ns":
                    engine_ns[field] = int(match[1])
            clients[key] = {"pid": pid, "device": target, **details, "memory_bytes": memory_bytes, "engine_ns": engine_ns}
            if details.get("drm-driver", "").startswith("nvidia"):
                forbidden.append({"pid": pid, "fd": fd.name, "target": target, "details": details})
            if "0000:01:00.0" in details.get("drm-pdev", ""):
                forbidden.append({"pid": pid, "fd": fd.name, "target": target, "details": details})
    tree_pss = sum(p.get("pss_bytes", 0) for p in processes)
    # Kernel 7.0 on this host does not completely charge amdgpu GEM pages to
    # memory.current (verified with the compatibility run). Count physical
    # residency once per DRM client. A CPU mapping of the same GEM pages may
    # already appear in PSS: adding both is a conservative upper bound, not an
    # exact physical-RAM estimator. Do not sum total/resident/legacy aliases.
    drm_resident = 0
    for client in clients.values():
        if client.get("drm-driver") != "amdgpu":
            continue
        values = client["memory_bytes"]
        for pool in ("vram", "gtt", "cpu"):
            drm_resident += values.get(f"drm-resident-{pool}", values.get(f"drm-memory-{pool}", 0))
    amd = Path("/sys/class/drm/renderD129/device")
    return {"elapsed_s": time.monotonic() - start,
            "process_tree_pss_bytes": tree_pss,
            "amd_unique_client_resident_bytes": drm_resident,
            "pss_plus_amd_resident_conservative_bytes": tree_pss + drm_resident,
            "process_tree_rss_bytes_not_deduplicated": sum(p.get("rss_bytes", 0) for p in processes),
            "memory_current_bytes": numeric_file(group / "memory.current"),
            "memory_peak_bytes": numeric_file(group / "memory.peak"),
            "memory_swap_current_bytes": numeric_file(group / "memory.swap.current"),
            "memory_events": kv_file(group / "memory.events"), "cpu_stat": kv_file(group / "cpu.stat"),
            "processes": processes, "drm_clients": list(clients.values()), "forbidden_nvidia_fds": forbidden,
            "amd_system_gpu_busy_percent": numeric_file(amd / "gpu_busy_percent"),
            "amd_system_vram_used_bytes": numeric_file(amd / "mem_info_vram_used"),
            "amd_system_gtt_used_bytes": numeric_file(amd / "mem_info_gtt_used"),
            "temperatures_millicelsius": {str(p): numeric_file(p) for p in Path("/sys/class/hwmon").glob("hwmon*/temp*_input")},
            "power_microwatts": {str(p): numeric_file(p) for p in Path("/sys/class/hwmon").glob("hwmon*/power*_average")},
            "cpu_freq_khz": {p.parent.parent.name: numeric_file(p) for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq")},
            "host_loadavg": read("/proc/loadavg")}


def environment(profile, threads):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="", GPU_DEVICE_ORDINAL="",
               OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
               TOKENIZERS_PARALLELISM="false", HF_HOME=str(DATA / "cache/hf"), XDG_CACHE_HOME=str(DATA / "cache"),
               MESA_SHADER_CACHE_DIR=str(DATA / "cache/mesa"), TMPDIR=str(DATA / "tmp"))
    for key in ("CUDA_CACHE_PATH", "GGML_BACKEND_PATH", "GGML_BACKEND_DL_PATH"):
        env.pop(key, None)
    if profile == "amd-vulkan":
        env.update(VK_DRIVER_FILES=RADV, VK_ICD_FILENAMES=RADV, GGML_VK_VISIBLE_DEVICES="0", DRI_PRIME="pci-0000_07_00_0!")
    else:
        env.update(VK_DRIVER_FILES="/nonexistent/moondream-cpu-no-vulkan.json", VK_ICD_FILENAMES="/nonexistent/moondream-cpu-no-vulkan.json", GGML_VK_VISIBLE_DEVICES="")
    return env


def terminate_owned(child):
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait(timeout=10)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def inside(args):
    group = cgroup_path()
    expected = args.memory_gib * 1024**3
    limits = {key: numeric_file(group / key) for key in ("memory.max", "memory.swap.max")}
    if limits != {"memory.max": expected, "memory.swap.max": 0}:
        raise RuntimeError(f"Refusing unconstrained execution: {limits}")
    env = environment(args.profile, args.threads)
    probe = None
    if args.profile == "amd-vulkan":
        result = subprocess.run([sys.executable, str(HERE / "vulkan_probe.py")], env=env, text=True, capture_output=True, timeout=30, check=True)
        probe = json.loads(result.stdout)
        hardware = json.loads((HERE / "hardware.json").read_text())
        expected_devices = json.loads(hardware["amd_only_vulkan"]["stdout"])["devices"]
        expected_uuid = expected_devices[0]["device_uuid"] if len(expected_devices) == 1 else None
        if len(probe["devices"]) != 1 or any(d["vendor_id"] != "0x1002" or d["device_id"] != "0x1681" or d["device_uuid"] != expected_uuid for d in probe["devices"]):
            raise RuntimeError(f"Unexpected Vulkan devices, refusing execution: {probe}")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"started_at": dt.datetime.now(dt.timezone.utc).isoformat(), "command": args.command,
                "profile": args.profile, "threads": args.threads, "cgroup": str(group), "limits": limits,
                "selected_environment": {key: env[key] for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "VK_DRIVER_FILES", "VK_ICD_FILENAMES", "GGML_VK_VISIBLE_DEVICES")},
                "vulkan_probe": probe, "simulation": "process-tree memory constraint; 32 GiB physical host differs from a real 16 GiB box",
                "gpu_memory_accounting": "memory.max does not fully charge this host's AMD GEM pages. Also enforce sampled process-tree PSS + unique AMD DRM resident(vram+gtt+cpu) conservative sum; possible CPU-map/shared-BO double counting, and sampling overshoot. This is an approximate UMA budget, not a kernel allocation cap.",
                "memory_watchdog_interval_s": args.sample_interval}
    metadata["shared_page_cache_caveat"] = "File-cache pages first charged to another cgroup can escape this cgroup's memory.current. An additional process-tree PSS watchdog bounds resident mapped model memory; GPU-driver pages still require DRM reconciliation."
    (output / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    child = subprocess.Popen(args.command, env=env, start_new_session=True)
    def stop(signum, frame):
        terminate_owned(child)
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    started = time.monotonic()
    violation = False
    oom = False
    resident_violation = False
    try:
        with (output / "telemetry.jsonl").open("a", buffering=1) as log:
            while True:
                sample = snapshot(group, started)
                log.write(json.dumps(sample, ensure_ascii=False) + "\n")
                if sample["forbidden_nvidia_fds"]:
                    violation = True
                    terminate_owned(child)
                if sample["memory_events"].get("oom_kill", 0):
                    oom = True
                    terminate_owned(child)
                if sample["pss_plus_amd_resident_conservative_bytes"] > expected:
                    resident_violation = True
                    terminate_owned(child)
                if child.poll() is not None:
                    break
                time.sleep(args.sample_interval)
        metadata.update(finished_at=dt.datetime.now(dt.timezone.utc).isoformat(), returncode=child.returncode,
                        nvidia_device_violation=violation, oom_kill_detected=oom,
                        resident_budget_violation=resident_violation, final=sample)
        (output / "run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        return 97 if violation else 98 if oom else 99 if resident_violation else child.returncode
    finally:
        terminate_owned(child)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("cpu", "amd-vulkan"), required=True)
    parser.add_argument("--memory-gib", type=int, choices=(10, 12), default=12)
    parser.add_argument("--threads", type=int, choices=range(1, 13), default=6)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sample-interval", type=float, default=0.5)
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    args.command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if not args.command or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", args.run_id):
        parser.error("Use a simple run ID and provide a command after --")
    if args.sample_interval < 0.1:
        parser.error("sample interval must be at least 0.1 seconds")
    args.output_dir = (args.output_dir or HERE / "runs" / args.run_id).resolve()
    if args.inside:
        raise SystemExit(inside(args))
    if (args.output_dir / "run.json").exists():
        parser.error("run output already exists; choose another run ID/output directory")
    command = ["systemd-run", "--user", "--wait", "--pipe", "--collect", f"--unit=moondream-r2-box-{args.run_id}",
               "--service-type=exec", "-p", "MemoryAccounting=yes", "-p", f"MemoryMax={args.memory_gib}G",
               "-p", "MemorySwapMax=0", "-p", "TasksMax=512", "-p", "OOMPolicy=continue", "-p", "KillMode=control-group", "-p", "TimeoutStopSec=15s",
               sys.executable, str(Path(__file__).resolve()), "--inside", "--profile", args.profile,
               "--memory-gib", str(args.memory_gib), "--threads", str(args.threads), "--run-id", args.run_id,
               "--output-dir", str(args.output_dir), "--sample-interval", str(args.sample_interval), "--", *args.command]
    def stop_unit(signum, frame):
        # Closing a backend commonly sends SIGTERM to its launcher. Explicitly
        # stop our user unit too, so a background model cannot outlive the owner.
        subprocess.run(["systemctl", "--user", "stop", f"moondream-r2-box-{args.run_id}.service"], check=False, timeout=25)
        path = args.output_dir / "run.json"
        if path.exists():
            metadata = json.loads(path.read_text())
            metadata.update(cancelled=True, cancellation_signal=signum, finished_at=dt.datetime.now(dt.timezone.utc).isoformat())
            path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop_unit)
    signal.signal(signal.SIGINT, stop_unit)
    try:
        result = subprocess.run(command)
        path = args.output_dir / "run.json"
        metadata = json.loads(path.read_text()) if path.exists() else {"command": args.command, "profile": args.profile}
        metadata["unit_returncode"] = result.returncode
        if "finished_at" not in metadata:
            metadata["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
            metadata["incomplete_inner_telemetry"] = True
            metadata["failure_reason"] = "inner guard ended before final snapshot; do not classify as valid completed measurement"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        raise SystemExit(result.returncode)
    except KeyboardInterrupt:
        stop_unit(signal.SIGINT, None)


if __name__ == "__main__":
    main()
