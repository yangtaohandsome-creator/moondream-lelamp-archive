#!/usr/bin/env python3
"""Prepare an isolated experimental CPU-text / AMD-Vulkan-vision SkyVision fork.

No model is loaded. Runtime selection is opt-in and fails rather than falling back
when the explicitly requested Vulkan backend is unavailable. Only Moondream is
registered in the private executable to keep compile time bounded.
"""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
OLD = Path("/media/yangyue/新加卷/moondream_benchmark_20261105/sources/SkyVision.cpp")
DATA = Path("/media/yangyue/新加卷/moondream_round2_20261106/box_runtime")
SOURCE = DATA / "SkyVision-vision-vulkan-experimental"
BUILD = DATA / "build-sky-vision-vulkan"


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    manifest_path = HERE / "sky-vulkan-experimental.json"
    if not SOURCE.exists():
        shutil.copytree(OLD, SOURCE, ignore=shutil.ignore_patterns(".git", "build", "build-cpu", "build-cuda", "__pycache__"))
        original_diff = subprocess.check_output(["git", "-C", str(OLD), "diff"], text=True)
        (HERE / "sky-base-benchmark.patch").write_text(original_diff)
        vision = SOURCE / "src/models/moondream/moondream_vision.cpp"
        text = vision.read_text()
        text = text.replace('#include "ggml-cpu.h"', '#include "ggml-cpu.h"\n#ifdef GGML_USE_VULKAN\n#   include "ggml-vulkan.h"\n#endif', 1)
        marker = "ggml_backend_t vision_pick_backend() {\n"
        insert = '''ggml_backend_t vision_pick_backend() {
    // This experimental fork changes vision placement only. The text engine
    // remains CPU when launched with --cpu / MD_CPU=1. No silent fallback.
    if (const char * requested = getenv("MD_VISION_VULKAN")) {
        if (atoi(requested) != 0) {
#ifdef GGML_USE_VULKAN
            ggml_backend_t b = ggml_backend_vk_init(0);
            if (b) {
                fprintf(stderr, "vision backend: explicit Vulkan (%s); text remains CPU\\n", ggml_backend_name(b));
                return b;
            }
#endif
            fprintf(stderr, "explicit MD_VISION_VULKAN requested but unavailable; refusing CPU fallback\\n");
            std::exit(70);
        }
    }
'''
        if text.count(marker) != 1:
            raise RuntimeError("Unexpected vision backend source; refusing patch")
        text = text.replace(marker, insert, 1)
        text = text.replace('%s\\\\cpp_post_ln_c%d.bin', '%s/cpp_post_ln_c%d.bin').replace('%s\\\\cpp_h_L%zu_c%d.bin', '%s/cpp_h_L%zu_c%d.bin')
        vision.write_text(text)
        registry = SOURCE / "src/core/runtime/vqa_registry.cpp"
        text = registry.read_text()
        start = text.index("const ArchEntry kArchs[] = {")
        end = text.index("\n};", start) + len("\n};")
        text = text[:start] + '''const ArchEntry kArchs[] = {
    { { "moondream3", "moondream", nullptr }, create_moondream,
      TokenizerMode::PlainGpt2, "models/moondream3.1", 51200, true, false, "moondream.html" },
};''' + text[end:]
        registry.write_text(text)
        cmake = SOURCE / "CMakeLists.txt"
        text = cmake.read_text()
        start = text.index("add_executable(vqa-cli\n")
        end = text.index("\ntarget_link_libraries(vqa-cli", start)
        text = text[:start] + '''add_executable(vqa-cli
    src/cli/vqa_cli.cpp
    src/cli/vqa_server.cpp
    src/cli/mcp_server.cpp
    src/core/engine/expert_cache.cpp
    src/core/engine/moe_compute.cpp
    src/core/engine/step_graph.cpp
    ${VQA_CORE_SRC}
    ${MOONDREAM_SRC})''' + text[end:]
        cmake.write_text(text)
        # The upstream shader generator spawns up to 16 parallel compiler tasks
        # internally, bypassing make -j. Serialize it so -j2 remains bounded.
        shader = SOURCE / "ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp"
        text = shader.read_text()
        needle = "std::max(1u, std::min(16u, std::thread::hardware_concurrency()))"
        if needle not in text:
            raise RuntimeError("Unexpected shader generator parallelism source")
        shader.write_text(text.replace(needle, "1u", 1))
        patched = ["src/models/moondream/moondream_vision.cpp", "src/core/runtime/vqa_registry.cpp", "CMakeLists.txt", "ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp"]
        manifest = {"created_at": dt.datetime.now(dt.timezone.utc).isoformat(), "status": "prepared_unvalidated",
                    "base_source": str(OLD), "source": str(SOURCE), "build": str(BUILD),
                    "base_commit": subprocess.check_output(["git", "-C", str(OLD), "rev-parse", "HEAD"], text=True).strip(),
                    "ggml_commit": subprocess.check_output(["git", "-C", str(OLD / "ggml"), "rev-parse", "HEAD"], text=True).strip(),
                    "base_benchmark_patch_sha256": digest(HERE / "sky-base-benchmark.patch"),
                    "patched_file_sha256": {name: digest(SOURCE / name) for name in patched},
                    "runtime": {"text": "CPU (--cpu, MD_CPU=1)", "vision": "Vulkan0 under RADV-only ICD when MD_VISION_VULKAN=1", "fallback": "none: unsupported Vulkan operations or unavailable backend must fail"},
                    "validation_required": ["same exact crops, positional embedding and patch-bias handling", "per-layer CPU/Vulkan tensor comparison", "projected image embedding comparison", "token/output agreement on independent development examples", "cgroup and DRM client memory reconciliation"],
                    "model_loaded": False}
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    manifest = json.loads(manifest_path.read_text())
    vision = SOURCE / "src/models/moondream/moondream_vision.cpp"
    text = vision.read_text()
    if "vision_check_vulkan_ops" not in text:
        helper = '''// Check the explicitly selected single-backend graph before execution.
// SkyVision has no scheduler that can silently move unsupported nodes to CPU.
static bool vision_check_vulkan_ops(ggml_backend_t backend, struct ggml_cgraph * graph) {
#ifdef GGML_USE_VULKAN
    if (ggml_backend_is_vk(backend)) {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            struct ggml_tensor * node = ggml_graph_node(graph, i);
            if (!ggml_backend_supports_op(backend, node)) {
                fprintf(stderr, "VULKAN_UNSUPPORTED_OP node=%s op=%s type=%s dims=%lld,%lld,%lld,%lld; no CPU fallback\\n",
                        node->name, ggml_op_name(node->op), ggml_type_name(node->type),
                        (long long)node->ne[0], (long long)node->ne[1], (long long)node->ne[2], (long long)node->ne[3]);
                return false;
            }
        }
    }
#endif
    return true;
}

'''
        text = text.replace("// ---------------------------------------------------------------- weights", helper + "// ---------------------------------------------------------------- weights", 1)
        text = text.replace("if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS)", "if (!vision_check_vulkan_ops(backend, gf) || ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS)")
        text = text.replace("bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;", "bool ok = vision_check_vulkan_ops(backend, gf) && ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;")
        text = text.replace("dump_dir ? &layer_dump : nullptr);", "dump_dir ? &layer_dump : nullptr);\n    if (enc.empty()) { fprintf(stderr, \"encoder failed; refusing projection of empty features\\n\"); return 2; }")
        vision.write_text(text)
        manifest["patched_file_sha256"]["src/models/moondream/moondream_vision.cpp"] = digest(vision)
        manifest["operation_support_audit"] = "every vision graph node checked against explicit Vulkan backend; unsupported node printed and graph rejected"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    text = vision.read_text()
    if "MD_VISION_FORCE_F32_PREC" not in text:
        text = text.replace('''static bool vision_check_vulkan_ops(ggml_backend_t backend, struct ggml_cgraph * graph) {
''', '''static bool vision_check_vulkan_ops(ggml_backend_t backend, struct ggml_cgraph * graph) {
    if (const char * force = getenv("MD_VISION_FORCE_F32_PREC")) {
        if (atoi(force) != 0) {
            for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
                struct ggml_tensor * node = ggml_graph_node(graph, i);
                if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_FLASH_ATTN_EXT) {
                    ggml_prec_set_acc(node, GGML_PREC_F32);
                    // Avoid backend-default internal Q8 activation conversion.
                    // Weight tensor storage is unchanged; this is arithmetic.
                    ggml_prec_set_src(node, GGML_PREC_F16, 1);
                }
            }
        }
    }
''', 1)
        # Intermediate nodes otherwise alias the graph allocator's reused
        # storage and all dumps can accidentally contain the final layer.
        text = text.replace('''        ggml_set_name(x, nm);
    }
''', '''        ggml_set_name(x, nm);
        if (per_layer_dump) ggml_set_output(x);
    }
''', 1)
        vision.write_text(text)
        manifest["previous_numerical_screen"] = "/media/yangyue/新加卷/moondream_round2_20261106/box_runtime/parity/vision-dog-compat-20261107/summary.json"
        manifest["precision_experiment"] = "opt-in MD_VISION_FORCE_F32_PREC=1 sets F32 accumulation and at-least-F16 src1 precision on MUL_MAT/FLASH_ATTN_EXT, forbids default internal Q8 activation conversion; storage unchanged"
        manifest["diagnostic_dump_fix"] = "mark each requested intermediate output live so graph allocator cannot reuse it before the dump"
        manifest["patched_file_sha256"]["src/models/moondream/moondream_vision.cpp"] = digest(vision)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    if args.build:
        configure = ["cmake", "-S", str(SOURCE), "-B", str(BUILD), "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=OFF", "-DGGML_VULKAN=ON", "-DGGML_NATIVE=ON", "-DGGML_BLAS=OFF", "-DBUILD_SHARED_LIBS=OFF"]
        build = ["cmake", "--build", str(BUILD), "--target", "vqa-cli", "moondream-vision-test", "moondream-preprocess-test", "--parallel", str(args.jobs)]
        env = os.environ.copy()
        env["TMPDIR"] = str(DATA.parent / "tmp")
        with (HERE.parent / "heavy.lock").open("a") as lock, (HERE / "build-sky-vulkan.log").open("a") as output:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for command in (configure, build):
                print(json.dumps({"command": command}, ensure_ascii=False), flush=True)
                manifest.setdefault("commands", []).append(command)
                manifest["status"] = "building"
                manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
                result = subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT)
                output.flush()
                if result.returncode:
                    manifest.update(status="build_failed", returncode=result.returncode)
                    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
                    raise SystemExit(result.returncode)
        manifest["status"] = "built_unvalidated"
        manifest["binary_sha256"] = digest(BUILD / "vqa-cli")
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": manifest["status"], "manifest": str(manifest_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
