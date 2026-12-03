#!/usr/bin/env python3
"""Durable no-dGPU box benchmark. Default invocation executes/resumes all stages.

Every model/decoder/detector worker is inside one 10/12 GiB guard. Development
selection precedes a frozen winner file; sealed test never chooses parameters.
Completion requires real JSONL/guard/stream evidence, not only successful launch.
"""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import collections
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = Path("/media/yangyue/新加卷/moondream_round2_20261106")
RESULTS = HERE / "results"
PYTHON = ROOT.parent / "moondream_benchmark_20261105/.venv/bin/python"
ACTIVE_CHILD = None
sys.path.insert(0, str(ROOT))
from evaluation.score import score_one, label_summary, parse_labels, binary_summary, binary_group_bootstrap
from engines import create, candidates


def rows(path):
    if not Path(path).exists():
        return []
    out = []
    for line in Path(path).read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue  # an interrupted last append is retried rather than treated as completion
    return out


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def append(path, value):
    path = Path(path)
    if path.exists() and path.stat().st_size:
        with path.open("rb") as previous:
            previous.seek(-1, 2)
            incomplete = previous.read(1) != b"\n"
        if incomplete:
            with path.open("a") as repair:
                repair.write("\n")
    with Path(path).open("a", buffering=1) as output:
        output.write(json.dumps(value, ensure_ascii=False) + "\n")
        output.flush()
        os.fsync(output.fileno())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def percentile(values, level):
    if not values:
        return None
    values = sorted(values)
    return values[max(0, math.ceil(level * len(values)) - 1)]


def summary(records, ontology, bootstrap_repeats=400):
    measured = [r for r in records if not r.get("warmup")]
    good = [r for r in measured if r.get("status") == "ok"]
    times = [r["outer_client_e2e_s"] for r in good]
    scored = [score_one(r["question"], r, ontology) for r in measured if r.get("question")]
    known_tp = sum(r.get("tp", 0) for r in scored)
    known_fp = sum(r.get("fp", 0) for r in scored)
    known_fn = sum(r.get("fn", 0) for r in scored)
    binary_rows = []
    open_tp = open_fn = 0
    for raw, scored_row in zip([r for r in measured if r.get("question")], scored):
        task = raw["question"]
        if task.get("box_action_predicate"):
            binary_rows.append(scored_row)
        elif task["task"] == "action":
            open_tp += scored_row.get("tp", 0)
            open_fn += scored_row.get("fn", 0)
    binary = binary_summary(binary_rows)
    binary["source_group_bootstrap"] = binary_group_bootstrap(binary_rows, repeats=bootstrap_repeats,metric='macro_f1_two_class')
    return {"n": len(measured), "ok": len(good), "statuses": {s: sum(r.get("status") == s for r in measured) for s in sorted({r.get("status", "?") for r in measured})},
            "p50_s": statistics.median(times) if times else None, "p95_s": percentile(times, .95),
            "known_state_lexical_proxy_f1_not_accuracy": 2 * known_tp / (2 * known_tp + known_fp + known_fn) if 2 * known_tp + known_fp + known_fn else None,
            "known_state_counts": {"tp": known_tp, "fp": known_fp, "fn": known_fn}, "label_summary": label_summary(scored),
            "binary_action_predicates": binary,
            "open_action_positive_recall": open_tp / (open_tp + open_fn) if open_tp + open_fn else None,
            "unknown_claims": sum(len(r.get("unknown_claims", [])) for r in scored),
            "limitations": "Known-state lexical scoring is not exhaustive hallucination precision. Timing main table uses a separate 30x5 fresh-image stage."}


def quality(item):
    stats = item.get("summary", {})
    macro = stats.get("binary_action_predicates", {}).get("macro_f1_two_class")
    return macro if macro is not None else float("-inf")


def guard_errors(guard, config):
    """Validate finalized resource evidence, not merely an outer exit status."""
    expected = config.get("memory_gib", 12) * 1024**3
    errors = []
    if guard.get("unit_returncode") != 0 or guard.get("returncode") != 0:
        errors.append("nonzero or missing guard/worker return code")
    if guard.get("limits") != {"memory.max": expected, "memory.swap.max": 0}:
        errors.append("memory/swap limits differ from requested budget")
    for key in ("nvidia_device_violation", "oom_kill_detected", "resident_budget_violation", "cancelled", "incomplete_inner_telemetry"):
        if guard.get(key):
            errors.append(key)
    final = guard.get("final", {})
    if not final or final.get("memory_swap_current_bytes", 0) != 0 or final.get("forbidden_nvidia_fds"):
        errors.append("missing/invalid final telemetry")
    if final.get("memory_events", {}).get("oom_kill", 0) or final.get("pss_plus_amd_resident_conservative_bytes", 0) > expected:
        errors.append("final memory budget violation")
    if guard.get("profile") != config.get("profile", "cpu"):
        errors.append("resource profile differs from configuration")
    if config.get("profile") == "amd-vulkan":
        devices = (guard.get("vulkan_probe") or {}).get("devices", [])
        if len(devices) != 1 or devices[0].get("vendor_id") != "0x1002" or devices[0].get("device_id") != "0x1681" or devices[0].get("device_uuid") != "00000000070000000000000000000000":
            errors.append("AMD device identity not verified")
    return errors


def accepted_records(directory, config, current_guard=None, stream=False):
    """Records from failed/OOM attempts never silently survive a resume."""
    cache, accepted = {}, []
    for record in rows(Path(directory) / ("stream.jsonl" if stream else "runs.jsonl")):
        guard_path = record.get("guard_dir")
        if not guard_path:
            continue
        if current_guard and Path(guard_path) == Path(current_guard):
            accepted.append(record)
            continue
        if guard_path not in cache:
            path = Path(guard_path) / "run.json"
            cache[guard_path] = path.is_file() and not guard_errors(json.loads(path.read_text()), config)
        if cache[guard_path]:
            accepted.append(record)
    return accepted


def audit_job(directory):
    """A completed flag needs exact query identities, successful guards and video evidence."""
    directory = Path(directory)
    errors = []
    if not (directory / "job.json").is_file() or not (directory / "done.json").is_file():
        return ["missing job or done checkpoint"]
    job, done = json.loads((directory / "job.json").read_text()), json.loads((directory / "done.json").read_text())
    if done.get("status") != "complete":
        return ["job is not complete"]
    if not (directory / "load.json").is_file():
        errors.append("missing model load metadata")
    valid = accepted_records(directory, job["config"], stream=bool(job.get("stream")))
    if job.get("stream"):
        good = [r for r in valid if r.get("status") == "ok"]
        if done.get("wall_runtime_s", 0) < job.get("stream_seconds", 1800):
            errors.append("continuous video wall duration incomplete")
        if len({r.get("frame_sha256") for r in good if r.get("is_new_frame")}) < 2:
            errors.append("continuous video lacks distinct real frames under a successful guard")
        if not good or max(r.get("result_wall_s", 0) for r in good) < job.get("stream_seconds", 1800) - 30:
            errors.append("continuous video has no recent successful inference near the end")
    else:
        expected = {(q["question_id"], repeat) for q in job["tasks"] for repeat in range(job.get("repeats", 1))}
        actual = [(r.get("question_id"), r.get("repeat")) for r in valid if r.get("status") in ("ok", "unsupported")]
        if set(actual) != expected:
            errors.append("question/repeat identities differ from exact expected set")
        if len(actual) != len(set(actual)):
            errors.append("duplicate question/repeat identities")
        for r in valid:
            if r.get("manifest_sha256") != job["manifest_sha256"] or r.get("predicate_manifest_sha256") != job.get("predicate_manifest_sha256"):
                errors.append("record frozen manifest mismatch")
                break
        if any(not r.get("fresh") for r in valid):
            errors.append("fresh-image protocol was not recorded")
    return errors


def scene_subset(tasks, count, all_questions=True):
    # Deterministic round robin across dataset and person-size strata, with
    # stable seeded hash order within strata. Never model-answer selection.
    grouped = collections.defaultdict(list)
    by_scene = collections.defaultdict(list)
    for task in tasks:
        if not task.get("box_action_predicate"):
            by_scene[task["scene_id"]].append(task)
    for scene, questions in by_scene.items():
        size = next((q.get("tags", {}).get("person_area_bin") for q in questions if q.get("tags", {}).get("person_area_bin")), "unknown")
        dataset = str(questions[0].get("source", {}).get("dataset", scene.split("_", 1)[0]))
        grouped[(dataset, size)].append(scene)
    for group in grouped.values():
        group.sort(key=lambda s: hashlib.sha256(("box-strata-20261106:" + s).encode()).hexdigest())
    scenes = []
    while len(scenes) < min(count, len(by_scene)):
        for key in sorted(grouped):
            if grouped[key] and len(scenes) < count:
                scenes.append(grouped[key].pop(0))
    result = [q for q in tasks if q["scene_id"] in scenes]
    if not all_questions:
        result = [next((q for q in result if q["scene_id"] == scene and q["task"] == "action" and q["question_id"].endswith("__global_actions")),
                       next(q for q in result if q["scene_id"] == scene)) for scene in scenes]
    else:
        # Ensure tuning subsets contain real reviewed positive and negative
        # predicate trials; unknown/absent labels are never converted to negatives.
        predicates = collections.defaultdict(list)
        for q in tasks:
            if q.get("box_action_predicate"):
                key = (q.get("answer_spec", {}).get("claim_label") or q.get("tags", {}).get("predicate") or q.get("answer_spec", {}).get("predicate_id") or q.get("tags", {}).get("predicate_id") or q["question"], q["answer_spec"]["expected"])
                predicates[key].append(q)
        for group in predicates.values():
            group.sort(key=lambda q: hashlib.sha256(q["question_id"].encode()).hexdigest())
            result.extend(group[:2] if count <= 8 else group)
        result = list({q["question_id"]: q for q in result}.values())
    return result


def prepare_inputs(task, config, directory, detector=None):
    from PIL import Image
    image = Image.open(task["image_path"]).convert("RGB")
    original = image.size
    strategy = config.get("image_strategy", "full")
    detection = {"strategy": strategy, "original_pixels": list(original), "detector_s": 0, "boxes": []}
    if strategy=='full' and config.get('input_edge',378)>max(image.size):
        source=task.get('source_input_path')
        expected=task.get('source_input_sha256')
        marked=task.get('tags',{}).get('input_target_marked') or 'target_marked' in task.get('condition','')
        if not source and not marked:
            source=task.get('source_image_path');expected=task.get('source_image_sha256')
        if source:
            if expected and sha(source)!=expected:raise RuntimeError('Higher-resolution source hash mismatch')
            image=Image.open(source).convert('RGB')
            detection.update(high_resolution_source_path=source,high_resolution_source_pixels=list(image.size))
        else:detection['higher_resolution_source_unavailable']=True
    images = [image]
    question = task["question"]
    if strategy == "hog_roi" and task["task"] == "action" and task["question_id"].endswith("__global_actions"):
        import cv2
        import numpy as np
        start = time.perf_counter()
        if task.get("source_image_path"):
            if task.get("source_image_sha256") and sha(task["source_image_path"]) != task["source_image_sha256"]:
                raise RuntimeError("ROI original source hash mismatch")
            image = Image.open(task["source_image_path"]).convert("RGB")
        detect_image = image.copy()
        detect_image.thumbnail((756, 756), Image.Resampling.LANCZOS)
        array = np.asarray(detect_image)
        boxes, confidence = detector.detectMultiScale(array[:, :, ::-1], winStride=(8, 8), padding=(8, 8), scale=1.05)
        # Suppress duplicate HOG boxes using actual detector confidence, never GT.
        retained = cv2.dnn.NMSBoxes([list(map(int, b)) for b in boxes], [float(c) for c in confidence], 0, .45)
        sx, sy = image.width / detect_image.width, image.height / detect_image.height
        images = []
        for i in list(retained.flatten())[:4] if len(retained) else []:
            x, y, w, h = boxes[int(i)]
            x1, y1, x2, y2 = max(0, int((x - .1 * w) * sx)), max(0, int((y - .1 * h) * sy)), min(image.width, int((x + 1.1 * w) * sx)), min(image.height, int((y + 1.1 * h) * sy))
            detection["boxes"].append([x1, y1, x2, y2])
            images.append(image.crop((x1, y1, x2, y2)))
        detection.update(detector_s=time.perf_counter() - start, detector="OpenCV built-in upright-person HOG; weaker indoor/small-person baseline", max_people=4, detector_miss=not images)
        question = "Describe the visible person's actions. Use short English action phrases. If unclear, say unclear."
    paths = []
    detection['sent_pixels']=[]
    for index, item in enumerate(images):
        item.thumbnail((config.get("input_edge", 378), config.get("input_edge", 378)), Image.Resampling.LANCZOS)
        path = directory / f"input-{index}.png"
        item.save(path)
        paths.append(str(path))
        detection['sent_pixels'].append(list(item.size))
    return paths, question, detection


def worker(job_path):
    job = json.loads(Path(job_path).read_text())
    config, tasks = job["config"], job["tasks"]
    output = Path(job["output"])
    output.mkdir(parents=True, exist_ok=True)
    records_path = output / "runs.jsonl"
    ontology = json.loads(Path(job["ontology"]).read_text())
    guard_dir=os.environ.get('BOX_RUN_OUTPUT_DIR')
    if os.environ.get('BOX_WORKER_INSIDE_GUARD')!='1' or not guard_dir:
        raise RuntimeError('Box model worker must run inside its owned memory/device guard')
    accumulated = accepted_records(output,config)
    done = {(r.get("question_id"), r.get("repeat")) for r in accumulated if not r.get("warmup") and r.get("status") in ("ok", "unsupported")}
    backend = None
    detector = None
    try:
        if config.get("image_strategy") == "hog_roi":
            import cv2
            cv2.setNumThreads(1)
            detector = cv2.HOGDescriptor()
            detector.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        backend = create(config)
        atomic(output / "load.json", {"ready": backend.ready, "command": backend.command, "page_cache": "not globally flushed; prior host cache retained"})
        temporary = output / "inputs"
        temporary.mkdir(exist_ok=True)
        if job.get("stream"):
            stream_worker(job, backend, detector, temporary, ontology)
            return
        warmed = False
        for repeat in range(job.get("repeats", 1)):
            for index, task in enumerate(tasks):
                if (task["question_id"], repeat) in done:
                    continue
                if sha(task["image_path"]) != task["image_sha256"]:
                    raise RuntimeError("frozen input hash mismatch: " + task["image_path"])
                if not warmed and job.get("warmup"):
                    paths, question, _ = prepare_inputs(task, config, temporary, detector)
                    if paths:
                        warm = backend.query(paths[0], question, fresh=True, max_tokens=config.get("max_tokens", task.get("max_tokens", 48)))
                        append(output / "warmups.jsonl", {"question_id": task["question_id"], "raw": warm, "at": time.time(), "excluded_from_measured_results": True})
                    warmed = True
                start = time.perf_counter()
                record = {"question_id": task["question_id"], "config_id": config["id"], "repeat": repeat, "question": task,
                          "phase": job["phase"], "manifest_sha256": job["manifest_sha256"], "predicate_manifest_sha256": job.get("predicate_manifest_sha256"), "fresh": True, "at": time.time(),"guard_dir":guard_dir}
                try:
                    paths, question, info = prepare_inputs(task, config, temporary, detector)
                    answers, replies = [], []
                    for path in paths:
                        response = backend.query(path, question, fresh=True, op="detect" if task["task"] == "localization" else "query", reasoning=False,
                                                 max_tokens=config.get("max_tokens", task.get("max_tokens", 48)))
                        replies.append(response)
                        answers.append(response.get("answer", ""))
                    record.update(status="ok", answer="; ".join(answers) if answers else "unclear", metrics={"responses": replies, "preprocessing": info},
                                  outer_client_e2e_s=time.perf_counter() - start)
                    if task['task']=='localization':
                        boxes=[]
                        for response in replies:
                            detection=json.loads(response.get('answer','{}'))
                            for b in detection.get('objects',detection.get('boxes',[])):
                                keys=('x_min','y_min','x_max','y_max') if 'x_min' in b else ('x1','y1','x2','y2')
                                boxes.append([float(b[k]) for k in keys])
                        record['boxes']=boxes
                except NotImplementedError as error:
                    record.update(status="unsupported", error=repr(error), answer="", outer_client_e2e_s=time.perf_counter() - start)
                append(records_path, record)
                accumulated.append(record)
                times = [r["outer_client_e2e_s"] for r in accumulated if r.get("status") == "ok"]
                if len(accumulated) % 10 == 0:
                    atomic(output / "progress.json", {"phase": job["phase"], "config": config, "n": len(accumulated),
                                                       "p50_s": statistics.median(times) if times else None, "at": time.time()})
                # A declared deployment pruning rule. Model ability remains in the
                # main capability benchmark; no slow model is hidden from its table.
                if job.get("prune_slow") and len(times) >= 5 and statistics.median(times) > 30:
                    stats = summary(accumulated, ontology)
                    atomic(output / "done.json", {"status": "pruned_latency", "reason": "five new-frame median exceeds predeclared 30s deployment screening threshold", "summary": stats})
                    return
        atomic(output / "done.json", {"status": "complete", "expected": len(tasks) * job.get("repeats", 1), "summary": summary(accumulated, ontology)})
    except BaseException as error:
        atomic(output / "failure.json", {"error": repr(error), "traceback": traceback.format_exc(), "at": time.time()})
        raise
    finally:
        if backend is not None:
            backend.close()


def stream_worker(job, backend, detector, temporary, ontology):
    import cv2
    import numpy as np
    from PIL import Image
    videos = [v for v in job["stream"] if v.get("split", "test") == "test"]
    videos = [v for v in videos if Path(v.get("video_path", v.get("path", ""))).is_file()]
    spans, elapsed = [], 0.0
    for video in videos:
        path = video.get("video_path", video.get("path"))
        cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = float(video.get("duration_s") or (cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps if fps else 0))
        cap.release()
        if duration > 0:
            if video.get("video_sha256") and sha(path) != video["video_sha256"]:
                raise RuntimeError("public video hash differs from frozen stream manifest: " + path)
            spans.append((elapsed, elapsed + duration, path, video))
            elapsed += duration
    if not spans:
        raise RuntimeError("No actual public test videos available; cannot substitute static-image loops")
    output = Path(job["output"])
    path = output / "stream.jsonl"
    duration = job.get("stream_seconds", 1800)
    # The first public frame is an explicit excluded warm-up. Decode remains CPU
    # in both profiles; only the declared inference engine may use AMD Vulkan.
    warm_capture = cv2.VideoCapture(spans[0][2], cv2.CAP_FFMPEG, [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])
    warm_ok, warm_frame = warm_capture.read()
    warm_capture.release()
    if warm_ok:
        warm_path = temporary / "stream-warmup.png"
        Image.fromarray(cv2.cvtColor(warm_frame, cv2.COLOR_BGR2RGB)).save(warm_path)
        warm_task = {"image_path": str(warm_path), "question_id": "stream__global_actions", "question": "Describe the actions people are performing. Use short English action phrases. If unclear, say unclear.", "task": "action"}
        warm_config = {**job["config"], "image_strategy": "full"}
        paths, question, _ = prepare_inputs(warm_task, warm_config, temporary)
        warm_response = backend.query(paths[0], question, fresh=True, max_tokens=job["config"].get("max_tokens", 48))
        append(output / "warmups.jsonl", {"raw": warm_response, "excluded_from_measured_results": True, "source_video": spans[0][2]})
    start = time.monotonic()
    previous_hash, previous_source = None, None
    capture, current_path = None, None
    history = []
    try:
        while time.monotonic() - start < duration:
            wall_input = time.monotonic() - start
            pass_index = int(wall_input // elapsed)
            source_t = wall_input % elapsed
            span = next((s for s in spans if s[0] <= source_t < s[1]), spans[-1])
            begin, end, filename, metadata = span
            if current_path != filename:
                if capture is not None:
                    capture.release()
                capture, current_path = cv2.VideoCapture(filename, cv2.CAP_FFMPEG, [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE]), filename
                history=[]
            if previous_source is not None and int(previous_source//elapsed)!=pass_index:
                history=[]
            capture.set(cv2.CAP_PROP_POS_MSEC, (source_t - begin) * 1000)
            ok, frame = capture.read()
            if not ok:
                append(path, {"status": "decode_failed", "video_path": filename, "source_time_s": source_t, "pass_index": pass_index})
                time.sleep(.1)
                continue
            decoded_position_s=capture.get(cv2.CAP_PROP_POS_MSEC)/1000.0
            frame_hash = hashlib.sha256(frame.tobytes()).hexdigest()
            if frame_hash == previous_hash:
                time.sleep(.1)
                continue
            previous_hash = frame_hash
            image = temporary / "stream-frame.png"
            Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(image)
            task = {"image_path": str(image), "question_id": "stream__global_actions", "question": "Describe the actions people are performing. Use short English action phrases. If unclear, say unclear.", "task": "action"}
            paths, question, info = prepare_inputs(task, job["config"], temporary, detector)
            replies = [backend.query(p, question, fresh=True, max_tokens=job["config"].get("max_tokens", 48)) for p in paths]
            answer = "; ".join(r.get("answer", "") for r in replies) if replies else "unclear"
            labels = parse_labels(answer, ontology, "actions")
            history.append(dict(labels=set(labels['positive']),source_wall_s=wall_input,clip_time_s=source_t-begin))
            history = history[-3:]
            smoothed = sorted(a for a in set.union(*(h['labels'] for h in history)) if sum(a in h['labels'] for h in history) >= len(history) // 2 + 1)
            wall_result = time.monotonic() - start
            append(path, {"status": "ok", "is_new_frame": True, "frame_sha256": frame_hash, "video_path": filename,
                          "clip_id": metadata.get("clip_id", metadata.get("source_group_id", Path(filename).stem)),
                          "source_time_s": source_t, "clip_time_s": source_t - begin, "source_wall_s": wall_input, "result_wall_s": wall_result,
                          "decoder_reported_clip_position_s":decoded_position_s,
                          "timestamp_caveat":"OpenCV FFmpeg reported position after decode; source request and decoder position both kept, not independently calibrated to camera timestamp",
                          "result_age_s": wall_result - wall_input, "pass_index": pass_index, "quality_independent_first_pass_only": pass_index == 0,
                          "guard_dir":os.environ['BOX_RUN_OUTPUT_DIR'],"target_sampling_fps":1.0,
                          "smoothing_source_window_s":[h['clip_time_s'] for h in history],
                          "smoothing_result_age_from_earliest_evidence_s":wall_result-history[0]['source_wall_s'],
                          "dropped_1fps_slots_since_previous": max(0, int(wall_input - previous_source) - 1) if previous_source is not None else 0,
                          "answer": answer, "positive": labels["positive"], "smoothed_three_result_majority": smoothed,
                          "preprocessing": info, "responses": replies})
            previous_source = wall_input
    finally:
        if capture is not None:
            capture.release()
    results = accepted_records(output,job['config'],current_guard=os.environ['BOX_RUN_OUTPUT_DIR'],stream=True)
    good = [r for r in results if r.get("status") == "ok"]
    atomic(output / "done.json", {"status": "complete", "wall_runtime_s": time.monotonic() - start, "target_s": duration,
                                  "n_fresh_frame_results": len(good), "available_unique_public_video_duration_s": elapsed,
                                  "first_pass_source_duration_observed_s": min(time.monotonic() - start, elapsed), "n_test_videos_available": len(spans),
                                  "n_test_videos_observed": len({r["video_path"] for r in good}),
                                  "n_unique_frame_hashes": len({r["frame_sha256"] for r in good}),
                                  "p50_result_age_s": statistics.median(r["result_age_s"] for r in good) if good else None,
                                  "p95_result_age_s": percentile([r["result_age_s"] for r in good], .95),
                                  "quality_scope": "first source pass only; later passes are heat/stability, not new independent evidence; episode scoring requires verified source intervals"})


def run_job(name, config, tasks, context, phase, repeats=1, warmup=False, prune=False, stream=None):
    global ACTIVE_CHILD
    directory = RESULTS / "jobs" / name
    directory.mkdir(parents=True, exist_ok=True)
    done_file = directory / "done.json"
    if done_file.exists():
        old = json.loads((directory / "job.json").read_text())
        if old["manifest_sha256"] != context["manifest_sha256"] or old.get("predicate_manifest_sha256") != context.get("predicate_manifest_sha256") or old["config"] != config:
            raise RuntimeError("Existing box job belongs to a different frozen manifest/config: " + name)
        existing=json.loads(done_file.read_text())
        if existing.get('status')=='complete':
            errors=audit_job(directory)
            if not errors:return existing
            atomic(directory/'rejected_checkpoint.json',dict(errors=errors,checkpoint=existing,at=time.time()))
            done_file.rename(directory/('rejected_done_'+str(time.time_ns())+'.json'))
        else:return existing
    attempts = rows(directory / "attempts.jsonl")
    if len(attempts) >= 2:
        failure = {"status": "failed", "attempts": len(attempts), "reason": "two recorded worker/guard failures; see attempts and raw logs", "summary": summary(rows(directory / "runs.jsonl"), context["ontology"])}
        atomic(done_file, failure)
        return failure
    job = {"config": config, "tasks": tasks, "output": str(directory), "phase": phase, "repeats": repeats, "warmup": warmup,
           "prune_slow": prune, "ontology": context["ontology_path"], "manifest_sha256": context["manifest_sha256"], "predicate_manifest_sha256": context.get("predicate_manifest_sha256"), "stream": stream, "stream_seconds": 1800}
    atomic(directory / "job.json", job)
    run_id = f"{name[:48]}-a{len(attempts)}"
    guard = directory / f"guard-a{len(attempts)}"
    command = [str(PYTHON), str(HERE / "box_run.py"), "--profile", config.get("profile", "cpu"), "--memory-gib", str(config.get("memory_gib", 12)),
               "--threads", str(config.get("threads", 6)), "--sample-interval", "0.1", "--run-id", run_id, "--output-dir", str(guard), "--", "/usr/bin/env",
               "BOX_WORKER_INSIDE_GUARD=1", "BOX_RUN_OUTPUT_DIR=" + str(guard), str(PYTHON), "-u", str(Path(__file__).resolve()), "--worker", str(directory / "job.json")]
    atomic(RESULTS / "active.json", {"phase": phase, "job": name, "config": config, "run_id": run_id, "at": time.time()})
    with (ROOT / "heavy.lock").open("a") as lock, (directory / "worker.log").open("a") as log:
        fcntl.flock(lock, fcntl.LOCK_EX)
        started = time.time()
        ACTIVE_CHILD = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        returncode = ACTIVE_CHILD.wait()
        ACTIVE_CHILD = None
    append(directory / "attempts.jsonl", {"command": command, "started_at": started, "finished_at": time.time(), "returncode": returncode, "guard": str(guard),
                                          "controller_sha256": sha(Path(__file__))})
    if done_file.exists():
        result=json.loads(done_file.read_text())
        guard_record=json.loads((guard/'run.json').read_text()) if (guard/'run.json').is_file() else {}
        invalid=guard_errors(guard_record,config)
        if result.get('status')=='complete':invalid+=audit_job(directory)
        if returncode==0 and not invalid:return result
        atomic(directory/f'rejected_attempt_{len(attempts)}.json',dict(errors=invalid,checkpoint=result,at=time.time()))
        done_file.rename(directory/('rejected_done_'+str(time.time_ns())+'.json'))
    if len(attempts) == 0:
        return run_job(name, config, tasks, context, phase, repeats, warmup, prune, stream)
    failure = {"status": "failed", "reason": "worker failed twice; raw guard and failure.json retained", "summary": summary(rows(directory / "runs.jsonl"), context["ontology"])}
    atomic(done_file, failure)
    return failure


def rank(items):
    viable = [(c, d) for c, d in items if d.get("status") == "complete" and d.get("summary", {}).get("ok")
              and math.isfinite(quality(d)) and (d.get("summary", {}).get("binary_action_predicates", {}).get("coverage") or 0) >= .8]
    if not viable:
        return []
    best = max(quality(d) for c, d in viable)
    qualified = [(c, d) for c, d in viable if quality(d) >= best - .05]
    best_recall = max(d["summary"].get("open_action_positive_recall") or 0 for c, d in qualified)
    quality_best = max(qualified, key=lambda p: quality(p[1]))
    fpr_ceiling = (quality_best[1]["summary"]["binary_action_predicates"].get("mean_fpr") or 0) + .05
    constrained = [(c, d) for c, d in qualified if (d["summary"].get("open_action_positive_recall") or 0) >= best_recall - .05
                   and (d["summary"]["binary_action_predicates"].get("mean_fpr") or 0) <= fpr_ceiling]
    qualified = constrained or [quality_best]
    speed = min(qualified, key=lambda p: p[1]["summary"]["p50_s"] or 1e9)
    accuracy = max(viable, key=lambda p: (quality(p[1]), -(p[1]["summary"]["p50_s"] or 1e9)))
    balanced = max(qualified, key=lambda p: quality(p[1]) / math.sqrt(p[1]["summary"]["p50_s"] or 1e9))
    result = []
    for c, d in (balanced, speed, accuracy):
        if all(c["id"] != old[0]["id"] for old in result):
            result.append((c, d))
    for c, d in sorted(qualified, key=lambda p: p[1]["summary"]["p50_s"] or 1e9):
        if len(result) >= 3:
            break
        if all(c["id"] != old[0]["id"] for old in result):
            result.append((c, d))
    return result[:3]


def development_device_alignment(screen,ontology):
    """Same weights/questions on CPU and AMD; this is output, not tensor, parity."""
    comparisons=[]
    grouped=collections.defaultdict(dict)
    for config,result in screen:
        if config['engine'] not in ('box_llama','box_sky'):continue
        key=(config['engine'],config.get('quant',config.get('file')))
        grouped[key][config['profile']]=(config,result)
    for key,profiles in grouped.items():
        if not all(k in profiles for k in ['cpu','amd-vulkan']):continue
        configs={k:profiles[k][0] for k in profiles};index={}
        for profile,c in configs.items():
            records=accepted_records(RESULTS/'jobs'/('screen-'+c['id']),c)
            index[profile]={r['question_id']:r for r in records if r.get('status')=='ok'}
        common=sorted(set(index['cpu'])&set(index['amd-vulkan']));cases=[]
        for qid in common:
            a,b=index['cpu'][qid],index['amd-vulkan'][qid]
            pa,pb=score_one(a['question'],a,ontology),score_one(b['question'],b,ontology)
            cases.append(dict(question_id=qid,cpu_answer=a.get('answer',''),amd_answer=b.get('answer',''),
                exact_text_agreement=a.get('answer','').strip().lower()==b.get('answer','').strip().lower(),
                cpu_known_positive_recall=pa.get('positive_recall'),amd_known_positive_recall=pb.get('positive_recall'),
                cpu_binary=pa.get('prediction'),amd_binary=pb.get('prediction')))
        comparisons.append(dict(engine=key[0],weight=key[1],cpu_config=configs['cpu']['id'],amd_config=configs['amd-vulkan']['id'],
            n_same_questions=len(common),n_same_source_groups=len({index['cpu'][q]['question']['source_group_id'] for q in common}),
            exact_text_agreement=sum(c['exact_text_agreement'] for c in cases)/len(cases) if cases else None,cases=cases,
            cpu_status=profiles['cpu'][1].get('status'),amd_status=profiles['amd-vulkan'][1].get('status'),
            limitation='Development output agreement is not full tensor/numerical equivalence. 9B CPU-text/AMD-vision remains experimental; per-layer screen evidence is separate.'))
    atomic(RESULTS/'development_device_alignment.json',dict(comparisons=comparisons,selected_from_dev_only=True,at=time.time()))


def supervise(args):
    RESULTS.mkdir(parents=True, exist_ok=True)
    controller = (HERE / "controller.lock").open("a")
    fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
    active = RESULTS / "active.json"
    if active.exists():
        old_active = json.loads(active.read_text())
        if old_active.get("run_id"):
            # Only this controller's last exact unit can be stale after an
            # interrupted owner. Do not enumerate/stop other jobs or services.
            subprocess.run(["systemctl", "--user", "stop", "moondream-r2-box-" + old_active["run_id"] + ".service"], capture_output=True, timeout=25)
    manifest, freeze = ROOT / "frozen/core.questions.jsonl", ROOT / "frozen/core.freeze.json"
    if not manifest.exists() or not freeze.exists():
        atomic(RESULTS / "completion.json", {"complete": False, "state": "pending_core_freeze", "at": time.time()})
        raise SystemExit(2)
    frozen = json.loads(freeze.read_text())
    if frozen["manifest_sha256"] != sha(manifest):
        raise RuntimeError("core manifest differs from frozen hash")
    ontology_candidates = [ROOT / "frozen/core.ontology.json", ROOT / "frozen/ontology.json", ROOT / "evaluation/ontology.json", ROOT / "data/ontology.pre_freeze.json"]
    ontology_path = next((p for p in ontology_candidates if p.exists() and (not frozen.get("ontology_sha256") or sha(p) == frozen["ontology_sha256"])), None)
    if ontology_path is None:
        raise RuntimeError("No ontology matching core.freeze.json; refusing scoring drift")
    ontology = json.loads(ontology_path.read_text())
    tasks = rows(manifest)
    errata_path = ROOT / "dataset_sources/core.errata.json"
    errata = json.loads(errata_path.read_text()) if errata_path.exists() else {"entries": []}
    if errata.get("frozen_manifest_sha256", sha(manifest)) != sha(manifest):
        raise RuntimeError("Core errata refers to a different frozen core")
    disputed = {qid for entry in errata["entries"] for qid in entry.get("question_ids", [])}
    # Development excludes known disputed truth; sealed test remains immutable.
    # Root reporting will show original + explicit errata sensitivity separately.
    dev, test = [q for q in tasks if q["split"] == "dev"], [q for q in tasks if q["split"] == "test"]
    if len({q['scene_id'] for q in dev}) != 80 or len({q['scene_id'] for q in test}) != 320:
        raise RuntimeError("Expected independent dev80/test320 core split")
    dev = [q for q in dev if q["question_id"] not in disputed]
    predicate_path = Path(args.predicate_manifest) if args.predicate_manifest else ROOT / "frozen/boundary.questions.jsonl"
    predicate_freeze = Path(args.predicate_freeze) if args.predicate_freeze else predicate_path.with_name("boundary.freeze.json")
    while not predicate_path.exists() or not predicate_freeze.exists():
        atomic(RESULTS / "completion.json", {"complete": False, "state": "pending_frozen_binary_action_predicates", "path": str(predicate_path), "at": time.time()})
        if args.validate_only:
            raise SystemExit(2)
        time.sleep(30)
    predicate_hash = sha(predicate_path)
    predicate_stamp = json.loads(predicate_freeze.read_text())
    if predicate_stamp.get("manifest_sha256") != predicate_hash:
        raise RuntimeError("Predicate boundary manifest does not match its frozen SHA")
    predicate_rows = [q for q in rows(predicate_path) if q.get("task") == "binary" and
                      ("predicate" in q.get("question_id", "") or "predicate" in q.get("condition", "") or q.get("tags", {}).get("predicate_id") or q.get("answer_spec", {}).get("predicate_id"))]
    if not predicate_rows or not any(q["split"] == "dev" and q["answer_spec"]["expected"] is True for q in predicate_rows) or not any(q["split"] == "dev" and q["answer_spec"]["expected"] is False for q in predicate_rows):
        atomic(RESULTS / "completion.json", {"complete": False, "state": "missing_verified_positive_negative_dev_predicates", "at": time.time()})
        raise SystemExit(2)
    for q in predicate_rows:
        if q["annotation"].get("audit_status") not in ("visual_verified", "human_verified") or not q["annotation"].get("frame_verified"):
            raise RuntimeError("Unreviewed predicate cannot choose a deployment winner")
    dev += [dict(q, box_action_predicate=True) for q in predicate_rows if q["split"] == "dev"]
    test += [dict(q, box_action_predicate=True) for q in predicate_rows if q["split"] == "test"]
    if {q["source_group_id"] for q in dev} & {q["source_group_id"] for q in test}:
        raise RuntimeError("Predicate/core source group leaks across development and test")
    context = {"ontology": ontology, "ontology_path": str(ontology_path), "manifest_sha256": sha(manifest), "predicate_manifest_sha256": predicate_hash}
    protocol = {"version": 2, "manifest_sha256": sha(manifest), "predicate_manifest_sha256": predicate_hash,
                "ontology_sha256": sha(ontology_path), "core_dev_scenes": 80, "core_test_scenes": 320,
                "core_errata_sha256": sha(errata_path) if errata_path.exists() else None,
                "disputed_dev_questions_excluded": sorted(qid for qid in disputed if any(q['question_id'] == qid and q['split'] == 'dev' for q in tasks)),
                "test_errata_policy": "primary sealed test unchanged; independent root sensitivity excludes disputed question IDs",
                "reviewed_predicate_dev_n": sum(q["split"] == "dev" for q in predicate_rows), "reviewed_predicate_test_n": sum(q["split"] == "test" for q in predicate_rows),
                "candidates": candidates(12), "screen_scenes": 30, "prune_latency": {"minimum_fresh_samples": 5, "median_over_s": 30},
                "sampling": "seeded hash order, round robin by source dataset/person-area stratum; add reviewed predicates with both truth states",
                "thread_trials": [2, 4, 6, 8, 12], "ubatch_trials": [64, 128, 256], "output_caps": [8, 16, 32, 48],
                "input_strategies": ["full378", "full756", "actual_HOG_detector_on_original_up_to756_then_ROI378_max4_people_for_global_actions"],
                "selection": "reviewed positive+negative binary-action both-class macro-F1; coverage>=80%; five-point F1/open-action-recall and FPR constraints; balanced F1/sqrt(seconds); positive-only core F1 is never selection accuracy",
                "fresh_speed": {"independent_images": 30, "repeats_each": 5, "warmup": True}, "continuous_public_video_wall_seconds_per_candidate": 1800,
                "memory_gib": [12, 10], "device_policy": "no NVIDIA; CPU or AMD-only RADV UUID; CPU+DRM resident conservative sampled memory watchdog",
                "test_seal": "test320 is run only after dev80 selection and winners.freeze.json"}
    protocol['scorer_sha256']=sha(ROOT/'evaluation/score.py')
    protocol['controller_sha256']=sha(Path(__file__))
    from execution_policy import policy, POLICY
    protocol['user_scope_amendment'] = dict(path=str(POLICY), sha256=sha(POLICY),
        excluded_future_routes=policy().get('excluded_future_routes', []))
    if (RESULTS / "protocol.json").exists() and json.loads((RESULTS / "protocol.json").read_text()) != protocol:
        raise RuntimeError("Box protocol changed after execution began; use a new experiment or explicit audited amendment")
    atomic(RESULTS / "protocol.json", protocol)
    if args.validate_only:
        atomic(RESULTS / "readiness.json", {"ready": True, "protocol": protocol, "model_loaded": False, "at": time.time()})
        return
    snapshot=RESULTS/'hardware_at_execution.json'
    if not snapshot.exists():
        subprocess.run([str(PYTHON),str(HERE/'hardware_preflight.py'),'--output',str(snapshot)],check=True)
    hardware=json.loads(snapshot.read_text())
    if not all(x.get('returncode')==0 for x in hardware['cgroup_probes'].values()):
        raise RuntimeError('Owned 10/12 GiB no-swap cgroup probe failed; refusing unconstrained model execution')
    atomic(RESULTS / "completion.json", {"complete": False, "state": "running", "manifest_sha256": sha(manifest), "at": time.time()})
    screen = []
    for config in candidates(12):
        item = run_job("screen-" + config["id"], config, scene_subset(dev, 30), context, "screen", prune=True)
        screen.append((config, item))
        atomic(RESULTS / "screening.json", [{"config": c, **d} for c, d in screen])
    development_device_alignment(screen,ontology)
    top = rank(screen)
    if not top:
        atomic(RESULTS / "completion.json", {"complete": False, "state": "no_viable_candidates", "at": time.time()})
        return
    optimized = []
    for base_config, _ in top:
        thread_trials = []
        for threads in [2, 4, 6, 8, 12]:
            c = {**base_config, "threads": threads, "id": base_config["id"] + f"-t{threads}"}
            d = run_job("tune-" + c["id"], c, scene_subset(dev, 8), context, "thread_tune", warmup=True)
            thread_trials.append((c, d))
        chosen = rank(thread_trials)[0][0] if rank(thread_trials) else base_config
        batch_trials = []
        if chosen["engine"] == "box_llama":
            for batch in (64, 128, 256):
                c = {**chosen, "ubatch": batch, "id": chosen["id"] + f"-ub{batch}"}
                batch_trials.append((c, run_job("batch-" + c["id"], c, scene_subset(dev, 8), context, "batch_tune", warmup=True)))
            chosen = rank(batch_trials)[0][0] if rank(batch_trials) else chosen
        output_trials = []
        for cap in (8, 16, 32, 48):
            for strategy, edge in (("full", 378), ("full", 756), ("hog_roi", 378)):
                c = {**chosen, "max_tokens": cap, "image_strategy": strategy, "input_edge": edge, "id": chosen["id"] + f"-o{cap}-{strategy}{edge}"}
                d = run_job("output-" + c["id"], c, scene_subset(dev, 8), context, "output_and_roi_tune", warmup=True)
                output_trials.append((c, d))
        variants = rank(output_trials) or [(chosen, {})]
        for c, _ in variants[:2]:
            d = run_job("dev80-" + c["id"], c, dev, context, "full_dev_quality", warmup=True)
            optimized.append((c, d))
    winners_path = RESULTS / "winners.freeze.json"
    if winners_path.exists():
        frozen_winners = json.loads(winners_path.read_text())
        if frozen_winners["manifest_sha256"] != sha(manifest) or frozen_winners.get("predicate_manifest_sha256") != predicate_hash:
            raise RuntimeError("Winner freeze belongs to another core manifest")
        winners = frozen_winners["configs"]
    else:
        winners = [c for c, _ in rank(optimized)]
        if not winners:
            raise RuntimeError("No optimized candidates survived full dev evaluation")
        atomic(winners_path, {"configs": winners, "selected_from_dev_only": True, "manifest_sha256": sha(manifest), "predicate_manifest_sha256": predicate_hash, "created_at": time.time(),
                              "rule": protocol["selection"], "up_to_three_distinct_variants": True})
    stages, budget_checks = [], []
    for c in winners:
        stages.append(run_job("test320-" + c["id"], c, test, context, "sealed_test_quality", warmup=True))
        stages.append(run_job("speed30x5-" + c["id"], c, scene_subset(dev, 30, all_questions=False), context, "new_image_speed", repeats=5, warmup=True))
        conservative = {**c, "memory_gib": 10, "id": c["id"] + "-10g"}
        budget_checks.append(run_job("fit10g-" + conservative["id"], conservative, scene_subset(dev, 30, all_questions=False), context, "memory10g", warmup=True))
    streams = Path(args.stream_manifest) if args.stream_manifest else ROOT / "dataset_sources/box_stream.test.jsonl"
    if not streams.exists():
        atomic(RESULTS / "completion.json", {"complete": False, "state": "pending_real_video_manifest", "expected_path": str(streams), "winners": winners, "at": time.time()})
        return
    videos = rows(streams)
    stream_stages = [run_job("stream30min-" + c["id"], c, [], context, "continuous_real_video", stream=videos) for c in winners]
    # Actual evidence, not status strings alone: every claimed completed job must
    # have model load metadata, complete raw records and successful unit telemetry.
    failures = []
    for directory in sorted((RESULTS / "jobs").glob("*")):
        done = directory / "done.json"
        if not done.exists():
            failures.append(str(directory) + ": missing done checkpoint")
            continue
        item = json.loads(done.read_text())
        if item.get("status") == "complete":
            failures.extend(str(directory)+': '+e for e in audit_job(directory))
    if any(s.get("status") != "complete" or s.get("wall_runtime_s", 0) < 1800 or s.get("n_unique_frame_hashes", 0) < 2 for s in stream_stages):
        failures.append("continuous video stage incomplete/failed")
    if any(s.get("status") != "complete" for s in stages):
        failures.append("final measurement stage incomplete")
    atomic(RESULTS / "completion.json", {"complete": not failures, "state": "complete" if not failures else "requires_review", "failures": failures,
                                          "winners": winners, "manifest_sha256": sha(manifest), "at": time.time(),
                                          "conservative_10g_checks": budget_checks,
                                          "scope": "box hardware benchmark data collected; Chinese interpretation/report and cross-run quality audit remain root responsibilities",
                                          "simulation_limit": "AMD GEM residency is a sampled conservative sum with PSS, not a hard UMA allocation cap; physical host remains 32 GiB"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker")
    parser.add_argument("--stream-manifest")
    parser.add_argument("--predicate-manifest")
    parser.add_argument("--predicate-freeze")
    parser.add_argument("--validate-only", action="store_true", help="validate frozen inputs/protocol without loading any model")
    args = parser.parse_args()
    scope_path=ROOT/'run_scope.json'
    if scope_path.exists() and 'box' in json.loads(scope_path.read_text()).get('deferred_stages',[]) and not args.validate_only:
        raise SystemExit('Box deployment optimization deferred by user; no model loaded')
    if args.worker:
        worker(args.worker)
    else:
        def stop(signum, frame):
            if ACTIVE_CHILD is not None and ACTIVE_CHILD.poll() is None:
                ACTIVE_CHILD.terminate()
                try:
                    ACTIVE_CHILD.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    ACTIVE_CHILD.kill()
                    ACTIVE_CHILD.wait()
            atomic(RESULTS / "completion.json", {"complete": False, "state": "interrupted_resumable", "signal": signum, "at": time.time()})
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        supervise(args)


if __name__ == "__main__":
    main()
