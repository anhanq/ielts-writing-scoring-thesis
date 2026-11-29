#!/usr/bin/env python3
"""Paired Claude medium/high and Gemini high scoring of LP001-LP012; offline by default."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import copy
import csv
import io
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared import environment, file_io, run_state
from scripts.synthetic_generation import compare_three_graders as graders
from scripts.synthetic_generation import mass_pilot_runtime as runtime
from scripts.synthetic_generation import score_mass_production_gemini as google
from scripts.synthetic_generation.score_mass_production_gemini_parallel import stop_on_interrupt

SOURCE = ROOT / "experiments/low_band_prompt_polish/v1/runs/run_01/examiner_packet"
DEFAULT_RUN = SOURCE.parent / "scorer_effort_comparison_v1"
IDS = tuple(f"LP{i:03d}" for i in range(1, 13))
SCORERS = ("claude_medium", "claude_high", "gemini")
VERSION = "lp12_paired_claude_effort_v1"
CONFIGS = {
    **{f"claude_{effort}": {"model": "claude-opus-5-5", "effort": effort, "max_tokens": 16384,
               "timeout_seconds": 900, "api_key_env": "ANTHROPIC_API_KEY", "automatic_retries": 0}
       for effort in ("medium", "high")},
    "gemini": {**google.CONFIG},
}
BATCHES = {f"B{i+1:02d}": list(IDS[i*4:(i+1)*4]) for i in range(3)}
read_json, sha256_file = file_io.read_json, file_io.sha256_file
stable_hash = graders.stable_hash


def code_hashes():
    from scripts.synthetic_generation import score_mass_production_gemini_parallel as parallel
    from scripts.synthetic_generation import generate_upper_band_model_comparison as timestamps
    modules = (environment, file_io, run_state, graders, runtime, google, parallel,
               graders.claude_core, graders.claude_protocol, graders.rubric_helper, timestamps)
    paths = {Path(__file__), *(Path(m.__file__) for m in modules)}
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(paths)}


def source_rows(source=SOURCE):
    source = Path(source).resolve()
    path = source / "essays.jsonl"
    manifest = read_json(source / "packet_manifest.json")
    if manifest.get("files", {}).get("essays.jsonl") != sha256_file(path):
        raise ValueError("Frozen neutral examiner text changed")
    rows = graders.read_jsonl(path)
    if len(rows) != 12:
        raise ValueError("Expected exactly twelve neutral LP responses")
    for rid, row in zip(IDS, rows):
        if (set(row) != {"review_id", "prompt", "essay"} or row["review_id"] != rid
                or any(not isinstance(row[k], str) or not row[k].strip() for k in ("prompt", "essay"))):
            raise ValueError(f"Non-neutral, empty or out-of-order input: {rid}")
    return rows, {"essays.jsonl": sha256_file(path), "packet_manifest.json": sha256_file(source/"packet_manifest.json")}


def components():
    rubric, digest = graders.rubric_helper.load_rubric()
    schema = graders.claude_protocol.expected_schema()
    schema["properties"]["review_id"]["enum"] = list(IDS)
    return graders.claude_protocol.make_scoring_prompt(rubric, schema), schema, digest


def requests_for(scorer, rows, prompt, schema):
    config = CONFIGS[scorer]
    if scorer == "gemini":
        return google.make_requests(rows, prompt, schema, config)
    return {r["review_id"]: {"model": config["model"], "max_tokens": config["max_tokens"],
        "system": prompt, "messages": [{"role": "user", "content": json.dumps(r, ensure_ascii=False)}],
        "output_config": {"effort": config["effort"], "format": {"type": "json_schema",
            "schema": graders.claude_core.api_schema(schema)}}} for r in rows}


def check_effort_pair(requests):
    """A matched pair may differ only in the API effort setting."""
    for rid in IDS:
        medium = copy.deepcopy(requests["claude_medium"][rid])
        high = requests["claude_high"][rid]
        if medium["output_config"]["effort"] != "medium" or high["output_config"]["effort"] != "high":
            raise ValueError("Unexpected paired effort setting: " + rid)
        medium["output_config"]["effort"] = "high"
        if medium != high:
            raise ValueError("Claude paired requests differ beyond effort: " + rid)


def prepare(run=DEFAULT_RUN, source=SOURCE):
    run, source = Path(run).resolve(), Path(source).resolve()
    if run == source or source in run.parents or run in source.parents:
        raise ValueError("Keep scoring separate from the examiner packet")
    rows, source_hashes = source_rows(source)
    prompt, schema, rubric_hash = components()
    requests = {s: requests_for(s, rows, prompt, schema) for s in SCORERS}
    check_effort_pair(requests)
    files = {
        "scoring_inputs.jsonl": "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows),
        "scoring_prompt.txt": prompt,
        "scoring_schema.json": json.dumps(schema, ensure_ascii=False, indent=2)+"\n",
        **{f"{s}_requests.jsonl": "".join(json.dumps({"review_id": rid, "request": request}, ensure_ascii=False)+"\n"
            for rid, request in requests[s].items()) for s in SCORERS}}
    packet = run / "neutral_packet"
    with run_state.exclusive_run_lock(packet/"packet_manifest.json"):
        if (packet/"packet_manifest.json").exists():
            existing = load_packet(run)
            if existing["manifest"]["source_directory"] != str(source):
                raise ValueError("Existing packet uses another source")
        else:
            if any((packet/n).exists() for n in files) or any((run/s/"run_manifest.json").exists() for s in SCORERS):
                raise ValueError("Unregistered existing files; inspect before preparation")
            for name, text in files.items():
                file_io.atomic_write_text(packet/name, text)
            file_io.atomic_write_json(packet/"packet_manifest.json", {
                "version": VERSION, "ids": list(IDS), "count": 12, "configs": CONFIGS,
                "source_directory": str(source), "source_sha256": source_hashes,
                "rubric_sha256": rubric_hash, "code_sha256": code_hashes(), "batches": BATCHES,
                "files": {name: sha256_file(packet/name) for name in files},
                "prepared_at_utc": runtime.utc_now(),
                "paired_policy": "Claude medium and high requests differ only in output_config.effort; each condition has its own journal and results. Historical runs and existing GPT scores are not rerun or overwritten.",
                "input_policy": "Independent neutral question/essay requests; no targets, profiles, generator identities, human or other-model ratings.",
                "label_status": "provisional_automated_scores_pending_examiner_validation"})
    load_packet(run)
    print(f"Prepared twelve independent requests for each scorer; no API calls made. {run}")


def load_packet(run=DEFAULT_RUN):
    packet = Path(run)/"neutral_packet"
    manifest = read_json(packet/"packet_manifest.json")
    names = {"scoring_inputs.jsonl", "scoring_prompt.txt", "scoring_schema.json", *(f"{s}_requests.jsonl" for s in SCORERS)}
    if (manifest.get("version") != VERSION or manifest.get("ids") != list(IDS) or manifest.get("count") != 12
            or manifest.get("configs") != CONFIGS or manifest.get("batches") != BATCHES
            or manifest.get("code_sha256") != code_hashes() or set(manifest.get("files", {})) != names):
        raise ValueError("Frozen scorer settings, implementation or inventory changed")
    for name, digest in manifest["files"].items():
        if sha256_file(packet/name) != digest:
            raise ValueError("Frozen scorer input changed: " + name)
    rows, hashes = source_rows(manifest["source_directory"])
    prompt, schema, rubric_hash = components()
    if (hashes != manifest["source_sha256"] or rubric_hash != manifest["rubric_sha256"]
            or graders.read_jsonl(packet/"scoring_inputs.jsonl") != rows
            or (packet/"scoring_prompt.txt").read_text() != prompt or read_json(packet/"scoring_schema.json") != schema):
        raise ValueError("Source essays or official rubric changed")
    requests = {s: requests_for(s, rows, prompt, schema) for s in SCORERS}
    check_effort_pair(requests)
    for s in SCORERS:
        if graders.read_jsonl(packet/f"{s}_requests.jsonl") != [{"review_id": rid, "request": req} for rid, req in requests[s].items()]:
            raise ValueError("Provider request changed: " + s)
    return {"rows": rows, "prompt": prompt, "schema": schema, "requests": requests, "manifest": manifest}


def provenance(packet, scorer):
    return {"packet_sha256": stable_hash(packet["manifest"]), "scorer": scorer, "version": VERSION}


def normalize(scorer, row, envelope):
    if scorer not in SCORERS:
        raise ValueError("Unknown scorer condition")
    if scorer == "gemini":
        return google.normalize(row, envelope, CONFIGS["gemini"])
    raw = envelope.get("raw_response") if isinstance(envelope, dict) else None
    if (not isinstance(raw, dict) or raw.get("model") != CONFIGS[scorer]["model"]
            or raw.get("type") != "message" or raw.get("role") != "assistant"
            or raw.get("stop_reason") != "end_turn"):
        raise ValueError("Incomplete, refused or wrong-model Claude response")
    content = raw.get("content")
    if not isinstance(content, list) or any(not isinstance(b, dict) for b in content):
        raise ValueError("Invalid Claude content")
    texts = [b.get("text") for b in content if b.get("type") == "text"]
    if (len(texts) != 1 or not isinstance(texts[0], str)
            or any(b.get("type") not in {"text", "thinking", "redacted_thinking"} for b in content)):
        raise ValueError("Expected one final Claude text block; tools, refusals and unknown blocks are invalid")
    value = graders.claude_core.strict_json(texts[0])
    graders.claude_protocol.validate_label(value, row["review_id"], row["essay"])
    scores = {c: float(value["criteria"][c]["band"]) for c in graders.CRITERIA}
    mean, rounded = graders.claude_core.task2_scores(scores)
    return {"review_id": row["review_id"], "scorer": scorer, "model": raw["model"],
        "model_version": raw["model"], "effort": CONFIGS[scorer]["effort"], "channel": "api",
        "scores": scores, "task2_mean_raw": mean, "task2_overall_provisional": rounded,
        "input_sha256": stable_hash(row), "naturalness": value["naturalness"]["category"],
        "needs_adjudication": value["needs_adjudication"], "uncertainty_note": value["uncertainty_note"],
        "rating": value, "response_id": raw.get("id"), "usage": raw.get("usage", {}),
        "elapsed_seconds": envelope.get("elapsed_seconds"),
        "label_status": "provisional_automated_scores_pending_examiner_validation"}


def verified_labels(run, scorer, packet=None):
    packet = packet or load_packet(run)
    folder = Path(run)/scorer
    path = folder/"run_manifest.json"
    if not path.exists():
        if list((folder/"attempts").glob("*.json")) or list((folder/"results").glob("*.json")):
            raise ValueError("Orphan attempts or results without journal")
        return {}, None
    journal = read_json(path)
    if (journal.get("fingerprint") != stable_hash({"jobs": packet["requests"][scorer], "provenance": provenance(packet, scorer)})
            or journal.get("provenance") != provenance(packet, scorer) or list(journal.get("items", {})) != list(IDS)):
        raise ValueError("Journal differs from the frozen scorer inputs")
    rows = {r["review_id"]: r for r in packet["rows"]}
    expected, labels = set(), {}
    for rid, item in journal["items"].items():
        attempts = item.get("attempts", [])
        if (item.get("status") not in {"pending", "in_flight", "api_error", "invalid_response", "complete"}
                or len(attempts) > 3 or bool(attempts) == (item["status"] == "pending")):
            raise ValueError("Invalid item state: " + rid)
        for n, attempt in enumerate(attempts, 1):
            request, response = runtime.attempt_paths(folder, rid, n)
            expected.add(request)
            if sha256_file(request) != attempt["request_sha256"] or read_json(request) != packet["requests"][scorer][rid]:
                raise ValueError("Saved request changed: " + rid)
            execution = attempt.get("execution", {})
            batch = next(b for b, ids in BATCHES.items() if rid in ids)
            if (execution.get("batch") != batch or type(execution.get("workers")) is not int
                    or not 1 <= execution["workers"] <= 3 or execution.get("packet_sha256") != stable_hash(packet["manifest"])
                    or not isinstance(execution.get("request_interval_seconds"), (int, float))
                    or isinstance(execution["request_interval_seconds"], bool)
                    or not math.isfinite(execution["request_interval_seconds"]) or execution["request_interval_seconds"] < 0):
                raise ValueError("Invalid execution metadata: " + rid)
            if attempt.get("response_sha256"):
                if sha256_file(response) != attempt["response_sha256"]:
                    raise ValueError("Saved response changed: " + rid)
                expected.add(response)
            elif response.exists() and item["status"] == "in_flight" and n == len(attempts):
                expected.add(response)
        if item["status"] == "complete":
            result = folder/"results"/f"{rid}.json"
            if sha256_file(result) != item["result_sha256"]:
                raise ValueError("Saved result changed: " + rid)
            _, response = runtime.attempt_paths(folder, rid, len(attempts))
            label = read_json(result)
            if label != normalize(scorer, rows[rid], read_json(response)):
                raise ValueError("Label does not reproduce raw response: " + rid)
            labels[rid] = label
    if expected != set((folder/"attempts").glob("*.json")):
        raise ValueError("Unregistered or missing attempt files")
    if {folder/"results"/f"{rid}.json" for rid in labels} != set((folder/"results").glob("*.json")):
        raise ValueError("Unregistered or missing result files")
    if len({r["model_version"] for r in labels.values()}) > 1:
        raise ValueError("Observed model version changed within one run")
    return labels, journal


def check_credentials(scorer):
    environment.load_project_environment()
    if scorer == "gemini":
        google.api_key()
    elif not os.getenv("ANTHROPIC_API_KEY", "").strip():
        raise ValueError("Set ANTHROPIC_API_KEY in the local environment before --live")


def invoke(scorer, request):
    if scorer == "gemini":
        return google.invoke(request, CONFIGS[scorer])
    from anthropic import Anthropic
    start = time.monotonic()
    with Anthropic(max_retries=0, timeout=CONFIGS[scorer]["timeout_seconds"]) as client:
        response = client.messages.create(**request)
        return {"elapsed_seconds": round(time.monotonic()-start, 3), "raw_response": response.model_dump(mode="json")}


def invoke_and_save(scorer, request, response_path, stop):
    try:
        response = invoke(scorer, request)
        file_io.atomic_write_json(response_path, response)
        if scorer == "gemini" and response.get("http_status") != 200:
            stop.set()
        return response
    except BaseException:
        stop.set()
        raise


def score(run=DEFAULT_RUN, *, scorer, workers=3, limit=None, retries=None, request_interval=2.0):
    if scorer not in SCORERS or type(workers) is not int or not 1 <= workers <= 3:
        raise ValueError("Choose claude_medium/claude_high/gemini and 1-3 workers")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("--limit must be a positive number of new calls")
    if (isinstance(request_interval, bool) or not isinstance(request_interval, (int, float))
            or not math.isfinite(request_interval) or request_interval < 0):
        raise ValueError("--request-interval must be finite and non-negative")
    retries = [] if retries is None else list(retries)
    if len(retries) != len(set(retries)) or any(rid not in IDS for rid in retries):
        raise ValueError("Retry IDs must be unique LP001-LP012 IDs")
    run = Path(run)
    packet = load_packet(run)  # Validate before creating scorer journal directories.
    with run_state.exclusive_run_lock(run/scorer/"run_manifest.json"):
        return _score_locked(run, scorer, packet, workers, limit, retries, float(request_interval))


def _score_locked(run, scorer, packet, workers, limit, retries, interval):
    labels, journal = verified_labels(run, scorer, packet)
    folder, path = run/scorer, run/scorer/"run_manifest.json"
    jobs = packet["requests"][scorer]
    journal = journal or {"fingerprint": stable_hash({"jobs": jobs, "provenance": provenance(packet, scorer)}),
        "provenance": provenance(packet, scorer), "created_at": runtime.utc_now(),
        "items": {rid: {"status": "pending", "attempts": []} for rid in IDS}}
    items = journal["items"]
    rows = {r["review_id"]: r for r in packet["rows"]}
    versions = {r["model_version"] for r in labels.values()}
    def checked(rid, raw):
        result = normalize(scorer, rows[rid], raw)
        if versions and result["model_version"] not in versions:
            raise ValueError("Observed model version changed; inspect before another call")
        versions.add(result["model_version"])
        return result
    for rid, item in items.items():
        if item["status"] == "in_flight":
            _, response = runtime.attempt_paths(folder, rid, len(item["attempts"]))
            if response.exists():
                runtime.save_result(path, journal, rid, response, checked)
    blocked = {rid for rid, i in items.items() if i["status"] not in {"pending", "complete"}}
    if set(retries) != blocked:
        raise ValueError(f"Unresolved attempts: {sorted(blocked)}. Inspect and acknowledge each with --ack-retry ID.")
    pending = [rid for rid, item in items.items() if item["status"] != "complete"]
    if not pending:
        print(f"{scorer}: 12/12 complete; no API call needed")
        return
    for rid in pending:
        n = len(items[rid]["attempts"])+1
        if n > 3:
            raise ValueError(f"{rid}: three technical attempts already recorded")
        if any(p.exists() for p in runtime.attempt_paths(folder, rid, n)):
            raise ValueError("Unregistered attempt file: " + rid)
    check_credentials(scorer)
    queues = {b: deque([rid for rid in ids if rid in retries]+[rid for rid in ids if rid in pending and rid not in retries])
              for b, ids in BATCHES.items()}
    order = deque(queues)
    active, busy, failures = {}, set(), []
    stop = threading.Event()
    calls, next_launch = 0, 0.0
    file_io.atomic_write_json(path, journal)
    def consume(future):
        rid, batch, response_path = active.pop(future)
        busy.remove(batch)
        try:
            future.result()
        except BaseException as exc:
            items[rid]["status"] = "api_error"
            items[rid]["attempts"][-1].update(error_type=type(exc).__name__, http_status=getattr(exc, "status_code", None))
            file_io.atomic_write_json(path, journal)
            failures.append(f"{rid}: {type(exc).__name__}")
            stop.set()
            return
        try:
            runtime.save_result(path, journal, rid, response_path, checked)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            failures.append(f"{rid}: local processing {type(exc).__name__}")
            stop.set()
            return
        if items[rid]["status"] != "complete":
            failures.append(f"{rid}: invalid response")
            stop.set()
        print(f"{scorer} {batch}: {rid} {items[rid]['status']}; total {sum(x['status']=='complete' for x in items.values())}/12", flush=True)
    with stop_on_interrupt(stop) as interruption:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix=scorer+"-lp") as pool:
            while active or (not stop.is_set() and any(queues.values()) and (limit is None or calls < limit)):
                try:
                    for future in [f for f in active if f.done()]:
                        consume(future)
                    chosen = None
                    if not stop.is_set() and len(active) < workers and (limit is None or calls < limit) and time.monotonic() >= next_launch:
                        retry_waiting = any(rid in retries for q in queues.values() for rid in q)
                        for _ in range(len(order)):
                            batch = order[0]
                            order.rotate(-1)
                            if queues[batch] and batch not in busy and (not retry_waiting or queues[batch][0] in retries):
                                chosen = batch
                                break
                    if chosen is not None:
                        rid = queues[chosen].popleft()
                        item = items[rid]
                        n = len(item["attempts"])+1
                        req_path, resp_path = runtime.attempt_paths(folder, rid, n)
                        file_io.atomic_write_json(req_path, jobs[rid])
                        item["attempts"].append({"at": runtime.utc_now(), "request_sha256": sha256_file(req_path),
                            "retry_acknowledged": rid in retries, "execution": {"batch": chosen, "workers": workers,
                                "request_interval_seconds": interval, "packet_sha256": stable_hash(packet["manifest"])}})
                        item["status"] = "in_flight"
                        file_io.atomic_write_json(path, journal)
                        print(f"{scorer} {chosen}: {rid}, attempt {n}; workers={workers}", flush=True)
                        future = pool.submit(invoke_and_save, scorer, jobs[rid], resp_path, stop)
                        active[future] = (rid, chosen, resp_path)
                        busy.add(chosen)
                        calls += 1
                        next_launch = time.monotonic()+interval
                        continue
                    if active:
                        wait(active, timeout=.2, return_when=FIRST_COMPLETED)
                    elif not stop.is_set() and any(queues.values()) and (limit is None or calls < limit):
                        stop.wait(min(.2, max(.001, next_launch-time.monotonic())))
                except KeyboardInterrupt:
                    interruption["interrupted"] = True
                    stop.set()
                except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                    failures.append("Coordinator: " + type(exc).__name__)
                    stop.set()
    complete, _ = verified_labels(run, scorer, packet)
    print(f"{scorer}: verified {len(complete)}/12; {calls} new calls")
    if failures:
        raise RuntimeError("; ".join(failures)+"; inspect before --ack-retry")
    if interruption["interrupted"]:
        raise KeyboardInterrupt


def status(run=DEFAULT_RUN):
    packet = load_packet(run)
    result = {}
    for s in SCORERS:
        labels, journal = verified_labels(run, s, packet)
        items = journal["items"] if journal else {rid: {"status": "pending", "attempts": []} for rid in IDS}
        result[s] = {"model": CONFIGS[s]["model"], "effort": CONFIGS[s].get("effort", CONFIGS[s].get("thinking_level")),
                     "completed": len(labels), "remaining": 12-len(labels),
                     "attempts": sum(len(i["attempts"]) for i in items.values()),
                     "states": dict(Counter(i["status"] for i in items.values())),
                     "unresolved_ids": [rid for rid, i in items.items() if i["status"] not in {"complete", "pending"}],
                     "observed_model_versions": sorted({x["model_version"] for x in labels.values()})}
    print(json.dumps(result, indent=2))
    return result


def export_results(run=DEFAULT_RUN):
    packet = load_packet(run)
    output = Path(run)/"exports_PRIVATE"
    all_labels = {}
    for scorer in SCORERS:
        labels, journal = verified_labels(run, scorer, packet)
        all_labels[scorer] = labels
        if not labels:
            continue
        ordered = [labels[rid] for rid in IDS if rid in labels]
        rows = [{"review_id": r["review_id"], **r["scores"], "mean": r["task2_mean_raw"],
                 "naturalness": r["naturalness"], "needs_adjudication": r["needs_adjudication"],
                 "uncertainty_note": r["uncertainty_note"]} for r in ordered]
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        file_io.atomic_write_text(output/f"{scorer}_scores.csv", buffer.getvalue())
        file_io.atomic_write_text(output/f"{scorer}_labels.jsonl", "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in ordered))
        file_io.atomic_write_json(output/f"{scorer}_summary.json", {"complete": len(labels), "planned": 12,
            "partial": len(labels) != 12, "missing_ids": [rid for rid in IDS if rid not in labels],
            "config": CONFIGS[scorer], "attempts": sum(len(x["attempts"]) for x in journal["items"].values()),
            "label_status": "provisional_automated_scores_pending_examiner_validation",
            "naturalness_note": "Raw model protocol categories are preserved, including Clearly forced; examiner Forced is a distinct recorded convention.",
            "packet_sha256": stable_hash(packet["manifest"])})
    export_claude_pairs(output, all_labels, packet)
    print(f"Exported verified available labels to {output}; partial exports are explicitly marked.")


def export_claude_pairs(output, all_labels, packet):
    medium, high = (all_labels[s] for s in ("claude_medium", "claude_high"))
    paired_ids = [rid for rid in IDS if rid in medium and rid in high]
    fields = ["review_id", "input_sha256"]
    for criterion in (*graders.CRITERIA, "mean"):
        fields.extend(f"{prefix}_{criterion}" for prefix in ("medium", "high", "delta", "abs_delta"))
    rows = []
    for rid in paired_ids:
        left, right = medium[rid], high[rid]
        if left["input_sha256"] != right["input_sha256"]:
            raise ValueError("Cannot pair different essay inputs: " + rid)
        row = {"review_id": rid, "input_sha256": left["input_sha256"]}
        for criterion in (*graders.CRITERIA, "mean"):
            a = left["task2_mean_raw"] if criterion == "mean" else left["scores"][criterion]
            b = right["task2_mean_raw"] if criterion == "mean" else right["scores"][criterion]
            row.update({f"medium_{criterion}": a, f"high_{criterion}": b,
                        f"delta_{criterion}": b-a, f"abs_delta_{criterion}": abs(b-a)})
        rows.append(row)
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    file_io.atomic_write_text(output/"paired_claude_scores.csv", handle.getvalue())
    file_io.atomic_write_json(output/"paired_claude_summary.json", {
        "paired_count": len(paired_ids), "planned": 12, "partial": len(paired_ids) != 12,
        "paired_ids": paired_ids,
        "missing_medium_ids": [rid for rid in IDS if rid not in medium],
        "missing_high_ids": [rid for rid in IDS if rid not in high],
        "delta_convention": "high minus medium; differences are not accuracy or error against examiner",
        "mean_signed_delta": {c: sum(r[f"delta_{c}"] for r in rows)/len(rows) if rows else None
                              for c in (*graders.CRITERIA, "mean")},
        "mean_absolute_disagreement": {c: sum(r[f"abs_delta_{c}"] for r in rows)/len(rows) if rows else None
                                      for c in (*graders.CRITERIA, "mean")},
        "packet_sha256": stable_hash(packet["manifest"]),
        "interpretation": "Descriptive paired scorer differences only. Accuracy requires independently locked examiner ratings. Twelve low-band pilot essays do not validate performance across the full band spectrum."})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--source", type=Path, default=SOURCE)
    live = commands.add_parser("score")
    live.add_argument("--scorer", choices=SCORERS, required=True)
    live.add_argument("--live", action="store_true")
    live.add_argument("--workers", type=int, default=3)
    live.add_argument("--limit", type=int)
    live.add_argument("--ack-retry", action="append", default=[])
    live.add_argument("--request-interval", type=float, default=2.0)
    commands.add_parser("status")
    commands.add_parser("export")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            prepare(args.run, args.source)
        elif args.command == "status":
            status(args.run)
        elif args.command == "export":
            export_results(args.run)
        else:
            if not args.live:
                raise ValueError("No API calls made. score requires --live")
            score(args.run, scorer=args.scorer, workers=args.workers, limit=args.limit,
                  retries=args.ack_retry, request_interval=args.request_interval)
    except KeyboardInterrupt:
        print("Stopped after saving running responses; check status before continuing.", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        print(f"LP effort scoring stopped: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
