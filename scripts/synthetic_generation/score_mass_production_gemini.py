#!/usr/bin/env python3
"""Independently score frozen N001–N080 with Gemini; paid calls require --live."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared import environment, file_io, run_state
from scripts.synthetic_generation import compare_three_graders as graders
from scripts.synthetic_generation import mass_pilot_runtime as runtime

read_json = graders.claude_core.read_json
read_jsonl = graders.claude_core.read_jsonl
stable_hash = graders.stable_hash
sha256_file = file_io.sha256_file
DEFAULT_SOURCE = ROOT / "experiments/mass_generation/v2/batch_001"
DEFAULT_RUN = ROOT / "experiments/mass_generation/scoring_claude_gemini/v1/n80_gemini_run_01"
IDS = tuple(f"N{i:03d}" for i in range(1, 81))
MODEL = "gemini-4-neon"
MODELS = (MODEL, "gemini-4-carbon")
VERSION = "n80_gemini_independent_scoring_v1"
CONFIG = {"model": MODEL, "thinking_level": "high", "max_output_tokens": 32768,
          "timeout_seconds": 900, "api_key_env": "GEMINI_API_KEY",
          "base_url": "https://generativelanguage.googleapis.com/v1beta/models",
          "channel": "api", "automatic_retries": 0}
PACKET_FILES = ("scoring_inputs.jsonl", "scoring_prompt.txt", "scoring_schema.json", "scoring_requests.jsonl")


def code_hashes():
    modules = (environment, file_io, run_state, graders, runtime, graders.claude_core,
               graders.claude_protocol)
    paths = {Path(__file__), *(Path(m.__file__) for m in modules),
             ROOT / "scripts/synthetic_generation/generate_upper_band_model_comparison.py"}
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(paths)}


def source_bundle(source):
    """Read the frozen neutral packet and rubric, never scorer/examiner labels."""
    source = Path(source).resolve()
    packet = source / "scoring_packet"
    manifest = read_json(packet / "packet_manifest.json")
    expected_files = {"scoring_inputs.jsonl", "claude_requests.jsonl", "grok_requests.jsonl", "jev_requests.jsonl"}
    if manifest.get("ids") != list(IDS) or set(manifest.get("files", {})) != expected_files:
        raise ValueError("Expected the frozen 80-essay N packet")
    hashes = {"scoring_packet/packet_manifest.json": sha256_file(packet / "packet_manifest.json"),
              "scorer_protocol.json": sha256_file(source / "scorer_protocol.json")}
    for name in sorted(expected_files):
        digest = sha256_file(packet / name)
        if digest != manifest["files"][name]:
            raise ValueError(f"Frozen source packet changed: {name}")
        hashes[f"scoring_packet/{name}"] = digest
    if hashes["scorer_protocol.json"] != manifest["protocol_sha256"]:
        raise ValueError("Frozen source scoring protocol changed")
    rows = read_jsonl(packet / "scoring_inputs.jsonl")
    if len(rows) != len(IDS):
        raise ValueError("Expected 80 essays")
    for rid, row in zip(IDS, rows):
        if (not isinstance(row, dict) or set(row) != {"review_id", "prompt", "essay"}
                or row["review_id"] != rid
                or any(not isinstance(row[k], str) or not row[k].strip() for k in ("prompt", "essay"))):
            raise ValueError(f"Non-neutral or invalid input: {rid}")
    if stable_hash({r["review_id"]: r for r in rows}) != manifest["neutral_sha256"]:
        raise ValueError("Neutral source checksum differs")
    protocol = read_json(source / "scorer_protocol.json")
    prompt, schema = protocol["prompt"], protocol["schema"]
    if schema["properties"]["review_id"]["enum"] != list(IDS):
        raise ValueError("Source schema has unexpected IDs")
    originals = read_jsonl(packet / "claude_requests.jsonl")
    if len(originals) != len(rows):
        raise ValueError("Source Claude request inventory differs")
    for row, original in zip(rows, originals):
        request = original["request"]
        if (original["review_id"] != row["review_id"] or request["system"] != prompt
                or request["output_config"]["format"]["schema"] != schema
                or request["messages"] != [{"role": "user", "content": json.dumps(row, ensure_ascii=False)}]):
            raise ValueError("Source rubric/schema/input does not match frozen Claude requests")
    if any(sha256_file(source / name) != digest for name, digest in hashes.items()):
        raise ValueError("Source changed during reading")
    return rows, prompt, schema, hashes


def make_requests(rows, prompt, schema, config):
    return {r["review_id"]: {"model": config["model"], "body": {
        "systemInstruction": {"parts": [{"text": prompt}]},
        "contents": [{"role": "user", "parts": [{"text": json.dumps(r, ensure_ascii=False)}]}],
        "generationConfig": {
            "candidateCount": 1, "maxOutputTokens": config["max_output_tokens"],
            "thinkingConfig": {"thinkingLevel": config["thinking_level"].upper(), "includeThoughts": False},
            "responseFormat": {"text": {"mimeType": "APPLICATION_JSON", "schema": schema}},
        },
    }} for r in rows}


def prepare(run=DEFAULT_RUN, source=DEFAULT_SOURCE, *, model=MODEL, thinking_level="high"):
    run, source = Path(run).resolve(), Path(source).resolve()
    if run == source or run in source.parents or source in run.parents:
        raise ValueError("Use a separate run directory outside the historical source batch")
    if model not in MODELS or thinking_level not in {"low", "medium", "high"}:
        raise ValueError("Unsupported model or thinking level for this runner")
    rows, prompt, schema, hashes = source_bundle(source)
    config = {**CONFIG, "model": model, "thinking_level": thinking_level}
    requests = make_requests(rows, prompt, schema, config)
    packet = run / "neutral_packet"
    path = packet / "packet_manifest.json"
    with run_state.exclusive_run_lock(path):
        if path.exists():
            saved = load_packet(run)
            if saved["config"] != config or saved["manifest"]["source_directory"] != str(source):
                raise ValueError("Existing run has different settings; use a new run directory")
        else:
            if any((packet / n).exists() for n in PACKET_FILES) or (run / "gemini/run_manifest.json").exists():
                raise ValueError("Unregistered files exist; inspect or choose a new run directory")
            texts = {
                "scoring_inputs.jsonl": (source / "scoring_packet/scoring_inputs.jsonl").read_text(encoding="utf-8"),
                "scoring_prompt.txt": prompt,
                "scoring_schema.json": json.dumps(schema, ensure_ascii=False, indent=2) + "\n",
                "scoring_requests.jsonl": "".join(json.dumps({"review_id": rid, "request": req}, ensure_ascii=False) + "\n"
                                                    for rid, req in requests.items()),
            }
            for name, text in texts.items():
                file_io.atomic_write_text(packet / name, text)
            file_io.atomic_write_json(path, {
                "version": VERSION, "count": len(rows), "ids": list(IDS), "config": config,
                "source_directory": str(source), "source_sha256": hashes,
                "files": {n: sha256_file(packet / n) for n in PACKET_FILES},
                "code_sha256": code_hashes(), "prepared_at_utc": graders.claude_core.utc_now(),
                "prompt_origin": "Exact frozen v2 Claude system prompt and output schema",
                "label_status": "provisional_automated_scores_pending_examiner_validation",
            })
    load_packet(run)
    print(f"Prepared {len(rows)} independent {model} / {thinking_level} requests. No API calls made.")


def load_packet(run=DEFAULT_RUN):
    run = Path(run).resolve()
    folder = run / "neutral_packet"
    manifest = read_json(folder / "packet_manifest.json")
    if (manifest.get("version") != VERSION or manifest.get("ids") != list(IDS)
            or manifest.get("count") != len(IDS) or set(manifest.get("files", {})) != set(PACKET_FILES)
            or manifest.get("code_sha256") != code_hashes()):
        raise ValueError("Frozen packet version, inventory or implementation changed")
    for name, digest in manifest["files"].items():
        if sha256_file(folder / name) != digest:
            raise ValueError(f"Frozen Gemini packet changed: {name}")
    config = manifest["config"]
    if (config != {**CONFIG, "model": config.get("model"), "thinking_level": config.get("thinking_level")}
            or config["model"] not in MODELS or config["thinking_level"] not in {"low", "medium", "high"}):
        raise ValueError("Invalid frozen Gemini settings")
    rows, prompt, schema, hashes = source_bundle(Path(manifest["source_directory"]))
    if (manifest["source_sha256"] != hashes or read_jsonl(folder / "scoring_inputs.jsonl") != rows
            or (folder / "scoring_prompt.txt").read_text(encoding="utf-8") != prompt
            or read_json(folder / "scoring_schema.json") != schema):
        raise ValueError("Gemini packet no longer matches its source")
    requests = make_requests(rows, prompt, schema, config)
    if read_jsonl(folder / "scoring_requests.jsonl") != [{"review_id": rid, "request": req} for rid, req in requests.items()]:
        raise ValueError("Frozen Gemini requests differ from neutral inputs")
    return {"rows": rows, "prompt": prompt, "schema": schema, "config": config,
            "requests": requests, "manifest": manifest}


def api_key():
    environment.load_project_environment()
    key = os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip()
    if not key:
        raise ValueError("Set GEMINI_API_KEY in the local environment or ignored .env before --live")
    return key


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # Never forward API credentials to another host.


def invoke(request, config):
    key = api_key()
    if config["base_url"] != CONFIG["base_url"] or request["model"] not in MODELS:
        raise ValueError("Unexpected Gemini API destination")
    req = urllib.request.Request(
        f"{config['base_url']}/{request['model']}:generateContent",
        data=json.dumps(request["body"], ensure_ascii=False).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )
    start = time.monotonic()
    try:
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=config["timeout_seconds"]) as response:
            status_code, raw = response.status, response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        try:
            status_code, raw = exc.code, exc.read().decode("utf-8", errors="replace")
        finally:
            exc.close()
    # There are no hidden retries. Transport exceptions are journaled by run_stage.
    raw = raw.replace(key, "[REDACTED_API_KEY]")
    envelope = {"http_status": status_code, "elapsed_seconds": round(time.monotonic() - start, 3)}
    try:
        envelope["raw_response"] = graders.claude_core.strict_json(raw)
    except ValueError:
        envelope["raw_body"] = raw
    return envelope


def normalize(row, response, config=CONFIG):
    if not isinstance(response, dict) or response.get("http_status") != 200:
        raise ValueError("Gemini HTTP error; inspect the saved response before retrying")
    raw = response.get("raw_response")
    if not isinstance(raw, dict) or raw.get("error"):
        raise ValueError("Invalid JSON envelope or API error")
    version = raw.get("modelVersion")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Missing actual Gemini modelVersion")
    feedback = raw.get("promptFeedback", {})
    if not isinstance(feedback, dict) or feedback.get("blockReason") not in (None, "BLOCK_REASON_UNSPECIFIED"):
        raise ValueError("Gemini blocked the prompt")
    candidates = raw.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 1 or not isinstance(candidates[0], dict):
        raise ValueError("Expected exactly one Gemini candidate")
    candidate = candidates[0]
    if candidate.get("finishReason") != "STOP":
        raise ValueError("Incomplete, blocked or refused response: " + str(candidate.get("finishReason")))
    for rating in (*feedback.get("safetyRatings", []), *candidate.get("safetyRatings", [])):
        if not isinstance(rating, dict) or rating.get("blocked") is True:
            raise ValueError("Blocked Gemini safety rating")
    content = candidate.get("content")
    if not isinstance(content, dict) or content.get("role") != "model":
        raise ValueError("Missing Gemini model content")
    parts = content.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("Missing Gemini answer parts")
    text = []
    for part in parts:
        if not isinstance(part, dict):
            raise ValueError("Malformed Gemini content part")
        if part.get("thought") is True:
            continue
        if not isinstance(part.get("text"), str):
            raise ValueError("Unexpected non-text answer part")
        text.append(part["text"])
    value = graders.claude_core.strict_json("".join(text))
    graders.claude_protocol.validate_label(value, row["review_id"], row["essay"])
    scores = {c: float(value["criteria"][c]["band"]) for c in graders.CRITERIA}
    mean, rounded = graders.claude_core.task2_scores(scores)
    return {"review_id": row["review_id"], "scorer": "gemini", "model": config["model"],
            "model_version": version, "channel": "api", "thinking_level": config["thinking_level"],
            "input_sha256": stable_hash(row), "scores": scores, "task2_mean_raw": mean,
            "task2_overall_provisional": rounded, "out_of_range": False,
            "naturalness": value["naturalness"]["category"], "needs_adjudication": value["needs_adjudication"],
            "uncertainty_note": value["uncertainty_note"], "rating": value,
            "response_id": raw.get("responseId"), "usage": raw.get("usageMetadata", {}),
            "label_status": "provisional_automated_scores_pending_examiner_validation"}


def provenance(packet):
    return {"packet_sha256": stable_hash(packet["manifest"]), "scorer": "gemini", "version": VERSION}


def verified_labels(run, packet):
    folder = Path(run) / "gemini"
    path = folder / "run_manifest.json"
    if not path.exists():
        return {}, None
    journal = read_json(path)
    if (journal.get("fingerprint") != stable_hash({"jobs": packet["requests"], "provenance": provenance(packet)})
            or list(journal.get("items", {})) != list(IDS)):
        raise ValueError("Gemini journal differs from frozen requests")
    rows = {r["review_id"]: r for r in packet["rows"]}
    labels = {}
    for rid, item in journal["items"].items():
        for number, attempt in enumerate(item["attempts"], 1):
            request_path, response_path = runtime.attempt_paths(folder, rid, number)
            if (sha256_file(request_path) != attempt["request_sha256"]
                    or read_json(request_path) != packet["requests"][rid]):
                raise ValueError(f"Saved request changed: {rid}")
            if attempt.get("response_sha256") and sha256_file(response_path) != attempt["response_sha256"]:
                raise ValueError(f"Saved response changed: {rid}")
        if item["status"] == "complete":
            result_path = folder / "results" / f"{rid}.json"
            if sha256_file(result_path) != item["result_sha256"] or not item["attempts"]:
                raise ValueError(f"Saved result changed: {rid}")
            _, response_path = runtime.attempt_paths(folder, rid, len(item["attempts"]))
            result = read_json(result_path)
            if normalize(rows[rid], read_json(response_path), packet["config"]) != result:
                raise ValueError(f"Result does not reproduce the saved response: {rid}")
            labels[rid] = result
    if len({x["model_version"] for x in labels.values()}) > 1:
        raise ValueError("Actual Gemini modelVersion changed within this run")
    return labels, journal


def score(run=DEFAULT_RUN, *, limit=None, retry=None):
    # Cover version discovery and journaling with the same writer exclusion.
    with run_state.exclusive_run_lock(Path(run) / "gemini" / "scoring_session.json"):
        return _score_locked(run, limit=limit, retry=retry)


def _score_locked(run, *, limit=None, retry=None):
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("--limit must be a positive integer")
    if retry is not None and retry not in IDS:
        raise ValueError("Unknown retry ID")
    packet = load_packet(run)
    labels, _ = verified_labels(run, packet)
    if len(labels) == len(IDS) and retry is None:
        print("Gemini: 80/80 complete; no API call needed")
        return
    api_key()  # Fail before opening an attempt when credentials are missing.
    versions = {x["model_version"] for x in labels.values()}
    rows = {r["review_id"]: r for r in packet["rows"]}
    def checked(rid, response):
        label = normalize(rows[rid], response, packet["config"])
        if versions and label["model_version"] not in versions:
            raise ValueError("Gemini modelVersion changed; use a separate run after inspection")
        versions.add(label["model_version"])
        return label
    runtime.run_stage(Path(run) / "gemini", packet["requests"], provenance(packet),
                      lambda req: invoke(req, packet["config"]), checked, limit=limit, retry=retry)
    verified_labels(run, packet)


def status(run=DEFAULT_RUN):
    packet = load_packet(run)
    labels, journal = verified_labels(run, packet)
    states = dict(Counter(x["status"] for x in journal["items"].values())) if journal else {"pending": len(IDS)}
    result = {"planned": len(IDS), "complete": len(labels), "remaining": len(IDS) - len(labels),
              "states": states, "model": packet["config"]["model"], "thinking_level": packet["config"]["thinking_level"],
              "actual_model_versions": sorted({x["model_version"] for x in labels.values()}),
              "unresolved_ids": [rid for rid, x in journal["items"].items() if x["status"] not in {"pending", "complete"}] if journal else []}
    print(json.dumps(result, indent=2))
    return result


def export_results(run=DEFAULT_RUN):
    packet = load_packet(run)
    labels, journal = verified_labels(run, packet)
    ordered = [labels[rid] for rid in IDS if rid in labels]
    folder = Path(run) / "exports"
    file_io.atomic_write_text(folder / "labels.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in ordered))
    flat = [{"review_id": x["review_id"], **x["scores"], "mean": x["task2_mean_raw"],
             "naturalness": x["naturalness"], "needs_adjudication": x["needs_adjudication"],
             "uncertainty_note": x["uncertainty_note"], "model": x["model"], "model_version": x["model_version"],
             "input_sha256": x["input_sha256"], "label_status": x["label_status"]} for x in ordered]
    file_io.atomic_write_csv(folder / "scores.csv", flat,
                             ["review_id", *graders.CRITERIA, "mean", "naturalness", "needs_adjudication",
                              "uncertainty_note", "model", "model_version", "input_sha256", "label_status"])
    tokens = Counter()
    attempts = 0
    if journal:
        for rid, item in journal["items"].items():
            for number, attempt in enumerate(item["attempts"], 1):
                attempts += 1
                _, path = runtime.attempt_paths(Path(run) / "gemini", rid, number)
                if path.exists():
                    raw = read_json(path).get("raw_response", {})
                    usage = raw.get("usageMetadata", {}) if isinstance(raw, dict) else {}
                    for key in ("promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount", "totalTokenCount", "cachedContentTokenCount"):
                        n = usage.get(key)
                        if type(n) is int and n >= 0:
                            tokens[key] += n
    summary = {"planned": len(IDS), "complete": len(ordered), "remaining": len(IDS) - len(ordered),
               "partial": len(ordered) != len(IDS), "missing_ids": [rid for rid in IDS if rid not in labels],
               "model": packet["config"]["model"], "thinking_level": packet["config"]["thinking_level"],
               "attempts": attempts, "reported_usage_all_saved_attempts": dict(tokens),
               "usage_note": "Missing usage on failed/ambiguous attempts is not zero billed cost. Consult provider billing.",
               "packet_sha256": stable_hash(packet["manifest"]),
               "label_status": "provisional_automated_scores_pending_examiner_validation",
               "exported_at_utc": graders.claude_core.utc_now()}
    file_io.atomic_write_json(folder / "summary.json", summary)
    print(f"Exported {len(ordered)}/80 provisional labels to {folder}; partial={summary['partial']}")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Freeze 80 requests offline")
    prep.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    prep.add_argument("--model", choices=MODELS, default=MODEL)
    prep.add_argument("--thinking-level", choices=("low", "medium", "high"), default="high")
    live = commands.add_parser("score", help="Run or continue independent paid calls")
    live.add_argument("--live", action="store_true")
    live.add_argument("--limit", type=int)
    live.add_argument("--ack-retry", metavar="ID")
    commands.add_parser("status", help="Verify files and show progress offline")
    commands.add_parser("export", help="Export verified results offline, including marked partial results")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            prepare(args.run, args.source, model=args.model, thinking_level=args.thinking_level)
        elif args.command == "score":
            if not args.live:
                raise ValueError("No API calls made. Add --live to run scoring.")
            score(args.run, limit=args.limit, retry=args.ack_retry)
        elif args.command == "status":
            status(args.run)
        else:
            export_results(args.run)
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        print(f"Gemini scoring stopped: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
