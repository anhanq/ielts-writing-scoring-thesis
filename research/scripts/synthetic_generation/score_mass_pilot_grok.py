#!/usr/bin/env python3
"""Blind Grok 4.7 high scoring of the 54 examiner-audited mass-pilot essays."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.file_io import atomic_write_json, atomic_write_text, read_json, read_jsonl, sha256_file
from scripts.shared.run_state import exclusive_run_lock
from scripts.synthetic_generation import compare_three_graders as graders
from scripts.synthetic_generation import generate_upper_band_model_comparison as generator
from scripts.synthetic_generation import mass_pilot_runtime as runtime
from scripts.synthetic_generation import run_qwen_scorer_pilot as previous

DEFAULT_SOURCE = ROOT / "experiments/mass_generation/v1/pilot_run_01"
DEFAULT_RUN = DEFAULT_SOURCE / "grok_high_validation/run_01"
VERSION = "mass_pilot54_grok_high_v1"
COUNT = 54
MODEL = "grok-4.7"
CONFIG = {
    "model": MODEL,
    "reasoning_effort": "high",
    "max_output_tokens": 16384,
    "timeout_seconds": 900,
    "api_key_env": "XAI_API_KEY",
    "base_url": "https://api.x.ai/v1",
}
PACKET_FILES = ("scoring_inputs.jsonl", "scoring_prompt.txt", "scoring_schema.json", "scoring_requests.jsonl")


def validate_scores(scores, *, half_band):
    if not isinstance(scores, dict) or set(scores) != set(graders.CRITERIA):
        raise ValueError("Expected exactly TR, CC, LR and GRA")
    for value in scores.values():
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= 9):
            raise ValueError("Non-finite, non-numeric or out-of-range criterion score")
        if half_band:
            graders.claude_core.validate_band(value)


def make_requests(rows, prompt, schema, config):
    return {r["review_id"]: {
        "model": config["model"],
        "reasoning": {"effort": config["reasoning_effort"]},
        "max_output_tokens": config["max_output_tokens"],
        "store": False,
        "input": [
            {"role": "developer", "content": prompt},
            {"role": "user", "content": json.dumps(r, ensure_ascii=False)},
        ],
        "text": {"format": {"type": "json_schema", "name": "ielts_task2_rating", "strict": True, "schema": schema}},
    } for r in rows}


def source_bundle(source):
    """Build a neutral packet and a separate private reference; never alter the source pilot."""
    paths = {name: source / name for name in (
        "labels_PRIVATE.jsonl", "examiner_scores_PRIVATE.json", "routing_PRIVATE.json", "plan_PRIVATE.json",
        "claude/attempts/M001_01.request.json", "claude/run_manifest.json", "generation/run_manifest.json",
    )}
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    labels = read_jsonl(paths["labels_PRIVATE.jsonl"])
    examiner = read_json(paths["examiner_scores_PRIVATE.json"])
    routing = read_json(paths["routing_PRIVATE.json"])
    plan = read_json(paths["plan_PRIVATE.json"])
    jobs = {j["review_id"]: j for j in plan["jobs"]}
    indexed = {r["review_id"]: r for r in labels}
    expected = {f"M{i:03d}" for i in range(1, 81)}
    if len(labels) != 80 or set(indexed) != expected or set(jobs) != expected:
        raise ValueError("Expected the completed 80-essay M pilot, without duplicate IDs")
    if examiner["review_metadata"].get("locked_before_seeing_mapping_and_model_scores") is not True:
        raise ValueError("Examiner scores must have been locked before unblinding")
    ids = sorted(examiner["scores"])
    if len(ids) != COUNT or set(ids) != {r["review_id"] for r in labels if r.get("human_scores")}:
        raise ValueError("Expected exactly the same 54 examiner-scored essays in both source files")
    generated = runtime.complete_results(source / "generation", sorted(expected))
    all_rows = {rid: {"review_id": rid, "prompt": jobs[rid]["question"], "essay": generated[rid]["essay"]}
                for rid in sorted(expected)}
    if (graders.stable_hash(all_rows) != routing["neutral_sha256"]
            or graders.stable_hash(plan) != routing["plan_sha256"]):
        raise ValueError("Generation or plan differs from the locked pilot routing")

    original = read_json(paths["claude/attempts/M001_01.request.json"])
    journal = read_json(paths["claude/run_manifest.json"])
    if sha256_file(paths["claude/attempts/M001_01.request.json"]) != journal["items"]["M001"]["attempts"][0]["request_sha256"]:
        raise ValueError("Original Claude rubric request checksum changed")
    if (original["model"] != "claude-opus-5-5" or original["output_config"]["effort"] != "medium"
            or json.loads(original["messages"][0]["content"]) != all_rows["M001"]):
        raise ValueError("Expected the original neutral Claude pilot request")
    prompt = original["system"]
    schema = original["output_config"]["format"]["schema"]
    if set(schema["properties"]["review_id"]["enum"]) != expected:
        raise ValueError("Unexpected source scoring schema")

    cases, baselines = {}, {s: {} for s in ("claude", "jev")}
    for rid in ids:
        row, human, job = indexed[rid], examiner["scores"][rid], jobs[rid]
        neutral = all_rows[rid]
        if any(row[k] != neutral[k] for k in neutral):
            raise ValueError(f"Essay or question changed after generation: {rid}")
        validate_scores(human["scores"], half_band=True)
        if (row["human_scores"] != human["scores"] or row["component_scores"] != human["scores"]
                or row["label_source"] != "examiner" or row["examiner_decision"] != human["decision"]
                or row["audit"] != routing["decisions"][rid]):
            raise ValueError(f"Examiner or audit sources disagree: {rid}")
        if any(row[k] != job[v] for k, v in (("arm", "arm"), ("pair_id", "pair_id"),
                                           ("question_id", "question_id"), ("target_band_metadata", "target_band"))):
            raise ValueError(f"Private mapping sources disagree: {rid}")
        for scorer in baselines:
            label = row["automated_scores"][scorer]
            validate_scores(label["scores"], half_band=scorer == "claude")
            if (label["scorer"] != scorer or label["review_id"] != rid
                    or label["input_sha256"] != graders.stable_hash(neutral)
                    or abs(label["task2_mean_raw"] - sum(label["scores"].values()) / 4) > 1e-9):
                raise ValueError(f"Invalid baseline or input hash: {scorer}/{rid}")
            baselines[scorer][rid] = label
        cases[rid] = {
            "question_id": job["question_id"], "pair_id": job["pair_id"], "arm": job["arm"],
            "requested_target": job["target_band"], "audit_route": row["audit"]["route"],
            "audit_reasons": row["audit"]["reasons"], "human_scores": human["scores"],
            "examiner_naturalness": human["naturalness"], "examiner_decision": human["decision"],
        }
    reference = {"review_metadata": examiner["review_metadata"], "cases": cases, "prior_labels": baselines,
                 "source_directory": str(source.resolve()), "source_sha256": hashes}
    if any(sha256_file(paths[name]) != digest for name, digest in hashes.items()):
        raise ValueError("Source files changed during preparation; rerun after they stop changing")
    return [all_rows[rid] for rid in ids], reference, prompt, schema


def prepare(run, source=DEFAULT_SOURCE):
    run, source = Path(run).resolve(), Path(source).resolve()
    if run == source or run in source.parents:
        raise ValueError("Use a separate Grok run directory; do not overwrite the source pilot")
    rows, reference, prompt, schema = source_bundle(source)
    requests = make_requests(rows, prompt, schema, CONFIG)
    contents = {
        "scoring_inputs.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        "scoring_prompt.txt": prompt,
        "scoring_schema.json": json.dumps(schema, ensure_ascii=False, indent=2) + "\n",
        "scoring_requests.jsonl": "".join(json.dumps({"review_id": rid, "request": request}, ensure_ascii=False) + "\n"
                                           for rid, request in requests.items()),
    }
    packet = run / "neutral_packet"
    manifest_path = packet / "packet_manifest.json"
    with exclusive_run_lock(manifest_path):
        if manifest_path.exists():
            existing = load_packet(run)
            if (existing[0] != rows or existing[2:] != (prompt, schema)
                    or load_reference(run, existing[1]) != reference):
                raise ValueError("Frozen packet differs from current sources; use a new run directory")
        else:
            if any((packet / name).exists() for name in PACKET_FILES) or (run / "reference_PRIVATE.json").exists():
                raise ValueError("Unregistered preparation files exist; inspect them or choose a new run directory")
            for name, content in contents.items():
                atomic_write_text(packet / name, content)
            atomic_write_json(run / "reference_PRIVATE.json", reference)
            atomic_write_json(manifest_path, {
                "version": VERSION, "count": COUNT, "ids": [r["review_id"] for r in rows], "provider": CONFIG,
                "files": {name: sha256_file(packet / name) for name in PACKET_FILES},
                "reference_sha256": sha256_file(run / "reference_PRIVATE.json"),
                "prompt_source": "Exact system prompt and API schema of the original pilot Claude M001 request",
                "selection": "All 54 already locked examiner ratings; required and random audit strata retained",
                "prepared_at_utc": generator.utc_now(),
            })
    print(f"Prepared {COUNT} independent {MODEL} high requests offline: {packet}")
    print("No API calls were made. Human scores, targets and baseline scores are in a separate private reference.")


def load_packet(run):
    packet = Path(run) / "neutral_packet"
    manifest = read_json(packet / "packet_manifest.json")
    if (manifest["version"] != VERSION or manifest["count"] != COUNT or manifest["provider"] != CONFIG
            or set(manifest["files"]) != set(PACKET_FILES)
            or any(sha256_file(packet / name) != manifest["files"][name] for name in PACKET_FILES)):
        raise ValueError("Frozen neutral scoring packet or model configuration changed")
    rows = read_jsonl(packet / "scoring_inputs.jsonl")
    ids = [r["review_id"] for r in rows]
    if (len(rows) != COUNT or len(set(ids)) != COUNT or ids != sorted(ids) or ids != manifest["ids"]
            or not set(ids) <= {f"M{i:03d}" for i in range(1, 81)}
            or any(set(r) != {"review_id", "prompt", "essay"}
                   or any(not isinstance(r[k], str) or not r[k].strip() for k in r) for r in rows)):
        raise ValueError("Expected 54 unique neutral question/essay records")
    prompt = (packet / "scoring_prompt.txt").read_text(encoding="utf-8")
    schema = read_json(packet / "scoring_schema.json")
    requests = make_requests(rows, prompt, schema, manifest["provider"])
    saved = read_jsonl(packet / "scoring_requests.jsonl")
    if saved != [{"review_id": rid, "request": request} for rid, request in requests.items()]:
        raise ValueError("Prepared requests differ from the neutral packet")
    return rows, manifest, prompt, schema


def load_reference(run, manifest):
    path = Path(run) / "reference_PRIVATE.json"
    if sha256_file(path) != manifest["reference_sha256"]:
        raise ValueError("Frozen examiner/baseline reference changed")
    reference = read_json(path)
    if set(reference["cases"]) != set(manifest["ids"]):
        raise ValueError("Reference IDs differ from neutral packet")
    return reference


def requests_for(packet):
    rows, manifest, prompt, schema = packet
    config = manifest["provider"]
    requests = make_requests(rows, prompt, schema, config)
    provenance = {"packet_sha256": graders.stable_hash(manifest),
                  "code_sha256": {p.name: sha256_file(p) for p in (
                      Path(__file__), Path(runtime.__file__), Path(previous.__file__),
                      Path(graders.claude_core.__file__), Path(graders.claude_protocol.__file__),
                  )}}
    return config, requests, provenance


def normalize(row, response):
    return previous.normalize(row, "grok", response)


def score(run, packet, *, limit=None, retry=None):
    config, requests, provenance = requests_for(packet)
    if limit is not None and (isinstance(limit, bool) or not 1 <= limit <= COUNT):
        raise ValueError(f"--limit must be from 1 to {COUNT}")
    if retry is not None and retry not in requests:
        raise ValueError("--ack-retry must be an ID from this packet")
    client = generator.client_for("grok", config)
    rows = {r["review_id"]: r for r in packet[0]}

    def invoke(request):
        response = client.responses.create(**request)
        return {"raw_response": response.model_dump(mode="json")}

    runtime.run_stage(Path(run) / "grok", requests, provenance, invoke,
                      lambda rid, response: normalize(rows[rid], response), limit=limit, retry=retry)


def check_journal(run, packet):
    _, requests, provenance = requests_for(packet)
    manifest_path = Path(run) / "grok/run_manifest.json"
    if not manifest_path.exists():
        return None
    manifest = read_json(manifest_path)
    if manifest["fingerprint"] != graders.stable_hash({"jobs": requests, "provenance": provenance}):
        raise ValueError("Grok journal belongs to different requests or code; do not resume it")
    if set(manifest["items"]) != set(requests):
        raise ValueError("Grok journal has a different request inventory")
    return manifest


def status(run, packet):
    manifest = check_journal(run, packet)
    if manifest is None:
        print(f"Prepared, not started: 0/{COUNT} scored; {MODEL}, high effort")
        return
    counts = Counter(item["status"] for item in manifest["items"].values())
    blocked = [rid for rid, item in manifest["items"].items() if item["status"] not in {"complete", "pending"}]
    print(f"Grok: {counts.get('complete', 0)}/{COUNT} complete; statuses: {dict(counts)}")
    if blocked:
        print("Inspect unresolved attempts before retrying:", ", ".join(blocked))


def compare(run, packet):
    from scripts.synthetic_generation.mass_grok_analysis import write_comparison
    reference = load_reference(run, packet[1])
    if check_journal(run, packet) is None:
        raise ValueError("No Grok results yet; run score --live first")
    labels = runtime.complete_results(Path(run) / "grok", packet[1]["ids"])
    for row in packet[0]:
        rid = row["review_id"]
        label = labels[rid]
        if (label["scorer"] != "grok" or label["model"] != MODEL or label["reasoning_effort"] != "high"
                or label["input_sha256"] != graders.stable_hash(row)):
            raise ValueError(f"Grok score is for a different input or configuration: {rid}")
        graders.claude_protocol.validate_label(label["rating"], rid, row["essay"])
    write_comparison(Path(run), packet[0], reference, labels)
    print(f"Compared Grok, Claude and Jev with {COUNT} examiner records: {Path(run) / 'comparison_PRIVATE'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare", help="Freeze 54 neutral requests and private references offline")
    setup.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    commands.add_parser("status", help="Show completion and unresolved attempts offline")
    live = commands.add_parser("score", help="Score or resume with Grok; requires --live")
    live.add_argument("--live", action="store_true", required=True)
    live.add_argument("--limit", type=int, help="Maximum NEW calls, not total completed calls")
    live.add_argument("--ack-retry", help="Explicitly retry one unresolved ID after inspecting its files")
    commands.add_parser("compare", help="Compare complete Grok scores with the frozen examiner/Claude/Jev reference")
    args = parser.parse_args()
    try:
        run = args.run.resolve()
        if args.command == "prepare":
            prepare(run, args.source)
            return
        packet = load_packet(run)
        if args.command == "status":
            status(run, packet)
        elif args.command == "compare":
            compare(run, packet)
        else:
            if args.limit is not None and not 1 <= args.limit <= COUNT:
                parser.error(f"--limit must be from 1 to {COUNT}")
            if args.ack_retry and args.ack_retry not in packet[1]["ids"]:
                parser.error("--ack-retry must name an ID in this packet")
            load_project_environment()
            if not os.getenv(CONFIG["api_key_env"]):
                parser.error("XAI_API_KEY is missing; no scoring request was sent")
            score(run, packet, limit=args.limit, retry=args.ack_retry)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        parser.exit(1, f"Grok scoring stopped: {exc}\n")


if __name__ == "__main__":
    main()
