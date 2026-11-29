#!/usr/bin/env python3
"""Prepare and run a frozen, paired production batch; all API calls require --live."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.file_io import atomic_write_json, atomic_write_text, read_csv, read_json, read_jsonl, sha256_file
from scripts.shared.run_state import exclusive_run_lock
from scripts.synthetic_generation import compare_three_graders as graders
from scripts.synthetic_generation import generate_upper_band_model_comparison as upper
from scripts.synthetic_generation import mass_pilot_runtime as runtime
from scripts.synthetic_generation import mass_production_plan as planner
from scripts.synthetic_generation import mass_production_review as review
from scripts.synthetic_generation import run_qwen_scorer_pilot as grok_validation

DEFAULT_RUN = ROOT / "experiments/mass_generation/v2/batch_001"
SCORERS = ("grok", "jev", "claude")


def code_hashes():
    paths = {Path(__file__), *(Path(m.__file__) for m in (
        planner, review, review.pilot, runtime, graders, upper, grok_validation,
        graders.claude_protocol, graders.claude_core, graders.rubric_helper))}
    paths.update(ROOT / "scripts/shared" / name for name in ("file_io.py", "run_state.py", "environment.py"))
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in sorted(paths)}


def scorer_protocol(plan):
    rubric, _ = graders.rubric_helper.load_rubric()
    schema = graders.claude_protocol.expected_schema()
    schema["properties"]["review_id"]["enum"] = sorted(j["review_id"] for j in plan["jobs"])
    return {
        "version": 2, "plan_sha256": graders.stable_hash(plan), "code_sha256": code_hashes(),
        "primary_scorer": "grok", "configs": {
            "grok": {"model": "grok-4.7", "reasoning_effort": "high", "max_output_tokens": 16384,
                     "base_url": "https://api.x.ai/v1", "api_key_env": "XAI_API_KEY", "timeout_seconds": 900},
            "claude": {"model": graders.CLAUDE_MODEL, "effort": "medium", "max_tokens": 16384},
            "jev": {"model": graders.JEV_MODEL},
        },
        "prompt": graders.claude_protocol.make_scoring_prompt(rubric, schema),
        "schema": graders.claude_core.api_schema(schema), "jev_questions": graders.jev_questions(),
        "channel": "api", "student_output": ["TR", "CC", "LR", "GRA"],
    }


def freeze_json(path, value):
    with exclusive_run_lock(path):
        if path.exists():
            if read_json(path) != value:
                raise ValueError(f"Frozen artifact changed: {path.name}; use a new batch directory")
        else:
            atomic_write_json(path, value)


def prepare(run, config=planner.DEFAULT_CONFIG):
    run = Path(run)
    planner.prepare(run, config)
    plan = planner.load_plan(run)
    freeze_json(run / "scorer_protocol.json", scorer_protocol(plan))
    print(f"Frozen three independent scorers; no API calls made. Run: {run}")


def load_plan(run):
    plan = planner.load_plan(Path(run))
    if read_json(Path(run) / "scorer_protocol.json") != scorer_protocol(plan):
        raise ValueError("Scorer protocol, rubric or implementation changed after prepare")
    return plan


def check_run_plan(run, plan):
    if plan != load_plan(run):
        raise ValueError("Supplied plan differs from frozen batch")


def generation_provenance(run, plan):
    return {"plan_sha256": graders.stable_hash(plan),
            "scorer_protocol_sha256": sha256_file(Path(run) / "scorer_protocol.json")}


def check_options(jobs, limit, retry):
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("--limit must be a positive integer")
    if retry is not None and retry not in jobs:
        raise ValueError(f"Unknown --ack-retry ID: {retry}")


def generate(run, plan, limit=None, retry=None):
    check_run_plan(run, plan)
    jobs = {j["review_id"]: j["request"] for j in plan["jobs"]}
    check_options(jobs, limit, retry)
    settings = plan["generator"]
    client = upper.client_for("qwen", settings)

    def invoke(request):
        response = client.responses.create(**request)
        return {"details": upper.response_details(response), "raw_response": response.model_dump(mode="json")}

    def normalize(rid, response):
        detail = response["details"]
        if detail["technical_problems"] or detail["model"] != settings["model"]:
            raise ValueError(f"Incomplete, wrapped or wrong-model generation: {rid}")
        if not isinstance(detail["essay"], str) or not detail["essay"].strip():
            raise ValueError(f"Empty essay: {rid}")
        return detail

    runtime.run_stage(Path(run) / "generation", jobs, generation_provenance(run, plan),
                      invoke, normalize, limit=limit, retry=retry)


def verified_results(folder, jobs, provenance):
    manifest = read_json(folder / "run_manifest.json")
    if manifest["fingerprint"] != graders.stable_hash({"jobs": jobs, "provenance": provenance}):
        raise ValueError(f"Journal inputs changed: {folder.name}")
    if list(manifest["items"]) != list(jobs):
        raise ValueError("Journal inventory or ordering changed")
    for rid, item in manifest["items"].items():
        for number, attempt in enumerate(item["attempts"], 1):
            request, response = runtime.attempt_paths(folder, rid, number)
            if read_json(request) != jobs[rid] or sha256_file(request) != attempt["request_sha256"]:
                raise ValueError(f"Saved request changed: {rid}/{number}")
            if attempt.get("response_sha256") and sha256_file(response) != attempt["response_sha256"]:
                raise ValueError(f"Saved response changed: {rid}/{number}")
    return runtime.complete_results(folder, jobs)


def neutral_rows(run, plan):
    check_run_plan(run, plan)
    jobs = {j["review_id"]: j for j in plan["jobs"]}
    results = verified_results(Path(run) / "generation", {rid: j["request"] for rid, j in jobs.items()},
                               generation_provenance(run, plan))
    return {rid: {"review_id": rid, "prompt": jobs[rid]["question"], "essay": results[rid]["essay"]}
            for rid in sorted(jobs)}


def scoring_requests(rows, protocol):
    output = {s: {} for s in SCORERS}
    for rid, row in rows.items():
        g, c, j = (protocol["configs"][s] for s in ("grok", "claude", "jev"))
        neutral = json.dumps(row, ensure_ascii=False)
        output["grok"][rid] = {
            "model": g["model"], "reasoning": {"effort": g["reasoning_effort"]},
            "max_output_tokens": g["max_output_tokens"], "store": False,
            "input": [{"role": "developer", "content": protocol["prompt"]}, {"role": "user", "content": neutral}],
            "text": {"format": {"type": "json_schema", "name": "ielts_task2_rating", "strict": True,
                                "schema": protocol["schema"]}},
        }
        output["claude"][rid] = {
            "model": c["model"], "max_tokens": c["max_tokens"], "system": protocol["prompt"],
            "messages": [{"role": "user", "content": neutral}],
            "output_config": {"effort": c["effort"], "format": {"type": "json_schema", "schema": protocol["schema"]}},
        }
        output["jev"][rid] = {"model": j["model"], "state": {"question": row["prompt"], "essay": row["essay"]},
                              "questions": protocol["jev_questions"]}
    return output


def _jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def historical_integrity(run, plan, rows):
    """Local-only overlap checks; reference essays never enter generation/scoring requests."""
    reference, hashes = [], {}
    for name in plan.get("historical_essay_sources", []):
        path = ROOT / name
        hashes[name] = sha256_file(path)
        values = read_csv(path) if path.suffix == ".csv" else read_jsonl(path) if path.suffix == ".jsonl" else read_json(path)
        if isinstance(values, dict):
            values = [values]
        for i, row in enumerate(values):
            if not isinstance(row, dict):
                continue
            text = next((row[k] for k in ("essay", "essay_text", "response", "answer", "sample_answer")
                         if isinstance(row.get(k), str) and row[k].strip()), None)
            if text:
                tokens = re.findall(r"[a-z0-9]+", text.lower())
                if tokens:
                    reference.append((f"{name}#{i + 1}", tuple(tokens), set(zip(*(tokens[n:] for n in range(5))))))
    if plan.get("historical_essay_sources") and not reference:
        raise ValueError("Historical sources supplied but no reference essays could be read")
    flags = {rid: [] for rid in rows}
    for rid, row in rows.items():
        tokens = re.findall(r"[a-z0-9]+", row["essay"].lower())
        grams = set(zip(*(tokens[n:] for n in range(5))))
        for ref, other, other_grams in reference:
            if tuple(tokens) == other:
                flags[rid].append("historical_exact_duplicate:" + ref)
            elif grams and other_grams and len(grams & other_grams) / len(grams | other_grams) >= .70:
                flags[rid].append("historical_near_duplicate:" + ref)
    result = {"neutral_sha256": graders.stable_hash(rows), "flags": flags,
              "reference_source_sha256": hashes, "reference_essay_count": len(reference),
              "public_K_check": "pending: cleaned public training corpus and final split are not yet locked"}
    freeze_json(Path(run) / "integrity_PRIVATE.json", result)
    return result


def prepare_scoring(run, plan):
    run = Path(run)
    rows = neutral_rows(run, plan)
    protocol = read_json(run / "scorer_protocol.json")
    requests = scoring_requests(rows, protocol)
    files = {"scoring_inputs.jsonl": _jsonl(rows.values())}
    files.update({f"{s}_requests.jsonl": _jsonl({"review_id": rid, "request": req} for rid, req in requests[s].items())
                  for s in SCORERS})
    packet = run / "scoring_packet"
    with exclusive_run_lock(packet / "packet_manifest.json"):
        if (packet / "packet_manifest.json").exists():
            load_scoring(run, plan)
        else:
            for name, content in files.items():
                atomic_write_text(packet / name, content)
            atomic_write_json(packet / "packet_manifest.json", {
                "version": 2, "ids": list(rows), "neutral_sha256": graders.stable_hash(rows),
                "plan_sha256": graders.stable_hash(plan), "protocol_sha256": sha256_file(run / "scorer_protocol.json"),
                "files": {name: sha256_file(packet / name) for name in files},
            })
    historical_integrity(run, plan, rows)
    print(f"Frozen {len(rows)} neutral inputs and {3 * len(rows)} independent scorer requests; no API calls made")


def load_scoring(run, plan):
    run = Path(run)
    rows = neutral_rows(run, plan)
    packet = run / "scoring_packet"
    manifest = read_json(packet / "packet_manifest.json")
    names = {"scoring_inputs.jsonl", *(f"{s}_requests.jsonl" for s in SCORERS)}
    if (set(manifest["files"]) != names or manifest["ids"] != list(rows)
            or manifest["plan_sha256"] != graders.stable_hash(plan)
            or manifest["protocol_sha256"] != sha256_file(run / "scorer_protocol.json")
            or manifest["neutral_sha256"] != graders.stable_hash(rows)
            or any(sha256_file(packet / n) != manifest["files"][n] for n in names)
            or read_jsonl(packet / "scoring_inputs.jsonl") != list(rows.values())):
        raise ValueError("Frozen neutral scoring packet changed")
    requests = scoring_requests(rows, read_json(run / "scorer_protocol.json"))
    for s in SCORERS:
        if read_jsonl(packet / f"{s}_requests.jsonl") != [{"review_id": rid, "request": req} for rid, req in requests[s].items()]:
            raise ValueError(f"Frozen {s} requests changed")
    return rows, requests, manifest


def scoring_provenance(run, manifest, scorer):
    return {"packet_sha256": graders.stable_hash(manifest), "scorer": scorer,
            "protocol_sha256": sha256_file(Path(run) / "scorer_protocol.json")}


def score(run, plan, scorer, limit=None, retry=None):
    if scorer not in SCORERS:
        raise ValueError("Choose grok, jev or claude")
    rows, requests, manifest = load_scoring(run, plan)
    check_options(requests[scorer], limit, retry)
    config = read_json(Path(run) / "scorer_protocol.json")["configs"][scorer]
    if scorer == "grok":
        client = upper.client_for("grok", config)

        def invoke(request):
            response = client.responses.create(**request)
            return {"raw_response": response.model_dump(mode="json")}
    else:
        invoke = graders.run_claude if scorer == "claude" else graders.run_jev

    def normalize(rid, response):
        if scorer == "grok":
            label = grok_validation.normalize(rows[rid], "grok", response)
            rating = label["rating"]
            label.update(naturalness=rating["naturalness"]["category"], needs_adjudication=rating["needs_adjudication"],
                         uncertainty_note=rating["uncertainty_note"])
        else:
            if scorer == "claude" and response["model"] != config["model"]:
                raise ValueError("Claude returned a different model")
            label = graders.normalize(scorer, rows[rid], response, config)
        if label["out_of_range"]:
            raise ValueError("Score outside the rubric scale")
        label["provenance"] = {"channel": "api", "effort": config.get("effort", config.get("reasoning_effort")),
                               "packet_sha256": graders.stable_hash(manifest)}
        return label

    runtime.run_stage(Path(run) / scorer, requests[scorer], scoring_provenance(run, manifest, scorer),
                      invoke, normalize, limit=limit, retry=retry)


def review_inputs(run, plan):
    rows, requests, manifest = load_scoring(run, plan)
    historical_integrity(run, plan, rows)
    labels = {s: verified_results(Path(run) / s, requests[s], scoring_provenance(run, manifest, s)) for s in SCORERS}
    return rows, labels


def status(run, plan):
    check_run_plan(run, plan)
    result = {"planned_essays": len(plan["jobs"]), "pairs": len({j["pair_id"] for j in plan["jobs"]}), "stages": {}}
    for stage in ("generation", *SCORERS):
        path = Path(run) / stage / "run_manifest.json"
        result["stages"][stage] = dict(Counter(x["status"] for x in read_json(path)["items"].values())) if path.exists() else {"not_started": len(plan["jobs"])}
    print(json.dumps(result, indent=2))
    return result


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Use a positive integer")
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Freeze batch and scorer protocol offline")
    p.add_argument("--config", type=Path, default=planner.DEFAULT_CONFIG)
    for name in ("status", "prepare-scoring", "screen"):
        sub.add_parser(name)
    for name in ("generate", "score"):
        p = sub.add_parser(name)
        if name == "score":
            p.add_argument("--scorer", choices=SCORERS, required=True)
        p.add_argument("--live", action="store_true", required=True)
        p.add_argument("--limit", type=positive_int)
        p.add_argument("--ack-retry")
    p = sub.add_parser("audit")
    p.add_argument("--screen", type=Path, required=True)
    p = sub.add_parser("summarize")
    p.add_argument("--examiner", type=Path, required=True)
    p.add_argument("--reviewer", required=True)
    p.add_argument("--review-date", required=True)
    p.add_argument("--assistance", required=True)
    p.add_argument("--locked-before-unblinding", action="store_true", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            prepare(args.run, args.config)
            return
        plan = load_plan(args.run)
        if args.command in {"generate", "score"}:
            load_project_environment()
            if args.command == "generate":
                generate(args.run, plan, args.limit, args.ack_retry)
            else:
                score(args.run, plan, args.scorer, args.limit, args.ack_retry)
        elif args.command == "status":
            status(args.run, plan)
        elif args.command == "prepare-scoring":
            prepare_scoring(args.run, plan)
        elif args.command == "screen":
            review.write_screen(args.run, neutral_rows(args.run, plan))
        else:
            rows, labels = review_inputs(args.run, plan)
            if args.command == "audit":
                review.write_audit(args.run, plan, rows, labels, args.screen)
            else:
                review.summarize(args.run, plan, rows, labels, args.examiner, {
                    "reviewer": args.reviewer, "review_date": args.review_date, "assistance": args.assistance,
                    "locked_before_seeing_mapping_and_model_scores": args.locked_before_unblinding,
                })
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        parser.exit(1, f"Mass production stopped: {exc}\n")


if __name__ == "__main__":
    main()
