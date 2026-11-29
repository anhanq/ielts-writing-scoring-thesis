#!/usr/bin/env python3
"""Independent, neutral GPT scoring of LP001–LP012; paid calls require --live.

The scorer never reads generation plans, profiles, targets or examiner scores.
Same-family generation/scoring makes these diagnostic model labels, not gold.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared import environment, file_io, run_state
from scripts.synthetic_generation import compare_three_graders as graders
from scripts.synthetic_generation import generate_upper_band_model_comparison as provider
from scripts.synthetic_generation import mass_pilot_runtime as runtime

SOURCE = ROOT / "experiments/low_band_prompt_polish/v1/runs/run_01/examiner_packet/essays.jsonl"
DEFAULT_RUN = SOURCE.parent.parent / "gpt_scoring_v1"
MODEL_SNAPSHOT = ROOT / "experiments/upper_band_generator_comparison/v1/runtime_config.json"
IDS = tuple(f"LP{i:03d}" for i in range(1, 13))
VERSION = "lp12_independent_gpt_high_scoring_v1"
MODEL = "gpt-6.1-sol"
FILES = ("scoring_inputs.jsonl", "scoring_prompt.txt", "scoring_schema.json", "scoring_requests.jsonl")
read_json = file_io.read_json
digest = graders.stable_hash


def json_text(value):
    return json.dumps(value, indent=2, ensure_ascii=False) + "\n"


def code_hashes():
    paths = {Path(__file__), Path(environment.__file__), Path(file_io.__file__), Path(run_state.__file__),
             Path(graders.__file__), Path(graders.claude_core.__file__), Path(graders.claude_protocol.__file__),
             Path(graders.rubric_helper.__file__), Path(provider.__file__), Path(runtime.__file__)}
    return {str(p.relative_to(ROOT)): file_io.sha256_file(p) for p in sorted(paths)}


def source_rows(source):
    rows = graders.read_jsonl(source)
    if len(rows) != 12 or [r.get("review_id") for r in rows] != list(IDS):
        raise ValueError("Expected twelve ordered LP001-LP012 responses")
    if any(set(r) != {"review_id", "prompt", "essay"} or
           any(not isinstance(r[k], str) or not r[k].strip() for k in ("prompt", "essay")) for r in rows):
        raise ValueError("Only neutral ID, question and essay are allowed")
    if len({r["essay"] for r in rows}) != 12:
        raise ValueError("Duplicate essay text; inspect before scoring")
    return rows


def components():
    rubric, rubric_hash = graders.rubric_helper.load_rubric()
    schema = graders.claude_protocol.expected_schema()
    schema["properties"]["review_id"]["enum"] = list(IDS)
    prompt = graders.claude_protocol.make_scoring_prompt(rubric, schema)
    config = read_json(MODEL_SNAPSHOT)["providers"]["gpt"]
    if config["model"] != MODEL or config["reasoning_effort"] != "high":
        raise ValueError("Expected the agreed GPT high model snapshot")
    config = {**config, "max_output_tokens": 16384, "timeout_seconds": 300, "sdk_max_retries": 0,
              "default_estimated_budget_usd": 5.0}
    return prompt, schema, config, rubric_hash


def requests_for(rows, prompt, schema, config):
    return {r["review_id"]: {"model": MODEL, "reasoning": {"effort": "high"},
        "max_output_tokens": config["max_output_tokens"], "store": False,
        "input": [{"role": "developer", "content": prompt},
                  {"role": "user", "content": json.dumps(r, ensure_ascii=False)}],
        "text": {"format": {"type": "json_schema", "name": "ielts_task2_rating", "strict": True,
                             "schema": schema}}} for r in rows}


def prepare(run=DEFAULT_RUN, source=SOURCE):
    run, source = Path(run).resolve(), Path(source).resolve()
    rows = source_rows(source)
    prompt, schema, config, rubric_hash = components()
    requests = requests_for(rows, prompt, schema, config)
    packet = run / "neutral_packet"
    path = packet / "packet_manifest.json"
    texts = {"scoring_inputs.jsonl": "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows),
             "scoring_prompt.txt": prompt, "scoring_schema.json": json_text(schema),
             "scoring_requests.jsonl": "".join(json.dumps({"review_id": rid, "request": req}, ensure_ascii=False)+"\n"
                                               for rid, req in requests.items())}
    with run_state.exclusive_run_lock(run/"operation.json"):
        if path.exists():
            saved = load_packet(run)
            if saved["manifest"]["source_path"] != str(source):
                raise ValueError("Prepared source differs; use another run")
        else:
            if any((packet/n).exists() for n in FILES) or (run/"gpt/run_manifest.json").exists():
                raise ValueError("Unregistered preparation or scoring files exist")
            for name, body in texts.items():
                file_io.atomic_write_text(packet/name, body)
            file_io.atomic_write_json(path, {"version": VERSION, "ids": list(IDS), "source_path": str(source),
                "source_sha256": file_io.sha256_file(source), "config": config,
                "rubric_sha256": rubric_hash, "model_snapshot_sha256": file_io.sha256_file(MODEL_SNAPSHOT),
                "code_sha256": code_hashes(), "files": {n: file_io.sha256_file(packet/n) for n in FILES},
                "prepared_at_utc": provider.utc_now(),
                "label_status": "diagnostic_same_family_scores_pending_blind_examiner_validation"})
    load_packet(run)
    print(f"Prepared 12 independent GPT/high requests. No API calls made. {run}")


def load_packet(run=DEFAULT_RUN):
    run = Path(run)
    packet = run/"neutral_packet"
    manifest = read_json(packet/"packet_manifest.json")
    if (manifest["version"] != VERSION or manifest["ids"] != list(IDS)
            or manifest["code_sha256"] != code_hashes() or set(manifest["files"]) != set(FILES)):
        raise ValueError("Frozen scoring inventory or implementation changed")
    for name, expected in manifest["files"].items():
        if file_io.sha256_file(packet/name) != expected:
            raise ValueError("Frozen scoring artifact changed: " + name)
    source = Path(manifest["source_path"])
    if file_io.sha256_file(source) != manifest["source_sha256"]:
        raise ValueError("Neutral source text changed")
    rows = source_rows(packet/"scoring_inputs.jsonl")
    if rows != source_rows(source):
        raise ValueError("Scoring inputs differ from exported essays")
    prompt, schema, config, rubric_hash = components()
    if (manifest["config"] != config or manifest["rubric_sha256"] != rubric_hash
            or manifest["model_snapshot_sha256"] != file_io.sha256_file(MODEL_SNAPSHOT)
            or (packet/"scoring_prompt.txt").read_text() != prompt
            or read_json(packet/"scoring_schema.json") != schema):
        raise ValueError("Frozen rubric, schema or settings changed")
    requests = requests_for(rows, prompt, schema, config)
    if graders.read_jsonl(packet/"scoring_requests.jsonl") != [{"review_id": k, "request": v} for k, v in requests.items()]:
        raise ValueError("Scoring requests changed")
    return {"rows": rows, "requests": requests, "config": config, "manifest": manifest}


def normalize(row, response):
    raw = response.get("raw_response")
    if (not isinstance(raw, dict) or raw.get("model") != MODEL or raw.get("status") != "completed"
            or raw.get("error") or not isinstance(raw.get("output"), list)):
        raise ValueError("Wrong model, incomplete or malformed response")
    if any(not isinstance(item, dict) for item in raw["output"]):
        raise ValueError("Malformed response output item")
    messages = [item for item in raw["output"] if item.get("type") == "message"]
    if any(not isinstance(item.get("content"), list) for item in messages):
        raise ValueError("Malformed message content")
    parts = [part for item in messages for part in item["content"]]
    if len(parts) != 1 or not isinstance(parts[0], dict) or parts[0].get("type") != "output_text":
        raise ValueError("Expected exactly one structured text reply, without refusal")
    value = graders.claude_core.strict_json(parts[0]["text"])
    graders.claude_protocol.validate_label(value, row["review_id"], row["essay"])
    scores = {c: float(value["criteria"][c]["band"]) for c in graders.CRITERIA}
    mean, rounded = graders.claude_core.task2_scores(scores)
    return {"review_id": row["review_id"], "scorer": "gpt", "model": MODEL, "reasoning_effort": "high",
            "channel": "api", "input_sha256": digest(row), "scores": scores, "task2_mean_raw": mean,
            "task2_overall_provisional": rounded, "naturalness": value["naturalness"]["category"],
            "needs_adjudication": value["needs_adjudication"], "uncertainty_note": value["uncertainty_note"],
            "rating": value, "response_id": raw.get("id"), "usage": raw.get("usage"),
            "label_status": "diagnostic_same_family_scores_pending_blind_examiner_validation"}


def provenance(packet):
    return {"packet_sha256": digest(packet["manifest"]), "version": VERSION}


def attempt_cost(attempt, response_path, request, config):
    reservation = provider.reserve_cost(request, config)
    if attempt.get("response_sha256"):
        raw = read_json(response_path).get("raw_response", {})
        usage = raw.get("usage") if isinstance(raw, dict) else None
        if isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0 for k in ("input_tokens", "output_tokens")):
            return provider.usage_cost(usage, config, reservation)
    return reservation


def verify(run=DEFAULT_RUN, packet=None):
    run = Path(run)
    current = load_packet(run)
    if packet is not None and packet != current:
        raise ValueError("Supplied packet differs from frozen inputs")
    packet = current
    folder = run/"gpt"
    path = folder/"run_manifest.json"
    if not path.exists():
        if list((folder/"attempts").glob("*.json")) or list((folder/"results").glob("*.json")):
            raise ValueError("Orphan scoring files without journal")
        return {}, None, 0.0
    journal = read_json(path)
    if (journal["fingerprint"] != digest({"jobs": packet["requests"], "provenance": provenance(packet)})
            or journal["provenance"] != provenance(packet) or list(journal["items"]) != list(IDS)):
        raise ValueError("Scoring journal does not match frozen requests")
    rows = {r["review_id"]: r for r in packet["rows"]}
    expected_files, labels, spent = set(), {}, 0.0
    for rid, item in journal["items"].items():
        if (item["status"] not in {"pending", "in_flight", "api_error", "invalid_response", "complete"}
                or len(item["attempts"]) > 3 or bool(item["attempts"]) == (item["status"] == "pending")):
            raise ValueError("Invalid attempt state: " + rid)
        for number, attempt in enumerate(item["attempts"], 1):
            req, res = runtime.attempt_paths(folder, rid, number)
            expected_files.add(req)
            if file_io.sha256_file(req) != attempt["request_sha256"] or read_json(req) != packet["requests"][rid]:
                raise ValueError("Request changed: " + rid)
            if attempt.get("response_sha256"):
                if file_io.sha256_file(res) != attempt["response_sha256"]:
                    raise ValueError("Response changed: " + rid)
                expected_files.add(res)
            elif res.exists() and item["status"] == "in_flight" and number == len(item["attempts"]):
                expected_files.add(res)
            spent += attempt_cost(attempt, res, packet["requests"][rid], packet["config"])
        if item["status"] == "complete":
            result = folder/"results"/f"{rid}.json"
            _, res = runtime.attempt_paths(folder, rid, len(item["attempts"]))
            if file_io.sha256_file(result) != item["result_sha256"] or read_json(result) != normalize(rows[rid], read_json(res)):
                raise ValueError("Saved result cannot be reproduced: " + rid)
            labels[rid] = read_json(result)
    if set((folder/"attempts").glob("*.json")) != expected_files:
        raise ValueError("Unregistered or missing attempt files")
    if set(p.stem for p in (folder/"results").glob("*.json")) != set(labels):
        raise ValueError("Unregistered result files")
    return labels, journal, round(spent, 8)


def score(run=DEFAULT_RUN, *, limit=None, retry=None, budget_usd=5.0):
    run = Path(run)
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("--limit must be a positive integer")
    if retry is not None and retry not in IDS:
        raise ValueError("Unknown retry ID")
    if (isinstance(budget_usd, bool) or not isinstance(budget_usd, (int, float))
            or not math.isfinite(budget_usd) or budget_usd <= 0):
        raise ValueError("Budget must be finite and positive")
    packet = load_packet(run)
    with run_state.exclusive_run_lock(run/"operation.json"):
        with run_state.exclusive_run_lock(run/"gpt/run_manifest.json"):
            labels, journal, spent = verify(run, packet)
            folder, path = run/"gpt", run/"gpt/run_manifest.json"
            rows = {r["review_id"]: r for r in packet["rows"]}
            if journal is None:
                journal = {"fingerprint": digest({"jobs": packet["requests"], "provenance": provenance(packet)}),
                           "provenance": provenance(packet), "created_at": provider.utc_now(),
                           "items": {rid: {"status": "pending", "attempts": []} for rid in IDS}}
            for rid, item in journal["items"].items():
                if item["status"] == "in_flight":
                    _, res = runtime.attempt_paths(folder, rid, len(item["attempts"]))
                    if res.exists():
                        runtime.save_result(path, journal, rid, res, lambda k, v: normalize(rows[k], v))
            blocked = [rid for rid, item in journal["items"].items() if item["status"] not in {"pending", "complete"}]
            if (retry and retry not in blocked) or any(rid != retry for rid in blocked):
                raise ValueError(f"Unresolved attempts: {blocked}. Inspect before --ack-retry ID")
            if all(x["status"] == "complete" for x in journal["items"].values()):
                print("GPT 12/12 complete; no API calls needed")
                return
            if path.exists():
                _, _, spent = verify(run, packet)
            calls, client = 0, None
            order = ([retry] if retry else []) + [rid for rid in IDS if rid != retry]
            for rid in order:
                item = journal["items"][rid]
                if item["status"] == "complete":
                    continue
                if limit is not None and calls >= limit:
                    break
                number = len(item["attempts"])+1
                if number > 3:
                    raise ValueError(f"{rid}: three technical attempts already recorded")
                request = packet["requests"][rid]
                reservation = provider.reserve_cost(request, packet["config"])
                if spent+reservation > budget_usd:
                    print(f"Estimated budget guard paused before {rid}; accounted ${spent:.4f}.")
                    break
                if client is None:
                    environment.load_project_environment()
                    client = provider.client_for("gpt", packet["config"])
                req, res = runtime.attempt_paths(folder, rid, number)
                if req.exists() or res.exists():
                    raise ValueError("Unregistered attempt file: " + rid)
                file_io.atomic_write_json(req, request)
                item["attempts"].append({"at": provider.utc_now(), "request_sha256": file_io.sha256_file(req),
                                         "retry_acknowledged": retry == rid})
                item["status"] = "in_flight"
                file_io.atomic_write_json(path, journal)
                calls += 1
                spent += reservation
                print(f"GPT {rid}, attempt {number}", flush=True)
                try:
                    result = client.responses.create(**request)
                    envelope = {"raw_response": result.model_dump(mode="json")}
                    file_io.atomic_write_json(res, envelope)
                except Exception as exc:
                    item["status"] = "api_error"
                    item["attempts"][-1].update(error_type=type(exc).__name__, http_status=getattr(exc, "status_code", None))
                    file_io.atomic_write_json(path, journal)
                    raise RuntimeError(f"{rid}: {type(exc).__name__}; inspect before --ack-retry") from None
                runtime.save_result(path, journal, rid, res, lambda k, v: normalize(rows[k], v))
                spent += attempt_cost(item["attempts"][-1], res, request, packet["config"])-reservation
                if item["status"] != "complete":
                    raise RuntimeError(f"{rid}: invalid response; inspect before --ack-retry")
                print(f"Saved {rid}; estimated accounting ${spent:.4f}", flush=True)
    status(run)


def status(run=DEFAULT_RUN):
    labels, journal, spent = verify(run)
    report = {"complete": len(labels), "planned": 12, "remaining": 12-len(labels),
              "attempts": sum(len(x["attempts"]) for x in journal["items"].values()) if journal else 0,
              "estimated_spend_usd": spent, "model": MODEL, "effort": "high",
              "unresolved_ids": [k for k, v in journal["items"].items() if v["status"] not in {"pending", "complete"}] if journal else []}
    print(json_text(report))
    return report


def export(run=DEFAULT_RUN):
    run = Path(run)
    labels, journal, spent = verify(run)
    if not labels:
        raise ValueError("No completed scores to export")
    records = [{"review_id": rid, **label["scores"], "mean": label["task2_mean_raw"],
                "naturalness": label["naturalness"], "needs_adjudication": label["needs_adjudication"],
                "uncertainty_note": label["uncertainty_note"]} for rid, label in sorted(labels.items())]
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    lines = ["# Independent GPT ratings for LP001 to LP012", "", "Researcher only. Do not send these scores to the examiner before the final blind review lock.", "",
             "GPT also generated these essays. These same-family model scores are diagnostic, not examiner gold labels. "
             "No generation target, profile, condition or other scorer output was supplied. Model: gpt-6.1-sol; reasoning high. "
             "The inherited model naturalness scale uses Clearly forced; the human form uses Forced. Raw categories remain separate.", "",
             f"Completed {len(labels)}/12. Estimated accounting ${spent:.4f} using the inherited price snapshot; not an invoice.", "",
             "| ID | TR | CC | LR | GRA | Raw mean | Naturalness | Adjudication |", "|---|---:|---:|---:|---:|---:|---|---|"]
    for r in records:
        lines.append(f"| {r['review_id']} | " + " | ".join(f"{r[k]:g}" for k in graders.CRITERIA) +
                     f" | {r['mean']:.3f} | {r['naturalness']} | {r['needs_adjudication']} |")
    for rid, label in sorted(labels.items()):
        lines += ["", f"## {rid}", ""]
        for criterion in graders.CRITERIA:
            item = label["rating"]["criteria"][criterion]
            lines += [f"**{criterion} {item['band']:g}:** {item['rationale']}", "",
                      "Evidence: " + "; ".join(json.dumps(q, ensure_ascii=False) for q in item["evidence"]), ""]
        lines += ["Naturalness: " + label["rating"]["naturalness"]["rationale"], ""]
    out = run/"exports_PRIVATE"
    file_io.atomic_write_text(out/"scores.csv", handle.getvalue())
    file_io.atomic_write_text(out/"labels.jsonl", "".join(json.dumps(labels[rid], ensure_ascii=False)+"\n" for rid in sorted(labels)))
    file_io.atomic_write_text(out/"GPT_Ratings_EN.md", "\n".join(lines))
    file_io.atomic_write_json(out/"summary.json", {"completed": len(labels), "planned": 12, "partial": len(labels) != 12,
        "missing_ids": [rid for rid in IDS if rid not in labels], "estimated_spend_usd": spent,
        "naturalness_counts": dict(Counter(r["naturalness"] for r in records)),
        "adjudication_ids": [r["review_id"] for r in records if r["needs_adjudication"]],
        "label_status": "diagnostic_same_family_scores_pending_blind_examiner_validation"})
    print(f"Exported {len(labels)}/12 model ratings to {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--source", type=Path, default=SOURCE)
    live = sub.add_parser("score")
    live.add_argument("--live", action="store_true")
    live.add_argument("--limit", type=int)
    live.add_argument("--ack-retry")
    live.add_argument("--budget-usd", type=float, default=5.0)
    sub.add_parser("status")
    sub.add_parser("export")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            prepare(args.run, args.source)
        elif args.command == "status":
            status(args.run)
        elif args.command == "export":
            export(args.run)
        else:
            if not args.live:
                raise ValueError("Scoring requires explicit --live; no API calls made")
            score(args.run, limit=args.limit, retry=args.ack_retry, budget_usd=args.budget_usd)
    except KeyboardInterrupt:
        print("Interrupted; inspect status before continuing. No automatic retry.", file=sys.stderr)
        return 130
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        print(f"GPT scoring stopped: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
