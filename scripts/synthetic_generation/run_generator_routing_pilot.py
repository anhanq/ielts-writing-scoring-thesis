#!/usr/bin/env python3
"""Prepare, generate and blind the 30-essay routing pilot. Paid calls require --live."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import csv
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.file_io import atomic_write_json, atomic_write_text, read_csv, read_json, sha256_file
from scripts.shared.run_state import exclusive_run_lock
from scripts.synthetic_generation import generate_descriptor_extremes_pilot as descriptor
from scripts.synthetic_generation import generate_profile_qualification_pool as profile
from scripts.synthetic_generation import generate_upper_band_model_comparison as upper
from scripts.synthetic_generation import mass_pilot_runtime as runtime

STUDY = ROOT / "experiments/generator_routing_pilot/v1"
DEFAULT_RUN = STUDY / "runs/run_01"
digest = upper.canonical_digest
DONORS = {"GRQ01": "OQ_2", "GRQ02": "OQ_6", "GRQ03": "OQ_20"}
EXPECTED_MODELS = {"gpt": ("gpt-6.1-sol", "high", 8192),
                   "grok": ("grok-4.7", "high", 8192),
                   "qwen": ("qwen3.8-max-0902", "xhigh", 16384)}
SCORE_FIELDS = ["review_id", "TR", "CC", "LR", "GRA", "naturalness", "score_confidence",
                "naturalness_confidence", "integrity", "decision", "notes"]


def _relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def _source_hashes(bundles, extra):
    paths = set(extra)
    for bundle in bundles:
        paths.add(bundle["config_path"])
        paths.update(ROOT / ref["path"] for ref in bundle["config"]["frozen_artifacts"].values())
        for value in bundle["documents"].values():
            if isinstance(value, dict):
                paths.update(ROOT / name for name in value.get("source_sha256", {}))
    return {_relative(p): sha256_file(p) for p in sorted(paths)}


def _code_hashes():
    paths = {Path(__file__), *(Path(m.__file__) for m in
              (descriptor, profile, profile.gen, profile.common, upper, runtime))}
    paths.update(ROOT / "scripts/shared" / name for name in
                 ("file_io.py", "environment.py", "run_state.py"))
    paths.add(ROOT / "scripts/synthetic_generation/compare_three_graders.py")
    return {_relative(p): sha256_file(p) for p in sorted(paths)}


def build_plan():
    """Assemble inherited text offline; no credentials, clients or network calls."""
    design = read_json(STUDY / "design.json")
    questions = read_json(STUDY / "questions.json")
    screening = read_json(STUDY / "question_screening_PRIVATE.json")
    settings = read_json(STUDY / "runtime_config.json")
    source = ROOT / questions["source_file"]
    originals = {x["id"]: x for x in read_csv(source)}
    if (sha256_file(source) != questions["source_file_sha256"]
            or sha256_file(ROOT / questions["metadata_snapshot_file"]) != questions["metadata_snapshot_sha256"]
            or sha256_file(STUDY / "questions.json") != screening["questions_sha256"]):
        raise ValueError("Question source or screening hashes changed")
    for inventory in screening["inventory"]:
        if sha256_file(ROOT / inventory["path"]) != inventory["sha256"]:
            raise ValueError("Question-screening reference changed: " + inventory["path"])
    qs = questions["records"]
    if ([q["question_id"] for q in qs] != list(DONORS)
            or [q["source_prompt_id"] for q in qs] != ["OQ_1", "OQ_32", "OQ_34"]):
        raise ValueError("Expected the three selected source-file questions")
    for q in qs:
        original = originals[q["source_prompt_id"]]
        if (q["prompt_text"] != original["question"] or q["source_label"] != original["source"]
                or q["source_url"] != original["link"]):
            raise ValueError("Question must be copied verbatim from the supplied CSV")
    expected_cells = [(3.0, ["gpt", "qwen"], "gpt"), (4.0, ["gpt", "qwen"], "gpt"),
                      (4.5, ["gpt", "grok", "qwen"], "grok"),
                      (5.5, ["gpt", "grok", "qwen"], "gpt")]
    if ([(x["target"], x["models"], x["primary_policy_model"]) for x in design["cells"]] != expected_cells
            or design["draws_per_question_target_model"] != 1
            or design["planned_generation_calls"] != 30
            or settings["max_attempts_per_item"] != 3
            or settings["focal_donors"] != DONORS):
        raise ValueError("Routing allocation, focal donors or retry policy changed")
    inherited = read_json(ROOT / design["model_settings_reference"])["providers"]
    providers = copy.deepcopy(inherited)
    for name, expected in EXPECTED_MODELS.items():
        model = providers[name]
        if (model["model"], model["reasoning_effort"], model["max_output_tokens"]) != expected:
            raise ValueError("Provider model/settings differ from the agreed comparison")
        if design["models"][name] != {k: model[k] for k in ("model", "reasoning_effort", "max_output_tokens")}:
            raise ValueError("Design and inherited provider settings disagree")
    db, pb = descriptor.load_bundle(), profile.load_bundle()
    labels = profile.gen.load_level_labels(profile.CONFIG.parent / "feature_levels.csv")
    jobs = []
    for q in qs:
        donor = DONORS[q["question_id"]]
        if design["focal_error_assignment_by_question"][q["question_id"]] != f"use existing frozen focal assignment of {donor}":
            raise ValueError("Design focal assignment differs from runtime configuration")
        for cell in design["cells"]:
            target = cell["target"]
            if target == 3:
                messages = descriptor.assemble_request(
                    {"prompt_text": q["prompt_text"]}, db["profiles"]["DD_B3"],
                    db["documents"]["prompt_components.json"])["input"]
                origin = {"descriptor_profile_id": "DD_B3", "focal_donor": None}
            else:
                card = next(c for c in pb["cards"].values()
                            if c["prompt_id"] == donor and c["desired_overall_band"] == target)
                messages = profile.assemble_request({**card, "prompt_text": q["prompt_text"]},
                                                     pb["documents"]["prompt_components.json"], labels)["input"]
                origin = {"source_card_id": card["card_id"], "source_profile_record_id": card["source_profile_record_id"],
                          "focal_donor": donor, "error_profile_id": card["error_profile_id"]}
            for provider in cell["models"]:
                request = upper.provider_request(provider, copy.deepcopy(messages), {"providers": providers})
                role = ("qwen_comparator" if provider == "qwen" else
                        "primary_policy" if provider == cell["primary_policy_model"] else "auxiliary")
                jobs.append({"provider": provider, "target": target, "question_id": q["question_id"],
                             "source_prompt_id": q["source_prompt_id"], "question": q["prompt_text"],
                             "pair_id": f"{q['question_id']}_T{target:g}", "draw": 1, "recipe": cell["recipe"],
                             "policy_role": role, "origin": origin, "request": request,
                             "request_sha256": digest(request), "messages_sha256": digest(messages)})
    # IDs follow an independently shuffled review order, not request/target/provider order.
    rng = random.Random(settings["review_seed"])
    for _ in range(1000):
        rng.shuffle(jobs)
        if all(a["pair_id"] != b["pair_id"] for a, b in zip(jobs, jobs[1:])):
            break
    else:
        raise ValueError("Could not separate matched essays in the review order")
    for i, job in enumerate(jobs, 1):
        job["review_id"] = f"R{i:03d}"
    random.Random(settings["execution_seed"]).shuffle(jobs)
    if (Counter(j["provider"] for j in jobs) != {"gpt": 12, "grok": 6, "qwen": 12}
            or Counter(j["policy_role"] for j in jobs) != {"primary_policy": 12, "qwen_comparator": 12, "auxiliary": 6}):
        raise ValueError("Expected 30 responses and 12 matched primary comparisons")
    grouped = defaultdict(list)
    for j in jobs:
        grouped[j["pair_id"]].append(j)
    if len(grouped) != 12 or any(len({j["messages_sha256"] for j in group}) != 1 for group in grouped.values()):
        raise ValueError("Paired model inputs differ")
    extra = {STUDY / name for name in ("design.json", "questions.json", "question_screening_PRIVATE.json",
                                      "runtime_config.json", "DESIGN_EN.md", "QUESTION_PROVENANCE_EN.md")}
    extra.update((source, ROOT / questions["metadata_snapshot_file"], ROOT / design["model_settings_reference"]))
    extra.update(ROOT / x["path"] for x in screening["inventory"])
    extra.add(ROOT / screening["previous_generator_comparison"]["mapping_path"])
    return {"study_id": "generator_routing_pilot_v1", "design": design, "settings": settings,
            "providers": providers, "jobs": jobs, "source_sha256": _source_hashes((db, pb), extra),
            "code_sha256": _code_hashes()}


def _freeze_files(folder, files, manifest_name):
    """Idempotent artifacts: never overwrite differing files or filled templates."""
    path = folder / manifest_name
    if path.exists():
        saved = read_json(path)
        if set(saved["files"]) != set(files):
            raise ValueError("Frozen artifact inventory changed")
        for name, text in files.items():
            target = folder / name
            if not target.is_file() or sha256_file(target) != saved["files"][name] or target.read_bytes() != text.encode("utf-8"):
                raise ValueError(f"Frozen artifact changed: {name}. Keep completed review forms in a separate folder.")
        return
    for name, text in files.items():
        target = folder / name
        if target.exists() and target.read_bytes() != text.encode("utf-8"):
            raise ValueError("Existing artifact differs: " + str(target))
        if not target.exists():
            atomic_write_text(target, text)
    atomic_write_json(path, {"created_at": upper.utc_now(),
                             "files": {n: sha256_file(folder / n) for n in files}})


def _json(value):
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def prepare(run=DEFAULT_RUN):
    run = Path(run)
    plan = build_plan()
    with exclusive_run_lock(run / "prepare_manifest.json"):
        if not (run / "prepare_manifest.json").exists() and (run / "generation").exists():
            raise ValueError("Generation exists without a frozen preparation manifest")
        checks = {"responses": 30, "primary_pairs": 12, "verbatim_source_questions": 3,
                  "same_messages_within_each_pair": True,
                  "generation_order": [j["review_id"] for j in plan["jobs"]],
                  "review_order": sorted(j["review_id"] for j in plan["jobs"]),
                  "request_sha256": {j["review_id"]: j["request_sha256"] for j in plan["jobs"]}}
        archive = ["# Private generation requests", "", "Do not send this file to the examiner.", ""]
        for j in plan["jobs"]:
            archive += [f"## {j['review_id']} | {j['provider']} | target {j['target']:g}", "",
                        "```json", json.dumps(j["request"], ensure_ascii=False, indent=2), "```", ""]
        _freeze_files(run, {"plan_PRIVATE.json": _json(plan), "request_checks.json": _json(checks),
                            "prompts_PRIVATE_EN.md": "\n".join(archive)}, "prepare_manifest.json")
    print(f"Prepared 30 responses (GPT 12, Grok 6, Qwen 12). No API calls made.\n{run}")
    return plan


def load_plan(run=DEFAULT_RUN):
    run = Path(run)
    manifest = read_json(run / "prepare_manifest.json")
    for name, expected in manifest["files"].items():
        if sha256_file(run / name) != expected:
            raise ValueError("Frozen preparation changed: " + name)
    plan = read_json(run / "plan_PRIVATE.json")
    for field in ("source_sha256", "code_sha256"):
        for name, expected in plan[field].items():
            if sha256_file(ROOT / name) != expected:
                raise ValueError("Frozen source/code changed: " + name)
    if plan != build_plan():
        raise ValueError("Frozen plan differs from canonical request assembly")
    return plan


def _jobs(plan):
    return {j["review_id"]: j["request"] for j in plan["jobs"]}


def _provenance(plan):
    return {"plan_sha256": digest(plan), "study_id": plan["study_id"]}


def _normalize(job, envelope, settings):
    """Validate transport and provenance, never essay quality or length."""
    raw, detail = envelope["raw_response"], envelope["details"]
    if not isinstance(raw, dict) or not isinstance(detail, dict) or not isinstance(raw.get("output"), list):
        raise ValueError("Malformed response envelope")
    if raw.get("status") != "completed" or raw.get("error"):
        raise ValueError("Incomplete or failed provider response")
    if raw.get("model") != job["request"]["model"]:
        raise ValueError("Returned model differs from the frozen requested model")
    if any(not isinstance(o, dict) or (o.get("type") == "message" and not isinstance(o.get("content"), list))
           for o in raw["output"]):
        raise ValueError("Malformed provider output blocks")
    blocks = [c for o in raw.get("output", []) if o.get("type") == "message"
              for c in o.get("content", [])]
    if any(not isinstance(c, dict) for c in blocks):
        raise ValueError("Malformed message content")
    if any(c.get("type") == "refusal" for c in blocks):
        raise ValueError("Provider refusal instead of essay")
    text = "".join(c["text"] for c in blocks if c.get("type") == "output_text").strip()
    if not text or upper.TECHNICAL_WRAPPER.search(text) or detail.get("technical_problems"):
        raise ValueError("Empty, incomplete or assistant-wrapped response")
    expected = {"id": raw.get("id"), "model": raw["model"], "status": raw["status"],
                "usage": raw.get("usage"), "essay": text, "essay_sha256": upper.digest_text(text),
                "word_count": len(text.split()),
                "paragraph_count": len([p for p in re.split(r"\n\s*\n", text) if p.strip()])}
    if any(detail.get(k) != value for k, value in expected.items()):
        raise ValueError("Normalized details disagree with saved raw response")
    return {**expected, "technical_problems": [], "request_sha256": job["request_sha256"],
            "estimated_cost_usd": upper.usage_cost(raw.get("usage"), settings,
                                                   upper.reserve_cost(job["request"], settings))}


def verify(run, plan=None):
    """Read-only verification includes failed attempts and re-derived final results."""
    run = Path(run)
    current = load_plan(run)
    if plan is not None and plan != current:
        raise ValueError("Supplied plan differs from frozen run")
    plan = current
    packet = run / "examiner_packet" / "packet_manifest.json"
    if packet.exists():
        for name, expected in read_json(packet)["files"].items():
            if sha256_file(packet.parent / name) != expected:
                raise ValueError("Frozen examiner packet changed: " + name)
    folder = run / "generation"
    path = folder / "run_manifest.json"
    if not path.exists():
        return {"completed": 0, "planned": 30, "attempts": 0, "estimated_spend_usd": 0.0,
                "statuses": {"not_started": 30}}
    manifest = read_json(path)
    jobs = {j["review_id"]: j for j in plan["jobs"]}
    if (manifest["fingerprint"] != runtime.stable_hash({"jobs": _jobs(plan), "provenance": _provenance(plan)})
            or list(manifest["items"]) != list(jobs)):
        raise ValueError("Journal inventory, inputs or provenance changed")
    spent, expected_paths = 0.0, set()
    statuses = {"pending", "in_flight", "api_error", "invalid_response", "complete"}
    for rid, item in manifest["items"].items():
        job = jobs[rid]
        if item["status"] not in statuses or len(item["attempts"]) > 3:
            raise ValueError("Invalid journal state: " + rid)
        if bool(item["attempts"]) == (item["status"] == "pending"):
            raise ValueError("Inconsistent pending/attempt state: " + rid)
        settings = plan["providers"][job["provider"]]
        for n, attempt in enumerate(item["attempts"], 1):
            request, response = runtime.attempt_paths(folder, rid, n)
            expected_paths.add(request)
            if sha256_file(request) != attempt["request_sha256"] or read_json(request) != job["request"]:
                raise ValueError(f"Saved request changed: {rid}/{n}")
            reservation = upper.reserve_cost(job["request"], settings)
            if attempt.get("response_sha256"):
                if sha256_file(response) != attempt["response_sha256"]:
                    raise ValueError(f"Saved response changed: {rid}/{n}")
                expected_paths.add(response)
                spent += upper.usage_cost(read_json(response)["raw_response"].get("usage"), settings, reservation)
            else:
                spent += reservation
                if response.exists() and item["status"] == "in_flight" and n == len(item["attempts"]):
                    expected_paths.add(response)  # recoverable save-before-journal crash
        if item["status"] == "complete":
            result = folder / "results" / f"{rid}.json"
            if sha256_file(result) != item["result_sha256"]:
                raise ValueError("Saved result changed: " + rid)
            _, response = runtime.attempt_paths(folder, rid, len(item["attempts"]))
            if read_json(result) != _normalize(job, read_json(response), settings):
                raise ValueError("Saved result differs from raw response: " + rid)
    if set((folder / "attempts").glob("*.json")) != expected_paths:
        raise ValueError("Unregistered/missing attempt files; inspect before another paid call")
    completed = sum(x["status"] == "complete" for x in manifest["items"].values())
    return {"completed": completed, "planned": 30,
            "attempts": sum(len(x["attempts"]) for x in manifest["items"].values()),
            "estimated_spend_usd": round(spent, 8),
            "statuses": dict(Counter(x["status"] for x in manifest["items"].values()))}


def generate(run, plan, limit=None, retry=None, budget_usd=None):
    run = Path(run)
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("--limit must be a positive integer")
    jobs = {j["review_id"]: j for j in plan["jobs"]}
    if retry and retry not in jobs:
        raise ValueError("Unknown --ack-retry ID")
    budget = plan["settings"]["default_estimated_budget_usd"] if budget_usd is None else budget_usd
    if isinstance(budget, bool) or not isinstance(budget, (float, int)) or not math.isfinite(budget) or budget <= 0:
        raise ValueError("Estimated budget must be finite and positive")
    # Outer lock covers preflight/accounting as well as the shared journal.
    with exclusive_run_lock(run / "generation_operation.json"):
        summary = verify(run, plan)
        folder = run / "generation"
        path = folder / "run_manifest.json"
        items = read_json(path)["items"] if path.exists() else {rid: {"status": "pending", "attempts": []} for rid in jobs}
        pending = []
        for rid, item in items.items():
            if item["status"] == "complete":
                continue
            # The journal will recover a saved response without making a new call.
            if item["status"] == "in_flight":
                _, response = runtime.attempt_paths(folder, rid, len(item["attempts"]))
                if response.exists():
                    try:
                        _normalize(jobs[rid], read_json(response), plan["providers"][jobs[rid]["provider"]])
                    except (ValueError, KeyError, TypeError):
                        pass
                    else:
                        continue
            pending.append(rid)
        if retry in pending:
            pending.remove(retry)
            pending.insert(0, retry)
        providers = {jobs[rid]["provider"] for rid in pending}
        missing = [plan["providers"][p]["api_key_env"] for p in sorted(providers)
                   if not os.getenv(plan["providers"][p]["api_key_env"], "").strip()]
        if missing:
            raise ValueError("Missing API key environment variables: " + ", ".join(missing))
        clients = {p: upper.client_for(p, plan["providers"][p]) for p in sorted(providers)}
        allowance = 0
        reserved = summary["estimated_spend_usd"]
        for rid in pending[:limit] if limit is not None else pending:
            j = jobs[rid]
            cost = upper.reserve_cost(j["request"], plan["providers"][j["provider"]])
            if reserved + cost > budget:
                break
            reserved += cost
            allowance += 1
        if pending and not allowance:
            raise ValueError(f"Estimated-budget guard stopped before a new call; accounted ${summary['estimated_spend_usd']:.4f}. "
                             "Inspect usage; --budget-usd changes only this operational cap.")
        model_provider = {s["model"]: p for p, s in plan["providers"].items()}

        def invoke(request):
            response = clients[model_provider[request["model"]]].responses.create(**request)
            return {"details": upper.response_details(response), "raw_response": response.model_dump(mode="json")}

        def normalize(rid, response):
            j = jobs[rid]
            return _normalize(j, response, plan["providers"][j["provider"]])

        runtime.run_stage(folder, _jobs(plan), _provenance(plan), invoke, normalize,
                          limit=allowance, retry=retry)
        result = verify(run, plan)
        print(f"Verified {result['completed']}/30; {result['attempts']} attempts; estimated API accounting "
              f"${result['estimated_spend_usd']:.4f} (inherited price snapshot, not invoice).")


def _csv_text(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def prepare_examiner(run, plan=None):
    run = Path(run)
    plan = load_plan(run) if plan is None else plan
    summary = verify(run, plan)
    if summary["completed"] != 30:
        raise ValueError("Complete all 30 planned responses before preparing the blind packet")
    jobs = {j["review_id"]: j for j in plan["jobs"]}
    results = runtime.complete_results(run / "generation", jobs)
    rows = [{"review_id": rid, "prompt": jobs[rid]["question"], "essay": results[rid]["essay"]}
            for rid in sorted(jobs)]
    lines = ["# Examiner review of 30 writing responses", "",
             "Assess each response independently. This packet intentionally omits generation information.", "",
             "## Review procedure", "",
             "1. Complete Round A for every response: TR, CC, LR and GRA using the project's IELTS Task 2 descriptors; "
             "brief evidence and plausible adjacent scores; naturalness and confidence. Use the existing half-band research convention consistently.",
             "2. After Round A is recorded for all responses, complete Round B. Recheck disputed language, copying, "
             "artificial patterns, text integrity and adequacy of evidence. Preserve Round A and explain any change.",
             "3. Lock final judgments before viewing any hidden assignments or other scores. Record reviewer, dates, "
             "assistance and blinding in a copy of the metadata template. Prefer unaided assessment; record specific assisted IDs if assistance is used.", "",
             "Copy the blank CSV templates to a separate review folder before filling them. Keep this original packet unchanged. "
             "Save the final Round B table as final_scores.csv. Use the following exact categories:", "",
             "- naturalness: Natural, Fairly natural, Slightly forced, Forced. Judge a plausible learner voice, realistic "
             "error patterns, register consistency and contextual fit; ordinary learner mistakes are not by themselves unnatural.",
             "- score_confidence and naturalness_confidence: high, moderate, low. A plausible adjacent score alone "
             "does not imply low confidence. Explain uncertainty in notes.",
             "- integrity: intact, review, unusable. Intact means no technical truncation or unresolved text problem; "
             "it does not require a conclusion or 250 words. Treat weak argument development through the relevant criterion.",
             "- decision: accept, review, exclude. Explain review/exclude decisions. Do not correct the supplied essay.",
             "- TR/CC/LR/GRA: use all four supported scores. If genuinely unassessable, leave all four blank, mark "
             "integrity review/unusable and decision review/exclude, and explain. Do not substitute a requested level for a score.", "",
             "Record evidence separately for each criterion. Do not infer authorship or scores from neighbouring responses.", ""]
    for r in rows:
        lines += [f"## {r['review_id']}", "", "### Question", "", r["prompt"], "", "### Essay", "", r["essay"], ""]
    template = [{field: rid if field == "review_id" else "" for field in SCORE_FIELDS} for rid in sorted(jobs)]
    evidence_fields = ["review_id", "TR_evidence", "CC_evidence", "LR_evidence", "GRA_evidence",
                       "naturalness_evidence", "adjacent_scores", "round_b_changes", "integrity_notes"]
    metadata = {"reviewer": "", "round_a_date": "", "round_b_date": "", "assistance": "",
                "assisted_ids_and_roles": [], "locked_before_unblinding": None,
                "round_a_completed_before_round_b": None}
    files = {"essays.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
             "Examiner_Guide_EN.md": "\n".join(lines),
             "round_a_scores_template.csv": _csv_text(template, SCORE_FIELDS),
             "round_b_scores_template.csv": _csv_text(template, SCORE_FIELDS),
             "evidence_template.csv": _csv_text([dict.fromkeys(evidence_fields, "") | {"review_id": rid}
                                                 for rid in sorted(jobs)], evidence_fields),
             "review_metadata_template.json": _json(metadata)}
    with exclusive_run_lock(run / "examiner_export.json"):
        _freeze_files(run / "examiner_packet", files, "packet_manifest.json")
        mapping = {"researcher_only": True, "plan_sha256": digest(plan),
                   "items": [{k: jobs[rid][k] for k in ("review_id", "provider", "target", "question_id",
                                                        "source_prompt_id", "pair_id", "policy_role", "recipe")}
                             for rid in sorted(jobs)]}
        path = run / "id_mapping_PRIVATE.json"
        if path.exists() and read_json(path) != mapping:
            raise ValueError("Private mapping changed")
        if not path.exists():
            atomic_write_json(path, mapping)
    print(f"Prepared blind packet for all 30 responses: {run / 'examiner_packet/Examiner_Guide_EN.md'}")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", "--run-dir", type=Path, default=DEFAULT_RUN)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("check", help="Check the design and inherited prompts offline")
    commands.add_parser("prepare", help="Freeze requests, source hashes and shuffled IDs offline")
    commands.add_parser("status", help="Verify logs and show progress without calling APIs")
    commands.add_parser("verify", help="Verify the frozen run offline")
    commands.add_parser("prepare-examiner", help="Export a complete blinded examiner packet offline")
    live = commands.add_parser("generate", help="Generate or resume; requires --live")
    live.add_argument("--live", action="store_true")
    live.add_argument("--resume", action="store_true", help="Explicit alias for automatic resume behavior")
    live.add_argument("--limit", "--max-new-calls", type=int)
    live.add_argument("--ack-retry", metavar="REVIEW_ID")
    live.add_argument("--budget-usd", type=float, help="Total estimated accounting cap for this run (default 5 USD)")
    args = parser.parse_args(argv)
    if args.command == "generate" and not args.live:
        parser.error("generate requires --live; no API calls were made")
    if args.command in (None, "check"):
        plan = build_plan()
        reservation = sum(upper.reserve_cost(j["request"], plan["providers"][j["provider"]]) for j in plan["jobs"])
        print(f"Checked 30 planned responses and 12 matched primary pairs. No API calls made.\n"
              f"Conservative first-pass accounting reservation: ${reservation:.4f}, using inherited prices.\n"
              "Run prepare to freeze requests before live generation.")
    elif args.command == "prepare":
        prepare(args.run)
    elif args.command in ("status", "verify"):
        print(_json(verify(args.run)))
    elif args.command == "prepare-examiner":
        prepare_examiner(args.run)
    else:
        load_project_environment()
        generate(args.run, load_plan(args.run), limit=args.limit, retry=args.ack_retry, budget_usd=args.budget_usd)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"Routing pilot stopped: {exc}", file=sys.stderr)
        raise SystemExit(1)
