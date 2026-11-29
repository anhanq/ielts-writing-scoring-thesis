#!/usr/bin/env python3
"""Run the frozen TN10 diagnostic after the independent six-source audit.

--check and --preview are offline. Live requests are copied from the frozen
24-request inventory, never rebuilt through an older generation method.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file
from scripts.synthetic_generation import generate_target_baselines as gen
from scripts.synthetic_generation import generate_fresh_prompt_pilot as overlap

CONFIG = ROOT / "experiments/score_overshoot_diagnostic/v1/runtime_config.json"
RUN_KIND = "score_overshoot_diagnostic_v1"
CRITERIA = ("TR", "CC", "LR", "GRA")
ARMS = ("LOCAL", "SCORES", "PROFILE", "FULL")
GRA_FEATURES = ("GRA1", "GRA2", "GRA3", "GRA4")
NATURALNESS = ("Natural", "Fairly natural", "Slightly forced", "Clearly forced")
ARTIFACTS = {"design", "cards", "requests", "checks", "mapping", "schema",
             "guide", "prompt_spec", "prompts"}
DERIVED_EXPORTS = {"synthetic_candidates.jsonl", "scoring_inputs.jsonl", "id_mapping_private.json",
                   "essays_for_review.md", "overlap_report.json"}


def read_json(path: Path) -> Any:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON field: {key}")
            result[key] = value
        return result

    def invalid(_):
        raise ValueError("Non-finite JSON number")

    return json.loads(Path(path).read_text(encoding="utf-8"),
                      object_pairs_hook=unique, parse_constant=invalid)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def request_hash(request: dict) -> str:
    return hashlib.sha256(json.dumps(request, ensure_ascii=False,
                                     sort_keys=True).encode()).hexdigest()


def saved_path(run: Path, relative: str) -> Path:
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError("Saved artifact path must be relative")
    path = (run / relative).resolve()
    if not path.is_relative_to(run.resolve()):
        raise ValueError("Saved artifact path escapes its run directory")
    return path


def load_bundle(path: Path = CONFIG) -> dict:
    config = read_json(path)
    if (config.get("run_kind") != RUN_KIND or set(config.get("frozen_artifacts", {})) != ARTIFACTS
            or config.get("max_attempts_per_item") != 3
            or config.get("word_count_range") != [250, 330]
            or config.get("min_paragraphs") != 3):
        raise ValueError("TN10 runtime inventory or fixed structural policy is invalid")
    paths = {}
    for key, ref in config["frozen_artifacts"].items():
        file = project_path(ref["path"])
        if not file.is_file() or sha256_file(file) != ref["sha256"]:
            raise ValueError(f"Frozen TN10 artifact changed: {key}")
        paths[key] = file
    design = read_json(paths["design"])
    cards_document = read_json(paths["cards"])
    cards = cards_document["items"]
    preview = read_json(paths["requests"])
    jobs = preview["items"]
    checks = read_json(paths["checks"])
    prompts = read_json(paths["prompts"])["items"]
    mapping = read_json(paths["mapping"])["items"]
    for document in (design, cards_document, read_json(paths["prompts"])):
        for relative, digest in document["source_refs"].items():
            if sha256_file(project_path(relative)) != digest:
                raise ValueError(f"Frozen source changed: {relative}")
    expected_generator = {"model": "gpt-6.1-sol", "reasoning_effort": "high",
        "max_output_tokens": 8192, "timeout_seconds": 180, "sdk_max_retries": 0,
        "store": False, "temperature": None, "top_p": None}
    if (design.get("version") != RUN_KIND or design.get("planned_new_essays") != 24
            or design.get("conditions") != list(ARMS)
            or design.get("generator") != expected_generator
            or checks["request_inventory_sha256"] != sha256_file(paths["requests"])
            or preview.get("api_calls") != 0 or len(jobs) != 24
            or [j["item_id"] for j in jobs] != design["execution_order"]
            or len({j["item_id"] for j in jobs}) != 24
            or Counter(j["condition"] for j in jobs) != dict.fromkeys(ARMS, 6)):
        raise ValueError("Frozen 24-cell design or request inventory is inconsistent")
    by_block = {c["block_id"]: c for c in cards}
    by_question = {p["prompt_id"]: p for p in prompts}
    if (len(cards) != 6 or len(by_block) != 6 or len(by_question) != 3
            or set(by_question) != set(design["question_ids"])):
        raise ValueError("TN10 requires six crossed cards and three questions")
    labels = gen.load_level_labels(paths["schema"])
    seed_path = next(project_path(p) for p in design["source_refs"]
                     if p.endswith("essay_seeds.jsonl"))
    seeds = {s["record_id"]: s for s in map(json.loads, seed_path.read_text().splitlines())}
    band_keys = ("task_response", "coherence_cohesion", "lexical_resource", "grammatical_range_accuracy")
    for card in cards:
        source = seeds[card["source_profile_record_id"]]
        levels = card["target_levels"]
        scores = {c: float(source["bands"][key]) for c, key in zip(CRITERIA, band_keys)}
        if (levels != source["final_levels"] or set(levels) != set(gen.FEATURES)
                or any(type(v) is not int or (f, v) not in labels for f, v in levels.items())
                or card["stored_component_reference"] != scores
                or card["stored_raw_mean_reference"] != sum(scores.values()) / 4
                or card.get("new_score_labels") is not None
                or card.get("new_feature_labels") is not None
                or card["prompt_text"] != by_question[card["prompt_id"]]["prompt_text"]):
            raise ValueError("Source profile, reference scores or question changed")
        block_jobs = [j for j in jobs if j["block_id"] == card["block_id"]]
        if Counter(j["condition"] for j in block_jobs) != dict.fromkeys(ARMS, 1):
            raise ValueError("Every question/profile block needs all four conditions")
    for job in jobs:
        request = job["request"]
        if (request_hash(request) != job["request_sha256"]
                or set(request) != {"model", "store", "max_output_tokens", "reasoning", "input"}
                or request["model"] != expected_generator["model"] or request["store"] is not False
                or request["max_output_tokens"] != 8192 or request["reasoning"] != {"effort": "high"}
                or [m["role"] for m in request["input"]] != ["developer", "user"]):
            raise ValueError("A frozen request or independent high-reasoning setting changed")
        user = request["input"][1]["content"]
        numeric = job["condition"] in ("SCORES", "FULL")
        profile = job["condition"] in ("PROFILE", "FULL")
        card = by_block[job["block_id"]]
        if (job["numeric_scores_supplied"] != numeric or job["global_profile_supplied"] != profile
                or ("NUMERICAL CRITERION TARGETS" in user) != numeric
                or ("GLOBAL LEARNER PROFILE" in user) != profile
                or card["prompt_text"] not in user
                or any(sid in user for sid in design["generation_profile_ids"])
                or any(seeds[sid]["essay"] in user for sid in design["generation_profile_ids"])):
            raise ValueError("Request factor assignment, question or source-text masking changed")
    for pid in by_question:
        question_jobs = [j for j in jobs if by_block[j["block_id"]]["prompt_id"] == pid]
        local = [j for j in question_jobs if j["condition"] == "LOCAL"]
        if len(local) != 2 or local[0]["request"] != local[1]["request"]:
            raise ValueError("LOCAL must retain two byte-identical independent requests per question")
        local_suffixes = {j["request"]["input"][1]["content"].split("LOCAL WRITING PATTERN\n", 1)[1]
                          for j in question_jobs}
        if len(local_suffixes) != 1:
            raise ValueError("Local writing/error instructions differ within a question")
    if (len(mapping) != 6 or {m["review_id"] for m in mapping} != {f"D{i:03d}" for i in range(1, 7)}
            or any(hashlib.sha256(seeds[m["record_id"]]["essay"].encode()).hexdigest() != m["essay_sha256"]
                   for m in mapping)):
        raise ValueError("Six-source blind mapping or text hashes changed")
    subset = config.get("second_rater_item_ids", [])
    selected = [j for j in jobs if j["item_id"] in subset]
    if (len(set(subset)) != 8 or len(selected) != 8
            or Counter(j["condition"] for j in selected) != dict.fromkeys(ARMS, 2)):
        raise ValueError("Preselected eight-response second-rater subset is invalid")
    return {"config": config, "config_path": Path(path).resolve(), "jobs": jobs,
            "design": design, "cards": by_block, "mapping": mapping, "labels": labels,
            "paths": paths}


def validate_stage_a(bundle: dict, scores_path: Path | None = None,
                     integrity_path: Path | None = None) -> dict:
    scores_path = project_path(scores_path or bundle["config"]["source_scores"])
    integrity_path = project_path(integrity_path or bundle["config"]["integrity_record"])
    if not scores_path.is_file() or not integrity_path.is_file():
        raise ValueError("Stage A is incomplete: six independent source rereads and a text-integrity record are required")
    scores, integrity = read_json(scores_path), read_json(integrity_path)
    required = ("reviewer_id", "scored_at", "tool_assistance", "blinding_status", "prior_exposure",
                "round_a_locked_at", "round_b_locked_at")
    if any(not isinstance(scores.get(k), str) or not scores[k].strip() for k in required):
        raise ValueError("Stage A needs reviewer/date, assistance/exposure records and both round locks")
    expected = {m["review_id"]: m for m in bundle["mapping"]}
    rows = scores.get("items", [])
    if len(rows) != 6 or {r["review_id"] for r in rows} != set(expected):
        raise ValueError("Stage A needs exactly D001-D006")
    for row in rows:
        for c in CRITERIA:
            value = row.get(c)
            if type(value) not in (int, float) or not 0 <= value <= 9 or value * 2 != int(value * 2):
                raise ValueError(f"Stage A needs a valid independent {c} score for {row['review_id']}")
        if row.get("naturalness") not in NATURALNESS or not row.get("round_a_evidence", "").strip():
            raise ValueError("Stage A needs naturalness and score evidence for every source")
        observed = row.get("gra_features", {})
        if set(observed) != set(GRA_FEATURES):
            raise ValueError("Stage A needs the separate GRA1-GRA4 audit")
        for feature, judgment in observed.items():
            level = judgment.get("observed_level")
            if not judgment.get("evidence", "").strip():
                raise ValueError("Every audited GRA feature needs source evidence")
            if level is None:
                if not judgment.get("uncertainty", "").strip():
                    raise ValueError("An uncertain GRA ordinal needs an explicit uncertainty note")
            elif type(level) is not int or (feature, level) not in bundle["labels"]:
                raise ValueError("An observed source GRA ordinal is outside the schema")
    integrity_status = integrity.get("status")
    limited_status = "reviewed_with_documented_source_limitations"
    if integrity.get("confirmed_missing_or_corrupted_text") is True:
        raise ValueError("Confirmed missing or corrupted source text must be resolved before generation")
    if (integrity_status not in ("reviewed_no_unresolved_text_issues", limited_status)
            or not integrity.get("reviewed_by") or not integrity.get("reviewed_at")
            or len(integrity.get("items", [])) != 6
            or {r["review_id"] for r in integrity["items"]} != set(expected)):
        raise ValueError("Stage A text-integrity review is incomplete")
    if integrity_status == limited_status:
        required_disposition = ("disposition_confirmed_by", "disposition_confirmed_on", "limitations_summary")
        if any(not isinstance(integrity.get(k), str) or not integrity[k].strip()
               for k in required_disposition):
            raise ValueError("Retaining source limitations requires a recorded dated disposition and limitations summary")
    for row in integrity["items"]:
        if row.get("confirmed_missing_or_corrupted_text") is True:
            raise ValueError("Confirmed missing or corrupted source text must be resolved before generation")
        row_status = row.get("status")
        retained_caveat = row_status == "retained_as_recorded_with_provenance_caveat"
        if retained_caveat:
            required_caveat = ("reported_concern", "source_check_result", "retention_rationale")
            if (integrity_status != limited_status
                    or any(not isinstance(row.get(k), str) or not row[k].strip() for k in required_caveat)):
                raise ValueError("A retained source caveat requires its concern, source check and explicit rationale")
        if (row.get("essay_sha256") != expected[row["review_id"]]["essay_sha256"]
                or row_status not in ("intact_as_recorded", "recorded_format_issue_reviewed",
                                      "retained_as_recorded_with_provenance_caveat")
                or not row.get("notes", "").strip()):
            raise ValueError("Resolve source-text concerns and record the reviewed original text before generation")
    # Fresh grades diagnose reference differences; they never select anchors or replace prompt targets.
    return {"scores_sha256": sha256_file(scores_path), "integrity_sha256": sha256_file(integrity_path),
            "scores_path": str(scores_path), "integrity_path": str(integrity_path)}


def build_request(job: dict, previous_problems: list[str] | None = None) -> dict:
    request = copy.deepcopy(job["request"])
    if previous_problems:
        request["input"][1]["content"] += (
            "\n\nSTRUCTURAL RETRY\nAn earlier independent response failed these checks: "
            + "; ".join(previous_problems)
            + ". Generate a fresh response following the same writing instructions. "
            "Meet the requested word count, paragraph and output-format requirements.\n")
    return request


def frozen_config(bundle: dict, stage_a: dict) -> dict:
    return {"runtime_config": bundle["config"], "runtime_sha256": sha256_file(bundle["config_path"]),
            "stage_a": stage_a, "code_sha256": {"runner": sha256_file(Path(__file__)),
                "response_helpers": sha256_file(Path(gen.__file__)),
                "overlap_helpers": sha256_file(Path(overlap.__file__))}}


def verify_run(run: Path, manifest: dict, bundle: dict, allow_in_flight: tuple[str, ...] = ()) -> None:
    jobs = bundle["jobs"]
    if list(manifest.get("items", {})) != [j["item_id"] for j in jobs]:
        raise ValueError("Saved TN10 inventory/order changed")
    for job in jobs:
        item = manifest["items"][job["item_id"]]
        if (item.get("item_id") != job["item_id"] or item.get("condition") != job["condition"]
                or item.get("block_id") != job["block_id"]
                or item.get("component_score_labels") is not None or item.get("feature_labels") is not None
                or item.get("overall_band_label") is not None):
            raise ValueError("Saved assignment changed or target scores were used as observed labels")
        if item.get("status") not in {"pending", "in_progress", "api_error", "structural_retry_needed",
                                      "attempts_exhausted", gen.CANDIDATE}:
            raise ValueError("Unknown item status")
        if len(item["attempts"]) > 3:
            raise ValueError("Attempt budget exceeded")
        for index, attempt in enumerate(item["attempts"]):
            if attempt.get("attempt") != index + 1 or attempt.get("status") not in {
                    "in_flight", "recorded", "api_error", "interrupted_retry_acknowledged"}:
                raise ValueError("Saved attempt order/status changed")
            for kind in ("request", "response"):
                if f"{kind}_path" in attempt:
                    file = saved_path(run, attempt[f"{kind}_path"])
                    if not file.is_file() or sha256_file(file) != attempt[f"{kind}_sha256"]:
                        raise ValueError(f"Saved {kind} missing or changed")
            previous = item["attempts"][index - 1].get("structural_problems") if index else None
            if read_json(saved_path(run, attempt["request_path"])) != build_request(job, previous):
                raise ValueError("Saved request differs from the frozen prompt and technical retry policy")
            if attempt["status"] == "in_flight":
                if job["item_id"] not in allow_in_flight or index != len(item["attempts"]) - 1:
                    raise ValueError("Interrupted in-flight request; inspect provider records before --resume --retry-in-flight ID")
            if attempt["status"] == "recorded":
                record = read_json(saved_path(run, attempt["response_path"]))
                if (gen.sha256_text(record["essay"]) != record["essay_sha256"]
                        or gen.word_count(record["essay"]) != record["word_count"]
                        or any(attempt.get(k) != v for k, v in record.items() if k not in {"essay", "essay_sha256"})):
                    raise ValueError("Saved response text/metadata changed")
        if item["status"] == gen.CANDIDATE:
            if not item["attempts"] or item["attempts"][-1]["status"] != "recorded":
                raise ValueError("Completed item has no recorded response")
            last = item["attempts"][-1]
            record = read_json(saved_path(run, last["response_path"]))
            file = saved_path(run, item["essay_path"])
            if (record["structural_problems"] or not file.is_file()
                    or sha256_file(file) != item["essay_sha256"]
                    or file.read_text() != record["essay"] + "\n"
                    or item["word_count"] != record["word_count"]):
                raise ValueError("Completed essay changed or failed its structural checks")
        elif (run / f"essays/{job['item_id']}.txt").exists():
            raise ValueError("Unregistered essay exists")
    for relative, digest in manifest.get("exports", {}).items():
        if relative not in DERIVED_EXPORTS | {"source_reread_snapshot_private.json"}:
            raise ValueError("Unknown export artifact")
        if manifest.get("export_status") == "in_progress" and relative in DERIVED_EXPORTS:
            # A recorded export transaction can rebuild derived views from verified core files.
            continue
        file = saved_path(run, relative)
        if not file.is_file() or sha256_file(file) != digest:
            raise ValueError("Saved export missing or changed; record examiner results in a separate copy")


def export_outputs(run: Path, manifest: dict, bundle: dict) -> None:
    manifest["export_status"] = "in_progress"
    atomic_write_json(run / "run_manifest.json", manifest)
    completed = [item for item in manifest["items"].values() if item["status"] == gen.CANDIDATE]
    candidates = []
    for item in completed:
        card = bundle["cards"][item["block_id"]]
        candidates.append({**item, "prompt": card["prompt_text"],
            "stored_component_reference": card["stored_component_reference"],
            "stored_raw_mean_reference": card["stored_raw_mean_reference"],
            "requested_feature_levels": card["target_levels"] if item["condition"] in ("PROFILE", "FULL") else None,
            "essay": saved_path(run, item["essay_path"]).read_text().strip()})
    atomic_write_text(run / "synthetic_candidates.jsonl",
                      "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in candidates))
    exported = ["synthetic_candidates.jsonl", "source_reread_snapshot_private.json"]
    if len(completed) == 24:
        order = [j["item_id"] for j in bundle["jobs"]]
        random.Random(bundle["config"]["review_shuffle_seed"]).shuffle(order)
        neutral, mapping = [], []
        guide = ["# Independent writing assessment", "",
            "Assess each response independently. Record reviewer, date, prior exposure and assistance.",
            "Score TR, CC, LR and GRA in half-band steps; this is the study's recording convention.",
            "Judge naturalness separately: Natural / Fairly natural / Slightly forced / Clearly forced.",
            "Lock all Round A scores before the separate Round B language audit or any treatment disclosure.",
            "Keep this exported packet unchanged; enter results in a separate copy or return ID-based notes.", ""]
        for number, sid in enumerate(order, 1):
            item = manifest["items"][sid]
            card = bundle["cards"][item["block_id"]]
            rid = f"T{number:03d}"
            essay = saved_path(run, item["essay_path"]).read_text().strip()
            neutral.append({"review_id": rid, "prompt": card["prompt_text"], "essay": essay})
            mapping.append({"review_id": rid, "item_id": sid, "condition": item["condition"],
                "block_id": item["block_id"], "source_profile_record_id": card["source_profile_record_id"],
                "stored_component_reference": card["stored_component_reference"],
                "second_rater_subset": sid in bundle["config"]["second_rater_item_ids"]})
            guide += [f"## {rid}", "", "**Question**", "", card["prompt_text"], "",
                "**Response**", "", essay, "", "| Criterion | Score | Evidence |",
                "|---|---:|---|", "| TR | | |", "| CC | | |", "| LR | | |", "| GRA | | |", "",
                "- Naturalness and evidence:", "- Plausible adjacent scores:", ""]
        guide += ["## Round A lock", "", "- Locked at:", "",
            "## Round B — observed grammatical features", "",
            "After all Round A scores are locked, record GRA1 range/flexibility, GRA2 accuracy of complex forms,",
            "GRA3 grammatical error frequency/impact and GRA4 punctuation. Quote exact evidence and successful uses.",
            "Separate confirmed errors from uncertain or acceptable constructions. These observations do not determine a score formula.", ""]
        for row in neutral:
            guide += [f"### {row['review_id']} — Round B", "",
                "| Feature | Observed level | Exact evidence and successful uses | Uncertainty |",
                "|---|---:|---|---|", "| GRA1 | | | |", "| GRA2 | | | |", "| GRA3 | | | |", "| GRA4 | | | |", ""]
        atomic_write_text(run / "scoring_inputs.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in neutral))
        atomic_write_json(run / "id_mapping_private.json", {"researcher_only": True, "items": mapping})
        atomic_write_text(run / "essays_for_review.md", "\n".join(guide))
        pairs = []
        for i, left in enumerate(neutral):
            for right in neutral[i + 1:]:
                pairs.append({"left_review_id": left["review_id"], "right_review_id": right["review_id"],
                    "same_question": left["prompt"] == right["prompt"],
                    **overlap.text_overlap(left["essay"], right["essay"])})
        atomic_write_json(run / "overlap_report.json", {"policy": "All 276 pairs; descriptive only, no automatic exclusion or rewriting.", "pairs": pairs})
        exported += ["scoring_inputs.jsonl", "id_mapping_private.json", "essays_for_review.md", "overlap_report.json"]
    manifest["exports"] = {name: sha256_file(run / name) for name in exported}
    manifest["export_status"] = "complete"
    atomic_write_json(run / "run_manifest.json", manifest)


def run_batch(bundle: dict, run: Path, *, client: Any = None, client_factory=None,
              resume: bool = False, retry_in_flight: tuple[str, ...] = (),
              source_scores: Path | None = None, integrity_record: Path | None = None) -> dict:
    stage_a = validate_stage_a(bundle, source_scores, integrity_record)
    frozen = frozen_config(bundle, stage_a)
    jobs = bundle["jobs"]
    ids = {job["item_id"] for job in jobs}
    if retry_in_flight and (not resume or len(set(retry_in_flight)) != len(retry_in_flight)
                            or not set(retry_in_flight).issubset(ids)):
        raise ValueError("In-flight retry requires --resume and valid unique item IDs")
    run = Path(run).resolve()
    path = run / "run_manifest.json"
    if resume:
        if not path.is_file():
            raise ValueError("No diagnostic run to resume")
    else:
        run.mkdir(parents=True, exist_ok=False)
    with (run / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            manifest = read_json(path)
            if manifest.get("run_kind") != RUN_KIND or manifest.get("config") != frozen:
                raise ValueError("Frozen inputs, source rereads, settings or code changed; cannot resume")
        else:
            manifest = {"run_kind": RUN_KIND, "created_at": gen.now_utc(), "config": frozen,
                "status": "in_progress", "items": {j["item_id"]: {
                    "item_id": j["item_id"], "condition": j["condition"], "block_id": j["block_id"],
                    "status": "pending", "attempts": [], "overall_band_label": None,
                    "component_score_labels": None, "feature_labels": None} for j in jobs}}
            atomic_write_json(path, manifest)
            atomic_write_json(run / "source_reread_snapshot_private.json", {
                "scores": read_json(Path(stage_a["scores_path"])),
                "integrity": read_json(Path(stage_a["integrity_path"]))})
            manifest["exports"] = {"source_reread_snapshot_private.json": sha256_file(run / "source_reread_snapshot_private.json")}
            atomic_write_json(path, manifest)
        verify_run(run, manifest, bundle, retry_in_flight)
        for sid in retry_in_flight:
            attempts = manifest["items"][sid]["attempts"]
            if not attempts or attempts[-1]["status"] != "in_flight":
                raise ValueError(f"{sid} has no interrupted in-flight request")
        if all(i["status"] == gen.CANDIDATE for i in manifest["items"].values()):
            manifest.update(candidate_count=24, status="candidates_pending_labeling_and_review")
            manifest.setdefault("finished_at", gen.now_utc())
            export_outputs(run, manifest, bundle)
            return manifest
        if manifest.get("export_status") == "in_progress":
            export_outputs(run, manifest, bundle)
        pending = [i for i in manifest["items"].values()
                   if i["status"] != gen.CANDIDATE and len(i["attempts"]) < 3]
        if pending and client is None:
            if client_factory is None:
                raise ValueError("A client factory is required for live generation")
            client = client_factory()
        for sid in retry_in_flight:
            manifest["items"][sid]["attempts"][-1].update(
                status="interrupted_retry_acknowledged", acknowledged_at=gen.now_utc())
        atomic_write_json(path, manifest)
        for job in jobs:
            item = manifest["items"][job["item_id"]]
            if item["status"] == gen.CANDIDATE:
                continue
            for number in range(len(item["attempts"]) + 1, 4):
                stem = f"attempts/{job['item_id']}_{number:02d}"
                req, res = stem + ".request.json", stem + ".response.json"
                if (run / req).exists() or (run / res).exists():
                    raise ValueError("Unregistered attempt exists; inspect before resume")
                previous = item["attempts"][-1].get("structural_problems") if item["attempts"] else None
                request = build_request(job, previous)
                atomic_write_json(run / req, request)
                attempt = {"attempt": number, "started_at": gen.now_utc(), "status": "in_flight",
                    "request_path": req, "request_sha256": sha256_file(run / req)}
                item["attempts"].append(attempt)
                item["status"] = "in_progress"
                atomic_write_json(path, manifest)
                try:
                    response = client.responses.create(**request)
                except Exception as exc:
                    attempt.update(status="api_error", error_type=type(exc).__name__,
                        http_status=getattr(exc, "status_code", None), finished_at=gen.now_utc())
                    item["status"] = "api_error"
                    manifest["status"] = "interrupted_api_error"
                    atomic_write_json(path, manifest)
                    export_outputs(run, manifest, bundle)
                    raise RuntimeError(f"{job['item_id']}: API error ({type(exc).__name__}); inspect before --resume") from None
                record = gen.response_record(response, bundle["config"])
                atomic_write_json(run / res, record)
                attempt.update(status="recorded", response_path=res, response_sha256=sha256_file(run / res),
                    **{k: v for k, v in record.items() if k not in {"essay", "essay_sha256"}})
                if record["structural_problems"]:
                    item["status"] = "structural_retry_needed"
                else:
                    ep = f"essays/{job['item_id']}.txt"
                    if (run / ep).exists():
                        raise ValueError("Candidate essay already exists")
                    atomic_write_text(run / ep, record["essay"] + "\n")
                    item.update(status=gen.CANDIDATE, essay_path=ep,
                        essay_sha256=sha256_file(run / ep), word_count=record["word_count"])
                atomic_write_json(path, manifest)
                if item["status"] == gen.CANDIDATE:
                    print(f"{job['item_id']}: saved ({item['word_count']} words); labels pending", flush=True)
                    break
            if item["status"] != gen.CANDIDATE:
                item["status"] = "attempts_exhausted"
                atomic_write_json(path, manifest)
        count = sum(i["status"] == gen.CANDIDATE for i in manifest["items"].values())
        manifest.update(candidate_count=count, finished_at=gen.now_utc(),
            status="candidates_pending_labeling_and_review" if count == 24 else "incomplete")
        export_outputs(run, manifest, bundle)
        return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    offline = parser.add_mutually_exclusive_group()
    offline.add_argument("--check", action="store_true", help="Validate frozen inputs and report Stage A readiness offline")
    offline.add_argument("--preview", type=Path, help="Copy all planned first requests to a new file offline")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--source-scores", type=Path)
    parser.add_argument("--integrity-record", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-in-flight", nargs="+", default=[], metavar="ITEM_ID")
    args = parser.parse_args(argv)
    bundle = load_bundle(args.config)
    if args.check or args.preview:
        if args.resume or args.retry_in_flight:
            raise ValueError("Offline modes cannot be combined with resume/retry")
        if args.preview:
            if args.preview.exists():
                raise ValueError("Preview requires a new destination")
            atomic_write_json(args.preview, {"status": "offline_preview_not_execution", "api_calls": 0,
                                            "items": bundle["jobs"]})
            print("Saved 24 unchanged offline requests; API calls: 0")
        else:
            print("Verified 24 frozen requests, complete profiles, screening hashes and high reasoning; API calls: 0")
            try:
                validate_stage_a(bundle, args.source_scores, args.integrity_record)
            except ValueError as exc:
                print(f"Stage A pending: {exc}")
            else:
                print("Stage A complete; generation is ready for a separate live command")
        return 0

    def create_client():
        load_project_environment()
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY is required in the shell or project .env")
        try:
            from openai import OpenAI
        except ImportError:
            raise ValueError("Use .venv/bin/python with the project's installed OpenAI SDK") from None
        return OpenAI(api_key=key, timeout=180, max_retries=0)

    run = args.run_dir or project_path(bundle["config"]["recommended_run_dir"])
    result = run_batch(bundle, run, client_factory=create_client, resume=args.resume,
        retry_in_flight=tuple(args.retry_in_flight), source_scores=args.source_scores,
        integrity_record=args.integrity_record)
    print(f"Saved {result['candidate_count']}/24 candidates; observed labels remain unassigned")
    return 0 if result["candidate_count"] == 24 else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError) as exc:
        print(f"Generation stopped: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
