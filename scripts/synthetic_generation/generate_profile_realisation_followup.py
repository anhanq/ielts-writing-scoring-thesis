#!/usr/bin/env python3
"""Run the frozen 48-response TN11 realization/L factorial experiment.

--check and --preview are offline. Live generation requires --generate;
first requests are copied verbatim from the frozen preparation inventory.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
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

CONFIG = ROOT / "experiments/profile_realisation_followup/v1/runtime_config.json"
RUN_KIND = "profile_realisation_followup_v1"
CRITERIA = ("TR", "CC", "LR", "GRA")
ARMS = ("A", "B", "C", "D")
COUNT = 48
EXPECTED_GENERATOR = {"model": "gpt-6.1-sol", "reasoning_effort": "high",
    "max_output_tokens": 8192, "timeout_seconds": 180, "sdk_max_retries": 0,
    "store": False, "temperature": None, "top_p": None}
GRA_FEATURES = ("GRA1", "GRA2", "GRA3", "GRA4")
NATURALNESS = ("Natural", "Fairly natural", "Slightly forced", "Clearly forced")
ARTIFACTS = {"design", "cards", "requests", "checks", "schema", "prompts",
             "components", "addendum", "prompt_spec", "source_review"}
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


def assemble_request(card: dict, condition: str, components: dict, labels: dict) -> dict:
    """Build one canonical first request; all source grades remain private."""
    if condition not in ARMS:
        raise ValueError("Unknown TN11 condition")
    variant = "original" if condition in ("A", "B") else "clarified"
    notes = components[f"{variant}_realisation"][card["source_profile_record_id"]]
    levels = card["target_levels"]
    profile = "GLOBAL LEARNER PROFILE\n" + "\n".join(
        f"{feature}={levels[feature]}: {labels[(feature, levels[feature])]}"
        for feature in gen.FEATURES)
    realization = "WHOLE-RESPONSE REALISATION\n" + "\n".join(
        f"{criterion}: {notes[criterion]}" for criterion in CRITERIA)
    closing = components["whole_response_suffix"]
    parts = ["WRITING TASK\n" + card["prompt_text"], "FORMAT\n" + components["format"],
             profile, realization + "\n\n" + closing]
    if condition in ("A", "C"):
        parts.append("LOCAL WRITING PATTERN\n" + components["local_writing_pattern"])
    parts += ["FOCAL LANGUAGE DIFFICULTIES\n" + components["error_tendencies"][card["error_profile_id"]],
              components["focal_suffix"]]
    return {"model": EXPECTED_GENERATOR["model"], "store": False, "max_output_tokens": 8192,
            "reasoning": {"effort": "high"}, "input": [
                {"role": "developer", "content": components["developer"]},
                {"role": "user", "content": "\n\n".join(parts)}]}


def prepare_inventory(design: dict, cards_document: dict, prompts_document: dict,
                      components: dict, labels: dict) -> list[dict]:
    """Prepare 48 first requests offline; never load credentials or call a model."""
    cards = {card["block_id"]: card for card in cards_document["items"]}
    by_cell = {(card["prompt_id"], card["source_profile_record_id"]): card for card in cards.values()}
    blocks = [(pid, profile, replicate) for pid in design["question_ids"]
              for profile in design["generation_profile_ids"] for replicate in (1, 2)]
    random.Random(design.get("execution_seed", 20261030)).shuffle(blocks)
    jobs = []
    for index, (pid, profile, replicate) in enumerate(blocks):
        card = by_cell[pid, profile]
        offset = index % 4
        for condition in ARMS[offset:] + ARMS[:offset]:
            request = assemble_request(card, condition, components, labels)
            jobs.append({"item_id": f"TN11_{card['block_id']}_{condition}_R{replicate:02d}",
                "block_id": card["block_id"], "condition": condition, "replicate": replicate,
                "realisation_variant": "original" if condition in ("A", "B") else "clarified",
                "mandatory_l_supplied": condition in ("A", "C"),
                "numeric_scores_supplied": False, "global_profile_supplied": True,
                "request": request, "request_sha256": request_hash(request)})
    return jobs


def _verify_source_refs(document: dict) -> None:
    for relative, digest in document.get("source_refs", {}).items():
        source = project_path(relative)
        if not source.is_file() or sha256_file(source) != digest:
            raise ValueError(f"Frozen TN11 source changed: {relative}")


def load_bundle(path: Path = CONFIG) -> dict:
    config = read_json(path)
    if (config.get("run_kind") != RUN_KIND
            or not ARTIFACTS.issubset(config.get("frozen_artifacts", {}))
            or config.get("max_attempts_per_item") != 3
            or config.get("word_count_range") != [250, 330]
            or config.get("min_paragraphs") != 3):
        raise ValueError("TN11 frozen inventory or structural policy is invalid")
    paths = {}
    for key, reference in config["frozen_artifacts"].items():
        file = project_path(reference["path"])
        if not file.is_file() or sha256_file(file) != reference["sha256"]:
            raise ValueError(f"Frozen TN11 artifact changed: {key}")
        paths[key] = file
    design, cards_document, prompts_document, components, preview, checks, source_review = (
        read_json(paths[key]) for key in ("design", "cards", "prompts", "components", "requests", "checks", "source_review"))
    for document in (design, cards_document, prompts_document, components, source_review):
        _verify_source_refs(document)
    jobs = preview["items"]
    if (design.get("version") != RUN_KIND or design.get("planned_new_essays") != COUNT
            or design.get("conditions") != list(ARMS)
            or design.get("generation_profile_ids") != ["MS_14", "MS_103"]
            or len(design.get("question_ids", [])) != 3
            or len(set(design["question_ids"])) != 3
            or design.get("generator") != EXPECTED_GENERATOR
            or checks.get("request_inventory_sha256") != sha256_file(paths["requests"])
            or preview.get("api_calls") != 0 or len(jobs) != COUNT
            or [job["item_id"] for job in jobs] != design["execution_order"]
            or len({job["item_id"] for job in jobs}) != COUNT
            or Counter(job["condition"] for job in jobs) != dict.fromkeys(ARMS, 12)):
        raise ValueError("Frozen TN11 design or 48-request inventory is inconsistent")
    cards = {card["block_id"]: card for card in cards_document["items"]}
    prompts = {prompt["prompt_id"]: prompt for prompt in prompts_document["items"]}
    if len(cards) != 6 or len(cards_document["items"]) != 6 or set(prompts) != set(design["question_ids"]):
        raise ValueError("TN11 requires six crossed cards and three questions")
    labels = gen.load_level_labels(paths["schema"])
    seed_paths = [project_path(p) for p in design.get("source_refs", {}) if p.endswith("essay_seeds.jsonl")]
    if len(seed_paths) != 1:
        raise ValueError("TN11 must identify the frozen seed corpus for profile verification")
    seeds = {row["record_id"]: row for row in map(json.loads, seed_paths[0].read_text().splitlines())}
    band_keys = ("task_response", "coherence_cohesion", "lexical_resource", "grammatical_range_accuracy")
    required_cells = {(pid, profile) for pid in design["question_ids"] for profile in design["generation_profile_ids"]}
    if {(card["prompt_id"], card["source_profile_record_id"]) for card in cards.values()} != required_cells:
        raise ValueError("Question/profile crossing is incomplete")
    assigned_pairs = []
    for pid in design["question_ids"]:
        pairs = {card["error_profile_id"] for card in cards.values() if card["prompt_id"] == pid}
        if len(pairs) != 1:
            raise ValueError("Focal tendencies must stay identical across profiles on each question")
        assigned_pairs.extend(pairs)
    if set(assigned_pairs) != {"EP_A", "EP_B", "EP_C"}:
        raise ValueError("TN11 must cover the three existing soft error pairs")
    for card in cards.values():
        source = seeds[card["source_profile_record_id"]]
        scores = {criterion: float(source["bands"][key]) for criterion, key in zip(CRITERIA, band_keys)}
        levels = card["target_levels"]
        if (levels != source["final_levels"] or set(levels) != set(gen.FEATURES)
                or any(type(level) is not int or (feature, level) not in labels for feature, level in levels.items())
                or card["stored_component_reference"] != scores
                or card["stored_raw_mean_reference"] != sum(scores.values()) / 4
                or card.get("new_score_labels") is not None or card.get("new_feature_labels") is not None
                or card["prompt_text"] != prompts[card["prompt_id"]]["prompt_text"]):
            raise ValueError("Frozen source profile, reference scores or new question changed")
        subset = [job for job in jobs if job["block_id"] == card["block_id"]]
        if Counter((job["condition"], job["replicate"]) for job in subset) != {
                (condition, replicate): 1 for condition in ARMS for replicate in (1, 2)}:
            raise ValueError("Every question/profile block needs four groups and two independent draws")
    for profile in design["generation_profile_ids"]:
        original = components["original_realisation"][profile]
        clarified = components["clarified_realisation"][profile]
        if set(original) != set(CRITERIA) or set(clarified) != set(CRITERIA):
            raise ValueError("Every realization package must cover all four criteria")
        if any(original[c] != clarified[c] for c in ("TR", "CC", "LR")):
            raise ValueError("TN11 clarification changes only the GRA realization note")
    if jobs != prepare_inventory(design, cards_document, prompts_document, components, labels):
        raise ValueError("Frozen requests differ from canonical assembly or balanced execution order")
    for job in jobs:
        user = job["request"]["input"][1]["content"]
        if ("NUMERICAL CRITERION TARGETS" in user or "GLOBAL LEARNER PROFILE" not in user
                or any(profile in user or seeds[profile]["essay"] in user for profile in design["generation_profile_ids"])):
            raise ValueError("Numerical targets or source-identifying text leaked into generation")
    for card in cards.values():
        for condition in ARMS:
            pair = [job["request"] for job in jobs if job["block_id"] == card["block_id"] and job["condition"] == condition]
            if pair[0] != pair[1]:
                raise ValueError("Independent draws must use byte-identical requests")
    if (source_review.get("status") != "inherited_confirmed_TN10_stage_a"
            or set(source_review.get("references", {})) != {"MS_14", "MS_103"}):
        raise ValueError("Inherited Stage A reference snapshot is incomplete")
    for profile, refs in source_review["references"].items():
        card = next(c for c in cards.values() if c["source_profile_record_id"] == profile)
        if refs.get("stored") != card["stored_component_reference"] or set(refs.get("fresh", {})) != set(CRITERIA):
            raise ValueError("Stored and fresh source references must remain separate")
        for value in refs["fresh"].values():
            if type(value) not in (int, float) or not 0 <= value <= 9 or value * 2 != int(value * 2):
                raise ValueError("Invalid fresh source-reference score")
    source_refs = source_review.get("source_refs", {})
    score_files = [project_path(p) for p in source_refs if p.endswith("/source_review/scores.json")]
    mapping_files = [project_path(p) for p in source_refs if p.endswith("/source_review/private_mapping.json")]
    if len(score_files) != 1 or len(mapping_files) != 1:
        raise ValueError("Source snapshot must identify the inherited reviews and private source mapping")
    reviewed = {row["review_id"]: row for row in read_json(score_files[0])["items"]}
    for row in read_json(mapping_files[0])["items"]:
        if row["record_id"] in source_review["references"]:
            fresh = {criterion: reviewed[row["review_id"]][criterion] for criterion in CRITERIA}
            if source_review["references"][row["record_id"]]["fresh"] != fresh:
                raise ValueError("Fresh source references differ from the confirmed inherited review")
    subset = config.get("second_rater_item_ids", [])
    selected = [job for job in jobs if job["item_id"] in subset]
    if (len(set(subset)) != 16 or len(selected) != 16
            or Counter(job["condition"] for job in selected) != dict.fromkeys(ARMS, 4)
            or {cards[job["block_id"]]["prompt_id"] for job in selected} != set(design["question_ids"])
            or Counter(cards[job["block_id"]]["source_profile_record_id"] for job in selected)
               != dict.fromkeys(design["generation_profile_ids"], 8)):
        raise ValueError("Preselected balanced sixteen-response second-rater subset is invalid")
    if "planned_review_mapping" in paths:
        planned = read_json(paths["planned_review_mapping"])
        order = [job["item_id"] for job in jobs]
        random.Random(config["review_shuffle_seed"]).shuffle(order)
        expected = [{"review_id": f"U{number:03d}", "item_id": item_id,
                     "second_rater_subset": item_id in subset}
                    for number, item_id in enumerate(order, 1)]
        if planned.get("review_shuffle_seed") != config["review_shuffle_seed"] or planned.get("items") != expected:
            raise ValueError("Preplanned opaque review mapping differs from the frozen shuffle")
    return {"config": config, "config_path": Path(path).resolve(), "jobs": jobs,
            "design": design, "cards": cards, "labels": labels, "paths": paths,
            "components": components, "source_review": source_review}


def build_request(job: dict, previous_problems: list[str] | None = None) -> dict:
    request = copy.deepcopy(job["request"])
    if previous_problems:
        request["input"][1]["content"] += (
            "\n\nSTRUCTURAL RETRY\nAn earlier independent response failed these checks: "
            + "; ".join(previous_problems)
            + ". Generate a fresh response following the same writing instructions. "
            "Meet the requested word count, paragraph and output-format requirements.\n")
    return request


def frozen_config(bundle: dict) -> dict:
    return {"runtime_config": bundle["config"], "runtime_sha256": sha256_file(bundle["config_path"]),
            "code_sha256": {"runner": sha256_file(Path(__file__)),
                "response_helpers": sha256_file(Path(gen.__file__)),
                "overlap_helpers": sha256_file(Path(overlap.__file__))}}




def verify_run(run: Path, manifest: dict, bundle: dict, allow_in_flight: tuple[str, ...] = ()) -> None:
    jobs = bundle["jobs"]
    if list(manifest.get("items", {})) != [j["item_id"] for j in jobs]:
        raise ValueError("Saved TN11 inventory/order changed")
    for job in jobs:
        item = manifest["items"][job["item_id"]]
        if (item.get("item_id") != job["item_id"] or item.get("condition") != job["condition"]
                or item.get("block_id") != job["block_id"]
                or item.get("replicate") != job["replicate"]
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
        if relative not in DERIVED_EXPORTS | {"source_reference_snapshot_private.json"}:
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
            "requested_feature_levels": card["target_levels"],
            "essay": saved_path(run, item["essay_path"]).read_text().strip()})
    atomic_write_text(run / "synthetic_candidates.jsonl",
                      "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in candidates))
    exported = ["synthetic_candidates.jsonl", "source_reference_snapshot_private.json"]
    if len(completed) == 48:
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
            rid = f"U{number:03d}"
            essay = saved_path(run, item["essay_path"]).read_text().strip()
            neutral.append({"review_id": rid, "prompt": card["prompt_text"], "essay": essay})
            mapping.append({"review_id": rid, "item_id": sid, "condition": item["condition"],
                "block_id": item["block_id"], "replicate": item["replicate"],
                "source_profile_record_id": card["source_profile_record_id"],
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
        guide += [bundle["paths"]["addendum"].read_text(encoding="utf-8"), "",
                  "### Grammatical feature scales", "",
                  "These are the complete schema scales, not requested output levels.", "",
                  "| Feature | Ordinal level | Description |", "|---|---:|---|"]
        with bundle["paths"]["schema"].open(encoding="utf-8", newline="") as source:
            for level in csv.DictReader(source):
                if level["feature_id"] in GRA_FEATURES:
                    description = (level["level_label"].replace("_", " ") + ". "
                                   + level["feature_definition"]).replace("|", "\\|")
                    guide.append(f"| {level['feature_id']} | {level['level_ordinal']} | {description} |")
        guide.append("")
        for row in neutral:
            guide += [f"### {row['review_id']} — Round B", "",
                "| Feature | Observed level | Exact evidence and successful uses | Uncertainty |",
                "|---|---:|---|---|", "| GRA1 | | | |", "| GRA2 | | | |", "| GRA3 | | | |", "| GRA4 | | | |", "",
                "| Supporting count | Value |", "|---|---:|",
                "| Total sentences | |", "| Error-free sentences | |",
                "| Finite-complex sentences attempted | |", "| Accurate finite-complex sentences | |",
                "| Confirmed grammar/punctuation errors | |", "| Whitespace words | |", "",
                "- Confirmed-error log, minimal fixes and reader impact:",
                "- Uncertain / acceptable constructions:",
                "- Correct non-finite structures and other successful uses:",
                "- Recurrence, distribution and voice:", ""]
        atomic_write_text(run / "scoring_inputs.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in neutral))
        atomic_write_json(run / "id_mapping_private.json", {"researcher_only": True, "items": mapping})
        atomic_write_text(run / "essays_for_review.md", "\n".join(guide))
        pairs = []
        for i, left in enumerate(neutral):
            for right in neutral[i + 1:]:
                pairs.append({"left_review_id": left["review_id"], "right_review_id": right["review_id"],
                    "same_question": left["prompt"] == right["prompt"],
                    **overlap.text_overlap(left["essay"], right["essay"])})
        atomic_write_json(run / "overlap_report.json", {"policy": "All 1128 pairs; descriptive only, no automatic exclusion or rewriting.", "pairs": pairs})
        exported += ["scoring_inputs.jsonl", "id_mapping_private.json", "essays_for_review.md", "overlap_report.json"]
    manifest["exports"] = {name: sha256_file(run / name) for name in exported}
    manifest["export_status"] = "complete"
    atomic_write_json(run / "run_manifest.json", manifest)


def run_batch(bundle: dict, run: Path, *, client: Any = None, client_factory=None,
              resume: bool = False, retry_in_flight: tuple[str, ...] = ()) -> dict:
    frozen = frozen_config(bundle)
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
                    "replicate": j["replicate"],
                    "status": "pending", "attempts": [], "overall_band_label": None,
                    "component_score_labels": None, "feature_labels": None} for j in jobs}}
            atomic_write_json(path, manifest)
            atomic_write_json(run / "source_reference_snapshot_private.json", bundle["source_review"])
            manifest["exports"] = {"source_reference_snapshot_private.json": sha256_file(run / "source_reference_snapshot_private.json")}
            atomic_write_json(path, manifest)
        verify_run(run, manifest, bundle, retry_in_flight)
        for sid in retry_in_flight:
            attempts = manifest["items"][sid]["attempts"]
            if not attempts or attempts[-1]["status"] != "in_flight":
                raise ValueError(f"{sid} has no interrupted in-flight request")
        if all(i["status"] == gen.CANDIDATE for i in manifest["items"].values()):
            manifest.update(candidate_count=48, status="candidates_pending_labeling_and_review")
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
            status="candidates_pending_labeling_and_review" if count == 48 else "incomplete")
        export_outputs(run, manifest, bundle)
        return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Validate all frozen inputs offline; no credentials or API")
    mode.add_argument("--preview", type=Path, help="Copy the 48 first requests to a new file offline")
    mode.add_argument("--generate", action="store_true", help="Explicitly execute the prepared 48-response run")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-in-flight", nargs="+", default=[], metavar="ITEM_ID")
    args = parser.parse_args(argv)
    bundle = load_bundle(args.config)
    if not args.generate:
        if args.resume or args.retry_in_flight or args.run_dir:
            raise ValueError("Offline modes cannot be combined with execution or resume options")
        if args.preview:
            if args.preview.exists():
                raise ValueError("Preview requires a new destination")
            atomic_write_json(args.preview, {"status": "offline_preview_not_execution", "api_calls": 0,
                                            "items": bundle["jobs"]})
            print("Saved 48 unchanged offline requests; API calls: 0")
        else:
            print("Verified 48 frozen requests, six complete cards, factorial isolation, source references and high reasoning; API calls: 0")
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
                       retry_in_flight=tuple(args.retry_in_flight))
    print(f"Saved {result['candidate_count']}/48 candidates; observed labels remain unassigned")
    return 0 if result["candidate_count"] == COUNT else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError) as exc:
        print(f"Generation stopped: {exc}", file=sys.stderr)
        raise SystemExit(2) from None


