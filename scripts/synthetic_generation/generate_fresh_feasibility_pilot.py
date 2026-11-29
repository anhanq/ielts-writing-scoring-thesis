#!/usr/bin/env python3
"""Generate six independent conventional/controlled pairs under CG_L_EP_v2.

Import, validation and --preview are offline. Only the live main() path creates
an API client. Generation targets are never assigned as observed score labels.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import random
import re
from string import Template
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file
from scripts.shared.project_paths import resolve_project_path
from scripts.synthetic_generation import generate_target_baselines as gen
from scripts.synthetic_generation import generate_fresh_prompt_pilot as fresh

CONFIG = ROOT / "experiments/fresh_feasibility_pilot/v1/batch_config.json"
RUN_KIND = "fresh_question_feasibility_pilot_v1"
METHOD_ID = "CG_L_EP_v2"
CONDITIONS = ("conventional", "controlled")
NEUTRAL_IDS = tuple(f"N{i:03d}" for i in range(1, 13))
ITEM_KEYS = (
    "synthetic_id", "condition", "pair_id", "source_prompt_id", "canonical_prompt_id",
    "prompt_text", "intended_overall_band", "source_card_id", "source_profile_record_id",
    "error_profile_id", "error_category_ids", "lexical_applied", "eligibility",
)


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


def checked_ref(ref: dict) -> Path:
    path = resolve_project_path(ref["path"])
    if sha256_file(path) != ref["sha256"]:
        raise ValueError(f"Frozen input changed: {ref['path']}")
    return path


def checked_path(run: Path, relative: str) -> Path:
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError("Run artifact paths must be relative")
    path = (run / relative).resolve()
    if not path.is_relative_to(run.resolve()):
        raise ValueError("Run artifact path escapes its directory")
    return path


def load_lifecycle(path: Path) -> dict | None:
    if not path.is_file():
        return None
    lifecycle = read_json(path)
    if (not isinstance(lifecycle, dict)
            or not isinstance(lifecycle.get("status"), str)
            or not lifecycle["status"].strip()):
        raise ValueError("Lifecycle marker requires a non-empty status")
    return lifecycle


def require_live_plan(bundle: dict) -> None:
    lifecycle = bundle.get("lifecycle")
    # Recheck an external lifecycle marker even if the bundle predates it.
    if bundle.get("lifecycle_path"):
        lifecycle = load_lifecycle(Path(bundle["lifecycle_path"])) or lifecycle
    for state in (bundle["config"], lifecycle or {}):
        if state.get("status", "").startswith("superseded"):
            replacement = state.get("superseded_by", "the replacement diagnostic protocol")
            raise ValueError(
                "This feasibility plan is superseded and cannot be run or resumed. "
                f"Replacement: {replacement}. Use --preview only for archival inspection."
            )


def load_bundle(path: Path = CONFIG) -> dict:
    path = Path(path).resolve()
    config = read_json(path)
    lifecycle_path = path.with_name("lifecycle.json")
    lifecycle = load_lifecycle(lifecycle_path)
    if (config.get("experiment_kind") != RUN_KIND
            or config.get("planned_essays") != 12
            or config.get("conditions") != list(CONDITIONS)):
        raise ValueError("Expected six questions and twelve independent two-arm candidates")
    if set(config["prompt_templates"]) != {"developer", "conventional", "controlled", "error_profile"}:
        raise ValueError("Unexpected prompt-template inventory")
    refs = {key: checked_ref(config[key]) for key in (
        "method_spec", "feature_schema", "source_prompts", "selection_audit",
        "target_cards", "error_profiles",
    )}
    for name in ("card_source_audit", "lexical_adaptations"):
        if name in config:
            refs[name] = checked_ref(config[name])
    template_paths = {key: checked_ref(ref) for key, ref in config["prompt_templates"].items()}
    method = read_json(refs["method_spec"])
    if method.get("method_id") != METHOD_ID:
        raise ValueError("This runner requires CG_L_EP_v2")
    expected_components = {
        "developer": method["composition"]["developer"],
        "controlled": method["composition"]["base_user"],
        "conventional": method["conventional_comparator"]["user_template"],
        "error_profile": method["composition"]["error_suffix"],
    }
    for key, reference in expected_components.items():
        if sha256_file(template_paths[key]) != reference["sha256"]:
            raise ValueError(f"Template differs from the selected method: {key}")
    if sha256_file(refs["error_profiles"]) != method["composition"]["error_profiles"]["sha256"]:
        raise ValueError("Error-profile definitions differ from the selected method")
    if sha256_file(refs["feature_schema"]) != method["source_artifacts"]["feature_schema"]["sha256"]:
        raise ValueError("Feature definitions differ from the selected method")
    overrides = config.get("generator_overrides", {})
    if (not isinstance(overrides, dict)
            or set(overrides) - {"reasoning_effort"}
            or (overrides and overrides["reasoning_effort"]
                not in ("low", "medium", "high", "xhigh", "max"))):
        raise ValueError("Only an explicit reasoning_effort generator override is supported")
    if overrides and not str(config.get("generator_override_rationale", "")).strip():
        raise ValueError("A batch reasoning override requires a recorded rationale")
    expected_generator = {**method["generator"], **overrides}
    if (config["generator"] != expected_generator
            or config["shared_generation_constraints"] != method["shared_generation_constraints"]):
        raise ValueError("Generator differs from the selected method and declared override, or structural constraints changed")
    constraints = config["shared_generation_constraints"]
    if (constraints["word_count_range"] != [250, 330]
            or constraints["min_paragraphs"] != 3
            or constraints["max_attempts_per_item"] != 3
            or constraints["independent_requests"] is not True):
        raise ValueError("The feasibility batch retains the fixed common constraints")
    prompts_file, cards_file = read_json(refs["source_prompts"]), read_json(refs["target_cards"])
    prompts, cards = prompts_file["items"], cards_file["items"]
    if len(prompts) != 6 or len(cards) != 6:
        raise ValueError("Expected exactly six questions and six target cards")
    by_id = {row["prompt_id"]: row for row in prompts}
    pids = [item["prompt_id"] for item in cards]
    if len(by_id) != 6 or len(set(pids)) != 6 or set(pids) != set(by_id):
        raise ValueError("Questions and cards must match one-to-one")
    if len({row["canonical_prompt_id"] for row in prompts}) != 6:
        raise ValueError("Duplicate canonical question")
    if len({fresh.normalized_question(row["prompt_text"]) for row in prompts}) != 6:
        raise ValueError("Duplicate question text")
    selection = read_json(refs["selection_audit"])
    for relative, digest in selection.get("source_sha256", {}).items():
        if sha256_file(resolve_project_path(relative)) != digest:
            raise ValueError(f"Prompt screening source changed: {relative}")
    selected = selection.get("selected")
    if selected is not None:
        selected_ids = [row.get("prompt_id", row.get("metadata", {}).get("source_prompt_id"))
                        for row in selected]
        if len(selected_ids) != 6 or set(selected_ids) != set(pids):
            raise ValueError("Selection audit does not match the configured questions")
    prior = (set(config.get("prior_prompt_ids", [])) | set(selection.get("prior_prompt_ids", []))
             | set(selection.get("prior_external_aliases", [])))
    if set(pids) & prior:
        raise ValueError("A question was already used in a previous development pilot")
    for document in (cards_file, read_json(refs["card_source_audit"]) if "card_source_audit" in refs else {}):
        for relative, digest in document.get("input_sha256", {}).items():
            if sha256_file(resolve_project_path(relative)) != digest:
                raise ValueError(f"Target-card source changed: {relative}")
        for reference in document.get("source_refs", {}).values():
            checked_ref(reference)
    seed_ref = cards_file.get("source_refs", {}).get("profile_library")
    source_seeds = {}
    if seed_ref is not None:
        source_seeds = {row["record_id"]: row for row in (
            json.loads(line) for line in checked_ref(seed_ref).read_text(encoding="utf-8").splitlines()
            if line.strip())}
    lexical = read_json(refs["lexical_adaptations"]) if "lexical_adaptations" in refs else None
    if lexical is not None:
        checked_ref(lexical["source_L_specification"])
        adaptations = {row["prompt_id"]: row for row in lexical["items"]}
        if len(adaptations) != len(lexical["items"]):
            raise ValueError("Duplicate lexical adaptation")
        if set(adaptations) != {item["prompt_id"] for item in cards if item.get("lexical_applied")}:
            raise ValueError("Lexical adaptations do not match applicable cards")
    profiles = {row["profile_id"]: row for row in read_json(refs["error_profiles"])["profiles"]}
    if set(profiles) != {"EP_A", "EP_B", "EP_C"}:
        raise ValueError("Expected the existing three focal error profiles")
    labels = gen.load_level_labels(refs["feature_schema"])
    for item in cards:
        pid = item["prompt_id"]
        if not re.fullmatch(r"[A-Za-z0-9_]+", pid) or not item.get("source_card_id"):
            raise ValueError("Invalid prompt or target-card ID")
        prompt = by_id[pid]
        eligibility = prompt["eligibility"]
        if (prompt.get("human_verified") is not True or not prompt.get("provenance")
                or not prompt["prompt_text"].strip()
                or eligibility.get("exact_seed_overlap") is not False
                or eligibility.get("exact_prior_pilot_overlap") is not False
                or not eligibility.get("test_overlap_status")):
            raise ValueError(f"Question eligibility/provenance incomplete: {pid}")
        band = item["intended_overall_band"]
        if (type(band) not in (int, float) or not 0 <= band <= 9
                or band * 2 != int(band * 2)):
            raise ValueError(f"Invalid approximate target band: {pid}")
        levels = item["controlled_target_levels"]
        if (set(levels) != set(gen.FEATURES)
                or any(type(v) is not int or (f, v) not in labels for f, v in levels.items())):
            raise ValueError(f"Incomplete/out-of-schema 17-feature profile: {pid}")
        source_levels = item.get("source_feature_levels")
        if source_levels is not None:
            if set(source_levels) != set(gen.FEATURES):
                raise ValueError(f"Incomplete source profile: {pid}")
            expected_changes = {f: {"source_level": source_levels[f], "target_level": levels[f]}
                                for f in gen.FEATURES if source_levels[f] != levels[f]}
            if item.get("profile_adjustments") != expected_changes:
                raise ValueError(f"Unrecorded target-profile adjustments: {pid}")
        if source_seeds:
            source = source_seeds.get(item["source_profile_record_id"])
            if (source is None or not source.get("complete_17_features")
                    or source.get("selection_flags")
                    or source.get("selection_status") != "candidate_for_target_card"
                    or source_levels != source["final_levels"]):
                raise ValueError(f"Source vector differs from its eligible complete seed: {pid}")
        if item.get("target_context_evidence_status") != "unvalidated_transfer":
            raise ValueError("New-question profiles must retain unvalidated-transfer status")
        if (not item.get("source_profile_record_id")
                or not item["control"]["instruction"].strip()
                or set(item["profile_realisation"]) != {"TR", "CC", "LR", "GRA"}
                or any(not isinstance(v, str) or not v.strip()
                       for v in item["profile_realisation"].values())):
            raise ValueError(f"Incomplete target-card control/provenance: {pid}")
        if item["error_profile_id"] not in profiles:
            raise ValueError(f"Unknown focal error profile: {pid}")
        if lexical is not None and item.get("lexical_applied"):
            adaptation = adaptations[pid]
            if (adaptation["final_control_instruction"] != item["control"]["instruction"]
                    or adaptation["final_LR_realisation"] != item["profile_realisation"]["LR"]
                    or adaptation["adaptation_id"] != item["lexical_adaptation_id"]
                    or item["controlled_target_levels"]["LR4"] <= 0):
                raise ValueError(f"Documented L wording/applicability differs from its card: {pid}")
        if item.get("overall_band_label", "missing") is not None or item.get("feature_labels", "missing") is not None:
            raise ValueError("Generation targets must not be assigned as observed labels")
    if Counter(item["error_profile_id"] for item in cards) != {"EP_A": 2, "EP_B": 2, "EP_C": 2}:
        raise ValueError("The six controlled slots assign each focal profile twice")
    expected = {f"FEAS1_{pid}_{suffix}" for pid in pids for suffix in gen.CONDITIONS.values()}
    if len(config["execution_order"]) != 12 or set(config["execution_order"]) != expected:
        raise ValueError("Execution order must contain each of the twelve jobs exactly once")
    if type(config["review_shuffle_seed"]) is not int:
        raise ValueError("Review shuffle seed must be an integer")
    return {"config": config, "config_sha256": sha256_file(path), "cards": cards,
            "lifecycle": lifecycle, "lifecycle_path": str(lifecycle_path),
            "prompts": by_id, "profiles": profiles, "labels": labels,
            "templates": {key: file.read_text(encoding="utf-8") for key, file in template_paths.items()},
            "selection": selection}


def error_suffix(bundle: dict, profile_id: str) -> str:
    tendencies = bundle["profiles"][profile_id]["tendencies"]
    lines = [f"- {row['name']}: {row['instruction']}" for row in tendencies]
    return Template(bundle["templates"]["error_profile"]).substitute(error_tendencies="\n".join(lines))


def prepare_jobs(bundle: dict) -> list[dict]:
    jobs = {}
    for item in bundle["cards"]:
        prompt = bundle["prompts"][item["prompt_id"]]
        for condition, suffix in gen.CONDITIONS.items():
            controlled = condition == "controlled"
            sid = f"FEAS1_{item['prompt_id']}_{suffix}"
            user_prompt = gen.build_user_prompt(
                {"prompt": {"prompt_text": prompt["prompt_text"]}}, item, condition,
                bundle["labels"], bundle["templates"][condition],
                bundle["config"]["shared_generation_constraints"],
            )
            if controlled:
                user_prompt += error_suffix(bundle, item["error_profile_id"])
            jobs[sid] = {
                "synthetic_id": sid, "condition": condition, "pair_id": item["prompt_id"],
                "source_prompt_id": item["prompt_id"], "canonical_prompt_id": prompt["canonical_prompt_id"],
                "prompt_text": prompt["prompt_text"], "intended_overall_band": item["intended_overall_band"],
                "source_card_id": item["source_card_id"],
                "source_profile_record_id": item["source_profile_record_id"] if controlled else None,
                "error_profile_id": item["error_profile_id"] if controlled else None,
                "error_category_ids": bundle["profiles"][item["error_profile_id"]]["category_ids"] if controlled else [],
                "lexical_applied": bool(item.get("lexical_applied", False)) if controlled else False,
                "eligibility": prompt["eligibility"],
                "developer_prompt": bundle["templates"]["developer"], "user_prompt": user_prompt,
            }
    return [jobs[sid] for sid in bundle["config"]["execution_order"]]


def frozen_config(bundle: dict, settings: dict, jobs: list[dict]) -> dict:
    return {"experiment": bundle["config"], "experiment_sha256": bundle["config_sha256"],
            "method_id": METHOD_ID, "generator": dict(settings),
            "code_sha256": {name: sha256_file(Path(module)) for name, module in {
                "runner": __file__, "generation_helpers": gen.__file__, "overlap_helpers": fresh.__file__,
            }.items()},
            "request_sha256_by_item": {job["synthetic_id"]: gen.json_hash(gen.build_request(job, settings)) for job in jobs}}


def verify_run(run: Path, manifest: dict, jobs: list[dict], settings: dict,
               allow_in_flight: tuple[str, ...] = ()) -> None:
    if list(manifest.get("items", {})) != [job["synthetic_id"] for job in jobs]:
        raise ValueError("Run job inventory or execution order changed")
    for job in jobs:
        item = manifest["items"][job["synthetic_id"]]
        if any(item.get(key) != job[key] for key in ITEM_KEYS):
            raise ValueError(f"Stored job provenance changed: {job['synthetic_id']}")
        if item.get("overall_band_label") is not None or item.get("feature_labels") is not None:
            raise ValueError("Generation manifest cannot contain observed score/feature labels")
        if item["status"] not in {"pending", "in_progress", "api_error", "structural_retry_needed",
                                  "attempts_exhausted", gen.CANDIDATE}:
            raise ValueError("Unknown generation-item status")
        for index, attempt in enumerate(item["attempts"]):
            if attempt.get("attempt") != index + 1 or attempt.get("status") not in {
                "in_flight", "recorded", "api_error", "interrupted_retry_acknowledged"
            }:
                raise ValueError("Unknown attempt status or changed attempt order")
            for kind in ("request", "response"):
                if f"{kind}_path" in attempt:
                    file = checked_path(run, attempt[f"{kind}_path"])
                    if not file.is_file() or sha256_file(file) != attempt[f"{kind}_sha256"]:
                        raise ValueError(f"Saved {kind} changed or missing")
            previous = item["attempts"][index-1].get("structural_problems") if index else None
            if read_json(checked_path(run, attempt["request_path"])) != gen.build_request(job, settings, previous):
                raise ValueError("Saved API request differs from the planned condition")
            if attempt["status"] == "in_flight":
                if job["synthetic_id"] not in allow_in_flight or index != len(item["attempts"]) - 1:
                    raise ValueError("Interrupted in-flight request: inspect saved request/provider records, then use --resume --retry-in-flight ID")
            if attempt["status"] == "recorded":
                response = read_json(checked_path(run, attempt["response_path"]))
                if (gen.sha256_text(response["essay"]) != response["essay_sha256"]
                        or gen.word_count(response["essay"]) != response["word_count"]
                        or any(attempt.get(key) != value for key, value in response.items()
                               if key not in {"essay", "essay_sha256"})):
                    raise ValueError("Saved response metadata or essay changed")
        if item["status"] == gen.CANDIDATE:
            if not item["attempts"]:
                raise ValueError("Completed candidate has no recorded response")
            last = item["attempts"][-1]
            response = read_json(checked_path(run, last["response_path"]))
            file = checked_path(run, item["essay_path"])
            if (last["status"] != "recorded" or response["structural_problems"]
                    or sha256_file(file) != item["essay_sha256"]
                    or file.read_text(encoding="utf-8") != response["essay"] + "\n"
                    or item["word_count"] != response["word_count"]):
                raise ValueError("Completed candidate differs from its accepted response")
        elif (run / f"essays/{job['synthetic_id']}.txt").exists():
            raise ValueError("Unregistered candidate essay exists")
    for relative, digest in manifest.get("exports", {}).items():
        file = checked_path(run, relative)
        if not file.is_file() or sha256_file(file) != digest:
            raise ValueError("Saved export changed or missing")


def export_outputs(run: Path, manifest: dict, bundle: dict) -> None:
    gen.export_candidates(run, manifest)
    exported = ["synthetic_candidates.jsonl"]
    items = [item for item in manifest["items"].values() if item["status"] == gen.CANDIDATE]
    if len(items) == 12:
        random.Random(bundle["config"]["review_shuffle_seed"]).shuffle(items)
        neutral, mapping = [], []
        text = ["# Essays for independent assessment", "", "Question and essay only; planned conditions, targets and profiles withheld.", ""]
        for rid, item in zip(NEUTRAL_IDS, items):
            essay = checked_path(run, item["essay_path"]).read_text(encoding="utf-8").strip()
            neutral.append({"review_id": rid, "prompt": item["prompt_text"], "essay": essay})
            mapping.append({"review_id": rid, **{key: item[key] for key in ITEM_KEYS if key != "prompt_text"}})
            text.extend([f"## {rid}", "", "**Question**", "", item["prompt_text"], "", "**Essay**", "", essay, ""])
        atomic_write_text(run / "scoring_inputs.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in neutral))
        atomic_write_json(run / "id_mapping_private.json", {"items": mapping})
        atomic_write_text(run / "essays_for_review.md", "\n".join(text))
        overlaps = []
        for index, left in enumerate(items):
            for right in items[index+1:]:
                overlaps.append({"left_synthetic_id": left["synthetic_id"], "right_synthetic_id": right["synthetic_id"],
                    "same_question": left["source_prompt_id"] == right["source_prompt_id"],
                    **fresh.text_overlap(checked_path(run, left["essay_path"]).read_text(encoding="utf-8"),
                                         checked_path(run, right["essay_path"]).read_text(encoding="utf-8"))})
        atomic_write_json(run / "overlap_report.json", {
            "method": "All 66 pairs; unique contiguous 4-, 5- and 12-token spans after lowercase English tokenisation with apostrophes. Spans may cross sentence boundaries.",
            "policy": "Researcher diagnostic only. No automatic exclusion, rewriting or assertion that paraphrases are absent.",
            "pairs": overlaps})
        exported.extend(["scoring_inputs.jsonl", "id_mapping_private.json", "essays_for_review.md", "overlap_report.json"])
    manifest["exports"] = {name: sha256_file(run / name) for name in exported}
    atomic_write_json(run / "run_manifest.json", manifest)


def run_batch(bundle: dict, settings: dict, jobs: list[dict], run: Path,
              client: Any = None, *, resume: bool = False, client_factory=None,
              retry_in_flight: tuple[str, ...] = ()) -> dict:
    require_live_plan(bundle)
    run = Path(run).resolve()
    frozen = frozen_config(bundle, settings, jobs)
    ids = {job["synthetic_id"] for job in jobs}
    if retry_in_flight and (not resume or len(set(retry_in_flight)) != len(retry_in_flight)
                            or not set(retry_in_flight).issubset(ids)):
        raise ValueError("Explicit in-flight retry requires --resume and valid unique synthetic IDs")
    path = run / "run_manifest.json"
    if resume:
        if not path.is_file():
            raise ValueError("No feasibility run to resume")
    else:
        run.mkdir(parents=True, exist_ok=False)
    with (run / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            manifest = read_json(path)
            if manifest.get("run_kind") != RUN_KIND or manifest.get("config") != frozen:
                raise ValueError("Frozen configuration/settings/code changed; use a new run directory")
        else:
            manifest = {"run_kind": RUN_KIND, "created_at": gen.now_utc(), "config": frozen,
                        "status": "in_progress", "items": {}}
            for job in jobs:
                manifest["items"][job["synthetic_id"]] = {
                    **{key: job[key] for key in ITEM_KEYS}, "status": "pending", "attempts": [],
                    "overall_band_label": None, "feature_labels": None,
                }
            atomic_write_json(path, manifest)
        verify_run(run, manifest, jobs, settings, retry_in_flight)
        for sid in retry_in_flight:
            attempts = manifest["items"][sid]["attempts"]
            if not attempts or attempts[-1]["status"] != "in_flight":
                raise ValueError(f"{sid} does not have an interrupted in-flight request")
        if all(item["status"] == gen.CANDIDATE for item in manifest["items"].values()):
            manifest.update(candidate_count=12, status="candidates_pending_labeling_and_review")
            manifest.setdefault("finished_at", gen.now_utc())
            export_outputs(run, manifest, bundle)
            return manifest
        if client is None:
            if client_factory is None:
                raise ValueError("A client or client_factory is required for live generation")
            client = client_factory()
        for sid in retry_in_flight:
            manifest["items"][sid]["attempts"][-1].update(
                status="interrupted_retry_acknowledged", acknowledged_at=gen.now_utc())
        atomic_write_json(path, manifest)
        constraints = bundle["config"]["shared_generation_constraints"]
        for job in jobs:
            item = manifest["items"][job["synthetic_id"]]
            if item["status"] == gen.CANDIDATE:
                continue
            for number in range(len(item["attempts"]) + 1, constraints["max_attempts_per_item"] + 1):
                stem = f"attempts/{job['synthetic_id']}_{number:02d}"
                req_path, res_path = stem + ".request.json", stem + ".response.json"
                if (run / req_path).exists() or (run / res_path).exists():
                    raise ValueError("Unregistered attempt exists; inspect it before resuming")
                previous = item["attempts"][-1].get("structural_problems") if item["attempts"] else None
                request = gen.build_request(job, settings, previous)
                atomic_write_json(run / req_path, request)
                attempt = {"attempt": number, "started_at": gen.now_utc(), "status": "in_flight",
                           "request_path": req_path, "request_sha256": sha256_file(run / req_path)}
                item["attempts"].append(attempt)
                item["status"] = manifest["status"] = "in_progress"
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
                    raise RuntimeError(f"{job['synthetic_id']}: API error ({type(exc).__name__}); inspect before --resume") from None
                record = gen.response_record(response, constraints)
                atomic_write_json(run / res_path, record)
                attempt.update(status="recorded", response_path=res_path,
                               response_sha256=sha256_file(run / res_path),
                               **{key: value for key, value in record.items() if key not in {"essay", "essay_sha256"}})
                if record["structural_problems"]:
                    item["status"] = "structural_retry_needed"
                else:
                    ep = f"essays/{job['synthetic_id']}.txt"
                    if (run / ep).exists():
                        raise ValueError("Candidate essay already exists")
                    atomic_write_text(run / ep, record["essay"] + "\n")
                    item.update(status=gen.CANDIDATE, essay_path=ep,
                                essay_sha256=sha256_file(run / ep), word_count=record["word_count"])
                atomic_write_json(path, manifest)
                if item["status"] == gen.CANDIDATE:
                    print(f"{job['synthetic_id']}: saved ({item['word_count']} words); labels pending")
                    break
            if item["status"] != gen.CANDIDATE:
                item["status"] = "attempts_exhausted"
                atomic_write_json(path, manifest)
        count = sum(item["status"] == gen.CANDIDATE for item in manifest["items"].values())
        manifest.update(candidate_count=count, finished_at=gen.now_utc(),
                        status="candidates_pending_labeling_and_review" if count == 12 else "incomplete")
        export_outputs(run, manifest, bundle)
        return manifest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--run-dir", type=Path, help="Default: recommended_run_dir in config")
    parser.add_argument("--preview", type=Path, help="Write requests to a new file, entirely offline")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-in-flight", nargs="+", default=[], metavar="SYNTHETIC_ID")
    parser.add_argument("--model", help="Explicitly override model for both arms; new run required")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high", "xhigh", "max"))
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    bundle = load_bundle(args.config)
    settings = gen.runtime_settings(bundle["config"], args.model, args.reasoning_effort)
    jobs = prepare_jobs(bundle)
    if args.preview:
        if args.resume or args.retry_in_flight or args.preview.exists():
            raise ValueError("Preview requires a new file and cannot be combined with resume/retry")
        atomic_write_json(args.preview, {"status": "preview_only_no_generation", "api_calls": 0,
            "config": frozen_config(bundle, settings, jobs),
            "requests": [{"synthetic_id": job["synthetic_id"], "condition": job["condition"],
                          "request": gen.build_request(job, settings)} for job in jobs]})
        print(f"Saved {len(jobs)} offline request previews; API calls: 0")
        return 0
    require_live_plan(bundle)
    run = args.run_dir or resolve_project_path(bundle["config"]["recommended_run_dir"])

    def create_client():
        load_project_environment()
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY is required in the shell or project .env")
        try:
            from openai import OpenAI
        except ImportError:
            raise ValueError("Install the project requirements before live generation") from None
        return OpenAI(api_key=key, max_retries=0, timeout=settings["timeout_seconds"])

    result = run_batch(bundle, settings, jobs, run, resume=args.resume,
                       retry_in_flight=tuple(args.retry_in_flight), client_factory=create_client)
    print(f"Saved {result['candidate_count']}/12 candidates to {run}; no observed labels assigned")
    return 0 if result["candidate_count"] == 12 else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError) as exc:
        print(f"Generation stopped: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
