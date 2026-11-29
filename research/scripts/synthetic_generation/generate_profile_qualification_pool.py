#!/usr/bin/env python3
"""TN15: 120 empirical-profile requests across private goals 4.0–7.5.

The PROFILE_ONLY framework is generalized to eight unchanged seed vectors.
No numeric band, source essay or source grade is supplied to the model.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import fcntl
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
from scripts.synthetic_generation import generate_profile_realisation_followup as common

CONFIG = ROOT / "experiments/profile_qualification_pool/v1/runtime_config.json"
RUN_KIND = "profile_qualification_pool_v1"
COUNT = 120
CRITERIA = ("TR", "CC", "LR", "GRA")
BAND_COUNTS = {4.0: 10, 4.5: 10, 5.0: 20, 5.5: 20, 6.0: 20, 6.5: 20, 7.0: 10, 7.5: 10}
AUDIT_COUNTS = {4.0: 6, 4.5: 4, 5.0: 4, 5.5: 4, 6.0: 4, 6.5: 4, 7.0: 4, 7.5: 6}
JOB_FIELDS = ("item_id", "pair_id", "prompt_id", "source_profile_record_id",
              "desired_overall_band", "stored_component_reference", "condition", "draw")
ARTIFACTS = {"design.json", "source_prompts.json", "selection_audit.json",
             "source_snapshot_PRIVATE.json", "profiles_PRIVATE.json", "target_cards.json",
             "prompt_components.json", "requests_preview.json", "request_checks.json",
             "review_assignment_PRIVATE.json", "audit_selection_PRIVATE.json",
             "EXAMINER_PROTOCOL_EN.md", "feature_levels.csv"}
EXPORTS = {"synthetic_candidates.jsonl", "scoring_inputs.jsonl", "id_mapping_private.json",
           "TN15_All_Responses_Y001_Y120_EN.md", "TN15_Examiner_Audit_36_EN.md",
           "teacher_scores_template.json", "examiner_scores_template.json", "audit_scoring_inputs.jsonl"}
EXPECTED_GENERATOR = {"model": "gpt-6.1-sol", "reasoning_effort": "high",
    "max_output_tokens": 8192, "timeout_seconds": 180, "sdk_max_retries": 0,
    "store": False, "temperature": None, "top_p": None}
read_json, project_path, saved_path = common.read_json, common.project_path, common.saved_path


def assemble_request(card: dict, components: dict, labels: dict) -> dict:
    notes = components["clarified_realisation"][card["source_profile_record_id"]]
    profile = "GLOBAL LEARNER PROFILE\n" + "\n".join(
        f"{f}={card['target_levels'][f]}: {labels[f, card['target_levels'][f]]}" for f in gen.FEATURES)
    realization = "WHOLE-RESPONSE REALISATION\n" + "\n".join(f"{k}: {notes[k]}" for k in CRITERIA)
    parts = ["WRITING TASK\n" + card["prompt_text"], "FORMAT\n" + components["format"], profile,
        realization + "\n\n" + components["whole_response_suffix"],
        "FOCAL LANGUAGE DIFFICULTIES\n" + components["error_tendencies"][card["error_profile_id"]],
        components["focal_suffix"]]
    return {"model": "gpt-6.1-sol", "store": False, "max_output_tokens": 8192,
        "reasoning": {"effort": "high"}, "input": [
            {"role": "developer", "content": components["developer"]},
            {"role": "user", "content": "\n\n".join(parts)}]}


def prepare_jobs(cards: list[dict], design: dict, components: dict, labels: dict) -> list[dict]:
    units = [(c, draw) for c in cards for draw in range(1, c["draws"] + 1)]
    random.Random(design["execution_seed"]).shuffle(units)
    jobs = []
    for card, draw in units:
        request = assemble_request(card, components, labels)
        jobs.append({"item_id": f"TN15_{card['card_id']}_R{draw:02d}", "pair_id": card["card_id"],
            "prompt_id": card["prompt_id"], "source_profile_record_id": card["source_profile_record_id"],
            "desired_overall_band": card["desired_overall_band"],
            "stored_component_reference": card["stored_component_reference"],
            "condition": "PROFILE_ONLY", "draw": draw, "request": request,
            "request_sha256": common.request_hash(request)})
    return jobs


def prepare_audit(jobs: list[dict], design: dict, assignment: list[dict]) -> list[dict]:
    rng = random.Random(design["audit_seed"])
    topics = list(design["question_ids"])
    rng.shuffle(topics)
    by_id = {x["item_id"]: x["review_id"] for x in assignment}
    selected, cursor = [], 0
    for band, n in AUDIT_COUNTS.items():
        for index in range(n):
            question = topics[(cursor + index) % len(topics)]
            options = [j for j in jobs if j["prompt_id"] == question and j["desired_overall_band"] == band]
            item = rng.choice(options)
            selected.append({"review_id": by_id[item["item_id"]], "item_id": item["item_id"],
                "target_stratum": band, "stratum_pool_n": BAND_COUNTS[band], "stratum_audit_n": n,
                "inclusion_probability": n / BAND_COUNTS[band],
                "expansion_weight": BAND_COUNTS[band] / n})
        cursor += n
    return sorted(selected, key=lambda x: x["review_id"])


def load_bundle(path: Path = CONFIG) -> dict:
    path = Path(path).resolve()
    config = read_json(path)
    if (config.get("run_kind") != RUN_KIND or config.get("planned_responses") != COUNT
            or config.get("generator") != EXPECTED_GENERATOR
            or set(config.get("frozen_artifacts", {})) != ARTIFACTS
            or config.get("word_count_range") != [250, 330]
            or config.get("min_paragraphs") != 3 or config.get("max_attempts_per_item") != 3):
        raise ValueError("TN15 frozen inventory, settings or acceptance policy changed")
    documents, paths = {}, {}
    for name, ref in config["frozen_artifacts"].items():
        file = project_path(ref["path"])
        if not file.is_file() or sha256_file(file) != ref["sha256"]:
            raise ValueError(f"Frozen TN15 artifact changed: {name}")
        paths[name] = file
        documents[name] = read_json(file) if name.endswith(".json") else file.read_text()
    snapshot = documents["source_snapshot_PRIVATE.json"]
    for relative, digest in {**snapshot["source_sha256"], **documents["selection_audit.json"]["source_sha256"]}.items():
        if sha256_file(project_path(relative)) != digest:
            raise ValueError(f"Frozen source changed: {relative}")
    design = documents["design.json"]
    if (design["planned_responses"] != COUNT or len(set(design["question_ids"])) != 10
            or design["band_counts"] != {str(k): v for k, v in BAND_COUNTS.items()}):
        raise ValueError("Expected ten questions and frozen 4.0–7.5 allocations")
    prompts = {q["prompt_id"]: q for q in documents["source_prompts.json"]["items"]}
    selection = documents["selection_audit.json"]
    if (len(prompts) != 10 or list(prompts) != design["question_ids"]
            or selection["selected_ids"] != list(prompts)
            or set(prompts) & set(selection["prior_and_reserved_ids"])):
        raise ValueError("Question selection changed or was previously used/reserved")
    seeds = {s["record_id"]: s for s in snapshot["selected_seeds"]}
    profiles = documents["profiles_PRIVATE.json"]["items"]
    if len(profiles) != 8 or {p["desired_overall_band"] for p in profiles} != set(BAND_COUNTS):
        raise ValueError("Exactly eight stored-label seed profiles required")
    components = documents["prompt_components.json"]
    labels = gen.load_level_labels(paths["feature_levels.csv"])
    for profile in profiles:
        seed = seeds[profile["source_profile_record_id"]]
        if (not seed["complete_17_features"] or seed["selection_status"] != "candidate_for_target_card"
                or seed["selection_flags"] or profile["target_levels"] != seed["final_levels"]
                or profile["desired_overall_band"] != float(seed["overall_band"])
                or profile["origin"] != "corpus_observed_annotation_vector"
                or set(profile["target_levels"]) != set(gen.FEATURES)
                or any((f, v) not in labels for f, v in profile["target_levels"].items())):
            raise ValueError("Seed eligibility, original vector or stored label changed")
        expected = dict(zip(CRITERIA, map(float, (seed["bands"][k] for k in (
            "task_response", "coherence_cohesion", "lexical_resource", "grammatical_range_accuracy")))))
        if profile["stored_component_reference"] != expected:
            raise ValueError("Stored component references must not be inferred from features")
        if set(components["clarified_realisation"][seed["record_id"]]) != set(CRITERIA):
            raise ValueError("All four profile-specific realization notes required")
    by_band = {x["desired_overall_band"]: x for x in profiles}
    cards = documents["target_cards.json"]["items"]
    if len(cards) != 80 or {(c["prompt_id"], c["desired_overall_band"]) for c in cards} != {
            (q, b) for q in prompts for b in BAND_COUNTS}:
        raise ValueError("Eighty crossed question/profile cards required")
    for card in cards:
        profile = by_band[card["desired_overall_band"]]
        if (card["prompt_text"] != prompts[card["prompt_id"]]["prompt_text"]
                or card["target_levels"] != profile["target_levels"]
                or card["stored_component_reference"] != profile["stored_component_reference"]
                or card["source_profile_record_id"] != profile["source_profile_record_id"]
                or card["draws"] != BAND_COUNTS[card["desired_overall_band"]] // 10
                or any(card[k] is not None for k in ("observed_overall_band", "observed_component_scores", "observed_feature_levels"))):
            raise ValueError("Card changed or intended values became observed labels")
    jobs = prepare_jobs(cards, design, components, labels)
    if jobs != documents["requests_preview.json"]["items"] or len(jobs) != COUNT:
        raise ValueError("Request inventory differs from frozen assembly")
    if Counter(j["desired_overall_band"] for j in jobs) != BAND_COUNTS:
        raise ValueError("Incorrect target allocation")
    for job in jobs:
        text = job["request"]["input"][1]["content"]
        if ("REQUESTED WRITING LEVEL" in text or "LOCAL WRITING PATTERN" in text
                or "NUMERICAL CRITERION TARGETS" in text
                or any(s["essay"] in text or s["record_id"] in text for s in seeds.values())):
            raise ValueError("Numeric score cue, mandatory L or source identity/text leaked")
    order = [j["item_id"] for j in jobs]
    random.Random(design["review_shuffle_seed"]).shuffle(order)
    assignment = [{"review_id": f"Y{i:03d}", "item_id": sid} for i, sid in enumerate(order, 1)]
    if assignment != documents["review_assignment_PRIVATE.json"]["items"]:
        raise ValueError("Opaque review assignment changed")
    audit = prepare_audit(jobs, design, assignment)
    if audit != documents["audit_selection_PRIVATE.json"]["items"] or len(audit) != 36:
        raise ValueError("Prospective stratified audit changed")
    return {"config": config, "config_path": path, "documents": documents, "jobs": jobs,
        "assignment": assignment, "audit": audit, "cards": {c["card_id"]: c for c in cards}}


def frozen_config(bundle: dict) -> dict:
    return {"runtime_config": bundle["config"], "runtime_sha256": sha256_file(bundle["config_path"]),
        "code_sha256": {"runner": sha256_file(Path(__file__)), "response_helpers": sha256_file(Path(gen.__file__)),
            "path_json_helpers": sha256_file(Path(common.__file__)),
            "atomic_io": sha256_file(ROOT / "scripts/shared/file_io.py")}}


def build_request(job: dict, problems: list[str] | None = None) -> dict:
    return common.build_request(job, problems)


def verify_run(run: Path, manifest: dict, bundle: dict,
               allow_in_flight: tuple[str, ...] = ()) -> None:
    if (manifest.get("run_kind") != RUN_KIND or manifest.get("config") != frozen_config(bundle)
            or list(manifest.get("items", {})) != [j["item_id"] for j in bundle["jobs"]]):
        raise ValueError("Saved inventory, frozen inputs, code or settings changed")
    registered = set()
    for job in bundle["jobs"]:
        item = manifest["items"][job["item_id"]]
        for key in JOB_FIELDS:
            if item.get(key) != job[key]:
                raise ValueError(f"Saved assignment changed: {key}")
        if any(item.get(k) is not None for k in ("overall_band_label",
                "component_score_labels", "feature_labels")):
            raise ValueError("Requested bands must not become observed labels")
        if item.get("status") not in {"pending", "in_progress", "api_error",
                "structural_retry_needed", "attempts_exhausted", gen.CANDIDATE}:
            raise ValueError("Unknown item status")
        if len(item["attempts"]) > 3:
            raise ValueError("Recorded attempt budget exceeded")
        for index, attempt in enumerate(item["attempts"]):
            if attempt["attempt"] != index + 1 or attempt["status"] not in {
                    "in_flight", "recorded", "api_error", "interrupted_retry_acknowledged"}:
                raise ValueError("Invalid saved attempt order/status")
            for kind in ("request", "response"):
                if kind + "_path" in attempt:
                    rel = attempt[kind + "_path"]
                    registered.add(rel)
                    if sha256_file(saved_path(run, rel)) != attempt[kind + "_sha256"]:
                        raise ValueError(f"Recorded {kind} changed")
            previous = item["attempts"][index - 1].get("structural_problems") if index else None
            if read_json(saved_path(run, attempt["request_path"])) != build_request(job, previous):
                raise ValueError("Saved request differs from frozen first/retry prompt")
            if attempt["status"] == "in_flight" and (
                    job["item_id"] not in allow_in_flight or index != len(item["attempts"]) - 1):
                raise ValueError("Interrupted request: inspect before --resume --retry-in-flight ITEM_ID")
            if attempt["status"] == "recorded":
                rec = read_json(saved_path(run, attempt["response_path"]))
                if (gen.sha256_text(rec["essay"]) != rec["essay_sha256"]
                        or gen.word_count(rec["essay"]) != rec["word_count"]
                        or len(rec["essay"].split()) != rec["whitespace_word_count"]
                        or any(attempt.get(k) != v for k, v in rec.items()
                               if k not in {"essay", "essay_sha256"})):
                    raise ValueError("Recorded response content/metadata changed")
        essay_path = run / f"essays/{job['item_id']}.txt"
        if item["status"] == gen.CANDIDATE:
            if not item["attempts"] or item["attempts"][-1]["status"] != "recorded":
                raise ValueError("Candidate has no recorded response")
            rec = read_json(saved_path(run, item["attempts"][-1]["response_path"]))
            if (rec["structural_problems"] or sha256_file(saved_path(run, item["essay_path"]))
                    != item["essay_sha256"] or essay_path.read_text() != rec["essay"] + "\n"
                    or item["word_count"] != rec["word_count"]
                    or item["whitespace_word_count"] != rec["whitespace_word_count"]):
                raise ValueError("Completed candidate changed or failed technical checks")
        elif essay_path.exists():
            raise ValueError("Unregistered essay exists")
    if (run / "attempts").exists():
        actual = {str(p.relative_to(run)) for p in (run / "attempts").glob("*.json")}
        if actual != registered:
            raise ValueError("Unregistered attempt files: inspect before resuming")
    for name, digest in manifest.get("exports", {}).items():
        if name not in EXPORTS:
            raise ValueError("Unknown export")
        if manifest.get("export_status") != "in_progress" and sha256_file(run / name) != digest:
            raise ValueError("Export changed; record examiner results in a separate file")



def export_outputs(run: Path, manifest: dict, bundle: dict) -> None:
    manifest["export_status"] = "in_progress"
    atomic_write_json(run / "run_manifest.json", manifest)
    rows = [{**item, "prompt": bundle["cards"][item["pair_id"]]["prompt_text"],
             "essay": saved_path(run, item["essay_path"]).read_text().strip()}
            for item in manifest["items"].values() if item["status"] == gen.CANDIDATE]
    atomic_write_text(run / "synthetic_candidates.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    names = ["synthetic_candidates.jsonl"]
    if len(rows) == COUNT:
        by_id = {x["item_id"]: x for x in rows}
        neutral, private, blank = [], [], []
        for assignment in bundle["assignment"]:
            item, rid = by_id[assignment["item_id"]], assignment["review_id"]
            neutral.append({"review_id": rid, "prompt": item["prompt"], "essay": item["essay"]})
            private.append({**assignment, **{k: item[k] for k in JOB_FIELDS if k != "item_id"}})
            blank.append({"review_id": rid, "TR": None, "CC": None, "LR": None, "GRA": None,
                "overall_submitted": None, "naturalness": None, "criterion_evidence": {},
                "naturalness_evidence": None, "plausible_adjacent_scores": {}, "revision_log": []})
        audit_ids = {x["review_id"] for x in bundle["audit"]}
        audit_rows = [x for x in neutral if x["review_id"] in audit_ids]
        def packet(title, entries):
            lines = [title, "", bundle["documents"]["EXAMINER_PROTOCOL_EN.md"], ""]
            for row in entries:
                lines += [f"## {row['review_id']}", "", "**Question**", "", row["prompt"], "",
                    "**Essay**", "", row["essay"], "", "| Criterion | Score | Exact evidence |",
                    "|---|---:|---|", "| TR | | |", "| CC | | |", "| LR | | |", "| GRA | | |", "",
                    "- Naturalness and evidence:", "- Plausible adjacent scores:", "- Language uncertainty:", ""]
            lines += ["## Finalization", "", "- Reviewer ID and assessment date:", "- Prior exposure:",
                "- Assistance and exact role, or none:", "- All assigned judgments finalized before disclosure:",
                "- Actual finalization date/time, if known:", ""]
            return "\n".join(lines)
        atomic_write_text(run / "scoring_inputs.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in neutral))
        atomic_write_text(run / "audit_scoring_inputs.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in audit_rows))
        atomic_write_json(run / "id_mapping_private.json", {"researcher_only": True, "items": private,
            "prospective_audit": bundle["audit"]})
        atomic_write_text(run / "TN15_All_Responses_Y001_Y120_EN.md", packet("# TN15 — all responses Y001–Y120", neutral))
        atomic_write_text(run / "TN15_Examiner_Audit_36_EN.md", packet("# TN15 — assigned examiner audit responses", audit_rows))
        metadata = {"reviewer_id": None, "assessment_date": None, "prior_exposure": None,
            "assistance": None, "locked_before_target_disclosure": None, "locked_at": None}
        atomic_write_json(run / "teacher_scores_template.json", {**metadata,
            "scorer_model_id": None, "scoring_prompt_version": None, "label_status": "provisional_model_labels", "items": blank})
        atomic_write_json(run / "examiner_scores_template.json", {**metadata,
            "locked_before_model_scores_disclosure": None,
            "items": [x for x in blank if x["review_id"] in audit_ids]})
        names += sorted(EXPORTS - {"synthetic_candidates.jsonl"})
    manifest["exports"] = {name: sha256_file(run / name) for name in names}
    manifest["export_status"] = "complete"
    atomic_write_json(run / "run_manifest.json", manifest)


def run_batch(bundle: dict, run: Path, *, client: Any = None, client_factory=None,
              resume: bool = False, retry_in_flight: tuple[str, ...] = ()) -> dict:
    run = Path(run).resolve()
    ids = {j["item_id"] for j in bundle["jobs"]}
    if retry_in_flight and (not resume or len(set(retry_in_flight)) != len(retry_in_flight)
                            or not set(retry_in_flight).issubset(ids)):
        raise ValueError("Interrupted retry requires --resume and valid unique IDs")
    if not resume:
        run.mkdir(parents=True, exist_ok=False)
    elif not (run / "run_manifest.json").is_file():
        raise ValueError("No run to resume")
    with (run / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = run / "run_manifest.json"
        if resume:
            manifest = read_json(path)
        else:
            manifest = {"run_kind": RUN_KIND, "created_at": gen.now_utc(),
                "config": frozen_config(bundle), "status": "in_progress", "items": {}}
            for job in bundle["jobs"]:
                manifest["items"][job["item_id"]] = {
                    **{k: job[k] for k in JOB_FIELDS},
                    "status": "pending", "attempts": [], "overall_band_label": None,
                    "component_score_labels": None, "feature_labels": None}
            atomic_write_json(path, manifest)
        verify_run(run, manifest, bundle, retry_in_flight)
        if (resume and manifest.get("export_status") == "complete"
                and all(item["status"] == gen.CANDIDATE for item in manifest["items"].values())):
            return manifest
        for sid in retry_in_flight:
            attempts = manifest["items"][sid]["attempts"]
            if not attempts or attempts[-1]["status"] != "in_flight":
                raise ValueError("Specified item has no last in-flight attempt")
        if any(i["status"] != gen.CANDIDATE and len(i["attempts"]) < 3
               for i in manifest["items"].values()) and client is None:
            if client_factory is None:
                raise ValueError("A client factory is required for live generation")
            client = client_factory()
        for sid in retry_in_flight:
            manifest["items"][sid]["attempts"][-1].update(
                status="interrupted_retry_acknowledged", acknowledged_at=gen.now_utc())
        atomic_write_json(path, manifest)
        for job in bundle["jobs"]:
            item = manifest["items"][job["item_id"]]
            if item["status"] == gen.CANDIDATE:
                continue
            for number in range(len(item["attempts"]) + 1, 4):
                stem = f"attempts/{job['item_id']}_{number:02d}"
                req, res = stem + ".request.json", stem + ".response.json"
                if (run / req).exists() or (run / res).exists():
                    raise ValueError("Attempt files already exist; inspect before resume")
                prior = item["attempts"][-1].get("structural_problems") if item["attempts"] else None
                request = build_request(job, prior)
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
                rec = gen.response_record(response, bundle["config"])
                rec["whitespace_word_count"] = len(rec["essay"].split())
                atomic_write_json(run / res, rec)
                attempt.update(status="recorded", response_path=res, response_sha256=sha256_file(run / res),
                    **{k: v for k, v in rec.items() if k not in {"essay", "essay_sha256"}})
                item["status"] = "structural_retry_needed"
                if not rec["structural_problems"]:
                    ep = f"essays/{job['item_id']}.txt"
                    if (run / ep).exists():
                        raise ValueError("Completed essay already exists")
                    atomic_write_text(run / ep, rec["essay"] + "\n")
                    item.update(status=gen.CANDIDATE, essay_path=ep,
                        essay_sha256=sha256_file(run / ep), word_count=rec["word_count"],
                        whitespace_word_count=rec["whitespace_word_count"])
                atomic_write_json(path, manifest)
                if item["status"] == gen.CANDIDATE:
                    print(f"{job['item_id']}: saved; observed labels pending", flush=True)
                    break
            if item["status"] != gen.CANDIDATE:
                item["status"] = "attempts_exhausted"
                atomic_write_json(path, manifest)
        count = sum(i["status"] == gen.CANDIDATE for i in manifest["items"].values())
        manifest.update(candidate_count=count, finished_at=gen.now_utc(),
            status="candidates_pending_labeling_and_review" if count == COUNT else "incomplete")
        export_outputs(run, manifest, bundle)
        return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--preview", type=Path)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--generate", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-in-flight", nargs="+", default=[], metavar="ITEM_ID")
    args = parser.parse_args(argv)
    bundle = load_bundle(args.config)
    if not args.generate:
        if args.resume or args.retry_in_flight or (args.run_dir and not args.verify):
            raise ValueError("Execution options require --generate; --run-dir also supports --verify")
        if args.verify:
            run = args.run_dir or project_path(bundle["config"]["recommended_run_dir"])
            verify_run(run, read_json(run / "run_manifest.json"), bundle)
            print("Recorded run verified; API calls: 0")
        elif args.preview:
            if args.preview.exists():
                raise ValueError("Preview destination must be new")
            atomic_write_json(args.preview, {"status": "offline_preview_not_execution",
                "api_calls": 0, "items": bundle["jobs"]})
            print("Saved 120 frozen first requests; API calls: 0")
        else:
            print("Verified 120 requests, 80 cards, eight seed profiles, prospective 36-response audit; API calls: 0")
        return 0

    def create_client():
        load_project_environment()
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY is required in the shell or project .env")
        from openai import OpenAI
        return OpenAI(api_key=key, timeout=180, max_retries=0)

    run = args.run_dir or project_path(bundle["config"]["recommended_run_dir"])
    manifest = run_batch(bundle, run, client_factory=create_client,
        resume=args.resume, retry_in_flight=tuple(args.retry_in_flight))
    print(f"Saved {manifest['candidate_count']}/120 candidates; observed labels remain null")
    return 0 if manifest["candidate_count"] == COUNT else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        print(f"Generation stopped: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
