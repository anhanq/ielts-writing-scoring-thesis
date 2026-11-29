#!/usr/bin/env python3
"""TN13: controlled PROFILE_ONLY / DIRECT / OFFSET_MINUS_05, 36 responses.

Offline preparation modes do not load credentials. Live calls require --generate.
Frozen TN11/TN12 files and their recorded outcomes are never modified.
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

CONFIG = ROOT / "experiments/controlled_band_offset_pilot/v1/runtime_config.json"
RUN_KIND = "controlled_band_offset_pilot_v1"
COUNT = 36
ARMS = ("PROFILE_ONLY", "DIRECT", "OFFSET_MINUS_05")
JOB_FIELDS = ("item_id", "pair_id", "prompt_id", "source_profile_record_id",
              "desired_overall_band", "requested_overall_band", "offset", "condition", "draw")
ARTIFACTS = {"design.json", "source_prompts.json", "source_snapshot.json",
             "target_cards.json", "prompt_components.json", "requests_preview.json",
             "review_assignment_PRIVATE.json", "request_checks.json", "feature_levels.csv",
             "EXAMINER_PROTOCOL_EN.md"}
EXPORTS = {"synthetic_candidates.jsonl", "scoring_inputs.jsonl", "id_mapping_private.json",
           "TN13_Examiner_Packet_W001_W036_EN.md", "examiner_scores_template.json"}
EXPECTED_GENERATOR = {"model": "gpt-6.1-sol", "reasoning_effort": "high",
    "max_output_tokens": 8192, "timeout_seconds": 180, "sdk_max_retries": 0,
    "store": False, "temperature": None, "top_p": None}
read_json = common.read_json
project_path = common.project_path
saved_path = common.saved_path


def assemble_request(card: dict, condition: str, components: dict, labels: dict) -> dict:
    if condition not in ARMS:
        raise ValueError("Unknown controlled-offset condition")
    # Exact TN11 D assembly; no mandatory L, source texts or numerical source grades.
    request = common.assemble_request(card, "D", components["tn11"], labels)
    band = card["conditions"][condition]["requested_overall_band"]
    if band is not None:
        request["input"][1]["content"] += "\n\nREQUESTED WRITING LEVEL\n" + (
            components["band_template"].format(requested_band=band))
    return request


def prepare_jobs(cards: list[dict], design: dict, components: dict, labels: dict) -> list[dict]:
    blocks = [(card, draw) for card in cards for draw in (1, 2)]
    random.Random(design["execution_seed"]).shuffle(blocks)
    jobs = []
    for index, (card, draw) in enumerate(blocks):
        rotation = index % len(ARMS)
        for arm in ARMS[rotation:] + ARMS[:rotation]:
            request = assemble_request(card, arm, components, labels)
            jobs.append({"item_id": f"TN13_{card['card_id']}_{arm}_R{draw:02d}",
                "pair_id": card["card_id"], "prompt_id": card["prompt_id"],
                "source_profile_record_id": card["source_profile_record_id"],
                "desired_overall_band": card["desired_overall_band"],
                **card["conditions"][arm], "condition": arm, "draw": draw,
                "request": request, "request_sha256": common.request_hash(request)})
    return jobs


def load_bundle(path: Path = CONFIG) -> dict:
    path = Path(path).resolve()
    config = read_json(path)
    if (config.get("run_kind") != RUN_KIND or config.get("planned_responses") != COUNT
            or set(config.get("frozen_artifacts", {})) != ARTIFACTS
            or config.get("generator") != EXPECTED_GENERATOR
            or config.get("word_count_range") != [250, 330]
            or config.get("min_paragraphs") != 3 or config.get("max_attempts_per_item") != 3):
        raise ValueError("TN13 frozen inventory, settings or structural policy changed")
    documents, paths = {}, {}
    for name, ref in config["frozen_artifacts"].items():
        source = project_path(ref["path"])
        if not source.is_file() or sha256_file(source) != ref["sha256"]:
            raise ValueError(f"Frozen TN13 artifact changed: {name}")
        paths[name] = source
        documents[name] = read_json(source) if name.endswith(".json") else source.read_text()
    snapshot = documents["source_snapshot.json"]
    for relative, digest in snapshot["source_sha256"].items():
        if sha256_file(project_path(relative)) != digest:
            raise ValueError(f"Frozen inherited source changed: {relative}")
    design = documents["design.json"]
    if (design["planned_responses"] != COUNT or design["desired_bands"] != [5.5, 6.0]
            or design["conditions"] != list(ARMS) or design["draws_per_cell"] != 2
            or design["profile_goal_mapping"] != {"MS_14": 5.5, "MS_103": 6.0}
            or design["question_ids"] != ["OQ_9", "OQ_22", "IL_7"]):
        raise ValueError("TN13 design changed")
    prompts = {q["prompt_id"]: q for q in documents["source_prompts.json"]["items"]}
    if len(prompts) != 3 or list(prompts) != design["question_ids"]:
        raise ValueError("Question inventory differs from design")
    if documents["source_prompts.json"]["items"] != read_json(project_path(
            snapshot["tn12_question_source"]))["items"]:
        raise ValueError("TN12 questions must be reused verbatim, not described as new")
    components = documents["prompt_components.json"]
    if components["tn11"] != read_json(project_path(snapshot["tn11_component_source"])):
        raise ValueError("TN11 D components changed")
    if components["band_template"] != read_json(project_path(
            snapshot["tn12_component_source"]))["band_template"]:
        raise ValueError("Numerical cue differs from TN12")
    source_cards = read_json(project_path(snapshot["tn11_card_source"]))["items"]
    source_by_profile = {x["source_profile_record_id"]: x for x in source_cards}
    cards = documents["target_cards.json"]["items"]
    labels = gen.load_level_labels(paths["feature_levels.csv"])
    if len(cards) != 6 or {(c["prompt_id"], c["source_profile_record_id"]) for c in cards} != {
            (q, profile) for q in prompts for profile in ("MS_14", "MS_103")}:
        raise ValueError("Exactly six crossed question/profile cards required")
    for card in cards:
        profile = card["source_profile_record_id"]
        src = source_by_profile[profile]
        goal = design["profile_goal_mapping"][profile]
        if (card["target_levels"] != src["target_levels"]
                or card["target_levels"].keys() != set(gen.FEATURES)
                or card["stored_component_reference"] != src["stored_component_reference"]
                or card["fresh_component_reference"] != snapshot["references"][profile]["fresh"]
                or card["prompt_text"] != prompts[card["prompt_id"]]["prompt_text"]
                or card["desired_overall_band"] != goal
                or card["card_id"] != f"{card['prompt_id']}_{profile}_T{int(goal * 10)}"
                or card["error_profile_id"] != design["question_error_tendencies"][card["prompt_id"]]
                or card["observed_overall_band"] is not None
                or card["observed_component_scores"] is not None
                or card["observed_feature_levels"] is not None):
            raise ValueError("Profile/goal/card provenance or null observed labels changed")
        if card["conditions"] != {
                "PROFILE_ONLY": {"requested_overall_band": None, "offset": None},
                "DIRECT": {"requested_overall_band": goal, "offset": 0.0},
                "OFFSET_MINUS_05": {"requested_overall_band": goal - 0.5, "offset": -0.5}}:
            raise ValueError("Invalid offset or no-number baseline")
    jobs = prepare_jobs(cards, design, components, labels)
    if jobs != documents["requests_preview.json"]["items"]:
        raise ValueError("Requests/order differ from frozen canonical assembly")
    if len(jobs) != COUNT or len({j["item_id"] for j in jobs}) != COUNT:
        raise ValueError("Expected 36 independent jobs")
    if Counter(j["condition"] for j in jobs) != dict.fromkeys(ARMS, 12):
        raise ValueError("Unbalanced condition inventory")
    for card in cards:
        subset = [j for j in jobs if j["pair_id"] == card["card_id"]]
        if Counter((j["condition"], j["draw"]) for j in subset) != {
                (arm, draw): 1 for arm in ARMS for draw in (1, 2)}:
            raise ValueError("Every card needs two independent draws per arm")
    order = [j["item_id"] for j in jobs]
    random.Random(design["review_shuffle_seed"]).shuffle(order)
    assignment = [{"review_id": f"W{i:03d}", "item_id": sid} for i, sid in enumerate(order, 1)]
    if assignment != documents["review_assignment_PRIVATE.json"]["items"]:
        raise ValueError("Opaque review mapping changed")
    return {"config": config, "config_path": path, "jobs": jobs,
            "documents": documents, "assignment": assignment,
            "cards": {c["card_id"]: c for c in cards}, "labels": labels}


def frozen_config(bundle: dict) -> dict:
    return {"runtime_config": bundle["config"],
            "runtime_sha256": sha256_file(bundle["config_path"]),
            "code_sha256": {"runner": sha256_file(Path(__file__)),
                "response_helpers": sha256_file(Path(gen.__file__)),
                "path_json_and_assembly_helpers": sha256_file(Path(common.__file__)),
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
    rows = []
    for item in manifest["items"].values():
        if item["status"] == gen.CANDIDATE:
            rows.append({**item, "prompt": bundle["cards"][item["pair_id"]]["prompt_text"],
                         "essay": saved_path(run, item["essay_path"]).read_text().strip()})
    atomic_write_text(run / "synthetic_candidates.jsonl",
                      "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    names = ["synthetic_candidates.jsonl"]
    if len(rows) == COUNT:
        by_id = {x["item_id"]: x for x in rows}
        neutral, mapping, template = [], [], []
        guide = ["# TN13 examiner packet — W001–W036", "",
                 bundle["documents"]["EXAMINER_PROTOCOL_EN.md"], ""]
        for assignment in bundle["assignment"]:
            item = by_id[assignment["item_id"]]
            rid = assignment["review_id"]
            neutral.append({"review_id": rid, "prompt": item["prompt"], "essay": item["essay"]})
            mapping.append({**assignment, **{k: item[k] for k in JOB_FIELDS if k != "item_id"}})
            template.append({"review_id": rid, "TR": None, "CC": None, "LR": None,
                "GRA": None, "overall_submitted": None, "naturalness": None,
                "criterion_evidence": {}, "naturalness_evidence": None,
                "plausible_adjacent_scores": {}, "revision_log": []})
            guide += [f"## {rid}", "", "**Question**", "", item["prompt"], "",
                "**Essay**", "", item["essay"], "", "| Criterion | Score | Evidence |",
                "|---|---:|---|", "| TR | | |", "| CC | | |", "| LR | | |", "| GRA | | |", "",
                "- Naturalness and evidence:", "- Plausible adjacent scores:", "- Other uncertainties:", ""]
        guide += ["## Finalization", "", "- Reviewer ID and date:", "- Prior exposure:",
            "- Assistance and exact role (or none):", "- All judgments finalized before disclosure:",
            "- Actual completion/lock date or timestamp:", ""]
        atomic_write_text(run / "scoring_inputs.jsonl",
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in neutral))
        atomic_write_json(run / "id_mapping_private.json", {"researcher_only": True, "items": mapping})
        atomic_write_text(run / "TN13_Examiner_Packet_W001_W036_EN.md", "\n".join(guide))
        atomic_write_json(run / "examiner_scores_template.json", {"reviewer_id": None,
            "assessment_date": None, "prior_exposure": None, "assistance": None,
            "locked_before_target_disclosure": None, "locked_at": None, "items": template})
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
            print("Saved 36 frozen first requests; API calls: 0")
        else:
            print("Verified 36 requests, six cards, three controlled arms, two draws, high reasoning; API calls: 0")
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
    print(f"Saved {manifest['candidate_count']}/36 candidates; observed labels remain null")
    return 0 if manifest["candidate_count"] == COUNT else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        print(f"Generation stopped: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
