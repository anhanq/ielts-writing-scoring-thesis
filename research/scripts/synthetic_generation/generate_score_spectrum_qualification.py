#!/usr/bin/env python3
"""One TN14 study, 150 responses, two preserved generation branches.

The legacy TN14/TN15 modules are implementation engines, not separate current
experiments. No live calls occur without explicit --generate.
"""
from __future__ import annotations

import argparse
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
from scripts.synthetic_generation import generate_descriptor_extremes_pilot as dd
from scripts.synthetic_generation import generate_profile_qualification_pool as ep

CONFIG = ROOT / "experiments/score_spectrum_qualification/v1/runtime_config.json"
RUN_KIND = "score_spectrum_qualification_v1"
COUNT = 150
BRANCHES = ("DESCRIPTOR_DERIVED", "EMPIRICAL_PROFILE")
ENGINES = {"DESCRIPTOR_DERIVED": dd, "EMPIRICAL_PROFILE": ep}
SUBDIRS = {"DESCRIPTOR_DERIVED": "descriptor", "EMPIRICAL_PROFILE": "empirical"}
ARTIFACTS = {"design.json", "branches.json", "source_prompts.json", "target_cards.json",
             "requests_preview.json", "review_assignment_PRIVATE.json", "audit_selection_PRIVATE.json",
             "EXAMINER_PROTOCOL_EN.md"}
EXPORTS = {"synthetic_candidates.jsonl", "scoring_inputs.jsonl", "audit_scoring_inputs.jsonl",
           "id_mapping_private.json", "teacher_scores_template.json", "examiner_scores_template.json",
           "TN14_All_Responses_Z001_Z150_EN.md", "TN14_Examiner_Review_66_EN.md"}
read_json = dd.read_json


def prepare_inventory(children: dict) -> list[dict]:
    jobs = []
    for branch in BRANCHES:
        short = "DD" if branch == BRANCHES[0] else "EP"
        for index, source in enumerate(children[branch]["jobs"], 1):
            jobs.append({"item_id": f"SQ_{short}_{index:03d}", "branch": branch,
                "child_item_id": source["item_id"], "child_card_id": source["pair_id"],
                "prompt_id": source["prompt_id"], "desired_overall_band": source["desired_overall_band"],
                "draw": source["draw"], "request": source["request"],
                "request_sha256": source["request_sha256"]})
    return jobs


def prepare_audit(jobs: list[dict], children: dict, assignment: list[dict]) -> list[dict]:
    global_ids = {a["item_id"]: a["review_id"] for a in assignment}
    empirical_audit = {a["item_id"]: a for a in children["EMPIRICAL_PROFILE"]["audit"]}
    rows = []
    for job in jobs:
        if job["branch"] == "DESCRIPTOR_DERIVED":
            n, sample_n, probability, weight = 6, 6, 1.0, 1.0
        elif job["child_item_id"] in empirical_audit:
            source = empirical_audit[job["child_item_id"]]
            n, sample_n = source["stratum_pool_n"], source["stratum_audit_n"]
            probability, weight = source["inclusion_probability"], source["expansion_weight"]
        else:
            continue
        rows.append({"review_id": global_ids[job["item_id"]], "item_id": job["item_id"],
            "branch": job["branch"], "child_item_id": job["child_item_id"],
            "target_stratum": job["desired_overall_band"], "stratum_pool_n": n,
            "stratum_audit_n": sample_n, "inclusion_probability": probability,
            "expansion_weight": weight})
    return sorted(rows, key=lambda r: r["review_id"])


def load_bundle(path: Path = CONFIG) -> dict:
    path = Path(path).resolve()
    config = read_json(path)
    if (config.get("run_kind") != RUN_KIND or config.get("planned_responses") != COUNT
            or config.get("generator") != dd.EXPECTED_GENERATOR
            or set(config.get("frozen_artifacts", {})) != ARTIFACTS):
        raise ValueError("Combined study inventory/settings changed")
    documents = {}
    for name, ref in config["frozen_artifacts"].items():
        source = dd.project_path(ref["path"])
        if not source.is_file() or sha256_file(source) != ref["sha256"]:
            raise ValueError(f"Frozen combined-study artifact changed: {name}")
        documents[name] = read_json(source) if name.endswith(".json") else source.read_text()
    design = documents["design.json"]
    if (design["experiment_id"] != "TN14" or design["planned_responses"] != COUNT
            or design["branch_order"] != list(BRANCHES) or design["examiner_assigned_n"] != 66):
        raise ValueError("Combined design differs from the preserved 30+120 plan")
    children = {}
    for branch in BRANCHES:
        reference = documents["branches.json"][branch]
        source = dd.project_path(reference["runtime_config_path"])
        if sha256_file(source) != reference["runtime_config_sha256"]:
            raise ValueError(f"Source branch configuration changed: {branch}")
        children[branch] = ENGINES[branch].load_bundle(source)
    jobs = prepare_inventory(children)
    if jobs != documents["requests_preview.json"]["items"] or len(jobs) != COUNT:
        raise ValueError("Combined requests differ from the source branch payloads")
    if len({j["item_id"] for j in jobs}) != COUNT:
        raise ValueError("Duplicate combined item IDs")
    expected_cards = [{"study_card_id": ("DD_" if branch == BRANCHES[0] else "EP_") + card["card_id"],
        "branch": branch, "source_card": card}
        for branch in BRANCHES for card in children[branch]["cards"].values()]
    if documents["target_cards.json"]["items"] != expected_cards:
        raise ValueError("Combined cards differ from preserved branch specifications")
    order = [j["item_id"] for j in jobs]
    random.Random(design["review_shuffle_seed"]).shuffle(order)
    assignment = [{"review_id": f"Z{i:03d}", "item_id": sid} for i, sid in enumerate(order, 1)]
    if assignment != documents["review_assignment_PRIVATE.json"]["items"]:
        raise ValueError("Unified review IDs changed")
    audit = prepare_audit(jobs, children, assignment)
    if len(audit) != 66 or audit != documents["audit_selection_PRIVATE.json"]["items"]:
        raise ValueError("Unified 30-complete + 36-sampled assessment changed")
    return {"config": config, "config_path": path, "documents": documents,
        "children": children, "jobs": jobs, "assignment": assignment, "audit": audit}


def frozen_config(bundle: dict) -> dict:
    return {"runtime_config": bundle["config"], "runtime_sha256": sha256_file(bundle["config_path"]),
        "code_sha256": {"orchestrator": sha256_file(Path(__file__)),
            **{branch: sha256_file(Path(engine.__file__)) for branch, engine in ENGINES.items()}},
        "child_frozen_configs": {branch: ENGINES[branch].frozen_config(bundle["children"][branch]) for branch in BRANCHES}}


def verify_run(run: Path, manifest: dict, bundle: dict, allow_in_flight: tuple[str, ...] = ()) -> None:
    if manifest.get("run_kind") != RUN_KIND or manifest.get("config") != frozen_config(bundle):
        raise ValueError("Combined run inputs/code/settings changed")
    if set(manifest.get("children", {})) != set(BRANCHES):
        raise ValueError("Combined run child inventory changed")
    for branch in BRANCHES:
        record = manifest["children"][branch]
        child_run = run / SUBDIRS[branch]
        if record.get("relative_dir") != SUBDIRS[branch]:
            raise ValueError("Child run location changed")
        file = child_run / "run_manifest.json"
        if file.exists():
            engine = ENGINES[branch]
            child = read_json(file)
            valid_ids = {j["item_id"] for j in bundle["children"][branch]["jobs"]}
            engine.verify_run(child_run, child, bundle["children"][branch],
                              tuple(x for x in allow_in_flight if x in valid_ids))
            if child.get("candidate_count") == engine.COUNT and record.get("status") == "complete":
                if record.get("manifest_sha256") != sha256_file(file):
                    raise ValueError("Completed child manifest changed")
        elif child_run.exists() or record.get("status") not in ("not_started", "running"):
            raise ValueError("Missing or unregistered child run; inspect before continuing")
    for name, digest in manifest.get("exports", {}).items():
        if name not in EXPORTS:
            raise ValueError("Unknown combined export")
        if manifest.get("export_status") != "in_progress" and sha256_file(run / name) != digest:
            raise ValueError("Combined export changed; store review results outside the frozen run")


def collect_outputs(run: Path, bundle: dict) -> list[dict]:
    by_source = {}
    for branch in BRANCHES:
        child_run = run / SUBDIRS[branch]
        file = child_run / "synthetic_candidates.jsonl"
        if file.exists():
            for line in file.read_text().splitlines():
                value = json.loads(line)
                key = (branch, value["item_id"])
                if key in by_source:
                    raise ValueError("Duplicate delegated candidate")
                by_source[key] = value
    result = []
    for job in bundle["jobs"]:
        source = by_source.get((job["branch"], job["child_item_id"]))
        if source is not None:
            result.append({**source, "child_item_id": job["child_item_id"], "item_id": job["item_id"],
                           "branch": job["branch"], "desired_overall_band": job["desired_overall_band"]})
    return result


def export_outputs(run: Path, manifest: dict, bundle: dict) -> None:
    outputs = collect_outputs(run, bundle)
    if len(outputs) != COUNT:
        raise ValueError("All 150 outputs are required for a unified examiner export")
    manifest["export_status"] = "in_progress"
    atomic_write_json(run / "run_manifest.json", manifest)
    by_id = {x["item_id"]: x for x in outputs}
    neutral, blank, mapping = [], [], []
    for assignment in bundle["assignment"]:
        item, rid = by_id[assignment["item_id"]], assignment["review_id"]
        neutral.append({"review_id": rid, "prompt": item["prompt"], "essay": item["essay"]})
        mapping.append({**assignment, "branch": item["branch"], "child_item_id": item["child_item_id"],
            "desired_overall_band": item["desired_overall_band"]})
        blank.append({"review_id": rid, "TR": None, "CC": None, "LR": None, "GRA": None,
            "overall_submitted": None, "naturalness": None, "criterion_evidence": {},
            "naturalness_evidence": None, "plausible_adjacent_scores": {}, "revision_log": []})
    selected = {x["review_id"] for x in bundle["audit"]}
    audited = [x for x in neutral if x["review_id"] in selected]
    def packet(title, rows):
        text = [title, "", bundle["documents"]["EXAMINER_PROTOCOL_EN.md"], ""]
        for row in rows:
            text += [f"## {row['review_id']}", "", "**Question**", "", row["prompt"], "",
                "**Response**", "", row["essay"], "", "| Criterion | Score | Evidence |",
                "|---|---:|---|", "| TR | | |", "| CC | | |", "| LR | | |", "| GRA | | |", "",
                "- Naturalness and evidence:", "- Plausible adjacent scores:", "- Language uncertainty:", ""]
        text += ["## Finalization", "", "- Reviewer ID and assessment date(s):", "- Prior exposure:",
            "- Assistance and exact role, or none:", "- Finalized before model scores and mapping disclosure:",
            "- Actual finalization date/time, if known:", ""]
        return "\n".join(text)
    metadata = {"reviewer_id": None, "assessment_date": None, "prior_exposure": None,
        "assistance": None, "locked_before_target_disclosure": None, "locked_at": None}
    atomic_write_text(run / "synthetic_candidates.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in outputs))
    atomic_write_text(run / "scoring_inputs.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in neutral))
    atomic_write_text(run / "audit_scoring_inputs.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in audited))
    atomic_write_json(run / "id_mapping_private.json", {"researcher_only": True, "items": mapping, "assessment_selection": bundle["audit"]})
    atomic_write_json(run / "teacher_scores_template.json", {**metadata, "scorer_model_id": None,
        "scoring_prompt_version": None, "label_status": "provisional_model_labels", "items": blank})
    atomic_write_json(run / "examiner_scores_template.json", {**metadata,
        "locked_before_model_scores_disclosure": None, "items": [x for x in blank if x["review_id"] in selected]})
    atomic_write_text(run / "TN14_All_Responses_Z001_Z150_EN.md", packet("# TN14 combined study — Z001–Z150", neutral))
    atomic_write_text(run / "TN14_Examiner_Review_66_EN.md", packet("# TN14 combined study — assigned examiner responses", audited))
    manifest["exports"] = {name: sha256_file(run / name) for name in sorted(EXPORTS)}
    manifest["export_status"] = "complete"
    atomic_write_json(run / "run_manifest.json", manifest)


def checkpoint(run: Path, manifest: dict) -> None:
    for branch in BRANCHES:
        file = run / SUBDIRS[branch] / "run_manifest.json"
        if file.exists():
            child = read_json(file)
            count = sum(i["status"] == dd.gen.CANDIDATE for i in child["items"].values())
            manifest["children"][branch].update(candidate_count=count,
                status="complete" if count == ENGINES[branch].COUNT else child.get("status", "in_progress"),
                manifest_sha256=sha256_file(file))
    manifest["candidate_count"] = sum(x.get("candidate_count", 0) for x in manifest["children"].values())
    atomic_write_json(run / "run_manifest.json", manifest)


def run_batch(bundle: dict, run: Path, *, client: Any = None, client_factory=None,
              resume: bool = False, retry_in_flight: tuple[str, ...] = ()) -> dict:
    run = Path(run).resolve()
    all_ids = {j["child_item_id"] for j in bundle["jobs"]}
    if retry_in_flight and (not resume or len(set(retry_in_flight)) != len(retry_in_flight)
                            or not set(retry_in_flight).issubset(all_ids)):
        raise ValueError("Interrupted retry requires --resume and known child item IDs")
    if not resume:
        # Refuse duplicate live work if an old standalone entry point was used.
        for branch in BRANCHES:
            legacy = dd.project_path(bundle["children"][branch]["config"]["recommended_run_dir"])
            if (legacy / "run_manifest.json").exists():
                raise ValueError("A standalone source run exists; reconcile/import it before starting a duplicate combined run")
        run.mkdir(parents=True, exist_ok=False)
    elif not (run / "run_manifest.json").exists():
        raise ValueError("No combined run to resume")
    with (run / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = run / "run_manifest.json"
        manifest = read_json(path) if resume else {"run_kind": RUN_KIND, "experiment_id": "TN14",
            "created_at": dd.gen.now_utc(), "config": frozen_config(bundle), "status": "in_progress",
            "children": {b: {"relative_dir": SUBDIRS[b], "status": "not_started", "candidate_count": 0} for b in BRANCHES}}
        if not resume:
            atomic_write_json(path, manifest)
        verify_run(run, manifest, bundle, retry_in_flight)
        if manifest.get("status") == "complete_pending_labeling_and_review" and manifest.get("export_status") == "complete":
            return manifest
        try:
            for branch in BRANCHES:
                child_run = run / SUBDIRS[branch]
                child_resume = (child_run / "run_manifest.json").exists()
                ids = {j["item_id"] for j in bundle["children"][branch]["jobs"]}
                manifest["children"][branch]["status"] = "running"
                atomic_write_json(path, manifest)
                ENGINES[branch].run_batch(bundle["children"][branch], child_run, client=client,
                    client_factory=client_factory, resume=child_resume,
                    retry_in_flight=tuple(x for x in retry_in_flight if x in ids))
                checkpoint(run, manifest)
                if manifest["children"][branch]["candidate_count"] != ENGINES[branch].COUNT:
                    manifest["status"] = "incomplete_child_attempt_budget"
                    atomic_write_json(path, manifest)
                    return manifest
        except BaseException:
            manifest["status"] = "interrupted"
            checkpoint(run, manifest)
            raise
        manifest.update(status="complete_pending_labeling_and_review", finished_at=dd.gen.now_utc())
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
    parser.add_argument("--retry-in-flight", nargs="+", default=[])
    args = parser.parse_args(argv)
    bundle = load_bundle(args.config)
    if not args.generate:
        if args.resume or args.retry_in_flight or (args.run_dir and not args.verify):
            raise ValueError("Execution options require generation; --run-dir also supports verification")
        if args.verify:
            run = args.run_dir or dd.project_path(bundle["config"]["recommended_run_dir"])
            verify_run(run, read_json(run / "run_manifest.json"), bundle)
            print("Combined run integrity verified; API calls: 0")
        elif args.preview:
            if args.preview.exists(): raise ValueError("Preview destination must be new")
            atomic_write_json(args.preview, {"api_calls": 0, "items": bundle["jobs"]})
        else:
            print("Verified combined TN14: 150 requests, 95 cards, 13 questions, 66 examiner IDs; API calls: 0")
        return 0
    def factory():
        load_project_environment()
        key = os.environ.get("OPENAI_API_KEY")
        if not key: raise ValueError("OPENAI_API_KEY required in shell or project .env")
        from openai import OpenAI
        return OpenAI(api_key=key, timeout=180, max_retries=0)
    run = args.run_dir or dd.project_path(bundle["config"]["recommended_run_dir"])
    result = run_batch(bundle, run, client_factory=factory, resume=args.resume,
                       retry_in_flight=tuple(args.retry_in_flight))
    print(f"Saved {result.get('candidate_count', 0)}/150 responses; observed labels remain null")
    return 0 if result.get("candidate_count") == COUNT else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        print(f"Combined generation stopped: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
