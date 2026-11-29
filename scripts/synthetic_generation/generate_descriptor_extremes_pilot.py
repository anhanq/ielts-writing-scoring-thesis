#!/usr/bin/env python3
"""TN14: 30 descriptor-derived responses for private anchors 2, 3, 4, 8, 9.

No numeric proficiency cue or complete empirical 17-feature vector is supplied.
Offline modes never load credentials. Live generation requires --generate.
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
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file
from scripts.synthetic_generation import generate_target_baselines as gen
from scripts.synthetic_generation import generate_profile_realisation_followup as common

CONFIG = ROOT / "experiments/descriptor_extremes_pilot/v1/runtime_config.json"
RUN_KIND = "descriptor_extremes_pilot_v1"
COUNT = 30
BANDS = (2, 3, 4, 8, 9)
CRITERIA = ("TR", "CC", "LR", "GRA")
JOB_FIELDS = ("item_id", "pair_id", "prompt_id", "descriptor_profile_id",
              "desired_overall_band", "component_target_reference", "condition", "draw")
ARTIFACTS = {"design.json", "source_prompts.json", "selection_audit.json",
             "descriptor_profiles.json", "descriptor_source_snapshot.json",
             "schema_mapping_audit.json", "target_cards.json", "prompt_components.json",
             "requests_preview.json", "review_assignment_PRIVATE.json", "request_checks.json",
             "EXAMINER_PROTOCOL_EN.md"}
EXPORTS = {"synthetic_candidates.jsonl", "scoring_inputs.jsonl", "id_mapping_private.json",
           "TN14_Examiner_Packet_X001_X030_EN.md", "examiner_scores_template.json"}
EXPECTED_GENERATOR = {"model": "gpt-6.1-sol", "reasoning_effort": "high",
    "max_output_tokens": 8192, "timeout_seconds": 180, "sdk_max_retries": 0,
    "store": False, "temperature": None, "top_p": None}
read_json, project_path, saved_path = common.read_json, common.project_path, common.saved_path


def assemble_request(card: dict, profile: dict, components: dict) -> dict:
    sections = ["WRITING TASK\n" + card["prompt_text"],
        "WRITER CAPABILITIES\n" + "\n".join(f"{k}: {profile['capabilities'][k]}" for k in CRITERIA),
        "WHOLE-RESPONSE REALISATION\n" + profile["whole_response_note"],
        "RESPONSE FORM\n" + components[profile["form_key"]], components["closing"]]
    return {"model": EXPECTED_GENERATOR["model"], "store": False,
        "max_output_tokens": 8192, "reasoning": {"effort": "high"}, "input": [
            {"role": "developer", "content": components["developer"]},
            {"role": "user", "content": "\n\n".join(sections)}]}


def prepare_jobs(cards: list[dict], design: dict, profiles: dict, components: dict) -> list[dict]:
    blocks = [(q, draw) for q in design["question_ids"] for draw in (1, 2)]
    random.Random(design["execution_seed"]).shuffle(blocks)
    by_cell = {(c["prompt_id"], c["desired_overall_band"]): c for c in cards}
    jobs = []
    for index, (question, draw) in enumerate(blocks):
        shift = index % len(BANDS)
        for band in BANDS[shift:] + BANDS[:shift]:
            card = by_cell[question, band]
            profile = profiles[card["descriptor_profile_id"]]
            request = assemble_request(card, profile, components)
            jobs.append({"item_id": f"TN14_{card['card_id']}_R{draw:02d}",
                "pair_id": card["card_id"], "prompt_id": question,
                "descriptor_profile_id": profile["profile_id"], "desired_overall_band": band,
                "component_target_reference": dict.fromkeys(CRITERIA, band),
                "condition": "DESCRIPTOR_ONLY", "draw": draw, "request": request,
                "request_sha256": common.request_hash(request)})
    return jobs


def load_bundle(path: Path = CONFIG) -> dict:
    path = Path(path).resolve()
    config = read_json(path)
    if (config.get("run_kind") != RUN_KIND or config.get("planned_responses") != COUNT
            or set(config.get("frozen_artifacts", {})) != ARTIFACTS
            or config.get("generator") != EXPECTED_GENERATOR
            or config.get("technical_acceptance_policy") != "completed_nonempty_unwrapped_response_no_length_or_paragraph_gate"
            or config.get("max_attempts_per_item") != 3):
        raise ValueError("TN14 inventory, model or acceptance policy changed")
    documents = {}
    for name, ref in config["frozen_artifacts"].items():
        source = project_path(ref["path"])
        if not source.is_file() or sha256_file(source) != ref["sha256"]:
            raise ValueError(f"Frozen TN14 artifact changed: {name}")
        documents[name] = read_json(source) if name.endswith(".json") else source.read_text()
    snapshot = documents["descriptor_source_snapshot.json"]
    for relative, digest in snapshot["source_sha256"].items():
        if sha256_file(project_path(relative)) != digest:
            raise ValueError(f"Frozen source changed: {relative}")
    audit = documents["selection_audit.json"]
    for relative, digest in audit["source_sha256"].items():
        if sha256_file(project_path(relative)) != digest:
            raise ValueError(f"Question-screening source changed: {relative}")
    design = documents["design.json"]
    if (design["planned_responses"] != COUNT or design["target_bands"] != list(BANDS)
            or design["draws_per_cell"] != 2 or len(set(design["question_ids"])) != 3):
        raise ValueError("Expected three questions, five anchors and two draws")
    questions = documents["source_prompts.json"]["items"]
    prompts = {q["prompt_id"]: q for q in questions}
    if len(prompts) != 3 or list(prompts) != design["question_ids"]:
        raise ValueError("Question inventory changed")
    if audit["selected_ids"] != list(prompts) or set(prompts) & set(audit["prior_and_reserved_ids"]):
        raise ValueError("Questions must be screened and previously unused")
    profiles_list = documents["descriptor_profiles.json"]["items"]
    profiles = {p["profile_id"]: p for p in profiles_list}
    if len(profiles_list) != 5 or {p["anchor_band"] for p in profiles_list} != set(BANDS):
        raise ValueError("Exactly five descriptor-derived profiles required")
    descriptor_rows = snapshot["items"]
    for profile in profiles_list:
        band = profile["anchor_band"]
        if (profile["origin"] != "descriptor_derived_researcher_specification"
                or profile["empirical_seed_id"] is not None
                or profile["empirical_validation_status"] != "not_yet_validated"
                or profile["full_17_feature_target"] is not None
                or set(profile["capabilities"]) != set(CRITERIA)
                or profile["form_key"] != ("limited_form" if band < 5 else "developed_form")):
            raise ValueError("Profile origin or response-form policy changed")
        for criterion in CRITERIA:
            expected = [r["descriptor_id"] for r in descriptor_rows
                        if int(r["band"]) == band and r["criterion_code"] == criterion]
            if not expected or profile["source_descriptor_ids"][criterion] != expected:
                raise ValueError("Every criterion must trace to its official descriptor clauses")
    cards = documents["target_cards.json"]["items"]
    if len(cards) != 15 or {(c["prompt_id"], c["desired_overall_band"]) for c in cards} != {
            (q, b) for q in prompts for b in BANDS}:
        raise ValueError("Fifteen crossed cards required")
    for card in cards:
        band = card["desired_overall_band"]
        if (card["prompt_text"] != prompts[card["prompt_id"]]["prompt_text"]
                or card["card_id"] != f"{card['prompt_id']}_B{band}"
                or profiles[card["descriptor_profile_id"]]["anchor_band"] != band
                or card["component_target_reference"] != dict.fromkeys(CRITERIA, band)
                or any(card[k] is not None for k in ("observed_overall_band", "observed_component_scores", "observed_feature_levels"))):
            raise ValueError("Target/reference card or null observed labels changed")
    jobs = prepare_jobs(cards, design, profiles, documents["prompt_components.json"])
    if jobs != documents["requests_preview.json"]["items"] or len(jobs) != COUNT:
        raise ValueError("Requests differ from frozen canonical assembly")
    for job in jobs:
        text = job["request"]["input"][1]["content"]
        if any(token in text for token in ("BAND SCORE", "REQUESTED WRITING LEVEL", "GLOBAL LEARNER PROFILE", "LOCAL WRITING PATTERN", "FOCAL LANGUAGE DIFFICULTIES", "DD_B")):
            raise ValueError("Numeric band, empirical profile or legacy local controls leaked into request")
    order = [j["item_id"] for j in jobs]
    random.Random(design["review_shuffle_seed"]).shuffle(order)
    assignment = [{"review_id": f"X{i:03d}", "item_id": sid} for i, sid in enumerate(order, 1)]
    if assignment != documents["review_assignment_PRIVATE.json"]["items"]:
        raise ValueError("Opaque review assignment changed")
    return {"config": config, "config_path": path, "documents": documents,
        "jobs": jobs, "assignment": assignment, "profiles": profiles,
        "cards": {c["card_id"]: c for c in cards}}


def frozen_config(bundle: dict) -> dict:
    return {"runtime_config": bundle["config"], "runtime_sha256": sha256_file(bundle["config_path"]),
        "code_sha256": {"runner": sha256_file(Path(__file__)),
            "text_helpers": sha256_file(Path(gen.__file__)),
            "path_json_helpers": sha256_file(Path(common.__file__)),
            "atomic_io": sha256_file(ROOT / "scripts/shared/file_io.py")}}


def build_request(job: dict, problems: list[str] | None = None) -> dict:
    request = copy.deepcopy(job["request"])
    if problems:
        request["input"][1]["content"] += (
            "\n\nTECHNICAL RETRY\nThe previous attempt had these delivery/output-wrapper problems: "
            + "; ".join(problems)
            + ". Produce a fresh response with the same capability instructions, without an assistant wrapper. "
              "Do not improve its language, length, relevance or organisation to compensate for the technical failure.")
    return request


def response_record(response: Any, constraints: dict) -> dict:
    essay = (getattr(response, "output_text", "") or "").strip()
    problems = []
    if not essay:
        problems.append("empty_response")
    if re.search(r"(?im)^\s*(?:```|#{1,6}\s|(?:essay|title|word count|overall band|band score)\s*:)", essay):
        problems.append("assistant_or_markdown_wrapper")
    status = getattr(response, "status", None)
    if status != "completed":
        problems.append(f"response_status={status}")
    error = gen.dump_value(getattr(response, "error", None))
    if error:
        problems.append("provider_response_error")
    wc = gen.word_count(essay)
    return {"generated_at": gen.now_utc(), "response_id": getattr(response, "id", None),
        "model_returned": getattr(response, "model", None), "response_status": status,
        "incomplete_details": gen.dump_value(getattr(response, "incomplete_details", None)),
        "error": error, "usage": gen.dump_value(getattr(response, "usage", None)),
        "word_count": wc, "whitespace_word_count": len(essay.split()), "essay": essay,
        "essay_sha256": gen.sha256_text(essay), "structural_problems": problems,
        "format_observations": {"paragraphs": len([x for x in re.split(r"\n\s*\n", essay) if x.strip()]),
            "at_most_20_regex_words": wc <= 20, "below_250_regex_words": wc < 250,
            "above_330_regex_words": wc > 330,
            "interpretation": "Descriptive only; no length, paragraph, language-quality or score acceptance gate."}}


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
        guide = ["# TN14 examiner packet — X001–X030", "",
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
        atomic_write_text(run / "TN14_Examiner_Packet_X001_X030_EN.md", "\n".join(guide))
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
                rec = response_record(response, bundle["config"])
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
            print("Saved 30 frozen first requests; API calls: 0")
        else:
            print("Verified 30 requests, five descriptor-derived anchors, three new questions, two draws; no length/paragraph acceptance gate; API calls: 0")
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
    print(f"Saved {manifest['candidate_count']}/30 candidates; observed labels remain null")
    return 0 if manifest["candidate_count"] == COUNT else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
        print(f"Generation stopped: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
