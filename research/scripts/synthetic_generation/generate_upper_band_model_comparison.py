#!/usr/bin/env python3
"""Generate the 96 new responses in the upper-band and model comparison pilot.

Offline inspection is the default. Network calls require --generate explicitly.
Historical TN14 responses are matched references and are never regenerated here.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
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


STUDY = ROOT / "experiments/upper_band_generator_comparison/v1"
CONFIG_PATH = STUDY / "runtime_config.json"
DEFAULT_RUN = STUDY / "runs/run_01"
ORIGINAL_INPUTS = ROOT / "experiments/score_spectrum_qualification/v1/runs/run_01/scoring_inputs.jsonl"
LIMITED_COMPONENTS = ROOT / "experiments/descriptor_extremes_pilot/v1/prompt_components.json"
SCHEDULE = STUDY / "MATCHED_SCHEDULE_PRIVATE.json"
UPPER_PROMPTS = STUDY / "PROMPTS_EN.md"
MIDPOINT_PROMPTS = STUDY / "MIDPOINT_CARDS_EN.md"
PROVIDERS = ("gpt", "grok", "qwen")
UPPER_TARGETS = (8, 8.5, 9)
LOW_MIDPOINTS = (2.5, 3.5)
TECHNICAL_WRAPPER = re.compile(
    r"(?im)^\s*(?:```|#{1,6}\s|(?:essay|title|word count|band score)\s*:)"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical_digest(value: Any) -> str:
    return digest_text(json.dumps(value, ensure_ascii=False, sort_keys=True))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def block_after_heading(markdown: str, heading: str) -> str:
    match = re.search(
        rf"(?ms)^## {re.escape(heading)}\s*\n(?:(?!^## ).)*?^```text\n(.*?)\n```",
        markdown,
    )
    if not match:
        raise ValueError(f"Missing prompt block: {heading}")
    return match.group(1)


def midpoint_request_text(
    question: str, band: float, markdown: str, components: dict[str, str]
) -> str:
    block = block_after_heading(markdown, f"Target {band:g}")
    capability, realization = block.split("\n\nWHOLE-RESPONSE REALISATION\n", 1)
    if not all(f"{name}:" in capability for name in ("TR", "CC", "LR", "GRA")):
        raise ValueError(f"Incomplete lower-midpoint card: {band}")
    return "\n\n".join(
        (
            "WRITING TASK\n" + question,
            "WRITER CAPABILITIES\n" + capability,
            "WHOLE-RESPONSE REALISATION\n" + realization,
            "RESPONSE FORM\n" + components["limited_form"],
            components["closing"],
        )
    )


def upper_request_text(question: str, band: float, markdown: str) -> tuple[str, str]:
    instruction = block_after_heading(markdown, "Shared instruction")
    template = block_after_heading(markdown, "Shared user template")
    capability = block_after_heading(markdown, f"Capability block for target {band:g}")
    if template.count("{{QUESTION}}") != 1 or template.count("{{CAPABILITY_BLOCK}}") != 1:
        raise ValueError("Upper-band template placeholders changed")
    user_text = template.replace("{{QUESTION}}", question).replace("{{CAPABILITY_BLOCK}}", capability)
    return instruction, user_text


def provider_request(provider: str, messages: list[dict[str, str]], config: dict) -> dict:
    settings = config["providers"][provider]
    request = {
        "model": settings["model"],
        "input": messages,
        "reasoning": {"effort": settings["reasoning_effort"]},
        "max_output_tokens": settings["max_output_tokens"],
    }
    if provider != "qwen":
        request["store"] = False
    return request


def source_request_path(relative: str) -> Path:
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        raise ValueError(f"Source request path invalid: {relative}")
    return path


def load_plan() -> dict:
    config = read_json(CONFIG_PATH)
    if (
        config["study_id"] != "upper_band_generator_comparison_v1"
        or config["planned_new_responses"] != 96
        or set(config["providers"]) != set(PROVIDERS)
        or config["max_attempts_per_item"] != 3
        or config["budget_usd"] <= 0
    ):
        raise ValueError("Unexpected pilot configuration")

    schedule = read_json(SCHEDULE)["items"]
    if len(schedule) != 24 or len({(x["target"], x["question_id"]) for x in schedule}) != 24:
        raise ValueError("The frozen TN14 schedule must contain 24 distinct cells")
    if sum(x["preselected_for_new_human_review"] for x in schedule) != 12:
        raise ValueError("Expected one preselected historical cell per target")

    original_inputs = {
        x["review_id"]: x for x in map(json.loads, ORIGINAL_INPUTS.read_text().splitlines())
    }
    old_jobs: list[dict] = []
    questions: dict[str, str] = {}
    for row in schedule:
        source = source_request_path(row["source_request"])
        if sha256_file(source) != row["source_request_sha256"]:
            raise ValueError(f"Frozen TN14 request changed: {source}")
        original = read_json(source)
        reference = original_inputs[row["tn14_review_id"]]
        if (
            digest_text(reference["prompt"]) != row["question_sha256"]
            or digest_text(reference["essay"]) != row["gpt_essay_sha256"]
            or reference["prompt"] not in original["input"][1]["content"]
            or [x["role"] for x in original["input"]] != ["developer", "user"]
        ):
            raise ValueError(f"Historical response or prompt changed: {row['tn14_review_id']}")
        question_id = row["question_id"]
        if question_id in questions and questions[question_id] != reference["prompt"]:
            raise ValueError(f"Conflicting question text for {question_id}")
        questions[question_id] = reference["prompt"]
        for provider in ("grok", "qwen"):
            old_jobs.append({
                "provider": provider,
                "condition": "existing_specification",
                "target": row["target"],
                "question_id": question_id,
                "question": reference["prompt"],
                "draw": 1,
                "human_review": row["preselected_for_new_human_review"],
                "historical_gpt_review_id": row["tn14_review_id"],
                "request": provider_request(provider, original["input"], config),
            })

    if {x["target"] for x in schedule} != {
        2, 3, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 9
    }:
        raise ValueError("Existing specification schedule does not cover its 12 targets")
    if not all(q in questions for q in ("OQ_3", "OQ_31")):
        raise ValueError("Missing shared midpoint questions")

    components = read_json(LIMITED_COMPONENTS)
    lower_md = MIDPOINT_PROMPTS.read_text(encoding="utf-8")
    upper_md = UPPER_PROMPTS.read_text(encoding="utf-8")
    new_jobs: list[dict] = []
    for target in LOW_MIDPOINTS:
        for question_id in ("OQ_3", "OQ_31"):
            question = questions[question_id]
            messages = [
                {"role": "developer", "content": components["developer"]},
                {"role": "user", "content": midpoint_request_text(question, target, lower_md, components)},
            ]
            for provider in PROVIDERS:
                new_jobs.append({
                    "provider": provider,
                    "condition": "lower_midpoint",
                    "target": target,
                    "question_id": question_id,
                    "question": question,
                    "draw": 1,
                    "human_review": True,
                    "historical_gpt_review_id": None,
                    "request": provider_request(provider, messages, config),
                })
    for target in UPPER_TARGETS:
        for question_id in ("OQ_3", "OQ_31"):
            question = questions[question_id]
            instruction, user_text = upper_request_text(question, target, upper_md)
            messages = [
                {"role": "developer", "content": instruction},
                {"role": "user", "content": user_text},
            ]
            for draw in (1, 2):
                for provider in PROVIDERS:
                    new_jobs.append({
                        "provider": provider,
                        "condition": "revised_upper",
                        "target": target,
                        "question_id": question_id,
                        "question": question,
                        "draw": draw,
                        "human_review": True,
                        "historical_gpt_review_id": None,
                        "request": provider_request(provider, messages, config),
                    })

    jobs = old_jobs + new_jobs
    if len(jobs) != 96 or Counter(x["condition"] for x in jobs) != {
        "existing_specification": 48, "lower_midpoint": 12, "revised_upper": 36
    } or sum(x["human_review"] for x in jobs) != 72:
        raise ValueError("Pilot does not have the planned 96/72 allocation")

    smoke = []
    for target in (2, 6, 9):
        selected = next(
            row for row in schedule
            if row["target"] == target and row["preselected_for_new_human_review"]
        )
        smoke.extend(
            x for x in jobs
            if x["condition"] == "existing_specification"
            and x["target"] == target
            and x["question_id"] == selected["question_id"]
        )
    remaining = [x for x in jobs if x not in smoke]
    random.Random(config["execution_seed"]).shuffle(remaining)
    jobs = smoke + remaining
    for number, job in enumerate(jobs, 1):
        job["item_id"] = f"MC{number:03d}"
        job["request_sha256"] = canonical_digest(job["request"])
    frozen_files = [CONFIG_PATH, SCHEDULE, ORIGINAL_INPUTS, LIMITED_COMPONENTS,
                    UPPER_PROMPTS, MIDPOINT_PROMPTS, Path(__file__)]
    provenance = {str(p.relative_to(ROOT)): sha256_file(p) for p in frozen_files}
    provenance.update({row["source_request"]: row["source_request_sha256"] for row in schedule})
    return {"config": config, "jobs": jobs, "provenance": provenance,
            "plan_sha256": canonical_digest(jobs)}


def reserve_cost(request: dict, settings: dict) -> float:
    input_bytes = len(json.dumps(request["input"], ensure_ascii=False).encode("utf-8"))
    return round((input_bytes * settings["input_usd_per_million"]
                  + request["max_output_tokens"] * settings["output_usd_per_million"]) / 1_000_000, 8)


def usage_cost(usage: dict | None, settings: dict, reservation: float) -> float:
    if not usage or usage.get("input_tokens") is None or usage.get("output_tokens") is None:
        return reservation
    return round((usage["input_tokens"] * settings["input_usd_per_million"]
                  + usage["output_tokens"] * settings["output_usd_per_million"]) / 1_000_000, 8)


def spent_usd(manifest: dict) -> float:
    return round(sum(
        attempt["estimated_cost_usd"]
        for record in manifest["items"].values()
        for attempt in record["attempts"]
    ), 8)


def new_manifest(plan: dict) -> dict:
    return {
        "study_id": plan["config"]["study_id"],
        "created_at": utc_now(),
        "plan_sha256": plan["plan_sha256"],
        "provenance": plan["provenance"],
        "budget_usd": plan["config"]["budget_usd"],
        "items": {
            job["item_id"]: {
                "provider": job["provider"],
                "condition": job["condition"],
                "target": job["target"],
                "question_id": job["question_id"],
                "draw": job["draw"],
                "human_review": job["human_review"],
                "request_sha256": job["request_sha256"],
                "status": "pending",
                "attempts": [],
            }
            for job in plan["jobs"]
        },
        "export_sha256": {},
    }


def verify_manifest(run: Path, manifest: dict, plan: dict) -> None:
    if (
        manifest["study_id"] != plan["config"]["study_id"]
        or manifest["plan_sha256"] != plan["plan_sha256"]
        or manifest["provenance"] != plan["provenance"]
        or manifest["budget_usd"] != plan["config"]["budget_usd"]
        or list(manifest["items"]) != [job["item_id"] for job in plan["jobs"]]
    ):
        raise ValueError("Saved run differs from the frozen plan or source files")
    for job in plan["jobs"]:
        record = manifest["items"][job["item_id"]]
        for key in ("provider", "condition", "target", "question_id", "draw",
                    "human_review", "request_sha256"):
            if record[key] != job[key]:
                raise ValueError(f"Saved cell changed: {job['item_id']} / {key}")
        if record["status"] not in {
            "pending", "in_flight", "api_error", "technical_invalid", "complete", "exhausted"
        } or len(record["attempts"]) > plan["config"]["max_attempts_per_item"]:
            raise ValueError(f"Invalid state for {job['item_id']}")
        for number, attempt in enumerate(record["attempts"], 1):
            if attempt["number"] != number:
                raise ValueError(f"Invalid attempt order for {job['item_id']}")
            request_path = run / attempt["request_path"]
            if not request_path.is_file() or sha256_file(request_path) != attempt["request_file_sha256"]:
                raise ValueError(f"Missing or changed request for {job['item_id']}")
            if attempt.get("response_path"):
                response_path = run / attempt["response_path"]
                if not response_path.is_file() or sha256_file(response_path) != attempt["response_file_sha256"]:
                    raise ValueError(f"Missing or changed response for {job['item_id']}")
        if record["status"] == "complete" and not record["attempts"][-1].get("essay_sha256"):
            raise ValueError(f"Missing accepted essay for {job['item_id']}")
    for name, expected in manifest.get("export_sha256", {}).items():
        if sha256_file(run / name) != expected:
            raise ValueError(f"Export changed: {name}")


def response_details(response: Any) -> dict:
    essay = (getattr(response, "output_text", None) or "").strip()
    usage_obj = getattr(response, "usage", None)
    usage = usage_obj.model_dump(mode="json") if usage_obj is not None else None
    problems = []
    if getattr(response, "status", None) != "completed":
        problems.append("response_incomplete")
    if not essay:
        problems.append("empty_text")
    if TECHNICAL_WRAPPER.search(essay):
        problems.append("assistant_wrapper")
    return {
        "id": getattr(response, "id", None),
        "model": getattr(response, "model", None),
        "status": getattr(response, "status", None),
        "usage": usage,
        "essay": essay,
        "essay_sha256": digest_text(essay),
        "technical_problems": problems,
        "word_count": len(essay.split()),
        "paragraph_count": len([p for p in re.split(r"\n\s*\n", essay) if p.strip()]),
    }


def save_response(run: Path, manifest: dict, job: dict, response: Any) -> None:
    record = manifest["items"][job["item_id"]]
    attempt = record["attempts"][-1]
    details = response_details(response)
    envelope = {"details": details, "raw_response": response.model_dump(mode="json")}
    response_path = run / "attempts" / f"{job['item_id']}_{attempt['number']:02d}.response.json"
    atomic_write_json(response_path, envelope)
    attempt["response_path"] = str(response_path.relative_to(run))
    attempt["response_file_sha256"] = sha256_file(response_path)
    complete_attempt(manifest, job, envelope)
    atomic_write_json(run / "run_manifest.json", manifest)


def complete_attempt(manifest: dict, job: dict, envelope: dict) -> None:
    record = manifest["items"][job["item_id"]]
    attempt = record["attempts"][-1]
    details = envelope["details"]
    attempt["response_id"] = details["id"]
    attempt["model_returned"] = details["model"]
    attempt["usage"] = details["usage"]
    attempt["estimated_cost_usd"] = usage_cost(
        details["usage"], manifest["pricing"][job["provider"]], attempt["reserved_usd"]
    )
    attempt["completed_at"] = utc_now()
    attempt["technical_problems"] = details["technical_problems"]
    attempt["essay_sha256"] = details["essay_sha256"] if not details["technical_problems"] else None
    record["status"] = "technical_invalid" if details["technical_problems"] else "complete"


def reconcile_saved_response(run: Path, manifest: dict, job: dict) -> bool:
    record = manifest["items"][job["item_id"]]
    if record["status"] != "in_flight":
        return False
    attempt = record["attempts"][-1]
    response_path = run / "attempts" / f"{job['item_id']}_{attempt['number']:02d}.response.json"
    if not response_path.is_file():
        return False
    envelope = read_json(response_path)
    attempt["response_path"] = str(response_path.relative_to(run))
    attempt["response_file_sha256"] = sha256_file(response_path)
    complete_attempt(manifest, job, envelope)
    atomic_write_json(run / "run_manifest.json", manifest)
    return True


def client_for(provider: str, settings: dict) -> Any:
    from openai import OpenAI

    key = os.getenv(settings["api_key_env"])
    if not key:
        raise ValueError(f"Missing {settings['api_key_env']} for {provider}")
    options = {"api_key": key, "max_retries": 0, "timeout": settings["timeout_seconds"]}
    if settings["base_url"]:
        options["base_url"] = settings["base_url"]
    return OpenAI(**options)


def export_complete(run: Path, manifest: dict, plan: dict) -> None:
    if any(row["status"] != "complete" for row in manifest["items"].values()):
        return
    order = [job["item_id"] for job in plan["jobs"]]
    random.Random(plan["config"]["review_shuffle_seed"]).shuffle(order)
    jobs = {job["item_id"]: job for job in plan["jobs"]}
    neutral = []
    mapping = []
    for number, item_id in enumerate(order, 1):
        job = jobs[item_id]
        attempt = manifest["items"][item_id]["attempts"][-1]
        envelope = read_json(run / attempt["response_path"])
        detail = envelope["details"]
        review_id = f"Y{number:03d}"
        neutral.append({"review_id": review_id, "prompt": job["question"], "essay": detail["essay"]})
        mapping.append({
            "review_id": review_id,
            "item_id": item_id,
            "provider": job["provider"],
            "model_returned": attempt["model_returned"],
            "condition": job["condition"],
            "target": job["target"],
            "question_id": job["question_id"],
            "draw": job["draw"],
            "human_review": job["human_review"],
            "historical_gpt_review_id": job["historical_gpt_review_id"],
            "question_sha256": digest_text(job["question"]),
            "essay_sha256": detail["essay_sha256"],
        })
    human = [entry for entry, assignment in zip(neutral, mapping) if assignment["human_review"]]
    def packet(rows: list[dict], title: str) -> str:
        lines = [title, "", "Score each essay independently using the May 2023 IELTS Writing Task 2 descriptors.",
                 "Record TR, CC, LR, GRA, evidence, plausible adjacent scores and naturalness.",
                 "Finalise scores before viewing any model, target or condition mapping.", ""]
        for row in rows:
            lines.extend((f"## {row['review_id']}", "", "### Question", "", row["prompt"],
                          "", "### Essay", "", row["essay"], ""))
        return "\n".join(lines)

    files = {
        "scoring_inputs.jsonl": "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in neutral),
        "examiner_inputs.jsonl": "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in human),
        "All_Responses_EN.md": packet(neutral, "# Model comparison — all 96 responses"),
        "Examiner_Review_72_EN.md": packet(human, "# Model comparison — 72 selected responses"),
    }
    for name, content in files.items():
        atomic_write_text(run / name, content)
    atomic_write_json(run / "id_mapping_private.json", {"researcher_only": True, "items": mapping})
    manifest["export_sha256"] = {
        name: sha256_file(run / name)
        for name in (*files, "id_mapping_private.json")
    }
    manifest["finished_at"] = utc_now()
    atomic_write_json(run / "run_manifest.json", manifest)


def run_generation(plan: dict, run: Path, *, resume: bool,
                   max_new_calls: int | None, retry_in_flight: str | None,
                   pilot_max_only: bool = False) -> None:
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = run / "run_manifest.json"
        if resume:
            if not manifest_path.exists():
                raise ValueError("No run manifest to resume")
            manifest = read_json(manifest_path)
        else:
            if manifest_path.exists() or any(path.name != ".lock" for path in run.iterdir()):
                raise ValueError("Existing run directory; use --resume or choose a new directory")
            manifest = new_manifest(plan)
            manifest["pricing"] = plan["config"]["providers"]
            atomic_write_json(manifest_path, manifest)
        verify_manifest(run, manifest, plan)
        clients = {}
        calls = 0
        for job in plan["jobs"]:
            if pilot_max_only and not (
                job["provider"] == "qwen"
                and job["condition"] == "existing_specification"
                and job["target"] in (3, 6, 9)
            ):
                continue
            item_id = job["item_id"]
            record = manifest["items"][item_id]
            if record["status"] == "complete":
                continue
            if reconcile_saved_response(run, manifest, job):
                if record["status"] == "complete":
                    continue
            if record["status"] == "in_flight":
                if retry_in_flight != item_id:
                    raise RuntimeError(
                        f"{item_id} has an unresolved request. Inspect it, then use "
                        f"--resume --retry-in-flight {item_id} to issue a new request."
                    )
                record["attempts"][-1]["interrupted_retry_acknowledged_at"] = utc_now()
                record["status"] = "api_error"
                atomic_write_json(manifest_path, manifest)
            if len(record["attempts"]) >= plan["config"]["max_attempts_per_item"]:
                record["status"] = "exhausted"
                atomic_write_json(manifest_path, manifest)
                raise RuntimeError(f"{item_id} exhausted its technical-attempt allowance")
            if max_new_calls is not None and calls >= max_new_calls:
                break

            settings = plan["config"]["providers"][job["provider"]]
            request = job["request"]
            reservation = reserve_cost(request, settings)
            if spent_usd(manifest) + reservation > manifest["budget_usd"]:
                raise RuntimeError(
                    f"Budget guard stopped before {item_id}. Estimated spend "
                    f"${spent_usd(manifest):.2f} of ${manifest['budget_usd']:.2f}."
                )
            if job["provider"] not in clients:
                clients[job["provider"]] = client_for(job["provider"], settings)
            number = len(record["attempts"]) + 1
            request_path = run / "attempts" / f"{item_id}_{number:02d}.request.json"
            atomic_write_json(request_path, request)
            record["attempts"].append({
                "number": number,
                "started_at": utc_now(),
                "request_path": str(request_path.relative_to(run)),
                "request_file_sha256": sha256_file(request_path),
                "reserved_usd": reservation,
                "estimated_cost_usd": reservation,
            })
            record["status"] = "in_flight"
            atomic_write_json(manifest_path, manifest)
            calls += 1
            try:
                response = clients[job["provider"]].responses.create(**request)
            except Exception as exc:
                record["status"] = "api_error"
                record["attempts"][-1]["error_type"] = type(exc).__name__
                record["attempts"][-1]["error_status_code"] = getattr(exc, "status_code", None)
                atomic_write_json(manifest_path, manifest)
                raise RuntimeError(f"{item_id} API error ({type(exc).__name__}); inspect before --resume") from None
            save_response(run, manifest, job, response)
            if record["status"] == "technical_invalid":
                raise RuntimeError(f"{item_id} returned invalid/incomplete output; inspect before --resume")

        export_complete(run, manifest, plan)
        completed = sum(x["status"] == "complete" for x in manifest["items"].values())
        print(f"Completed {completed}/96 new responses. Estimated API spend ${spent_usd(manifest):.4f}.")
        if completed == 96:
            print(f"Examiner packet: {run / 'Examiner_Review_72_EN.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Validate and summarise the frozen plan offline")
    mode.add_argument("--generate", action="store_true", help="Make model API calls")
    mode.add_argument("--verify", action="store_true", help="Verify a saved run offline")
    parser.add_argument("--resume", action="store_true", help="Continue the same run")
    parser.add_argument("--retry-in-flight", metavar="ITEM_ID", help="Acknowledge an unresolved call")
    parser.add_argument("--max-new-calls", type=int, help="Stop after this many new API calls")
    parser.add_argument("--pilot-max-only", action="store_true",
                        help="Generate six Qwen Max cases at targets 3, 6 and 9 for the Max/Flash pilot")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    if (args.resume or args.retry_in_flight or args.max_new_calls is not None
            or args.pilot_max_only) and not args.generate:
        parser.error("--resume, --retry-in-flight, --max-new-calls and --pilot-max-only require --generate")
    if args.retry_in_flight and not args.resume:
        parser.error("--retry-in-flight requires --resume")
    if args.max_new_calls is not None and args.max_new_calls < 1:
        parser.error("--max-new-calls must be positive")
    plan = load_plan()
    if args.verify:
        manifest = read_json(args.run_dir / "run_manifest.json")
        verify_manifest(args.run_dir, manifest, plan)
        print(f"Verified {sum(x['status'] == 'complete' for x in manifest['items'].values())}/96 responses")
    elif args.generate:
        load_project_environment()
        run_generation(plan, args.run_dir, resume=args.resume,
                       max_new_calls=args.max_new_calls,
                       retry_in_flight=args.retry_in_flight,
                       pilot_max_only=args.pilot_max_only)
    else:
        print("Validated 96 planned responses and 72 examiner-selected cases. No API calls made.")
        print("First six calls cover targets 2, 6 and 9 on Grok and Qwen.")
        print(f"Maximum configured API budget: ${plan['config']['budget_usd']:.2f}")


if __name__ == "__main__":
    main()
