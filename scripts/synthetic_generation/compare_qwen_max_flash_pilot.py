#!/usr/bin/env python3
"""Run a six-cell Qwen Max/Flash paired pilot, reusing Max responses from the main run.

Default --check is offline. --generate makes only the six Flash API requests.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import fcntl
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file
from scripts.synthetic_generation import generate_upper_band_model_comparison as main

STUDY = ROOT / "experiments/upper_band_generator_comparison/v1/qwen_max_flash_pilot"
CONFIG_PATH = STUDY / "config.json"
DEFAULT_RUN = STUDY / "runs/run_01"
NATURALNESS = ("Natural", "Fairly natural", "Slightly forced", "Forced")
CRITERIA = ("TR", "CC", "LR", "GRA")


def selected_max_jobs(main_plan: dict, config: dict) -> list[dict]:
    jobs = [
        job for job in main_plan["jobs"]
        if job["provider"] == "qwen"
        and job["condition"] == "existing_specification"
        and job["target"] in config["targets"]
    ]
    jobs.sort(key=lambda job: (job["target"], job["question_id"]))
    if len(jobs) != len(config["targets"]) * config["questions_per_target"]:
        raise ValueError("The main schedule does not contain the expected six Max cells")
    for target in config["targets"]:
        if len({job["question_id"] for job in jobs if job["target"] == target}) != 2:
            raise ValueError(f"Expected two different questions at target {target}")
    return jobs


def source_max_responses(main_run: Path, main_plan: dict, jobs: list[dict]) -> dict[str, dict]:
    manifest_path = main_run / "run_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Main run is missing. Run the main script with --pilot-max-only first.")
    manifest = main.read_json(manifest_path)
    main.verify_manifest(main_run, manifest, main_plan)
    sources = {}
    for job in jobs:
        record = manifest["items"][job["item_id"]]
        if record["status"] != "complete":
            raise ValueError(f"Main Max response {job['item_id']} is not complete")
        attempt = record["attempts"][-1]
        if sha256_file(main_run / attempt["request_path"]) != attempt["request_file_sha256"]:
            raise ValueError(f"Changed Max request: {job['item_id']}")
        envelope = main.read_json(main_run / attempt["response_path"])
        details = envelope["details"]
        if details["technical_problems"] or details["essay_sha256"] != main.digest_text(details["essay"]):
            raise ValueError(f"Invalid Max response: {job['item_id']}")
        sources[job["item_id"]] = {
            "response_file": str((main_run / attempt["response_path"]).resolve()),
            "response_sha256": attempt["response_file_sha256"],
            "essay_sha256": details["essay_sha256"],
            "model_returned": attempt["model_returned"],
            "estimated_cost_usd": attempt["estimated_cost_usd"],
            "usage": attempt["usage"],
        }
    return sources


def load_plan(main_run: Path, *, require_max: bool) -> tuple[dict, list[dict]]:
    config = main.read_json(CONFIG_PATH)
    if (
        config["study_id"] != "qwen38_max_flash_paired_pilot_v1"
        or config["targets"] != [3, 6, 9]
        or config["questions_per_target"] != 2
        or config["flash_model"] != "qwen3.8-flash"
        or config["flash_budget_usd"] <= 0
    ):
        raise ValueError("Unexpected pilot configuration")
    main_plan = main.load_plan()
    max_jobs = selected_max_jobs(main_plan, config)
    max_sources = source_max_responses(main_run, main_plan, max_jobs) if require_max else {}
    max_settings = main_plan["config"]["providers"]["qwen"]
    flash_settings = {
        **max_settings,
        "model": config["flash_model"],
        "input_usd_per_million": config["flash_input_usd_per_million"],
        "output_usd_per_million": config["flash_output_usd_per_million"],
    }
    jobs = []
    for number, max_job in enumerate(max_jobs, 1):
        request = json.loads(json.dumps(max_job["request"]))
        request["model"] = flash_settings["model"]
        if request["input"] != max_job["request"]["input"] or any(
            request[key] != max_job["request"][key] for key in ("reasoning", "max_output_tokens")
        ):
            raise ValueError("Flash request differs from Max beyond model ID")
        job = {
            "item_id": f"QF{number:03d}",
            "provider": "qwen_flash",
            "condition": max_job["condition"],
            "target": max_job["target"],
            "question_id": max_job["question_id"],
            "question": max_job["question"],
            "draw": max_job["draw"],
            "human_review": True,
            "max_item_id": max_job["item_id"],
            "max_source": max_sources.get(max_job["item_id"]),
            "request": request,
            "request_sha256": main.canonical_digest(request),
        }
        jobs.append(job)
    pilot_config = {
        "study_id": config["study_id"],
        "budget_usd": config["flash_budget_usd"],
        "max_attempts_per_item": config["max_attempts_per_item"],
        "review_shuffle_seed": config["review_shuffle_seed"],
        "providers": {"qwen_flash": flash_settings},
    }
    provenance = {
        str(CONFIG_PATH.relative_to(ROOT)): sha256_file(CONFIG_PATH),
        str(Path(__file__).relative_to(ROOT)): sha256_file(Path(__file__)),
        "main_plan_sha256": main_plan["plan_sha256"],
    }
    plan = {
        "config": pilot_config,
        "jobs": jobs,
        "provenance": provenance,
        "plan_sha256": main.canonical_digest(jobs),
    }
    return plan, max_jobs


def export_review(run: Path, manifest: dict, plan: dict) -> None:
    if any(record["status"] != "complete" for record in manifest["items"].values()):
        return
    if manifest.get("export_sha256"):
        return
    pairs = []
    for job in plan["jobs"]:
        max_source = job["max_source"]
        if not max_source or sha256_file(Path(max_source["response_file"])) != max_source["response_sha256"]:
            raise ValueError(f"Max source changed: {job['max_item_id']}")
        max_details = main.read_json(Path(max_source["response_file"]))["details"]
        flash_attempt = manifest["items"][job["item_id"]]["attempts"][-1]
        flash_details = main.read_json(run / flash_attempt["response_path"])["details"]
        for label, details, cost, usage in (
            ("max", max_details, max_source["estimated_cost_usd"], max_source["usage"]),
            ("flash", flash_details, flash_attempt["estimated_cost_usd"], flash_attempt["usage"]),
        ):
            pairs.append({
                "model_group": label,
                "target": job["target"],
                "question_id": job["question_id"],
                "question": job["question"],
                "essay": details["essay"],
                "essay_sha256": details["essay_sha256"],
                "max_item_id": job["max_item_id"],
                "flash_item_id": job["item_id"],
                "estimated_cost_usd": cost,
                "usage": usage,
                "word_count": details["word_count"],
            })
    random.Random(plan["config"]["review_shuffle_seed"]).shuffle(pairs)
    inputs = []
    mapping = []
    lines = [
        "# Qwen Max versus Flash: blind examiner packet", "",
        "Score each response independently using the public IELTS Writing Task 2 descriptors.",
        "Record TR, CC, LR, GRA, evidence and naturalness. Consider whether the voice,",
        "errors, wording and development are plausible for a candidate at the achieved level.",
        "Finalise judgments before viewing the model and target mapping.", "",
    ]
    for number, row in enumerate(pairs, 1):
        review_id = f"QX{number:03d}"
        inputs.append({"review_id": review_id, "prompt": row["question"], "essay": row["essay"]})
        mapping.append({"review_id": review_id, **{key: value for key, value in row.items()
                                                if key not in ("question", "essay")}})
        lines.extend((f"## {review_id}", "", "### Question", "", row["question"],
                      "", "### Essay", "", row["essay"], ""))
    immutable = {
        "examiner_inputs.jsonl": "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in inputs),
        "Examiner_Review_12_EN.md": "\n".join(lines),
    }
    for name, content in immutable.items():
        atomic_write_text(run / name, content)
    atomic_write_json(run / "id_mapping_private.json", {"researcher_only": True, "items": mapping})
    template = "review_id,TR,CC,LR,GRA,naturalness,evidence\n" + "".join(
        f"{row['review_id']},,,,,,\n" for row in inputs
    )
    atomic_write_text(run / "examiner_scores.csv", template)
    manifest["export_sha256"] = {
        name: sha256_file(run / name) for name in (*immutable, "id_mapping_private.json")
    }
    manifest["finished_at"] = main.utc_now()
    atomic_write_json(run / "run_manifest.json", manifest)


def generate(plan: dict, run: Path, *, resume: bool, max_new_calls: int | None,
             retry_in_flight: str | None) -> None:
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = run / "run_manifest.json"
        if resume:
            if not manifest_path.is_file():
                raise ValueError("No Flash pilot run to resume")
            manifest = main.read_json(manifest_path)
        else:
            if any(path.name != ".lock" for path in run.iterdir()):
                raise ValueError("Existing Flash pilot run; use --resume")
            manifest = main.new_manifest(plan)
            manifest["pricing"] = plan["config"]["providers"]
            atomic_write_json(manifest_path, manifest)
        main.verify_manifest(run, manifest, plan)
        calls = 0
        client = None
        for job in plan["jobs"]:
            item_id = job["item_id"]
            record = manifest["items"][item_id]
            if record["status"] == "complete":
                continue
            if main.reconcile_saved_response(run, manifest, job):
                if record["status"] == "complete":
                    continue
            if record["status"] == "in_flight":
                if retry_in_flight != item_id:
                    raise RuntimeError(f"Inspect unresolved {item_id}, then use --resume --retry-in-flight {item_id}")
                record["attempts"][-1]["interrupted_retry_acknowledged_at"] = main.utc_now()
                record["status"] = "api_error"
                atomic_write_json(manifest_path, manifest)
            if len(record["attempts"]) >= plan["config"]["max_attempts_per_item"]:
                record["status"] = "exhausted"
                atomic_write_json(manifest_path, manifest)
                raise RuntimeError(f"{item_id} exhausted its technical-attempt allowance")
            if max_new_calls is not None and calls >= max_new_calls:
                break
            settings = plan["config"]["providers"]["qwen_flash"]
            reservation = main.reserve_cost(job["request"], settings)
            if main.spent_usd(manifest) + reservation > manifest["budget_usd"]:
                raise RuntimeError(f"Flash budget guard stopped before {item_id}")
            if client is None:
                client = main.client_for("qwen_flash", settings)
            number = len(record["attempts"]) + 1
            request_path = run / "attempts" / f"{item_id}_{number:02d}.request.json"
            atomic_write_json(request_path, job["request"])
            record["attempts"].append({
                "number": number,
                "started_at": main.utc_now(),
                "request_path": str(request_path.relative_to(run)),
                "request_file_sha256": sha256_file(request_path),
                "reserved_usd": reservation,
                "estimated_cost_usd": reservation,
            })
            record["status"] = "in_flight"
            atomic_write_json(manifest_path, manifest)
            calls += 1
            try:
                response = client.responses.create(**job["request"])
            except Exception as exc:
                record["status"] = "api_error"
                record["attempts"][-1]["error_type"] = type(exc).__name__
                record["attempts"][-1]["error_status_code"] = getattr(exc, "status_code", None)
                atomic_write_json(manifest_path, manifest)
                raise RuntimeError(f"{item_id} API error ({type(exc).__name__}); inspect before --resume") from None
            main.save_response(run, manifest, job, response)
            if record["status"] == "technical_invalid":
                raise RuntimeError(f"{item_id} returned incomplete/invalid output; inspect before --resume")
        export_review(run, manifest, plan)
        completed = sum(row["status"] == "complete" for row in manifest["items"].values())
        print(f"Completed {completed}/6 Flash responses; estimated incremental cost ${main.spent_usd(manifest):.4f}.")
        if completed == 6:
            print(f"Blind review packet: {run / 'Examiner_Review_12_EN.md'}")


def analyse(run: Path, manifest: dict, plan: dict, scores_path: Path) -> None:
    if any(record["status"] != "complete" for record in manifest["items"].values()):
        raise ValueError("Complete all six Flash responses before analysis")
    mapping = main.read_json(run / "id_mapping_private.json")["items"]
    expected = {row["review_id"] for row in mapping}
    with scores_path.open(newline="", encoding="utf-8-sig") as file:
        submitted = list(csv.DictReader(file))
    if len(submitted) != 12 or {row["review_id"] for row in submitted} != expected:
        raise ValueError("Examiner scores must contain each of the 12 review IDs exactly once")
    by_id = {row["review_id"]: row for row in submitted}
    groups = defaultdict(list)
    by_cell = defaultdict(dict)
    for assignment in mapping:
        row = by_id[assignment["review_id"]]
        scores = {}
        for criterion in CRITERIA:
            value = float(row[criterion])
            if not 0 <= value <= 9 or value * 2 != int(value * 2):
                raise ValueError(f"Invalid {criterion} score for {assignment['review_id']}")
            scores[criterion] = value
        naturalness = row["naturalness"].strip()
        if naturalness not in NATURALNESS:
            raise ValueError(f"Invalid naturalness for {assignment['review_id']}")
        result = {
            **assignment,
            "scores": scores,
            "score_mean": sum(scores.values()) / 4,
            "naturalness": naturalness,
            "evidence": row["evidence"],
        }
        result["signed_target_error"] = result["score_mean"] - result["target"]
        result["absolute_target_error"] = abs(result["signed_target_error"])
        groups[result["model_group"]].append(result)
        by_cell[(result["target"], result["question_id"])][result["model_group"]] = result
    if len(by_cell) != 6 or any(set(pair) != {"max", "flash"} for pair in by_cell.values()):
        raise ValueError("Incomplete paired cells")
    summary = {}
    for model, rows in groups.items():
        input_tokens = sum((r["usage"] or {}).get("input_tokens", 0) for r in rows)
        output_tokens = sum((r["usage"] or {}).get("output_tokens", 0) for r in rows)
        reasoning_tokens = sum(
            ((r["usage"] or {}).get("output_tokens_details") or {}).get("reasoning_tokens", 0)
            for r in rows
        )
        summary[model] = {
            "n": len(rows),
            "mean_absolute_target_error": sum(r["absolute_target_error"] for r in rows) / len(rows),
            "mean_signed_target_error": sum(r["signed_target_error"] for r in rows) / len(rows),
            "naturalness_counts": {label: sum(r["naturalness"] == label for r in rows)
                                   for label in NATURALNESS},
            "estimated_api_cost_usd": sum(r["estimated_cost_usd"] for r in rows),
            "mean_word_count": sum(r["word_count"] for r in rows) / len(rows),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "reasoning_tokens_if_reported": reasoning_tokens,
        }
    lines = ["# Qwen Max versus Flash: descriptive pilot results", "",
             "Six paired questions across targets 3, 6 and 9. Human scores only; no significance claim.", "",
             "| Model | N | Mean absolute target error | Mean signed error | Natural / Fairly natural | Mean words | Input / output tokens | Estimated API cost |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for model in ("max", "flash"):
        s = summary[model]
        plausible = s["naturalness_counts"]["Natural"] + s["naturalness_counts"]["Fairly natural"]
        lines.append(f"| {model} | {s['n']} | {s['mean_absolute_target_error']:.3f} | "
                     f"{s['mean_signed_target_error']:+.3f} | {plausible}/6 | "
                     f"{s['mean_word_count']:.1f} | {s['input_tokens']} / {s['output_tokens']} | "
                     f"${s['estimated_api_cost_usd']:.4f} |")
    lines.extend(("", "| Target | Question | Max mean | Flash mean | Max naturalness | Flash naturalness |",
                  "|---:|---|---:|---:|---|---|"))
    for (target, question_id), pair in sorted(by_cell.items()):
        a, b = pair["max"], pair["flash"]
        lines.append(f"| {target:g} | {question_id} | {a['score_mean']:.3f} | {b['score_mean']:.3f} | "
                     f"{a['naturalness']} | {b['naturalness']} |")
    lines.extend(("", "Interpret each pair against its question and examiner evidence. This sample cannot establish a general model ranking.", ""))
    atomic_write_json(run / "comparison_results_private.json", {
        "scores_file_sha256": sha256_file(scores_path),
        "summary": summary,
        "pairs": list(by_cell.values()),
    })
    atomic_write_text(run / "Comparison_EN.md", "\n".join(lines))
    print(f"Wrote {run / 'Comparison_EN.md'}")


def main_cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--generate", action="store_true")
    modes.add_argument("--verify", action="store_true")
    modes.add_argument("--analyse", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-in-flight", metavar="ITEM_ID")
    parser.add_argument("--max-new-calls", type=int)
    parser.add_argument("--main-run-dir", type=Path, default=main.DEFAULT_RUN)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--scores", type=Path)
    args = parser.parse_args()
    if (args.resume or args.retry_in_flight or args.max_new_calls is not None) and not args.generate:
        parser.error("--resume, --retry-in-flight and --max-new-calls require --generate")
    if args.retry_in_flight and not args.resume:
        parser.error("--retry-in-flight requires --resume")
    if args.max_new_calls is not None and args.max_new_calls < 1:
        parser.error("--max-new-calls must be positive")
    if args.scores and not args.analyse:
        parser.error("--scores requires --analyse")
    require_max = args.generate or args.verify or args.analyse
    plan, max_jobs = load_plan(args.main_run_dir, require_max=require_max)
    if args.check:
        max_reservation = sum(main.reserve_cost(job["request"],
                                   main.load_plan()["config"]["providers"]["qwen"]) for job in max_jobs)
        flash_reservation = sum(main.reserve_cost(job["request"],
                                     plan["config"]["providers"]["qwen_flash"]) for job in plan["jobs"])
        print("Six matched cells:")
        for job in plan["jobs"]:
            print(f"  {job['item_id']} target={job['target']} question={job['question_id']} source={job['max_item_id']}")
        print(f"One-pass reservations: Max ${max_reservation:.4f}, Flash ${flash_reservation:.4f}.")
        print("No API calls made. Generate the six Max cases in the main run first.")
        return
    if args.generate:
        load_project_environment()
        generate(plan, args.run_dir, resume=args.resume,
                 max_new_calls=args.max_new_calls, retry_in_flight=args.retry_in_flight)
        return
    if args.verify or args.analyse:
        manifest = main.read_json(args.run_dir / "run_manifest.json")
        main.verify_manifest(args.run_dir, manifest, plan)
        if args.verify:
            print("Verified Flash pilot and the six pinned Max source responses.")
        else:
            analyse(args.run_dir, manifest, plan,
                    args.scores or args.run_dir / "examiner_scores.csv")
        return
    parser.error("Select --check, --generate, --verify or --analyse")


if __name__ == "__main__":
    main_cli()
