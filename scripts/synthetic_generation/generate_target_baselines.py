#!/usr/bin/env python3
"""Generate 10 independent conventional/controlled candidates from batch v2.

The historical filename is retained. It no longer runs the five-baseline design.
This module is import-safe: only main() constructs an API client. No score labels
are assigned here. Use --preview PATH to export requests without loading a key.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from string import Template
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.project_paths import resolve_project_path, same_run_configuration
from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file

CONFIG_PATH = ROOT / "experiments/generation_batch_v2/batch_config.json"
CARDS_PATH = ROOT / "experiments/generation_batch_v2/target_cards_v1/target_cards.json"
LEVELS_PATH = ROOT / "resources/schemas/band_feature_schema/v2/feature_levels.csv"
DEFAULT_RUN_DIR = ROOT / "experiments/generation_batch_v2/runs/run_v1"
EXPECTED_IDS = ("OQ_51", "OQ_44", "OQ_34", "IL_4", "IL_12")
FEATURES = (
    "TR1", "TR2", "TR3", "TR4", "TR5", "CC1", "CC2", "CC3", "CC4",
    "LR1", "LR2", "LR3", "LR4", "GRA1", "GRA2", "GRA3", "GRA4",
)
CONDITIONS = {"conventional": "CONV", "controlled": "CTRL"}
CANDIDATE = "candidate_pending_labeling_and_review"
WORD_RE = re.compile(r"\b[\w]+(?:['’\-][\w]+)*\b", re.UNICODE)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def json_hash(value: Any) -> str:
    return sha256_text(json.dumps(value, ensure_ascii=False, sort_keys=True))


def load_cards(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("target_cards_version") != "v1" or len(data.get("cards", [])) != 5:
        raise ValueError("Expected exactly five source target_cards_v1 cards")
    ids = tuple(card["prompt"]["source_prompt_id"] for card in data["cards"])
    if ids != EXPECTED_IDS:
        raise ValueError(f"Card IDs/order changed: {ids!r}")
    checksum = path.parent / "CHECKSUM_SHA256.txt"
    if sha256_file(path) != checksum.read_text(encoding="utf-8").split()[0]:
        raise ValueError("Source target-card checksum does not match")
    for relative, expected in data["input_sha256"].items():
        if sha256_file(resolve_project_path(relative)) != expected:
            raise ValueError(f"Frozen source-card input changed: {relative}")
    for card in data["cards"]:
        if not card["prompt"]["human_verified"] or card["novelty"]["exact_seed_overlap"]:
            raise ValueError(f"Prompt not cleared: {card['card_id']}")
        if card["source_profile"]["selection_flags"]:
            raise ValueError(f"Source profile has selection flags: {card['card_id']}")
        if not card["control"]["human_verified_coding"] or card["control"]["registry_status"] != "official":
            raise ValueError(f"Control not cleared: {card['card_id']}")
        for key in ("source_essay_text_in_generation_input", "source_prompt_text_in_generation_input",
                    "source_control_text_in_generation_input", "source_feature_quote_in_generation_input"):
            if card["pair_plan"][key]:
                raise ValueError(f"Source leakage flag set: {card['card_id']}/{key}")
    return data["cards"]


def load_level_labels(path: Path) -> dict[tuple[str, int], str]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {(r["feature_id"], int(r["level_ordinal"])):
                f"{r['feature_name']}: {r['level_label'].replace('_', ' ')}. {r['feature_definition']}"
                for r in csv.DictReader(handle)}


def validate_config(config: dict[str, Any], cards: list[dict[str, Any]],
                    labels: dict[tuple[str, int], str]) -> None:
    if (config["batch_version"] != "v2" or config["planned_essays"] != 10
            or config["conditions"] != list(CONDITIONS)):
        raise ValueError("Expected v2 with 5 prompts and 2 conditions")
    if tuple(x["prompt_id"] for x in config["items"]) != EXPECTED_IDS:
        raise ValueError("Batch must contain the five selected prompts exactly once")
    constraints = config["shared_generation_constraints"]
    low, high = constraints["word_count_range"]
    if not (0 < low <= high and constraints["min_paragraphs"] >= 1
            and constraints["max_attempts_per_item"] >= 1 and constraints["independent_requests"] is True):
        raise ValueError("Invalid shared generation constraints")
    for item, card in zip(config["items"], cards):
        if (item["source_card_id"] != card["card_id"]
                or item["source_profile_record_id"] != card["source_profile"]["record_id"]
                or item["source_overall_band_reference_only"] != card["source_profile"]["overall_band_reference_only"]):
            raise ValueError(f"Source provenance mismatch: {item['prompt_id']}")
        band = item["intended_overall_band"]
        if isinstance(band, bool) or not isinstance(band, (int, float)) or not (0 <= band <= 9 and band * 2 == int(band * 2)):
            raise ValueError(f"Invalid intended band: {item['prompt_id']}")
        levels = item["controlled_target_levels"]
        if set(levels) != set(FEATURES):
            raise ValueError(f"Incomplete target vector: {item['prompt_id']}")
        if any(type(v) is not int or (f, v) not in labels for f, v in levels.items()):
            raise ValueError(f"Out-of-schema target level: {item['prompt_id']}")
        source = card["source_profile"]["final_feature_levels"]
        changes = {f: {"source_level": source[f], "target_level": levels[f]}
                   for f in FEATURES if source[f] != levels[f]}
        if changes != item["profile_adjustments"]:
            raise ValueError(f"Profile adjustments not fully recorded: {item['prompt_id']}")
        if item["target_profile_evidence_status"] != "counterfactual" or item["target_context_evidence_status"] != "unvalidated_transfer":
            raise ValueError("Designed profiles on new prompts must not be labelled observed")
        for key in ("subtype", "source_record_id", "target_feature"):
            if item["control"][key] != card["control"][key]:
                raise ValueError(f"Control provenance mismatch: {item['prompt_id']}/{key}")
        if not item["control"]["instruction"].strip():
            raise ValueError("Empty control instruction")
        if item["overall_band_label"] is not None or item["feature_labels"] is not None:
            raise ValueError("Generation targets must not be preassigned as labels")
    expected = {f"SYN2_{pid}_{suffix}" for pid in EXPECTED_IDS for suffix in CONDITIONS.values()}
    if len(config["execution_order"]) != 10 or set(config["execution_order"]) != expected:
        raise ValueError("Execution order must contain all ten independent items exactly once")


def load_bundle(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    refs = [config["source_cards"], config["feature_schema"], *config["prompt_templates"].values(),
            *config.get("revision_evidence", [])]
    if "profile_review" in config:
        refs.append(config["profile_review"])
    for ref in refs:
        if sha256_file(resolve_project_path(ref["path"])) != ref["sha256"]:
            raise ValueError(f"Configured input changed: {ref['path']}")
    cards = load_cards(resolve_project_path(config["source_cards"]["path"]))
    labels = load_level_labels(resolve_project_path(config["feature_schema"]["path"]))
    validate_config(config, cards, labels)
    if "profile_review" in config:
        review = json.loads(resolve_project_path(config["profile_review"]["path"]).read_text(encoding="utf-8"))
        if set(review["items"]) != set(EXPECTED_IDS):
            raise ValueError("Profile review must cover all five prompts")
        for item in config["items"]:
            audited = review["items"][item["prompt_id"]]
            if (audited["new_target_levels"] != item["controlled_target_levels"]
                    or audited["profile_realisation"] != item.get("profile_realisation")):
                raise ValueError(f"Profile differs from reviewed revision: {item['prompt_id']}")
            if set(item["profile_realisation"]) != {"TR", "CC", "LR", "GRA"}:
                raise ValueError("Expected four criterion realisation notes")
            if any(not isinstance(note, str) or not note.strip()
                   for note in item["profile_realisation"].values()):
                raise ValueError("Empty profile realisation note")
    templates = {k: (resolve_project_path(ref["path"])).read_text(encoding="utf-8")
                 for k, ref in config["prompt_templates"].items()}
    return {"config": config, "cards": cards, "labels": labels, "templates": templates,
            "config_sha256": sha256_file(config_path)}


def build_user_prompt(card: dict[str, Any], item: dict[str, Any], condition: str,
                      labels: dict[tuple[str, int], str], template: str,
                      constraints: dict[str, Any]) -> str:
    """Allowlist only; no source prose, raw reviewer quotes, plans, or other essay."""
    values = {"question": card["prompt"]["prompt_text"],
              "intended_band": f"{item['intended_overall_band']:.1f}",
              "min_words": constraints["word_count_range"][0],
              "max_words": constraints["word_count_range"][1],
              "min_paragraphs": constraints["min_paragraphs"]}
    if condition == "controlled":
        levels = item["controlled_target_levels"]
        values["feature_profile"] = "\n".join(
            f"- {f}: level {levels[f]} — {labels[(f, levels[f])]}" for f in FEATURES)
        for criterion in ("TR", "CC", "LR", "GRA"):
            values[f"feature_profile_{criterion}"] = "\n".join(
                f"- {f}: level {levels[f]} — {labels[(f, levels[f])]}"
                for f in FEATURES if f.startswith(criterion))
        if "profile_realisation" in item:
            values["profile_realisation"] = "\n".join(
                f"- {criterion}: {item['profile_realisation'][criterion]}"
                for criterion in ("TR", "CC", "LR", "GRA"))
        values["control_instruction"] = item["control"]["instruction"]
    elif condition != "conventional":
        raise ValueError(f"Unknown condition: {condition}")
    return Template(template).substitute(values)


def prepare_jobs(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    config = bundle["config"]
    jobs = {}
    for card, item in zip(bundle["cards"], config["items"]):
        for condition, suffix in CONDITIONS.items():
            sid = f"SYN2_{item['prompt_id']}_{suffix}"
            jobs[sid] = {"synthetic_id": sid, "condition": condition,
                         "source_prompt_id": item["prompt_id"],
                         "canonical_prompt_id": card["prompt"]["canonical_prompt_id"],
                         "prompt_text": card["prompt"]["prompt_text"],
                         "intended_overall_band": item["intended_overall_band"],
                         "source_card_id": item["source_card_id"],
                         "developer_prompt": bundle["templates"]["developer"],
                         "user_prompt": build_user_prompt(card, item, condition, bundle["labels"],
                             bundle["templates"][condition], config["shared_generation_constraints"])}
    return [jobs[sid] for sid in config["execution_order"]]


def runtime_settings(config: dict[str, Any], model: str | None = None,
                     reasoning_effort: str | None = None) -> dict[str, Any]:
    settings = dict(config["generator"])
    if model:
        settings["model"] = model
    if reasoning_effort:
        settings["reasoning_effort"] = reasoning_effort
    if not settings["model"] or settings["max_output_tokens"] < 16 or settings["timeout_seconds"] <= 0:
        raise ValueError("Invalid generator settings")
    if settings["store"] is not False or settings["sdk_max_retries"] != 0:
        raise ValueError("Use store=false and explicit recorded attempts only")
    if settings["temperature"] is not None or settings["top_p"] is not None:
        raise ValueError("This batch leaves temperature/top_p at provider defaults")
    if settings["model"] == "gpt-6.1-sol" and settings["reasoning_effort"] not in ("low", "medium", "high", "xhigh", "max"):
        raise ValueError("gpt-6.1-sol requires a supported reasoning effort")
    return settings


def build_request(job: dict[str, Any], settings: dict[str, Any],
                  previous_problems: list[str] | None = None) -> dict[str, Any]:
    user_prompt = job["user_prompt"]
    if previous_problems:
        user_prompt += ("\n\nSTRUCTURAL RETRY\nAn earlier independent response failed these checks: "
                        + "; ".join(previous_problems)
                        + ". Generate a fresh response following the same writing instructions. "
                        "Meet the requested word count, paragraph and output-format requirements.\n")
    request = {"model": settings["model"], "store": False,
               "max_output_tokens": settings["max_output_tokens"],
               "input": [{"role": "developer", "content": job["developer_prompt"]},
                         {"role": "user", "content": user_prompt}]}
    if settings["reasoning_effort"]:
        request["reasoning"] = {"effort": settings["reasoning_effort"]}
    return request


def word_count(text: str) -> int:
    return len(WORD_RE.findall(text))


def structural_problems(text: str, minimum: int, maximum: int,
                        min_paragraphs: int = 3) -> list[str]:
    problems = []
    count = word_count(text)
    if not minimum <= count <= maximum:
        problems.append(f"word_count={count}, expected {minimum}–{maximum}")
    if len([p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]) < min_paragraphs:
        problems.append(f"fewer than {min_paragraphs} paragraphs")
    if re.search(r"(?im)^\s*(?:```|#{1,6}\s|(?:essay|title|word count|overall band|band score)\s*:)", text):
        problems.append("non-essay wrapper")
    # An unfinished conclusion is an intentional control, not an API truncation.
    return problems


def dump_value(value: Any) -> Any:
    return value.model_dump(mode="json") if hasattr(value, "model_dump") else value


def response_record(response: Any, constraints: dict[str, Any]) -> dict[str, Any]:
    essay = (getattr(response, "output_text", "") or "").strip()
    problems = structural_problems(essay, *constraints["word_count_range"], constraints["min_paragraphs"])
    status = getattr(response, "status", None)
    if status != "completed":
        problems.append(f"response_status={status}")
    error = dump_value(getattr(response, "error", None))
    if error:
        problems.append("provider_response_error")
    return {"generated_at": now_utc(), "response_id": getattr(response, "id", None),
            "model_returned": getattr(response, "model", None), "response_status": status,
            "incomplete_details": dump_value(getattr(response, "incomplete_details", None)),
            "error": error, "usage": dump_value(getattr(response, "usage", None)),
            "word_count": word_count(essay), "essay": essay,
            "essay_sha256": sha256_text(essay), "structural_problems": problems}


def frozen_run_config(bundle: dict[str, Any], settings: dict[str, Any],
                      jobs: list[dict[str, Any]]) -> dict[str, Any]:
    return {"batch_config": bundle["config"], "batch_config_sha256": bundle["config_sha256"],
            "script_sha256": sha256_file(Path(__file__)), "generator": settings,
            "request_sha256_by_item": {j["synthetic_id"]: json_hash(build_request(j, settings)) for j in jobs}}


def verify_resume_files(run_dir: Path, manifest: dict[str, Any]) -> None:
    """Fail before any new API call if a recorded request/output was changed."""
    for item in manifest["items"].values():
        for attempt in item["attempts"]:
            for kind in ("request", "response"):
                if f"{kind}_path" in attempt:
                    path = run_dir / attempt[f"{kind}_path"]
                    if not path.is_file() or sha256_file(path) != attempt[f"{kind}_sha256"]:
                        raise ValueError(f"Recorded {kind} missing or changed: {path}")
            if attempt["status"] == "in_flight":
                raise ValueError("Interrupted in-flight request; inspect its saved request/response before resuming. "
                                 "The script will not silently send it again.")
        if item["status"] == CANDIDATE:
            path = run_dir / item["essay_path"]
            if not path.is_file() or sha256_file(path) != item["essay_sha256"]:
                raise ValueError(f"Completed essay missing or changed: {path}")
        elif (run_dir / f"essays/{item['synthetic_id']}.txt").exists():
            raise ValueError(f"Unregistered essay exists: {item['synthetic_id']}")


def export_candidates(run_dir: Path, manifest: dict[str, Any]) -> None:
    rows = []
    for item in manifest["items"].values():
        if item["status"] == CANDIDATE:
            rows.append({k: item[k] for k in ("synthetic_id", "condition", "source_prompt_id",
                         "canonical_prompt_id", "prompt_text", "intended_overall_band", "status")} |
                        {"essay": (run_dir / item["essay_path"]).read_text(encoding="utf-8").strip(),
                         "overall_band_label": None, "feature_labels": None})
    atomic_write_text(run_dir / "synthetic_candidates.jsonl",
                      "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def run_batch(bundle: dict[str, Any], settings: dict[str, Any], jobs: list[dict[str, Any]],
              run_dir: Path, client: Any, *, resume: bool = False) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    path = run_dir / "run_manifest.json"
    config = frozen_run_config(bundle, settings, jobs)
    if resume:
        if not path.is_file():
            raise ValueError(f"No v2 manifest to resume: {path}")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("run_kind") != "independent_two_arm_v2" or not same_run_configuration(manifest["config"], config, Path(__file__)):
            raise ValueError("Resume configuration differs; use the same inputs/model/settings or a new run directory")
        verify_resume_files(run_dir, manifest)
    else:
        # Exclusive creation prevents accidental overwrite and competing new runs.
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest = {"run_kind": "independent_two_arm_v2", "created_at": now_utc(),
                    "config": config, "status": "in_progress", "items": {}}
        for job in jobs:
            manifest["items"][job["synthetic_id"]] = {
                k: job[k] for k in ("synthetic_id", "condition", "source_prompt_id",
                                   "canonical_prompt_id", "prompt_text", "intended_overall_band", "source_card_id")}
            manifest["items"][job["synthetic_id"]].update(
                status="pending", attempts=[], overall_band_label=None, feature_labels=None)
        atomic_write_json(path, manifest)

    # A process lock prevents two --resume invocations from issuing duplicate requests.
    import fcntl
    with (run_dir / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process is using this run directory") from exc
        # Reload after taking the lock in case a competing run just finished.
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not same_run_configuration(manifest["config"], config, Path(__file__)):
            raise ValueError("Run configuration changed")
        verify_resume_files(run_dir, manifest)
        constraints = bundle["config"]["shared_generation_constraints"]
        for job in jobs:
            item = manifest["items"][job["synthetic_id"]]
            if item["status"] == CANDIDATE:
                continue
            for number in range(len(item["attempts"]) + 1, constraints["max_attempts_per_item"] + 1):
                base = f"attempts/{job['synthetic_id']}_{number:02d}"
                request_path, response_path = base + ".request.json", base + ".response.json"
                if (run_dir / request_path).exists() or (run_dir / response_path).exists():
                    raise ValueError(f"Unregistered attempt exists: {base}; inspect before resuming")
                previous = item["attempts"][-1].get("structural_problems") if item["attempts"] else None
                request = build_request(job, settings, previous)
                atomic_write_json(run_dir / request_path, request)
                attempt = {"attempt": number, "started_at": now_utc(), "status": "in_flight",
                           "request_path": request_path, "request_sha256": sha256_file(run_dir / request_path)}
                item["attempts"].append(attempt)
                item["status"] = "in_progress"
                manifest["status"] = "in_progress"
                atomic_write_json(path, manifest)
                try:
                    response = client.responses.create(**request)
                except Exception as exc:
                    # Never persist exception text: it may contain credentials or request data.
                    attempt.update(status="api_error", error_type=type(exc).__name__,
                                   http_status=getattr(exc, "status_code", None), finished_at=now_utc())
                    item["status"] = "api_error"
                    manifest["status"] = "interrupted_api_error"
                    atomic_write_json(path, manifest)
                    export_candidates(run_dir, manifest)
                    raise RuntimeError(f"{job['synthetic_id']}: API call failed ({type(exc).__name__}); "
                                       "attempt recorded. Resolve the API issue, then use --resume.") from None
                record = response_record(response, constraints)
                atomic_write_json(run_dir / response_path, record)
                attempt.update(status="recorded", response_path=response_path,
                               response_sha256=sha256_file(run_dir / response_path),
                               **{k: v for k, v in record.items() if k not in ("essay", "essay_sha256")})
                if record["structural_problems"]:
                    item["status"] = "structural_retry_needed"
                else:
                    essay_path = f"essays/{job['synthetic_id']}.txt"
                    if (run_dir / essay_path).exists():
                        raise ValueError(f"Essay already exists: {essay_path}")
                    atomic_write_text(run_dir / essay_path, record["essay"] + "\n")
                    item.update(status=CANDIDATE, essay_path=essay_path,
                                essay_sha256=sha256_file(run_dir / essay_path),
                                word_count=record["word_count"])
                atomic_write_json(path, manifest)
                if item["status"] == CANDIDATE:
                    print(f"{job['synthetic_id']}: saved ({item['word_count']} words); labeling/review pending")
                    break
            if item["status"] != CANDIDATE:
                item["status"] = "attempts_exhausted"
                atomic_write_json(path, manifest)
        total = sum(item["status"] == CANDIDATE for item in manifest["items"].values())
        manifest.update(status="candidates_pending_labeling_and_review" if total == 10 else "incomplete",
                        candidate_count=total, finished_at=now_utc())
        atomic_write_json(path, manifest)
        export_candidates(run_dir, manifest)
        return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--model", help="Override the configured gpt-6.1-sol for BOTH arms")
    parser.add_argument("--reasoning-effort", choices=("none", "low", "medium", "high", "xhigh", "max"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--resume", action="store_true", help="Resume v2 only; skip verified completed items")
    parser.add_argument("--preview", type=Path, metavar="JSON_PATH",
                        help="Export 10 requests without importing the SDK, loading .env, or calling an API")
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    bundle = load_bundle(args.config)
    settings = runtime_settings(bundle["config"], args.model, args.reasoning_effort)
    jobs = prepare_jobs(bundle)
    if args.preview:
        if args.resume:
            raise ValueError("--preview cannot be combined with --resume")
        if args.preview.exists():
            raise ValueError("Preview path already exists; choose a new path")
        atomic_write_json(args.preview, {"status": "preview_only_no_generation",
            "config": frozen_run_config(bundle, settings, jobs),
            "requests": [{"synthetic_id": j["synthetic_id"], "condition": j["condition"],
                          "request": build_request(j, settings)} for j in jobs]})
        print(f"Saved 10 request previews to {args.preview}; no API call")
        return 0
    if args.run_dir.exists() and not args.resume:
        raise ValueError("Run directory exists; use --resume or choose a new --run-dir")
    if args.resume and not (args.run_dir / "run_manifest.json").exists():
        raise ValueError("No run manifest to resume")
    load_project_environment()
    api_key = os.getenv(args.api_key_env)
    if not api_key:
        raise ValueError(f"Missing API key in {args.api_key_env}")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Install requirements.txt before generation") from exc
    client = OpenAI(api_key=api_key, max_retries=0, timeout=settings["timeout_seconds"])
    print(f"Batch v2: 5 conventional + 5 controlled; model={settings['model']}")
    manifest = run_batch(bundle, settings, jobs, args.run_dir, client, resume=args.resume)
    print(f"Saved {manifest['candidate_count']}/10 candidates to {args.run_dir}; no labels assigned")
    return 0 if manifest["candidate_count"] == 10 else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Generation stopped: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
