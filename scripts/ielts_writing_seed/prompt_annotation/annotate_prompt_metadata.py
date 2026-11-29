#!/usr/bin/env python3
"""LLM-assisted annotation for the canonical IELTS Writing seed prompt corpus.

The script sends only canonical_prompt_id and canonical_prompt to the configured
LLM API, uses strict Structured Outputs, supports resume/retry, and produces a
review CSV.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.project_paths import same_run_configuration
from scripts.shared.file_io import (
    append_jsonl,
    atomic_write_csv,
    atomic_write_json,
    read_csv,
    read_json as load_json,
    read_jsonl,
    sha256_file as sha256,
)
from scripts.shared.llm import create_openai_client, resolve_api_key, usage_to_json
from scripts.shared.run_state import exclusive_run_lock
from scripts.ielts_writing_seed.corpus_building.build_unified_corpus import prompt_identity

DEFAULT_ENV_FILE = ROOT / ".env"
DEFAULT_INPUT = (
    ROOT
    / "data/ielts_writing_seed/prompts/frozen/v1/canonical_prompts.csv"
)
DEFAULT_SCHEMA = ROOT / "resources/schemas/prompt_annotation/v2/annotation_schema.json"
DEFAULT_GUIDELINE = ROOT / "docs/protocols/prompt_annotation/v2/guidelines.md"
DEFAULT_QUESTION_TAXONOMY = ROOT / "resources/schemas/prompt_annotation/v2/question_type_taxonomy.csv"
DEFAULT_TOPIC_TAXONOMY = ROOT / "resources/shared/ielts_topic_taxonomy/v1.2.0/taxonomy.csv"
DEFAULT_SYSTEM_PROMPT = ROOT / "resources/prompts/prompt_annotation/v2/system.txt"
DEFAULT_USER_PROMPT = ROOT / "resources/prompts/prompt_annotation/v2/user.txt"
DEFAULT_RAW_OUTPUT = ROOT / "experiments/prompt_annotation/seed/working/model_outputs/annotations.jsonl"
DEFAULT_ERROR_OUTPUT = ROOT / "experiments/prompt_annotation/seed/working/model_outputs/errors.jsonl"
DEFAULT_REVIEW_OUTPUT = ROOT / "experiments/prompt_annotation/seed/working/human_review/prompt_annotations.csv"
DEFAULT_RUN_MANIFEST = ROOT / "experiments/prompt_annotation/seed/working/model_outputs/run_manifest.json"
GUIDELINE_BEGIN = "<!-- LLM-ANNOTATION-GUIDELINE-BEGIN -->"
GUIDELINE_END = "<!-- LLM-ANNOTATION-GUIDELINE-END -->"
PROTOCOL_VERSION = "2.1.0"
ANNOTATION_PROMPT_VERSION = "v004"
TAXONOMY_VERSION = "question_type_v2.2.0+topic_v1.2.0"
TASK_INSTRUCTION_RE = re.compile(
    r"\?|\bdiscus{1,2}\b|\bto what extent\b|\bagree or disagree\b|"
    r"\bdo (?:you|the advantages|advantages)\b|\bwhat\b|\bwhy\b|\bhow\b|"
    r"\bwhich\b|\bexplain\b|\bprovide reasons\b|^\s*should\b",
    flags=re.IGNORECASE,
)
# Fixed contested pilot. The three groups distinguish memorising named examples
# from applying the same boundary rules to unseen prompts, while also exercising
# the protocol-v2 handling of multi-part task instructions.
PILOT_GUIDELINE_EXAMPLE_IDS = [
    "PR_9116587ac478",
    "PR_a2837b24c03a",
    "PR_9733d1a24db5",
    "PR_8bf6f9ec43fa",
]
PILOT_GENERALIZATION_IDS = [
    "PR_97810f5cffcf",
    "PR_52746d555432",
    "PR_99fbf246b790",
    "PR_5c81ba573dc7",
    "PR_dba04f6bea4e",
]
PILOT_TWO_PART_REGRESSION_IDS = [
    "PR_24765c41d247",
    "PR_f293ff736f8f",
    "PR_389e58a8658d",
]
PILOT_IDS = (
    PILOT_GUIDELINE_EXAMPLE_IDS
    + PILOT_GENERALIZATION_IDS
    + PILOT_TWO_PART_REGRESSION_IDS
)

TYPE_TASK_RULES = {
    "opinion": {"state_position", "support_position"},
    "discussion_opinion": {"discuss_view_1", "discuss_view_2", "state_own_opinion"},
    "advantages_disadvantages": {"identify_advantages", "identify_disadvantages"},
    "advantages_outweigh_disadvantages": {
        "identify_advantages", "identify_disadvantages", "make_outweigh_judgement",
    },
    "positive_negative_development": {
        "evaluate_positive_negative", "state_evaluative_position",
    },
    "direct_opinion": {"state_direct_judgement", "support_judgement"},
}

REVIEW_COLUMNS = [
    "canonical_prompt_id", "canonical_prompt",
    "llm_question_type", "llm_primary_topic",
    "llm_required_tasks", "llm_stance_requirement", "llm_confidence",
    "llm_ambiguity_notes",
    "final_question_type", "final_primary_topic",
    "final_required_tasks", "final_stance_requirement",
    "review_decision", "review_notes", "human_verified", "reviewed_at",
    "annotator_model", "annotation_prompt_version", "taxonomy_version",
    "response_id", "annotated_at",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--guideline", type=Path, default=DEFAULT_GUIDELINE)
    parser.add_argument(
        "--provider",
        choices=["openai-responses", "openai-compatible-chat"],
        default=os.getenv("ANNOTATION_PROVIDER", "openai-responses"),
    )
    parser.add_argument("--model", default=os.getenv("ANNOTATION_MODEL") or os.getenv("OPENAI_ANNOTATION_MODEL"))
    parser.add_argument("--base-url", default=os.getenv("ANNOTATION_BASE_URL"))
    parser.add_argument("--api-key-env", default=os.getenv("ANNOTATION_API_KEY_ENV", "ANNOTATION_API_KEY"))
    parser.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high"], default="high")
    parser.add_argument("--question-taxonomy", type=Path, default=DEFAULT_QUESTION_TAXONOMY)
    parser.add_argument("--topic-taxonomy", type=Path, default=DEFAULT_TOPIC_TAXONOMY)
    parser.add_argument("--system-prompt", type=Path, default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--user-prompt", type=Path, default=DEFAULT_USER_PROMPT)
    parser.add_argument("--raw-output", type=Path, default=DEFAULT_RAW_OUTPUT)
    parser.add_argument("--error-output", type=Path, default=DEFAULT_ERROR_OUTPUT)
    parser.add_argument("--review-output", type=Path, default=DEFAULT_REVIEW_OUTPUT)
    parser.add_argument("--run-manifest", type=Path, default=DEFAULT_RUN_MANIFEST)
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run the fixed 12-prompt contested regression pilot.",
    )
    parser.add_argument("--ids", nargs="*", help="Annotate only these canonical prompt IDs.")
    parser.add_argument("--limit", type=int, help="Limit selected prompts after filtering.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Start this run from scratch by deleting its existing raw, error, "
            "review, and manifest artefacts before making API calls."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print request previews without API calls.")
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--sleep", type=float, default=0.25, help="Delay between successful API calls.")
    return parser.parse_args()


def reset_run_artifacts(args: argparse.Namespace) -> None:
    """Make --overwrite mean a clean run rather than append-and-shadow."""
    for path in (
        args.raw_output,
        args.error_output,
        args.review_output,
        args.run_manifest,
    ):
        if path.exists():
            path.unlink()


def taxonomy_text(rows: list[dict[str, str]], key: str) -> str:
    fields = [
        key, "definition", "inclusion_rule", "exclusion_rule",
        "default_required_tasks", "task_assignment_rule", "stance_requirement",
    ]
    if key == "topic_id":
        fields = [key, "definition", "include_when", "exclude_or_redirect"]
    return "\n".join(
        "- " + " | ".join(row.get(field, "").strip() for field in fields)
        for row in rows
    )


def load_llm_guideline(path: Path) -> str:
    """Extract the LLM-facing protocol from the versioned guideline file."""
    text = path.read_text(encoding="utf-8")
    if GUIDELINE_BEGIN not in text or GUIDELINE_END not in text:
        raise ValueError(
            f"Guideline markers are missing from {path}: "
            f"{GUIDELINE_BEGIN} / {GUIDELINE_END}"
        )
    before_end, _, _ = text.partition(GUIDELINE_END)
    _, _, excerpt = before_end.partition(GUIDELINE_BEGIN)
    excerpt = excerpt.strip()
    if not excerpt:
        raise ValueError(f"LLM guideline excerpt is empty in {path}")
    return excerpt


def build_system_prompt(
    schema: dict[str, Any],
    guideline: Path = DEFAULT_GUIDELINE,
    question_taxonomy: Path = DEFAULT_QUESTION_TAXONOMY,
    topic_taxonomy: Path = DEFAULT_TOPIC_TAXONOMY,
    system_prompt: Path = DEFAULT_SYSTEM_PROMPT,
) -> str:
    question_rows = read_csv(question_taxonomy)
    topic_rows = read_csv(topic_taxonomy)
    template = system_prompt.read_text(encoding="utf-8")
    guideline_text = load_llm_guideline(guideline)
    required_tasks = schema["properties"]["required_tasks"]["items"]["enum"]
    stance_labels = schema["properties"]["stance_requirement"]["enum"]
    return (
        template
        .replace("{{ANNOTATION_GUIDELINE}}", guideline_text)
        .replace("{{QUESTION_TAXONOMY}}", taxonomy_text(question_rows, "question_type"))
        .replace("{{TOPIC_TAXONOMY}}", taxonomy_text(topic_rows, "topic_id"))
        .replace("{{REQUIRED_TASKS}}", "; ".join(required_tasks))
        .replace("{{STANCE_LABELS}}", "; ".join(stance_labels))
    )


def build_user_prompt(
    canonical_prompt_id: str,
    prompt_text: str,
    user_prompt: Path = DEFAULT_USER_PROMPT,
) -> str:
    return (
        user_prompt.read_text(encoding="utf-8")
        .replace("{{PROMPT_ID}}", canonical_prompt_id)
        .replace("{{PROMPT_TEXT}}", prompt_text)
    )


def validate_source(rows: list[dict[str, str]]) -> None:
    required = {"canonical_prompt_id", "canonical_prompt"}
    if not rows:
        raise ValueError("Input corpus is empty.")
    missing_columns = required - set(rows[0])
    if missing_columns:
        raise ValueError(f"Input is missing columns: {sorted(missing_columns)}")
    ids = [row["canonical_prompt_id"].strip() for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate canonical_prompt_id values in input corpus.")
    if any(not row["canonical_prompt"].strip() for row in rows):
        raise ValueError("One or more prompts are empty.")
    incomplete = [
        row["canonical_prompt_id"] for row in rows
        if not TASK_INSTRUCTION_RE.search(row["canonical_prompt"])
    ]
    if incomplete:
        raise ValueError(
            "Prompts without an explicit task instruction require source verification: "
            + ", ".join(incomplete)
        )


def read_source_rows(path: Path) -> list[dict[str, str]]:
    """Read canonical seed CSV or the author's final external-prompt CSV.

    External source rows remain untouched. Exact duplicates share one annotation,
    and an incomplete task is recorded by the wrapper rather than invented here.
    """
    records = read_csv(path)
    if not records or not {"id", "question", "source", "link"}.issubset(records[0]):
        return records
    source_ids: set[str] = set()
    canonical_ids: set[str] = set()
    seed_ids = {row["canonical_prompt_id"] for row in read_csv(DEFAULT_INPUT)}
    rows: list[dict[str, str]] = []
    for record in records:
        source_id = record["id"].strip()
        prompt_text = record["question"].strip()
        if not re.fullmatch(r"(?:OQ|IL)_\d+", source_id):
            raise ValueError(f"Invalid external prompt ID: {source_id!r}")
        if source_id in source_ids:
            raise ValueError(f"Duplicate external prompt ID: {source_id}")
        source_ids.add(source_id)
        if not prompt_text or not record["source"].strip():
            raise ValueError(f"Missing question or source: {source_id}")
        if not TASK_INSTRUCTION_RE.search(prompt_text):
            continue
        schema_id, full_hash, _ = prompt_identity(prompt_text)
        if schema_id in seed_ids:
            continue
        if schema_id in canonical_ids:
            continue
        canonical_ids.add(schema_id)
        rows.append({
            "canonical_prompt_id": schema_id,
            "canonical_prompt": prompt_text,
            "external_prompt_id": source_id,
            "canonical_prompt_sha256": full_hash,
            "source": record["source"],
            "source_url": record["link"],
        })
    validate_source(rows)
    return rows


def validate_annotation(annotation: dict[str, Any], expected_id: str, schema: dict[str, Any]) -> None:
    if annotation.get("canonical_prompt_id") != expected_id:
        raise ValueError(
            "Model returned canonical_prompt_id="
            f"{annotation.get('canonical_prompt_id')!r}, expected {expected_id!r}"
        )
    required = set(schema["required"])
    if set(annotation) != required:
        raise ValueError(f"Unexpected annotation keys: got {sorted(annotation)}, expected {sorted(required)}")
    question_types = set(schema["properties"]["question_type"]["enum"])
    topics = set(schema["properties"]["primary_topic"]["enum"])
    tasks = set(schema["properties"]["required_tasks"]["items"]["enum"])
    stances = set(schema["properties"]["stance_requirement"]["enum"])
    if annotation["question_type"] not in question_types:
        raise ValueError("Unknown question_type.")
    if annotation["primary_topic"] not in topics:
        raise ValueError("Unknown primary_topic.")
    required_tasks = annotation["required_tasks"]
    if len(required_tasks) != len(set(required_tasks)):
        raise ValueError("required_tasks must contain unique labels.")
    if not required_tasks or any(task not in tasks for task in required_tasks):
        raise ValueError("Unknown or empty required_tasks.")
    if annotation["stance_requirement"] not in stances:
        raise ValueError("Unknown stance_requirement.")
    missing_tasks = TYPE_TASK_RULES.get(annotation["question_type"], set()) - set(required_tasks)
    if missing_tasks:
        raise ValueError(
            f"Missing required tasks for {annotation['question_type']}: {sorted(missing_tasks)}"
        )
    if annotation["question_type"] == "causes_solutions":
        explanatory = {"explain_causes", "explain_problems"}
        solutions = {"propose_solutions", "propose_measures", "propose_other_measures"}
        if not explanatory.intersection(required_tasks) or not solutions.intersection(required_tasks):
            raise ValueError(
                "causes_solutions requires an explanatory task and a solution/measure task."
            )
    confidence = annotation["confidence"]
    if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        raise ValueError("confidence must be between 0 and 1.")
    if confidence < 0.75 and not annotation["ambiguity_notes"].strip():
        raise ValueError("confidence below 0.75 requires ambiguity_notes.")


def select_rows(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    requested = set(args.ids or (PILOT_IDS if args.pilot else []))
    selected = [
        row
        for row in rows
        if not requested or row["canonical_prompt_id"] in requested
    ]
    missing = requested - {row["canonical_prompt_id"] for row in selected}
    if missing:
        raise ValueError(f"Unknown requested prompt IDs: {sorted(missing)}")
    if args.limit is not None:
        selected = selected[: args.limit]
    return selected


def latest_successes(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for record in records:
        if record.get("status") == "success":
            result[record["canonical_prompt_id"]] = record
    return result


def validate_existing_record_scope(
    successes: dict[str, dict[str, Any]],
    active_canonical_ids: set[str],
) -> None:
    stale_ids = sorted(set(successes) - active_canonical_ids)
    if stale_ids:
        raise ValueError(
            "Raw annotation output contains IDs excluded from the active canonical "
            f"corpus: {stale_ids}. Archive or remove the previous annotation outputs "
            "before starting the new 118-prompt run."
        )


def write_review_csv(
    source_rows: list[dict[str, str]],
    successes: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    existing = {}
    if output_path.exists():
        existing = {
            row["canonical_prompt_id"]: row for row in read_csv(output_path)
        }
    output = []
    for source in source_rows:
        canonical_prompt_id = source["canonical_prompt_id"]
        record = successes.get(canonical_prompt_id)
        old = existing.get(canonical_prompt_id, {})
        annotation = record.get("annotation", {}) if record else {}
        row = {column: old.get(column, "") for column in REVIEW_COLUMNS}
        row.update({
            "canonical_prompt_id": canonical_prompt_id,
            "canonical_prompt": source["canonical_prompt"],
            "llm_question_type": annotation.get("question_type", ""),
            "llm_primary_topic": annotation.get("primary_topic", ""),
            "llm_required_tasks": ";".join(annotation.get("required_tasks", [])),
            "llm_stance_requirement": annotation.get("stance_requirement", ""),
            "llm_confidence": annotation.get("confidence", ""),
            "llm_ambiguity_notes": annotation.get("ambiguity_notes", ""),
            "annotator_model": record.get("model", "") if record else "",
            "annotation_prompt_version": ANNOTATION_PROMPT_VERSION if record else "",
            "taxonomy_version": TAXONOMY_VERSION if record else "",
            "response_id": record.get("response_id", "") if record else "",
            "annotated_at": record.get("annotated_at", "") if record else "",
        })
        output.append(row)
    atomic_write_csv(output_path, output, REVIEW_COLUMNS)


def call_model(
    client: Any,
    args: argparse.Namespace,
    system_prompt: str,
    user_prompt: str,
    schema: dict[str, Any],
) -> tuple[dict[str, Any], str, Any]:
    if args.provider == "openai-responses":
        request: dict[str, Any] = {
            "model": args.model,
            "input": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "ielts_writing_seed_prompt_annotation_protocol_v2",
                    "strict": True,
                    "schema": schema,
                }
            },
            "store": False,
        }
        if args.reasoning_effort != "none":
            request["reasoning"] = {"effort": args.reasoning_effort}
        response = client.responses.create(**request)
        return json.loads(response.output_text), response.id, response.usage

    response = client.chat.completions.create(
        model=args.model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "ielts_writing_seed_prompt_annotation_protocol_v2",
                "strict": True,
                "schema": schema,
            },
        },
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("Chat completion returned empty content.")
    return json.loads(content), response.id, response.usage


def run_signature(
    args: argparse.Namespace,
    source_count: int,
    selected_ids: list[str],
) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "annotation_prompt_version": ANNOTATION_PROMPT_VERSION,
        "taxonomy_version": TAXONOMY_VERSION,
        "annotation_unit": "canonical_prompt",
        "source_id_field": "canonical_prompt_id",
        "source_text_field": "canonical_prompt",
        "provider": args.provider,
        "model": args.model,
        "base_url": args.base_url,
        "reasoning_effort": args.reasoning_effort if args.provider == "openai-responses" else None,
        "source_records": source_count,
        "selected_records": len(selected_ids),
        "selected_prompt_ids": selected_ids,
        "source": {"path": str(args.input), "sha256": sha256(args.input)},
        "schema": {"path": str(args.schema), "sha256": sha256(args.schema)},
        "guideline": {"path": str(args.guideline), "sha256": sha256(args.guideline)},
        "question_taxonomy": {"path": str(args.question_taxonomy), "sha256": sha256(args.question_taxonomy)},
        "topic_taxonomy": {"path": str(args.topic_taxonomy), "sha256": sha256(args.topic_taxonomy)},
        "system_prompt": {"path": str(args.system_prompt), "sha256": sha256(args.system_prompt)},
        "user_prompt": {"path": str(args.user_prompt), "sha256": sha256(args.user_prompt)},
        "api_key_env": args.api_key_env,
        "api_key_stored": False,
        "runner": {
            "path": str(Path(__file__).relative_to(ROOT)),
            "sha256": sha256(Path(__file__)),
        },
    }


def initialise_or_resume_manifest(
    args: argparse.Namespace,
    source_count: int,
    selected_ids: list[str],
) -> dict[str, Any]:
    expected = run_signature(args, source_count, selected_ids)
    if args.run_manifest.exists():
        manifest = load_json(args.run_manifest)
        mismatches = []
        for key, value in expected.items():
            actual = manifest.get(key)
            if key == "runner" and isinstance(actual, dict):
                actual = {field: actual.get(field) for field in value}
            if not same_run_configuration(actual, value, Path(__file__)):
                mismatches.append(key)
        if mismatches:
            raise ValueError(
                "Existing run manifest does not match the current run "
                f"({', '.join(mismatches)}). Use a new run directory or pass "
                "--overwrite to start that run from scratch."
            )
        return manifest

    if args.raw_output.exists() or args.error_output.exists():
        raise ValueError(
            "Raw/error output exists without a matching run manifest. Use a new "
            "run directory or pass --overwrite to start from scratch."
        )

    manifest = {
        **expected,
        "run_id": str(uuid.uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": {
            **expected["runner"],
            "argv": sys.argv[1:],
        },
    }
    atomic_write_json(args.run_manifest, manifest)
    return manifest


def run_annotation(args: argparse.Namespace) -> int:
    if args.overwrite and not args.dry_run:
        reset_run_artifacts(args)

    source_rows = read_source_rows(args.input)
    validate_source(source_rows)
    selected = select_rows(source_rows, args)
    schema = load_json(args.schema)
    system_prompt = build_system_prompt(
        schema, args.guideline, args.question_taxonomy, args.topic_taxonomy, args.system_prompt
    )
    existing_records = read_jsonl(args.raw_output)
    successes = latest_successes(existing_records)
    validate_existing_record_scope(
        successes,
        {row["canonical_prompt_id"] for row in source_rows},
    )

    if args.dry_run:
        preview = selected[: min(3, len(selected))]
        print(json.dumps({
            "input_records": len(source_rows),
            "selected_records": len(selected),
            "provider": args.provider,
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "already_completed": len(successes),
            "request_previews": [
                {
                    "canonical_prompt_id": row["canonical_prompt_id"],
                    "user_prompt": build_user_prompt(
                        row["canonical_prompt_id"],
                        row["canonical_prompt"],
                        args.user_prompt,
                    ),
                }
                for row in preview
            ],
        }, ensure_ascii=False, indent=2))
        write_review_csv(source_rows, successes, args.review_output)
        return 0

    if not args.model:
        print("No annotation model configured. Set ANNOTATION_MODEL or pass --model.", file=sys.stderr)
        return 2
    api_key = resolve_api_key(args.api_key_env, allow_openai_fallback=True)
    if not api_key:
        print(
            f"No API key found. Set {args.api_key_env} (preferred) or OPENAI_API_KEY.",
            file=sys.stderr,
        )
        return 2

    try:
        client = create_openai_client(api_key, base_url=args.base_url)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    selected_ids = [row["canonical_prompt_id"] for row in selected]
    manifest = initialise_or_resume_manifest(
        args,
        len(source_rows),
        selected_ids,
    )
    run_id = manifest["run_id"]
    attempted = completed = skipped = failed = 0
    for row in selected:
        canonical_prompt_id = row["canonical_prompt_id"]
        if canonical_prompt_id in successes and not args.overwrite:
            skipped += 1
            continue
        attempted += 1
        user_prompt = build_user_prompt(
            canonical_prompt_id, row["canonical_prompt"], args.user_prompt
        )
        for attempt in range(1, args.max_retries + 1):
            try:
                annotation, response_id, usage = call_model(
                    client, args, system_prompt, user_prompt, schema
                )
                validate_annotation(annotation, canonical_prompt_id, schema)
                timestamp = datetime.now(timezone.utc).isoformat()
                record = {
                    "status": "success",
                    "run_id": run_id,
                    "canonical_prompt_id": canonical_prompt_id,
                    "annotation": annotation,
                    "provider": args.provider,
                    "model": args.model,
                    "reasoning_effort": args.reasoning_effort,
                    "protocol_version": PROTOCOL_VERSION,
                    "annotation_prompt_version": ANNOTATION_PROMPT_VERSION,
                    "taxonomy_version": TAXONOMY_VERSION,
                    "response_id": response_id,
                    "annotated_at": timestamp,
                    "retry_count": attempt - 1,
                    "usage": usage_to_json(usage),
                }
                append_jsonl(args.raw_output, record)
                successes[canonical_prompt_id] = record
                completed += 1
                print(
                    f"[{completed + skipped}/{len(selected)}] "
                    f"{canonical_prompt_id}: success"
                )
                time.sleep(args.sleep)
                break
            except Exception as exc:  # API errors and local validation errors are both recorded.
                retryable = attempt < args.max_retries
                append_jsonl(args.error_output, {
                    "status": "error",
                    "run_id": run_id,
                    "canonical_prompt_id": canonical_prompt_id,
                    "model": args.model,
                    "protocol_version": PROTOCOL_VERSION,
                    "attempt": attempt,
                    "retryable": retryable,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "occurred_at": datetime.now(timezone.utc).isoformat(),
                })
                if not retryable:
                    failed += 1
                    print(
                        f"{canonical_prompt_id}: failed after {attempt} attempts: {exc}",
                        file=sys.stderr,
                    )
                    break
                delay = min(30.0, (2 ** (attempt - 1)) + random.random())
                print(
                    f"{canonical_prompt_id}: attempt {attempt} failed; "
                    f"retrying in {delay:.1f}s",
                    file=sys.stderr,
                )
                time.sleep(delay)

        write_review_csv(source_rows, successes, args.review_output)

    print(json.dumps({
        "selected": len(selected), "attempted": attempted, "completed": completed,
        "skipped": skipped, "failed": failed, "review_csv": str(args.review_output),
    }, indent=2))
    return 1 if failed else 0


def main() -> int:
    try:
        load_project_environment()
        args = parse_args()
        with exclusive_run_lock(args.run_manifest):
            return run_annotation(args)
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
