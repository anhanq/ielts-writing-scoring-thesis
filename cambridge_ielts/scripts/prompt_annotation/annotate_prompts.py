#!/usr/bin/env python3
"""LLM-assisted annotation for the frozen Cambridge IELTS prompt corpus.

The script sends only prompt_id and prompt text to the OpenAI Responses API,
uses strict Structured Outputs, supports resume/retry, and produces a review CSV.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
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

DEFAULT_ENV_FILE = ROOT / ".env"
DEFAULT_INPUT = ROOT / "cambridge_ielts/data/corpus/v1/prompts_and_sample_answers.csv"
DEFAULT_SCHEMA = ROOT / "cambridge_ielts/metadata/prompt_annotation/v1/annotation_schema.json"
DEFAULT_QUESTION_TAXONOMY = ROOT / "cambridge_ielts/metadata/prompt_annotation/v1/question_type_taxonomy.csv"
DEFAULT_TOPIC_TAXONOMY = ROOT / "resources/shared/ielts_topic_taxonomy_v1.csv"
DEFAULT_SYSTEM_PROMPT = ROOT / "cambridge_ielts/prompts/prompt_annotation/v1/system.txt"
DEFAULT_USER_PROMPT = ROOT / "cambridge_ielts/prompts/prompt_annotation/v1/user.txt"
DEFAULT_RAW_OUTPUT = ROOT / "cambridge_ielts/data/prompt_annotations/v1/model_outputs/annotations.jsonl"
DEFAULT_ERROR_OUTPUT = ROOT / "cambridge_ielts/data/prompt_annotations/v1/model_outputs/errors.jsonl"
DEFAULT_REVIEW_OUTPUT = ROOT / "cambridge_ielts/data/prompt_annotations/v1/human_review/prompt_annotations.csv"
DEFAULT_RUN_MANIFEST = ROOT / "cambridge_ielts/data/prompt_annotations/v1/model_outputs/run_manifest.json"
PILOT_IDS = [
    "C21_T1", "C21_T2", "C21_T3", "C20_T2", "C20_T4", "C15_T4",
    "C13_T4", "C10_T1", "C7_T4", "C4_T1", "C1_T1", "C1_T4",
]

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
    "two_part_question": {"answer_question_1", "answer_question_2"},
    "direct_opinion": {"state_direct_judgement", "support_judgement"},
    "open_discursive": {"interpret_proposition", "develop_reasoned_response"},
}

REVIEW_COLUMNS = [
    "prompt_id", "prompt",
    "llm_question_type", "llm_primary_topic", "llm_secondary_topics",
    "llm_required_tasks", "llm_stance_requirement", "llm_confidence",
    "llm_ambiguity_notes",
    "final_question_type", "final_primary_topic", "final_secondary_topics",
    "final_required_tasks", "final_stance_requirement",
    "review_decision", "review_notes", "human_verified", "reviewed_at",
    "annotator_model", "annotation_prompt_version", "taxonomy_version",
    "response_id", "annotated_at",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument(
        "--provider",
        choices=["openai-responses", "openai-compatible-chat"],
        default=os.getenv("ANNOTATION_PROVIDER", "openai-responses"),
    )
    parser.add_argument("--model", default=os.getenv("ANNOTATION_MODEL") or os.getenv("OPENAI_ANNOTATION_MODEL"))
    parser.add_argument("--base-url", default=os.getenv("ANNOTATION_BASE_URL"))
    parser.add_argument("--api-key-env", default=os.getenv("ANNOTATION_API_KEY_ENV", "ANNOTATION_API_KEY"))
    parser.add_argument("--reasoning-effort", choices=["none", "low", "medium", "high"], default="low")
    parser.add_argument("--question-taxonomy", type=Path, default=DEFAULT_QUESTION_TAXONOMY)
    parser.add_argument("--topic-taxonomy", type=Path, default=DEFAULT_TOPIC_TAXONOMY)
    parser.add_argument("--system-prompt", type=Path, default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--user-prompt", type=Path, default=DEFAULT_USER_PROMPT)
    parser.add_argument("--raw-output", type=Path, default=DEFAULT_RAW_OUTPUT)
    parser.add_argument("--error-output", type=Path, default=DEFAULT_ERROR_OUTPUT)
    parser.add_argument("--review-output", type=Path, default=DEFAULT_REVIEW_OUTPUT)
    parser.add_argument("--run-manifest", type=Path, default=DEFAULT_RUN_MANIFEST)
    parser.add_argument("--pilot", action="store_true", help="Run the fixed 12-prompt stratified pilot.")
    parser.add_argument("--ids", nargs="*", help="Annotate only these prompt IDs.")
    parser.add_argument("--limit", type=int, help="Limit selected prompts after filtering.")
    parser.add_argument("--overwrite", action="store_true", help="Re-run IDs already present in raw output.")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print request previews without API calls.")
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--sleep", type=float, default=0.25, help="Delay between successful API calls.")
    return parser.parse_args()


def taxonomy_text(rows: list[dict[str, str]], key: str) -> str:
    fields = [
        key, "definition", "inclusion_rule", "exclusion_rule",
        "default_required_tasks", "stance_requirement",
    ]
    if key == "topic_id":
        fields = [key, "definition", "include_when", "exclude_or_redirect"]
    return "\n".join(
        "- " + " | ".join(row.get(field, "").strip() for field in fields)
        for row in rows
    )


def build_system_prompt(
    schema: dict[str, Any],
    question_taxonomy: Path = DEFAULT_QUESTION_TAXONOMY,
    topic_taxonomy: Path = DEFAULT_TOPIC_TAXONOMY,
    system_prompt: Path = DEFAULT_SYSTEM_PROMPT,
) -> str:
    question_rows = read_csv(question_taxonomy)
    topic_rows = read_csv(topic_taxonomy)
    template = system_prompt.read_text(encoding="utf-8")
    required_tasks = schema["properties"]["required_tasks"]["items"]["enum"]
    stance_labels = schema["properties"]["stance_requirement"]["enum"]
    return (
        template
        .replace("{{QUESTION_TAXONOMY}}", taxonomy_text(question_rows, "question_type"))
        .replace("{{TOPIC_TAXONOMY}}", taxonomy_text(topic_rows, "topic_id"))
        .replace("{{REQUIRED_TASKS}}", "; ".join(required_tasks))
        .replace("{{STANCE_LABELS}}", "; ".join(stance_labels))
    )


def build_user_prompt(
    prompt_id: str,
    prompt_text: str,
    user_prompt: Path = DEFAULT_USER_PROMPT,
) -> str:
    return (
        user_prompt.read_text(encoding="utf-8")
        .replace("{{PROMPT_ID}}", prompt_id)
        .replace("{{PROMPT_TEXT}}", prompt_text)
    )


def validate_source(rows: list[dict[str, str]]) -> None:
    required = {"prompt_id", "prompt"}
    if not rows:
        raise ValueError("Input corpus is empty.")
    missing_columns = required - set(rows[0])
    if missing_columns:
        raise ValueError(f"Input is missing columns: {sorted(missing_columns)}")
    ids = [row["prompt_id"].strip() for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate prompt_id values in input corpus.")
    if any(not row["prompt"].strip() for row in rows):
        raise ValueError("One or more prompts are empty.")


def validate_annotation(annotation: dict[str, Any], expected_id: str, schema: dict[str, Any]) -> None:
    if annotation.get("prompt_id") != expected_id:
        raise ValueError(f"Model returned prompt_id={annotation.get('prompt_id')!r}, expected {expected_id!r}")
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
    secondary = annotation["secondary_topics"]
    if len(secondary) > 3 or len(secondary) != len(set(secondary)):
        raise ValueError("secondary_topics must contain 0-3 unique labels.")
    if any(topic not in topics for topic in secondary):
        raise ValueError("Unknown secondary topic.")
    if annotation["primary_topic"] in secondary:
        raise ValueError("primary_topic must not be repeated in secondary_topics.")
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
    selected = [row for row in rows if not requested or row["prompt_id"] in requested]
    missing = requested - {row["prompt_id"] for row in selected}
    if missing:
        raise ValueError(f"Unknown requested prompt IDs: {sorted(missing)}")
    if args.limit is not None:
        selected = selected[: args.limit]
    return selected


def latest_successes(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for record in records:
        if record.get("status") == "success":
            result[record["prompt_id"]] = record
    return result


def write_review_csv(
    source_rows: list[dict[str, str]],
    successes: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    existing = {}
    if output_path.exists():
        existing = {row["prompt_id"]: row for row in read_csv(output_path)}
    output = []
    for source in source_rows:
        prompt_id = source["prompt_id"]
        record = successes.get(prompt_id)
        old = existing.get(prompt_id, {})
        annotation = record.get("annotation", {}) if record else {}
        row = {column: old.get(column, "") for column in REVIEW_COLUMNS}
        row.update({
            "prompt_id": prompt_id,
            "prompt": source["prompt"],
            "llm_question_type": annotation.get("question_type", ""),
            "llm_primary_topic": annotation.get("primary_topic", ""),
            "llm_secondary_topics": ";".join(annotation.get("secondary_topics", [])),
            "llm_required_tasks": ";".join(annotation.get("required_tasks", [])),
            "llm_stance_requirement": annotation.get("stance_requirement", ""),
            "llm_confidence": annotation.get("confidence", ""),
            "llm_ambiguity_notes": annotation.get("ambiguity_notes", ""),
            "annotator_model": record.get("model", "") if record else "",
            "annotation_prompt_version": "v001" if record else "",
            "taxonomy_version": "1.0.0" if record else "",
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
                    "name": "ielts_prompt_annotation_v1",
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
                "name": "ielts_prompt_annotation_v1",
                "strict": True,
                "schema": schema,
            },
        },
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("Chat completion returned empty content.")
    return json.loads(content), response.id, response.usage


def write_run_manifest(args: argparse.Namespace, source_count: int) -> None:
    atomic_write_json(args.run_manifest, {
        "run_version": "v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "provider": args.provider,
        "model": args.model,
        "base_url": args.base_url,
        "reasoning_effort": args.reasoning_effort if args.provider == "openai-responses" else None,
        "source_records": source_count,
        "source": {"path": str(args.input), "sha256": sha256(args.input)},
        "schema": {"path": str(args.schema), "sha256": sha256(args.schema)},
        "question_taxonomy": {"path": str(args.question_taxonomy), "sha256": sha256(args.question_taxonomy)},
        "topic_taxonomy": {"path": str(args.topic_taxonomy), "sha256": sha256(args.topic_taxonomy)},
        "system_prompt": {"path": str(args.system_prompt), "sha256": sha256(args.system_prompt)},
        "user_prompt": {"path": str(args.user_prompt), "sha256": sha256(args.user_prompt)},
        "api_key_env": args.api_key_env,
        "api_key_stored": False,
    })


def main() -> int:
    try:
        load_project_environment()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    args = parse_args()
    source_rows = read_csv(args.input)
    validate_source(source_rows)
    selected = select_rows(source_rows, args)
    schema = load_json(args.schema)
    system_prompt = build_system_prompt(
        schema, args.question_taxonomy, args.topic_taxonomy, args.system_prompt
    )
    existing_records = read_jsonl(args.raw_output)
    successes = latest_successes(existing_records)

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
                {"prompt_id": row["prompt_id"], "user_prompt": build_user_prompt(row["prompt_id"], row["prompt"], args.user_prompt)}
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
    write_run_manifest(args, len(source_rows))
    attempted = completed = skipped = failed = 0
    for row in selected:
        prompt_id = row["prompt_id"]
        if prompt_id in successes and not args.overwrite:
            skipped += 1
            continue
        attempted += 1
        user_prompt = build_user_prompt(prompt_id, row["prompt"], args.user_prompt)
        for attempt in range(1, args.max_retries + 1):
            try:
                annotation, response_id, usage = call_model(
                    client, args, system_prompt, user_prompt, schema
                )
                validate_annotation(annotation, prompt_id, schema)
                timestamp = datetime.now(timezone.utc).isoformat()
                record = {
                    "status": "success",
                    "prompt_id": prompt_id,
                    "annotation": annotation,
                    "provider": args.provider,
                    "model": args.model,
                    "reasoning_effort": args.reasoning_effort,
                    "annotation_prompt_version": "v001",
                    "taxonomy_version": "1.0.0",
                    "response_id": response_id,
                    "annotated_at": timestamp,
                    "retry_count": attempt - 1,
                    "usage": usage_to_json(usage),
                }
                append_jsonl(args.raw_output, record)
                successes[prompt_id] = record
                completed += 1
                print(f"[{completed + skipped}/{len(selected)}] {prompt_id}: success")
                time.sleep(args.sleep)
                break
            except Exception as exc:  # API errors and local validation errors are both recorded.
                retryable = attempt < args.max_retries
                append_jsonl(args.error_output, {
                    "status": "error",
                    "prompt_id": prompt_id,
                    "model": args.model,
                    "attempt": attempt,
                    "retryable": retryable,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "occurred_at": datetime.now(timezone.utc).isoformat(),
                })
                if not retryable:
                    failed += 1
                    print(f"{prompt_id}: failed after {attempt} attempts: {exc}", file=sys.stderr)
                    break
                delay = min(30.0, (2 ** (attempt - 1)) + random.random())
                print(f"{prompt_id}: attempt {attempt} failed; retrying in {delay:.1f}s", file=sys.stderr)
                time.sleep(delay)

        write_review_csv(source_rows, successes, args.review_output)

    print(json.dumps({
        "selected": len(selected), "attempted": attempted, "completed": completed,
        "skipped": skipped, "failed": failed, "review_csv": str(args.review_output),
    }, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
