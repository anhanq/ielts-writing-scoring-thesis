#!/usr/bin/env python3
"""Validate provisional or reviewed annotations for canonical seed prompts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import read_csv
from scripts.ielts_writing_seed.prompt_annotation.annotate_prompt_metadata import read_source_rows

DEFAULT_CANONICAL_PROMPTS = (
    ROOT
    / "data/ielts_writing_seed/prompts/frozen/v1/canonical_prompts.csv"
)
DEFAULT_ANNOTATIONS = ROOT / "experiments/prompt_annotation/seed/working/human_review/prompt_annotations.csv"
DEFAULT_SCHEMA = ROOT / "resources/schemas/prompt_annotation/v2/annotation_schema.json"

TYPE_TASK_RULES = {
    "opinion": {"state_position", "support_position"},
    "discussion_opinion": {"discuss_view_1", "discuss_view_2", "state_own_opinion"},
    "advantages_disadvantages": {"identify_advantages", "identify_disadvantages"},
    "advantages_outweigh_disadvantages": {"identify_advantages", "identify_disadvantages", "make_outweigh_judgement"},
    "positive_negative_development": {"evaluate_positive_negative", "state_evaluative_position"},
    "direct_opinion": {"state_direct_judgement", "support_judgement"},
}


def split_labels(value: str) -> list[str]:
    return [item.strip() for item in (value or "").split(";") if item.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--canonical-prompts",
        "--seed",
        dest="canonical_prompts",
        type=Path,
        default=DEFAULT_CANONICAL_PROMPTS,
        help="Canonical prompt corpus; --seed is retained as a compatibility alias.",
    )
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument(
        "--require-all",
        action="store_true",
        help="Require annotations for every canonical prompt.",
    )
    parser.add_argument("--require-human", action="store_true", help="Validate final_* fields and completed human review.")
    args = parser.parse_args()

    if not args.canonical_prompts.exists():
        print(
            json.dumps(
                {
                    "valid": False,
                    "errors": [
                        f"Canonical prompt file not found: {args.canonical_prompts}"
                    ],
                },
                indent=2,
            )
        )
        return 2
    if not args.annotations.exists():
        print(json.dumps({"valid": False, "errors": [f"Annotation file not found: {args.annotations}"]}, indent=2))
        return 2
    if not args.schema.exists():
        print(json.dumps({"valid": False, "errors": [f"Schema file not found: {args.schema}"]}, indent=2))
        return 2

    canonical_prompts = read_source_rows(args.canonical_prompts)
    rows = read_csv(args.annotations)
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    canonical_ids = {
        row["canonical_prompt_id"] for row in canonical_prompts
    }
    errors: list[str] = []
    ids = [row.get("canonical_prompt_id", "") for row in rows]
    if len(ids) != len(set(ids)):
        errors.append("Duplicate canonical_prompt_id values in annotation CSV.")
    unknown_ids = set(ids) - canonical_ids
    if unknown_ids:
        errors.append(f"Unknown prompt IDs: {sorted(unknown_ids)}")
    if args.require_all and set(ids) != canonical_ids:
        errors.append(
            "Coverage mismatch: "
            f"expected {len(canonical_ids)} canonical IDs, "
            f"found {len(set(ids) & canonical_ids)}."
        )

    question_types = set(schema["properties"]["question_type"]["enum"])
    topics = set(schema["properties"]["primary_topic"]["enum"])
    tasks_allowed = set(schema["properties"]["required_tasks"]["items"]["enum"])
    stances = set(schema["properties"]["stance_requirement"]["enum"])
    checked = 0
    for line, row in enumerate(rows, 2):
        prefix = "final_" if args.require_human else "llm_"
        question_type = row.get(prefix + "question_type", "").strip()
        if not question_type:  # Working CSV may contain unannotated rows during pilot/resume.
            if args.require_all or args.require_human:
                errors.append(
                    f"Row {line} {row.get('canonical_prompt_id')}: "
                    f"missing {prefix}question_type."
                )
            continue
        checked += 1
        primary = row.get(prefix + "primary_topic", "").strip()
        tasks = split_labels(row.get(prefix + "required_tasks", ""))
        stance = row.get(prefix + "stance_requirement", "").strip()
        if question_type not in question_types:
            errors.append(f"Row {line}: unknown question_type {question_type!r}.")
        if primary not in topics:
            errors.append(f"Row {line}: unknown primary_topic {primary!r}.")
        if not tasks or any(task not in tasks_allowed for task in tasks):
            errors.append(f"Row {line}: empty or unknown required task.")
        missing_tasks = TYPE_TASK_RULES.get(question_type, set()) - set(tasks)
        if missing_tasks:
            errors.append(f"Row {line}: {question_type} missing tasks {sorted(missing_tasks)}.")
        if question_type == "causes_solutions":
            explanatory = {"explain_causes", "explain_problems"}
            solutions = {"propose_solutions", "propose_measures", "propose_other_measures"}
            if not explanatory.intersection(tasks) or not solutions.intersection(tasks):
                errors.append(
                    f"Row {line}: causes_solutions needs an explanatory task and a solution/measure task."
                )
        if stance not in stances:
            errors.append(f"Row {line}: unknown stance_requirement {stance!r}.")
        if args.require_human:
            decision = row.get("review_decision", "").strip()
            verified = row.get("human_verified", "").strip().lower()
            if decision not in {"accept", "revise"}:
                errors.append(f"Row {line}: review_decision must be accept or revise.")
            if verified not in {"true", "1", "yes"}:
                errors.append(f"Row {line}: human_verified is not true.")
            if decision == "revise" and not row.get("review_notes", "").strip():
                errors.append(f"Row {line}: revised record requires review_notes.")
            if not row.get("reviewed_at", "").strip():
                errors.append(f"Row {line}: reviewed_at is missing.")

    report = {
        "canonical_prompt_records": len(canonical_prompts),
        "annotation_rows": len(rows),
        "annotated_rows_checked": checked,
        "require_all": args.require_all,
        "require_human": args.require_human,
        "valid": not errors,
        "errors": errors,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
