#!/usr/bin/env python3
"""Validate provisional or human-reviewed Cambridge IELTS prompt annotations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import read_csv

DEFAULT_CORPUS = ROOT / "cambridge_ielts/data/corpus/v1/prompts_and_sample_answers.csv"
DEFAULT_ANNOTATIONS = ROOT / "cambridge_ielts/data/prompt_annotations/v1/human_review/prompt_annotations.csv"
DEFAULT_SCHEMA = ROOT / "cambridge_ielts/metadata/prompt_annotation/v1/annotation_schema.json"

TYPE_TASK_RULES = {
    "opinion": {"state_position", "support_position"},
    "discussion_opinion": {"discuss_view_1", "discuss_view_2", "state_own_opinion"},
    "advantages_disadvantages": {"identify_advantages", "identify_disadvantages"},
    "advantages_outweigh_disadvantages": {"identify_advantages", "identify_disadvantages", "make_outweigh_judgement"},
    "positive_negative_development": {"evaluate_positive_negative", "state_evaluative_position"},
    "two_part_question": {"answer_question_1", "answer_question_2"},
    "direct_opinion": {"state_direct_judgement", "support_judgement"},
    "open_discursive": {"interpret_proposition", "develop_reasoned_response"},
}


def split_labels(value: str) -> list[str]:
    return [item.strip() for item in (value or "").split(";") if item.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", "--seed", dest="corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--require-all", action="store_true", help="Require annotations for all 84 prompts.")
    parser.add_argument("--require-human", action="store_true", help="Validate final_* fields and completed human review.")
    args = parser.parse_args()

    corpus = read_csv(args.corpus)
    rows = read_csv(args.annotations)
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    corpus_ids = {row["prompt_id"] for row in corpus}
    errors: list[str] = []
    ids = [row.get("prompt_id", "") for row in rows]
    if len(ids) != len(set(ids)):
        errors.append("Duplicate prompt_id values in annotation CSV.")
    unknown_ids = set(ids) - corpus_ids
    if unknown_ids:
        errors.append(f"Unknown prompt IDs: {sorted(unknown_ids)}")
    if args.require_all and set(ids) != corpus_ids:
        errors.append(f"Coverage mismatch: expected {len(corpus_ids)} IDs, found {len(set(ids) & corpus_ids)}.")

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
                errors.append(f"Row {line} {row.get('prompt_id')}: missing {prefix}question_type.")
            continue
        checked += 1
        primary = row.get(prefix + "primary_topic", "").strip()
        secondary = split_labels(row.get(prefix + "secondary_topics", ""))
        tasks = split_labels(row.get(prefix + "required_tasks", ""))
        stance = row.get(prefix + "stance_requirement", "").strip()
        if question_type not in question_types:
            errors.append(f"Row {line}: unknown question_type {question_type!r}.")
        if primary not in topics:
            errors.append(f"Row {line}: unknown primary_topic {primary!r}.")
        if len(secondary) > 3 or len(secondary) != len(set(secondary)):
            errors.append(f"Row {line}: secondary_topics must contain 0-3 unique labels.")
        if primary in secondary:
            errors.append(f"Row {line}: primary_topic repeated in secondary_topics.")
        if any(topic not in topics for topic in secondary):
            errors.append(f"Row {line}: unknown secondary topic.")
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
        "corpus_records": len(corpus),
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
