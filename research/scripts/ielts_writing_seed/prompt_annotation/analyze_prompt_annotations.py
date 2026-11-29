#!/usr/bin/env python3
"""Compute thesis-ready quality metrics for reviewed prompt annotations."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import read_csv, read_jsonl, sha256_file as sha256

DEFAULT_RUN_DIR = (
    ROOT
    / "experiments/prompt_annotation/seed/runs"
    / "2026-08-25_protocol-v2.1_high"
)
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "experiments/prompt_annotation/reports"
    / "protocol_v2.1_high_full"
)
FIELDS = (
    ("question_type", "llm_question_type", "final_question_type"),
    ("primary_topic", "llm_primary_topic", "final_primary_topic"),
    ("required_tasks", "llm_required_tasks", "final_required_tasks"),
    ("stance_requirement", "llm_stance_requirement", "final_stance_requirement"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def task_set(value: str) -> set[str]:
    return {item.strip() for item in (value or "").split(";") if item.strip()}


def field_equal(row: dict[str, str], name: str, llm_key: str, final_key: str) -> bool:
    if name == "required_tasks":
        return task_set(row[llm_key]) == task_set(row[final_key])
    return row[llm_key].strip() == row[final_key].strip()


def safe_div(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def cohen_kappa(pairs: Iterable[tuple[str, str]]) -> float | None:
    pairs = list(pairs)
    if not pairs:
        return None
    observed = sum(left == right for left, right in pairs) / len(pairs)
    left_counts = Counter(left for left, _ in pairs)
    right_counts = Counter(right for _, right in pairs)
    labels = set(left_counts) | set(right_counts)
    expected = sum(
        (left_counts[label] / len(pairs)) * (right_counts[label] / len(pairs))
        for label in labels
    )
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(observed, 1.0) else None
    return (observed - expected) / (1 - expected)


def roc_auc(scores: list[float], labels: list[int]) -> float | None:
    """AUC using average ranks; higher score predicts revision."""
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    order = sorted(range(len(scores)), key=lambda index: scores[index])
    ranks = [0.0] * len(scores)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and scores[order[end]] == scores[order[position]]:
            end += 1
        average_rank = ((position + 1) + end) / 2
        for offset in range(position, end):
            ranks[order[offset]] = average_rank
        position = end
    positive_rank_sum = sum(rank for rank, label in zip(ranks, labels) if label)
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2 or len(x) != len(y):
        return None
    mean_x, mean_y = statistics.mean(x), statistics.mean(y)
    numerator = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    denominator = math.sqrt(
        sum((a - mean_x) ** 2 for a in x) * sum((b - mean_y) ** 2 for b in y)
    )
    return numerator / denominator if denominator else None


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt_pct(value: float | None) -> str:
    return "NA" if value is None else f"{value:.1%}"


def fmt_num(value: float | None, digits: int = 3) -> str:
    return "NA" if value is None else f"{value:.{digits}f}"


def main() -> int:
    args = parse_args()
    review_path = args.run_dir / "human_review/prompt_annotations.csv"
    raw_path = args.run_dir / "model_outputs/annotations.jsonl"
    manifest_path = args.run_dir / "model_outputs/run_manifest.json"
    error_path = args.run_dir / "model_outputs/errors.jsonl"
    rows = read_csv(review_path)
    raw_records = read_jsonl(raw_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if len(rows) != 118 or len(raw_records) != 118:
        raise ValueError(f"Expected 118 reviewed and raw records; got {len(rows)} and {len(raw_records)}")
    if len({row["canonical_prompt_id"] for row in rows}) != 118:
        raise ValueError("Review CSV contains duplicate canonical_prompt_id values")
    if any(row["human_verified"].strip().lower() not in {"true", "1", "yes"} for row in rows):
        raise ValueError("Every row must be human_verified")
    if any(row["review_decision"].strip() not in {"accept", "revise"} for row in rows):
        raise ValueError("Every row must have review_decision accept or revise")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    decision_counts = Counter(row["review_decision"].strip() for row in rows)
    contested_rows = [
        row for row in rows
        if "contested" in row.get("review_notes", "").lower()
        or "confirmation recommended" in row.get("review_notes", "").lower()
    ]

    field_rows: list[dict[str, Any]] = []
    match_flags: dict[str, list[bool]] = {}
    for name, llm_key, final_key in FIELDS:
        flags = [field_equal(row, name, llm_key, final_key) for row in rows]
        match_flags[name] = flags
        metric = {
            "field": name,
            "records": n,
            "matches": sum(flags),
            "revisions": n - sum(flags),
            "agreement": sum(flags) / n,
            "cohen_kappa": None,
            "metric_note": "Exact set match; task order ignored" if name == "required_tasks" else "Exact categorical match",
        }
        if name != "required_tasks":
            metric["cohen_kappa"] = cohen_kappa(
                (row[llm_key].strip(), row[final_key].strip()) for row in rows
            )
        field_rows.append(metric)

    exact_flags = [all(match_flags[name][index] for name, _, _ in FIELDS) for index in range(n)]
    changed_field_counts = [sum(not match_flags[name][index] for name, _, _ in FIELDS) for index in range(n)]

    confusion_outputs: dict[str, list[dict[str, Any]]] = {}
    for name, llm_key, final_key in FIELDS:
        if name == "required_tasks":
            continue
        categories = sorted({row[llm_key].strip() for row in rows} | {row[final_key].strip() for row in rows})
        confusion_outputs[name] = [
            {
                "llm_label": llm_label,
                "final_human_label": final_label,
                "count": sum(
                    row[llm_key].strip() == llm_label and row[final_key].strip() == final_label
                    for row in rows
                ),
            }
            for llm_label in categories
            for final_label in categories
        ]

    task_labels = sorted(
        set().union(*(task_set(row["llm_required_tasks"]) | task_set(row["final_required_tasks"]) for row in rows))
    )
    task_metric_rows: list[dict[str, Any]] = []
    total_tp = total_fp = total_fn = 0
    jaccards = []
    for row in rows:
        predicted, final = task_set(row["llm_required_tasks"]), task_set(row["final_required_tasks"])
        union = predicted | final
        jaccards.append(len(predicted & final) / len(union) if union else 1.0)
    for label in task_labels:
        tp = sum(label in task_set(row["llm_required_tasks"]) and label in task_set(row["final_required_tasks"]) for row in rows)
        fp = sum(label in task_set(row["llm_required_tasks"]) and label not in task_set(row["final_required_tasks"]) for row in rows)
        fn = sum(label not in task_set(row["llm_required_tasks"]) and label in task_set(row["final_required_tasks"]) for row in rows)
        precision, recall = safe_div(tp, tp + fp), safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall) if precision is not None and recall is not None else None
        task_metric_rows.append({
            "task_label": label,
            "llm_count": tp + fp,
            "final_count": tp + fn,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })
        total_tp += tp
        total_fp += fp
        total_fn += fn
    micro_precision = safe_div(total_tp, total_tp + total_fp)
    micro_recall = safe_div(total_tp, total_tp + total_fn)
    micro_f1 = safe_div(2 * micro_precision * micro_recall, micro_precision + micro_recall)

    confidences = [float(row["llm_confidence"]) for row in rows]
    revisions = [1 if row["review_decision"].strip() == "revise" else 0 for row in rows]
    confidence_groups: dict[str, list[float]] = {
        decision: [float(row["llm_confidence"]) for row in rows if row["review_decision"].strip() == decision]
        for decision in ("accept", "revise")
    }
    confidence_level_rows = []
    for confidence in sorted(set(confidences)):
        indices = [i for i, value in enumerate(confidences) if value == confidence]
        revised = sum(revisions[i] for i in indices)
        confidence_level_rows.append({
            "confidence": confidence,
            "records": len(indices),
            "accepted": len(indices) - revised,
            "revised": revised,
            "revision_rate": revised / len(indices),
        })

    revision_rows = []
    for index, row in enumerate(rows):
        if row["review_decision"].strip() != "revise":
            continue
        changed = [name for name, _, _ in FIELDS if not match_flags[name][index]]
        revision_rows.append({
            "canonical_prompt_id": row["canonical_prompt_id"],
            "canonical_prompt": row["canonical_prompt"],
            "llm_confidence": float(row["llm_confidence"]),
            "changed_field_count": len(changed),
            "changed_fields": ";".join(changed),
            "llm_question_type": row["llm_question_type"],
            "final_question_type": row["final_question_type"],
            "llm_primary_topic": row["llm_primary_topic"],
            "final_primary_topic": row["final_primary_topic"],
            "llm_required_tasks": row["llm_required_tasks"],
            "final_required_tasks": row["final_required_tasks"],
            "llm_stance_requirement": row["llm_stance_requirement"],
            "final_stance_requirement": row["final_stance_requirement"],
            "review_notes": row["review_notes"],
        })

    distribution_rows = []
    for name, llm_key, final_key in FIELDS:
        if name == "required_tasks":
            continue
        llm_counts = Counter(row[llm_key].strip() for row in rows)
        final_counts = Counter(row[final_key].strip() for row in rows)
        for label in sorted(set(llm_counts) | set(final_counts)):
            distribution_rows.append({
                "field": name,
                "label": label,
                "llm_count": llm_counts[label],
                "final_count": final_counts[label],
                "difference": final_counts[label] - llm_counts[label],
                "final_share": final_counts[label] / n,
            })

    usage_rows = []
    timestamps = []
    for record in raw_records:
        usage = record.get("usage") or {}
        input_details = usage.get("input_tokens_details") or {}
        output_details = usage.get("output_tokens_details") or {}
        timestamp = record.get("annotated_at", "")
        if timestamp:
            timestamps.append(datetime.fromisoformat(timestamp))
        usage_rows.append({
            "canonical_prompt_id": record["canonical_prompt_id"],
            "input_tokens": usage.get("input_tokens", 0),
            "cached_tokens": input_details.get("cached_tokens", 0),
            "cache_write_tokens": input_details.get("cache_write_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "reasoning_tokens": output_details.get("reasoning_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
            "retry_count": record.get("retry_count", 0),
            "annotated_at": timestamp,
        })
    usage_totals = {key: sum(int(row[key]) for row in usage_rows) for key in (
        "input_tokens", "cached_tokens", "cache_write_tokens", "output_tokens",
        "reasoning_tokens", "total_tokens", "retry_count",
    )}
    error_events = len(read_jsonl(error_path)) if error_path.exists() else 0
    observed_span_seconds = (max(timestamps) - min(timestamps)).total_seconds() if timestamps else None

    confidence_summary = {
        decision: {
            "records": len(values),
            "mean": statistics.mean(values) if values else None,
            "median": statistics.median(values) if values else None,
            "minimum": min(values) if values else None,
            "maximum": max(values) if values else None,
        }
        for decision, values in confidence_groups.items()
    }
    confidence_auc = roc_auc([1 - value for value in confidences], revisions)
    confidence_revision_correlation = pearson(confidences, revisions)

    metrics = {
        "analysis_scope": {
            "records": n,
            "run_dir": str(args.run_dir),
            "run_id": manifest.get("run_id"),
            "model": manifest.get("model"),
            "reasoning_effort": manifest.get("reasoning_effort"),
            "protocol_version": manifest.get("protocol_version"),
            "annotation_prompt_version": manifest.get("annotation_prompt_version"),
            "taxonomy_version": manifest.get("taxonomy_version"),
            "analysis_created_at": datetime.now().astimezone().isoformat(),
        },
        "provenance": {
            "review_csv": {"path": str(review_path), "sha256": sha256(review_path)},
            "raw_jsonl": {"path": str(raw_path), "sha256": sha256(raw_path)},
            "run_manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
        },
        "human_review": {
            "verified_records": n,
            "accepted_records": decision_counts["accept"],
            "revised_records": decision_counts["revise"],
            "revision_rate": decision_counts["revise"] / n,
            "records_with_contested_review_notes": len(contested_rows),
            "contested_prompt_ids": [row["canonical_prompt_id"] for row in contested_rows],
            "release_status": "provisional_pending_contested_note_resolution" if contested_rows else "ready_to_freeze",
        },
        "agreement": {
            "exact_record_matches": sum(exact_flags),
            "exact_record_revisions": n - sum(exact_flags),
            "exact_record_agreement": sum(exact_flags) / n,
            "field_metrics": field_rows,
            "changed_field_count_distribution": dict(sorted(Counter(changed_field_counts).items())),
        },
        "required_tasks_multilabel": {
            "subset_accuracy": sum(match_flags["required_tasks"]) / n,
            "mean_jaccard": statistics.mean(jaccards),
            "micro_true_positive": total_tp,
            "micro_false_positive": total_fp,
            "micro_false_negative": total_fn,
            "micro_precision": micro_precision,
            "micro_recall": micro_recall,
            "micro_f1": micro_f1,
        },
        "confidence_revision": {
            "groups": confidence_summary,
            "pearson_r_confidence_vs_revision": confidence_revision_correlation,
            "roc_auc_using_one_minus_confidence": confidence_auc,
            "interpretation_note": (
                "Exploratory association only. Confidence is model self-report, and the "
                "same reviewed run must be used for both confidence and revision status."
            ),
        },
        "usage": {
            "successful_calls": len(raw_records),
            "error_events": error_events,
            "observed_annotation_span_seconds": observed_span_seconds,
            "totals": usage_totals,
            "averages_per_successful_call": {
                key: usage_totals[key] / len(raw_records)
                for key in usage_totals if key != "retry_count"
            },
            "cost_note": "Monetary cost is not calculated because no versioned provider-price snapshot is stored with the run.",
        },
        "methodological_note": (
            "These statistics quantify agreement between provisional LLM annotations and "
            "the final human-reviewed labels. They are not inter-rater reliability among "
            "independent human annotators and should not be described as such."
        ),
    }

    (output_dir / "annotation_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(output_dir / "field_agreement.csv", field_rows, list(field_rows[0]))
    for name, confusion_rows in confusion_outputs.items():
        write_csv(
            output_dir / f"confusion_{name}.csv",
            confusion_rows,
            ["llm_label", "final_human_label", "count"],
        )
    write_csv(output_dir / "required_task_label_metrics.csv", task_metric_rows, list(task_metric_rows[0]))
    write_csv(output_dir / "revision_cases.csv", revision_rows, list(revision_rows[0]))
    write_csv(output_dir / "confidence_by_level.csv", confidence_level_rows, list(confidence_level_rows[0]))
    write_csv(output_dir / "final_label_distribution.csv", distribution_rows, list(distribution_rows[0]))
    write_csv(output_dir / "run_usage_by_prompt.csv", usage_rows, list(usage_rows[0]))

    workbook_payload = {
        "metrics": metrics,
        "review_rows": rows,
        "record_audit": [
            {
                "canonical_prompt_id": row["canonical_prompt_id"],
                "llm_confidence": float(row["llm_confidence"]),
                "review_decision": row["review_decision"],
                "llm_question_type": row["llm_question_type"],
                "final_question_type": row["final_question_type"],
                "llm_primary_topic": row["llm_primary_topic"],
                "final_primary_topic": row["final_primary_topic"],
                "llm_required_tasks_normalized": ";".join(sorted(task_set(row["llm_required_tasks"]))),
                "final_required_tasks_normalized": ";".join(sorted(task_set(row["final_required_tasks"]))),
                "task_jaccard": (
                    len(task_set(row["llm_required_tasks"]) & task_set(row["final_required_tasks"]))
                    / len(task_set(row["llm_required_tasks"]) | task_set(row["final_required_tasks"]))
                ),
                "llm_stance_requirement": row["llm_stance_requirement"],
                "final_stance_requirement": row["final_stance_requirement"],
                "review_notes": row["review_notes"],
            }
            for row in rows
        ],
        "confusion": confusion_outputs,
        "task_label_metrics": task_metric_rows,
        "task_labels": task_labels,
        "revision_cases": revision_rows,
        "label_distribution": distribution_rows,
        "confidence_by_level": confidence_level_rows,
        "usage_by_prompt": usage_rows,
    }
    (output_dir / "workbook_payload.json").write_text(
        json.dumps(workbook_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    field_lines = "\n".join(
        f"| `{row['field']}` | {row['matches']}/{n} | {fmt_pct(row['agreement'])} | {fmt_num(row['cohen_kappa'])} |"
        for row in field_rows
    )
    changed_lines = "\n".join(
        f"| `{row['canonical_prompt_id']}` | {row['changed_fields']} | {row['llm_confidence']:.2f} | {row['review_notes']} |"
        for row in revision_rows
    )
    release_note = (
        "The annotation release should remain provisional until every contested review "
        "note is explicitly resolved or documented as a final adjudication decision."
        if contested_rows
        else "All contested review notes have been documented as final human adjudication "
        "decisions; the annotation release is ready to freeze."
    )
    report = f"""# Prompt annotation quality metrics — Protocol v2.1 high

## Scope and provenance

- Records: **{n}** canonical IELTS Writing Task 2 prompts
- Model: `{manifest.get('model')}`; reasoning effort: `{manifest.get('reasoning_effort')}`
- Protocol: `{manifest.get('protocol_version')}`; annotation prompt: `{manifest.get('annotation_prompt_version')}`
- Taxonomies: `{manifest.get('taxonomy_version')}`
- Run ID: `{manifest.get('run_id')}`
- Review CSV SHA-256: `{sha256(review_path)}`
- Validation: 118/118 LLM annotations and 118/118 completed human reviews; {error_events} API error events
- QC warning: **{len(contested_rows)}** human-verified row(s) still contain contested/confirmation-recommended notes: {', '.join(f'`{row["canonical_prompt_id"]}`' for row in contested_rows) if contested_rows else 'none'}.

## Main results

- Human decisions: **{decision_counts['accept']} accept**, **{decision_counts['revise']} revise** ({decision_counts['revise'] / n:.1%} revision rate).
- Exact agreement across all four fields: **{sum(exact_flags)}/{n} ({sum(exact_flags) / n:.1%})**.
- Required-task micro-F1: **{micro_f1:.3f}**; mean Jaccard similarity: **{statistics.mean(jaccards):.3f}**.

| Field | Exact matches | Agreement | Cohen's kappa |
|---|---:|---:|---:|
{field_lines}

`required_tasks` is a multi-label field. Its agreement is order-insensitive exact-set
agreement; Cohen's kappa is therefore not reported for that field. Label-level precision,
recall, F1, and the confusion tables are available in the accompanying CSV/XLSX artefacts.

## Confidence and manual revision

- Mean confidence, accepted records: **{confidence_summary['accept']['mean']:.3f}** (n={confidence_summary['accept']['records']}).
- Mean confidence, revised records: **{confidence_summary['revise']['mean']:.3f}** (n={confidence_summary['revise']['records']}).
- Pearson correlation, confidence vs revision indicator: **{fmt_num(confidence_revision_correlation)}**.
- ROC AUC using `1 − confidence` to rank revisions: **{fmt_num(confidence_auc)}**.

This confidence analysis is exploratory. The confidence value is a model self-report,
not a calibrated probability, and only {decision_counts['revise']} revised records are available.

## Revised records

| Prompt ID | Changed fields | Confidence | Human-review note |
|---|---|---:|---|
{changed_lines}

## Run usage

- Successful calls: **{len(raw_records)}**; retries: **{usage_totals['retry_count']}**; error events: **{error_events}**.
- Input tokens: **{usage_totals['input_tokens']:,}**; cached input tokens: **{usage_totals['cached_tokens']:,}**.
- Output tokens: **{usage_totals['output_tokens']:,}**, including **{usage_totals['reasoning_tokens']:,}** reasoning tokens.
- Total tokens reported by the API: **{usage_totals['total_tokens']:,}**.
- Observed span from first to last successful annotation: **{observed_span_seconds:.1f} seconds**. This is not per-request latency.
- Monetary cost is not calculated because the run does not contain a versioned provider-price snapshot.

## Reporting limitation

These metrics measure agreement between provisional LLM annotations and final
human-reviewed labels. They are **not** inter-rater reliability between independent human
annotators and must not be reported as such. Because the same researcher reviewed all
records, the final labels are adjudicated research annotations rather than independently
double-annotated ground truth.

The metrics are reproducible for the checksummed review CSV. {release_note}
"""
    (output_dir / "metrics_report.md").write_text(report, encoding="utf-8")

    checksum_targets = sorted(
        path for path in output_dir.iterdir()
        if path.is_file() and path.name != "CHECKSUMS_SHA256.txt"
    )
    (output_dir / "CHECKSUMS_SHA256.txt").write_text(
        "".join(f"{sha256(path)}  {path.name}\n" for path in checksum_targets),
        encoding="utf-8",
    )
    print(json.dumps({
        "output_dir": str(output_dir),
        "records": n,
        "accepted": decision_counts["accept"],
        "revised": decision_counts["revise"],
        "exact_record_agreement": sum(exact_flags) / n,
        "required_tasks_micro_f1": micro_f1,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
