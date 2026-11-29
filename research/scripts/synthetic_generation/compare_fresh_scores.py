#!/usr/bin/env python3
"""Compare completed fresh-pilot model labels with examiner scores, offline.

This is intentionally separate from the scorer: examiner scores and comments
are read only here, after all ten model responses have been validated.
"""
from __future__ import annotations

import argparse
import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file
from scripts.synthetic_generation.score_fresh_prompt_pilot import (
    CRITERIA,
    DEFAULT_OUTPUT,
    IDS,
    load_completed_labels,
)

DEFAULT_EXAMINER = (
    ROOT / "experiments/fresh_prompt_pilot/v1/examiner_review_run_01/examiner_scores.json"
)
LIMITATIONS = (
    "This ten-essay pilot has a narrow score range. It supports calibration and "
    "discrepancy review, not held-out validation of scoring performance.",
    "Examiner criteria are user-submitted scores. Examiner identity, rating date, "
    "assistance and prior exposure are unknown unless supplied in the source file.",
    "Both Task 2 means and rounded overall values are derived from four equally "
    "weighted criterion scores. The examiner did not supply a separate overall label.",
    "Half-band criterion scores are the study protocol. Derived overall values are "
    "rounded to the nearest 0.5 with ties upward; no label is corrected automatically.",
    "Signed error and bias mean Claude minus examiner. A positive value indicates "
    "a higher model score. Review flags are not automatic evidence of model error.",
)


def numeric(value: Any, field: str) -> Decimal:
    if type(value) not in (int, float):
        raise ValueError(f"{field}: expected a finite number")
    number = Decimal(str(value))
    if not number.is_finite() or not Decimal(0) <= number <= Decimal(9):
        raise ValueError(f"{field}: expected a number in [0, 9]")
    return number


def band(value: Any, field: str) -> Decimal:
    number = numeric(value, field)
    if number * 2 != (number * 2).to_integral_value():
        raise ValueError(f"{field}: expected a 0.5-step criterion band")
    return number


def derived(scores: dict[str, Decimal]) -> tuple[Decimal, Decimal]:
    mean = sum(scores.values(), Decimal(0)) / 4
    rounded = (mean * 2).quantize(Decimal(1), rounding=ROUND_HALF_UP) / 2
    return mean, rounded


def by_id(items: Any, source: str) -> dict[str, dict[str, Any]]:
    if not isinstance(items, list):
        raise ValueError(f"{source}: expected a list of ten records")
    result: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict) or item.get("review_id") not in IDS:
            raise ValueError(f"{source}: unexpected or missing review_id")
        review_id = item["review_id"]
        if review_id in result:
            raise ValueError(f"{source}: duplicate review_id {review_id}")
        result[review_id] = item
    if set(result) != set(IDS):
        raise ValueError(f"{source}: expected exactly F001–F010")
    return result


def metrics(errors: list[Decimal]) -> dict[str, int | float]:
    count = len(errors)
    exact = sum(error == 0 for error in errors)
    within = sum(abs(error) <= Decimal("0.5") for error in errors)
    return {
        "n": count,
        "mae": float(sum(map(abs, errors), Decimal(0)) / count),
        "bias_claude_minus_examiner": float(sum(errors, Decimal(0)) / count),
        "exact_count": exact,
        "exact_rate": exact / count,
        "within_0_5_count": within,
        "within_0_5_rate": within / count,
    }


def build_report(labels: list[dict[str, Any]], examiner: dict[str, Any]) -> dict[str, Any]:
    model_items = by_id(labels, "Claude labels")
    if not isinstance(examiner, dict):
        raise ValueError("Examiner source must be an object")
    human_items = by_id(examiner.get("items"), "Examiner scores")
    fields = (*CRITERIA, "task2_mean_raw", "task2_overall_derived")
    errors: dict[str, list[Decimal]] = {key: [] for key in fields}
    rows = []
    flagged = []
    for review_id in IDS:
        model, human = model_items[review_id], human_items[review_id]
        if not isinstance(model.get("criteria"), dict) or set(model["criteria"]) != set(CRITERIA):
            raise ValueError(f"{review_id}: invalid Claude criteria")
        if not isinstance(human.get("scores"), dict) or set(human["scores"]) != set(CRITERIA):
            raise ValueError(f"{review_id}: invalid examiner criteria")
        model_scores: dict[str, Decimal] = {}
        human_scores: dict[str, Decimal] = {}
        for criterion in CRITERIA:
            entry = model["criteria"][criterion]
            if not isinstance(entry, dict) or "band" not in entry:
                raise ValueError(f"{review_id}: missing Claude {criterion} band")
            model_scores[criterion] = band(entry["band"], f"{review_id} Claude {criterion}")
            human_scores[criterion] = band(human["scores"][criterion], f"{review_id} examiner {criterion}")
        model_mean, model_overall = derived(model_scores)
        human_mean, human_overall = derived(human_scores)
        if numeric(model.get("task2_mean_raw"), f"{review_id} Claude mean") != model_mean:
            raise ValueError(f"{review_id}: Claude mean is inconsistent with criterion bands")
        if band(model.get("task2_overall_provisional"), f"{review_id} Claude overall") != model_overall:
            raise ValueError(f"{review_id}: Claude overall is inconsistent with criterion bands")
        if type(model.get("needs_adjudication")) is not bool or not isinstance(model.get("uncertainty_note"), str):
            raise ValueError(f"{review_id}: invalid model adjudication fields")
        if model["needs_adjudication"] and not model["uncertainty_note"].strip():
            raise ValueError(f"{review_id}: model adjudication needs an uncertainty note")
        model_values = {**model_scores, "task2_mean_raw": model_mean, "task2_overall_derived": model_overall}
        human_values = {**human_scores, "task2_mean_raw": human_mean, "task2_overall_derived": human_overall}
        signed = {key: model_values[key] - human_values[key] for key in fields}
        for key, error in signed.items():
            errors[key].append(error)
        discrepancies = [name for name in CRITERIA if abs(signed[name]) >= 1]
        row = {
            "review_id": review_id,
            "claude": {key: float(value) for key, value in model_values.items()},
            "examiner": {key: float(value) for key, value in human_values.items()},
            "signed_errors_claude_minus_examiner": {key: float(value) for key, value in signed.items()},
            "criterion_discrepancies_at_least_1": discrepancies,
            "model_needs_adjudication": model["needs_adjudication"],
            "model_uncertainty_note": model["uncertainty_note"],
            "examiner_uncertainty": human.get("uncertainty"),
            "examiner_naturalness": human.get("naturalness"),
        }
        rows.append(row)
        if discrepancies or model["needs_adjudication"]:
            flagged.append(review_id)
    return {
        "comparison_version": "fresh_pilot_claude_examiner_v1",
        "n": len(rows),
        "limitations": list(LIMITATIONS),
        "examiner_metadata": {key: examiner.get(key) for key in (
            "received_date_local", "examiner_identity", "rating_date", "assistance_status", "prior_exposure_status"
        )},
        "models_requested": sorted({str(item.get("model_requested", "unknown")) for item in labels}),
        "models_returned": sorted({str(item.get("model_returned", "unknown")) for item in labels}),
        "metrics": {key: metrics(values) for key, values in errors.items()},
        "review_ids_flagged": flagged,
        "items": rows,
    }


def cell(value: Any) -> str:
    return str(value if value is not None else "Not supplied").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# Claude–examiner comparison: F001–F010", ""]
    lines.extend(f"- {note}" for note in report["limitations"])
    lines.extend(["", "## Agreement", "", "| Score | N | MAE | Bias (Claude − examiner) | Exact | Within 0.5 |", "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for key, values in report["metrics"].items():
        lines.append(f"| {key} | {values['n']} | {values['mae']:.3f} | {values['bias_claude_minus_examiner']:+.3f} | {values['exact_count']}/{values['n']} | {values['within_0_5_count']}/{values['n']} |")
    lines.extend(["", "## Scores by essay", "", "Criterion tuples are TR / CC / LR / GRA. Overall columns are derived, not separate examiner grades.", "", "| ID | Examiner criteria | Claude criteria | Criterion errors | Examiner mean → overall | Claude mean → overall |", "| --- | --- | --- | --- | --- | --- |"])
    for item in report["items"]:
        human, model, signed = item["examiner"], item["claude"], item["signed_errors_claude_minus_examiner"]
        human_tuple = " / ".join(f"{human[key]:g}" for key in CRITERIA)
        model_tuple = " / ".join(f"{model[key]:g}" for key in CRITERIA)
        error_tuple = " / ".join(f"{signed[key]:+g}" for key in CRITERIA)
        lines.append(f"| {item['review_id']} | {human_tuple} | {model_tuple} | {error_tuple} | {human['task2_mean_raw']:g} → {human['task2_overall_derived']:g} | {model['task2_mean_raw']:g} → {model['task2_overall_derived']:g} |")
    lines.extend(["", "## Cases to review", "", "Flagged when any criterion differs by at least 1.0 or Claude requests adjudication. Smaller differences may also merit review. Original labels remain unchanged.", ""])
    flagged = set(report["review_ids_flagged"])
    if not flagged:
        lines.append("No cases meet these automatic review triggers.")
    for item in report["items"]:
        if item["review_id"] not in flagged:
            continue
        lines.extend([f"### {item['review_id']}", ""])
        for criterion in item["criterion_discrepancies_at_least_1"]:
            lines.append(f"- {criterion}: Claude {item['claude'][criterion]:g}; examiner {item['examiner'][criterion]:g}; error {item['signed_errors_claude_minus_examiner'][criterion]:+g}.")
        lines.append(f"- Claude requests adjudication: {'yes' if item['model_needs_adjudication'] else 'no'}.")
        if item["model_uncertainty_note"]:
            lines.append(f"- Claude uncertainty: {cell(item['model_uncertainty_note'])}")
        lines.append(f"- Examiner uncertainty: {cell(item['examiner_uncertainty'])}")
        lines.append(f"- Examiner naturalness: {cell(item['examiner_naturalness'])}")
        lines.append("")
    lines.extend(["", "## Provenance", "", "Source paths and SHA-256 hashes are recorded in `claude_vs_examiner.json`. This report was computed offline after the scoring run completed; examiner data was not supplied to the scorer.", ""])
    return "\n".join(lines)


def compare(scoring_dir: Path, examiner_scores: Path) -> dict[str, Any]:
    labels = load_completed_labels(scoring_dir)
    examiner = json.loads(examiner_scores.read_text(encoding="utf-8"))
    report = build_report(labels, examiner)
    sources = [scoring_dir / "run_manifest.json", examiner_scores, Path(__file__)]
    sources.extend(scoring_dir / "labels" / f"{review_id}.json" for review_id in IDS)
    aggregate = scoring_dir / "provisional_scores.jsonl"
    if aggregate.exists():
        sources.append(aggregate)
    report["sources"] = [{"path": str(path.resolve()), "sha256": sha256_file(path)} for path in sources]
    atomic_write_json(scoring_dir / "claude_vs_examiner.json", report)
    atomic_write_text(scoring_dir / "claude_vs_examiner.md", render_markdown(report))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scoring-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--examiner-scores", type=Path, default=DEFAULT_EXAMINER)
    args = parser.parse_args()
    try:
        report = compare(args.scoring_dir, args.examiner_scores)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Comparison failed: {exc}\n")
    print(f"Compared {report['n']} essays; {len(report['review_ids_flagged'])} flagged for review.")
    print(args.scoring_dir / "claude_vs_examiner.md")


if __name__ == "__main__":
    main()
