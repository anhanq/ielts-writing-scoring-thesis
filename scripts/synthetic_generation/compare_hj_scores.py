#!/usr/bin/env python3
"""Compare a completed, blind H/J Claude run with original examiner scores.

Offline only. Examiner material is first read here, after scoring is complete.
All 30 unique essays are retained; the six reused CURRENT records are not added
a second time. Reports describe development agreement, not held-out accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import atomic_write_csv, atomic_write_json, atomic_write_text, sha256_file

BASE = ROOT / "experiments/scorer_calibration/hj_v1"
DEFAULT_SCORING = BASE / "scoring_run_01"
DEFAULT_PRIVATE = BASE / "private"
DEFAULT_OUTPUT = BASE / "comparison_run_01"
DEFAULT_EXAMINER_H = ROOT / "experiments/error_profile_pilot/v1/review_run_01/examiner_scores.json"
DEFAULT_EXAMINER_J = ROOT / "experiments/prompt_refinement_pilot/v1/review_run_01/examiner_scores.json"
CRITERIA = ("TR", "CC", "LR", "GRA")
IDS = tuple(f"S{i:03d}" for i in range(1, 31))
SOURCE_IDS = tuple(f"H{i:03d}" for i in range(1, 13)) + tuple(f"J{i:03d}" for i in range(1, 19))
SCORE_FIELDS = (*CRITERIA, "task2_mean_raw", "task2_overall_derived")
LIMITATIONS = (
    "This is a 30-essay exploratory development agreement check, not held-out scoring validation. No calibration/check split is claimed.",
    "The responses reuse a small number of development questions. Essays and the 120 criterion observations are not independent population samples.",
    "Examiner references are the user-submitted numeric Round A scores in the two source JSON files. Later review prose is not treated as regrading.",
    "Reviewer identity, rating date, tool assistance and blinding are unknown where the source metadata is null. The reference is not assumed to be error-free.",
    "The observed score range is narrow; agreement here does not establish reliable scoring at lower or higher bands, on real candidates, or on unseen prompts.",
    "Half-band criterion estimates and nearest-0.5 Task 2 rounding with ties upward are the study protocol. Overall values are derived from four equally weighted criteria, not separately supplied examiner grades.",
    "Signed error is Claude minus examiner. A review flag does not establish which judgment is correct; no score or essay is automatically changed or removed.",
    "If these results inform changes to the scoring prompt, check the revised prompt on additional examiner-scored essays not used for that adjustment before claiming generalisation.",
)


def strict_json(text: str) -> Any:
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"Non-finite JSON value: {value}")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid_constant)


def read_json(path: Path) -> Any:
    return strict_json(path.read_text(encoding="utf-8"))


def canonical_hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def band(value: Any, field: str) -> Decimal:
    if type(value) not in (int, float):
        raise ValueError(f"{field}: expected a numeric band")
    number = Decimal(str(value))
    if not number.is_finite() or not Decimal(0) <= number <= Decimal(9):
        raise ValueError(f"{field}: expected a finite band in [0, 9]")
    if number * 2 != (number * 2).to_integral_value():
        raise ValueError(f"{field}: expected a 0.5-step band")
    return number


def derived(scores: dict[str, Decimal]) -> tuple[Decimal, Decimal]:
    mean = sum(scores.values(), Decimal(0)) / 4
    rounded = (mean * 2).quantize(Decimal(1), rounding=ROUND_HALF_UP) / 2
    return mean, rounded


def metrics(errors: list[Decimal]) -> dict[str, int | float]:
    if not errors:
        raise ValueError("Cannot calculate agreement from an empty group")
    n = len(errors)
    exact = sum(error == 0 for error in errors)
    within = sum(abs(error) <= Decimal("0.5") for error in errors)
    return {
        "n": n,
        "mae": float(sum(map(abs, errors), Decimal(0)) / n),
        "bias_claude_minus_examiner": float(sum(errors, Decimal(0)) / n),
        "exact_count": exact,
        "exact_rate": exact / n,
        "within_0_5_count": within,
        "within_0_5_rate": within / n,
        "claude_higher_count": sum(error > 0 for error in errors),
        "claude_lower_count": sum(error < 0 for error in errors),
    }


def by_id(items: Any, expected: tuple[str, ...], source: str) -> dict[str, dict]:
    if not isinstance(items, list):
        raise ValueError(f"{source}: expected a list")
    result = {}
    for item in items:
        if not isinstance(item, dict) or item.get("review_id") not in expected:
            raise ValueError(f"{source}: unexpected or missing review_id")
        rid = item["review_id"]
        if rid in result:
            raise ValueError(f"{source}: duplicate review_id {rid}")
        result[rid] = item
    if set(result) != set(expected):
        raise ValueError(f"{source}: missing or extra records")
    return result


def criterion_rationale(human: dict, criterion: str) -> str | None:
    rationales = human.get("criterion_rationales")
    value = rationales.get(criterion) if isinstance(rationales, dict) else None
    if isinstance(value, str):
        return value
    for line in str(human.get("notes", "")).splitlines():
        if line.startswith(f"{criterion}:"):
            return line[len(criterion) + 1:].strip()
    return None


def summarise(rows: list[dict]) -> dict[str, dict]:
    result = {
        key: metrics([Decimal(str(row["signed_errors_claude_minus_examiner"][key])) for row in rows])
        for key in SCORE_FIELDS
    }
    result["pooled_components"] = metrics([
        Decimal(str(row["signed_errors_claude_minus_examiner"][criterion]))
        for row in rows for criterion in CRITERIA
    ])
    return result


def build_report(labels: list[dict], examiner_sources: dict[str, dict],
                 mapping: dict, neutral_inputs: list[dict]) -> dict:
    """Build a report without reading files or changing source labels."""
    model_items = by_id(labels, IDS, "Claude labels")
    neutral = by_id(neutral_inputs, IDS, "Neutral packet")
    links = by_id(mapping.get("items"), IDS, "Private mapping")
    source_ids = [link.get("source_review_id") for link in links.values()]
    if len(set(source_ids)) != 30 or set(source_ids) != set(SOURCE_IDS):
        raise ValueError("Mapping must link exactly once to each H001–H012 and J001–J018")
    humans = {}
    if set(examiner_sources) != {"H", "J"}:
        raise ValueError("Expected H and J examiner sources")
    for series, source in examiner_sources.items():
        if not isinstance(source, dict):
            raise ValueError(f"{series}: examiner source must be an object")
        humans.update(by_id(source.get("items"), tuple(rid for rid in SOURCE_IDS if rid[0] == series), f"{series} examiner"))
    fingerprints = set()
    rows = []
    for rid in IDS:
        item, link, text = model_items[rid], links[rid], neutral[rid]
        if set(text) != {"review_id", "prompt", "essay"} or any(
            not isinstance(text.get(key), str) or not text[key].strip() for key in ("prompt", "essay")
        ):
            raise ValueError(f"{rid}: unexpected neutral fields or empty question/essay")
        fingerprint = canonical_hash({"prompt": text["prompt"], "essay": text["essay"]})
        if fingerprint in fingerprints:
            raise ValueError("Duplicate question/essay pair would be counted twice")
        fingerprints.add(fingerprint)
        digest = canonical_hash(text)
        if link.get("neutral_input_sha256") != digest or item.get("neutral_input_sha256") != digest:
            raise ValueError(f"{rid}: model label/mapping/neutral input identity mismatch")
        source_id = link["source_review_id"]
        human = humans[source_id]
        if not isinstance(human.get("scores"), dict) or set(human["scores"]) != set(CRITERIA):
            raise ValueError(f"{source_id}: invalid examiner criteria")
        if not isinstance(item.get("criteria"), dict) or set(item["criteria"]) != set(CRITERIA):
            raise ValueError(f"{rid}: invalid Claude criteria")
        model_scores, human_scores = {}, {}
        for criterion in CRITERIA:
            entry = item["criteria"][criterion]
            if not isinstance(entry, dict):
                raise ValueError(f"{rid}: invalid {criterion} output")
            model_scores[criterion] = band(entry.get("band"), f"{rid} Claude {criterion}")
            human_scores[criterion] = band(human["scores"][criterion], f"{source_id} examiner {criterion}")
        model_mean, model_overall = derived(model_scores)
        human_mean, human_overall = derived(human_scores)
        for key, expected in (("task2_mean_raw", model_mean), ("task2_overall_provisional", model_overall)):
            value = item.get(key)
            if type(value) not in (int, float) or not Decimal(str(value)).is_finite() or Decimal(str(value)) != expected:
                raise ValueError(f"{rid}: inconsistent derived Claude {key}")
        if type(item.get("needs_adjudication")) is not bool or not isinstance(item.get("uncertainty_note"), str):
            raise ValueError(f"{rid}: invalid uncertainty fields")
        if item["needs_adjudication"] and not item["uncertainty_note"].strip():
            raise ValueError(f"{rid}: adjudication requires an uncertainty note")
        model_values = {**model_scores, "task2_mean_raw": model_mean, "task2_overall_derived": model_overall}
        human_values = {**human_scores, "task2_mean_raw": human_mean, "task2_overall_derived": human_overall}
        signed = {key: model_values[key] - human_values[key] for key in SCORE_FIELDS}
        discrepancies = [key for key in CRITERIA if abs(signed[key]) >= 1]
        rows.append({
            "review_id": rid,
            "source_review_id": source_id,
            "source_series": source_id[0],
            "source_prompt_id": link.get("source_prompt_id"),
            "neutral_input_sha256": digest,
            "claude": {key: float(value) for key, value in model_values.items()},
            "examiner": {key: float(value) for key, value in human_values.items()},
            "signed_errors_claude_minus_examiner": {key: float(value) for key, value in signed.items()},
            "criterion_discrepancies_at_least_1": discrepancies,
            "model_needs_adjudication": item["needs_adjudication"],
            "model_uncertainty_note": item["uncertainty_note"],
            "model_criterion_assessments": item["criteria"],
            "examiner_criterion_rationales": {key: criterion_rationale(human, key) for key in CRITERIA},
            "examiner_naturalness": human.get("naturalness"),
            "flagged_for_review": bool(discrepancies or item["needs_adjudication"]),
        })
    coverage = {}
    for key in SCORE_FIELDS:
        values = [row["examiner"][key] for row in rows]
        coverage[key] = {"minimum": min(values), "maximum": max(values),
                         "counts": {f"{value:g}": values.count(value) for value in sorted(set(values))}}
    return {
        "comparison_version": "hj_claude_examiner_agreement_v1",
        "status": "exploratory_agreement_pending_discrepancy_review",
        "n_unique_essays": len(rows),
        "n_criterion_observations": len(rows) * 4,
        "limitations": list(LIMITATIONS),
        "examiner_metadata": {series: {key: source.get(key) for key in (
            "label_source", "reviewer_id", "scored_at", "tool_assistance", "blinding_status"
        )} for series, source in examiner_sources.items()},
        "models_requested": sorted({str(item.get("model_requested", "unknown")) for item in labels}),
        "models_returned": sorted({str(item.get("model_returned", "unknown")) for item in labels}),
        "metrics": summarise(rows),
        "by_source_series": {series: summarise([row for row in rows if row["source_series"] == series]) for series in ("H", "J")},
        "examiner_score_coverage": coverage,
        "source_review_ids_flagged": [row["source_review_id"] for row in rows if row["flagged_for_review"]],
        "items": rows,
    }


def cell(value: Any) -> str:
    return str(value if value is not None else "Not supplied").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: dict) -> str:
    lines = ["# Claude–examiner agreement: H001–H012 and J001–J018", "",
             "Thirty unique essays; the six historical CURRENT copies are not counted again. Scoring used opaque S IDs. H/J identities and examiner material enter only this offline comparison.", "",
             "## Agreement", "",
             "Bias = Claude − examiner. The pooled row contains 120 criterion observations from 30 essays, not 120 independent essays.", "",
             "| Score | N | MAE | Bias | Exact | Within 0.5 |", "|---|---:|---:|---:|---:|---:|"]
    for key, values in report["metrics"].items():
        lines.append(f"| {key} | {values['n']} | {values['mae']:.3f} | {values['bias_claude_minus_examiner']:+.3f} | {values['exact_count']}/{values['n']} | {values['within_0_5_count']}/{values['n']} |")
    lines.extend(["", "## Descriptive agreement by source series", "", "These are development subsets, not independent validation splits or a method comparison.", "",
                  "| Series | Score | N | MAE | Bias | Within 0.5 |", "|---|---|---:|---:|---:|---:|"])
    for series, group in report["by_source_series"].items():
        for key in (*CRITERIA, "pooled_components"):
            values = group[key]
            lines.append(f"| {series} | {key} | {values['n']} | {values['mae']:.3f} | {values['bias_claude_minus_examiner']:+.3f} | {values['within_0_5_count']}/{values['n']} |")
    lines.extend(["", "## Examiner-score coverage", "", "| Score | Minimum | Maximum | Counts |", "|---|---:|---:|---|"])
    for key, coverage in report["examiner_score_coverage"].items():
        counts = "; ".join(f"{score}: {count}" for score, count in coverage["counts"].items())
        lines.append(f"| {key} | {coverage['minimum']:g} | {coverage['maximum']:g} | {counts} |")
    lines.extend(["", "## Scores by essay", "", "Criterion tuples are TR / CC / LR / GRA. Overall columns are derived under the study protocol.", "",
                  "| Source ID | Scoring ID | Examiner criteria | Claude criteria | Signed differences | Examiner mean → overall | Claude mean → overall | Review flag |",
                  "|---|---|---|---|---|---|---|---|"])
    for row in sorted(report["items"], key=lambda item: item["source_review_id"]):
        human, model, error = row["examiner"], row["claude"], row["signed_errors_claude_minus_examiner"]
        values = [" / ".join(f"{group[key]:g}" for key in CRITERIA) for group in (human, model)]
        errors = " / ".join(f"{error[key]:+g}" for key in CRITERIA)
        lines.append(f"| {row['source_review_id']} | {row['review_id']} | {values[0]} | {values[1]} | {errors} | {human['task2_mean_raw']:g} → {human['task2_overall_derived']:g} | {model['task2_mean_raw']:g} → {model['task2_overall_derived']:g} | {'Yes' if row['flagged_for_review'] else 'No'} |")
    lines.extend(["", "## Cases for discrepancy review", "", "A case is flagged if a criterion differs by at least 1.0 or Claude requests adjudication. Smaller differences can also matter. No universal pass/fail threshold is imposed.", ""])
    flagged = [row for row in report["items"] if row["flagged_for_review"]]
    if not flagged:
        lines.append("No cases meet the automatic review triggers.")
    for row in sorted(flagged, key=lambda item: item["source_review_id"]):
        lines.extend([f"### {row['source_review_id']} ({row['review_id']})", ""])
        for criterion in row["criterion_discrepancies_at_least_1"]:
            assessment = row["model_criterion_assessments"][criterion]
            lines.append(f"- {criterion}: examiner {row['examiner'][criterion]:g}; Claude {row['claude'][criterion]:g}; difference {row['signed_errors_claude_minus_examiner'][criterion]:+g}.")
            lines.append(f"- Claude rationale: {cell(assessment.get('rationale'))}")
            lines.append(f"- Claude evidence: {'; '.join(cell(q) for q in assessment.get('evidence', []))}")
            lines.append(f"- Examiner rationale: {cell(row['examiner_criterion_rationales'][criterion])}")
        lines.append(f"- Claude requests adjudication: {'Yes' if row['model_needs_adjudication'] else 'No'}.")
        if row["model_uncertainty_note"]:
            lines.append(f"- Claude uncertainty: {cell(row['model_uncertainty_note'])}")
        lines.append("")
    lines.extend(["", "## Interpretation limits", ""])
    lines.extend(f"- {note}" for note in report["limitations"])
    lines.extend(["", "## Provenance", "", "`claude_vs_examiner.json` records source paths and SHA-256 hashes. Original examiner scores, essays and model labels remain unchanged. No examiner material was included in scoring requests.", ""])
    return "\n".join(lines)


def csv_rows(report: dict) -> list[dict]:
    rows = []
    for item in sorted(report["items"], key=lambda row: row["source_review_id"]):
        row = {key: item[key] for key in ("source_review_id", "review_id", "source_series", "source_prompt_id")}
        for criterion in SCORE_FIELDS:
            row[f"examiner_{criterion}"] = item["examiner"][criterion]
            row[f"claude_{criterion}"] = item["claude"][criterion]
            row[f"difference_{criterion}"] = item["signed_errors_claude_minus_examiner"][criterion]
        row.update({"flagged_for_review": item["flagged_for_review"],
                    "criteria_gap_at_least_1": ";".join(item["criterion_discrepancies_at_least_1"]),
                    "model_needs_adjudication": item["model_needs_adjudication"],
                    "model_uncertainty_note": item["model_uncertainty_note"]})
        rows.append(row)
    return rows


def compare(scoring_dir: Path = DEFAULT_SCORING, private_dir: Path = DEFAULT_PRIVATE,
            out_dir: Path = DEFAULT_OUTPUT, examiner_h: Path = DEFAULT_EXAMINER_H,
            examiner_j: Path = DEFAULT_EXAMINER_J) -> dict:
    # Runtime import keeps all examiner access outside the scoring module.
    from scripts.synthetic_generation.score_hj_essays import load_completed_labels

    scoring, private, out = (Path(value).resolve() for value in (scoring_dir, private_dir, out_dir))
    if out.exists():
        raise ValueError("Comparison output exists; choose a new directory to preserve the prior report")
    protected = (scoring, private, Path(examiner_h).resolve().parent, Path(examiner_j).resolve().parent)
    if any(out.is_relative_to(path) or path.is_relative_to(out) for path in protected):
        raise ValueError("Comparison output must be separate from scoring/private/source directories")
    labels = load_completed_labels(scoring)
    manifest = read_json(scoring / "run_manifest.json")
    packet = project_path(manifest["config"]["packet_dir"])
    if out.is_relative_to(packet) or packet.is_relative_to(out):
        raise ValueError("Comparison output must be separate from the frozen scoring packet")
    provenance_path = private / "provenance.json"
    mapping_path = private / "scoring_id_mapping.json"
    provenance = read_json(provenance_path)
    if project_path(provenance["packet_dir"]) != packet:
        raise ValueError("Private provenance belongs to a different scoring packet")
    if sha256_file(mapping_path) != provenance["mapping_sha256"]:
        raise ValueError("Private source mapping changed")
    if sha256_file(packet / "review_packet_manifest.json") != provenance["packet_manifest_sha256"]:
        raise ValueError("Scoring packet manifest differs from preparation provenance")
    for source in provenance["source_files"]:
        if sha256_file(project_path(source["path"])) != source["sha256"]:
            raise ValueError(f"Prepared source changed: {source['path']}")
    neutral_path = packet / "scoring_inputs.jsonl"
    neutral = [strict_json(line) for line in neutral_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    mapping = read_json(mapping_path)
    neutral_by_id = by_id(neutral, IDS, "Neutral packet")
    originals = {}
    for link in mapping["items"]:
        original_path = project_path(link["source_run"]) / "scoring_inputs.jsonl"
        if original_path not in originals:
            rows = [strict_json(line) for line in original_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            originals[original_path] = {row["review_id"]: row for row in rows}
            if len(originals[original_path]) != len(rows):
                raise ValueError("Duplicate historical source review ID")
        original = originals[original_path].get(link["source_review_id"])
        expected = neutral_by_id[link["review_id"]]
        if not original or any(original.get(key) != expected[key] for key in ("prompt", "essay")):
            raise ValueError("Private mapping does not match the original H/J question and essay")
    source_paths = {"H": Path(examiner_h).resolve(), "J": Path(examiner_j).resolve()}
    examiner_hashes = {series: sha256_file(path) for series, path in source_paths.items()}
    sources = {series: read_json(path) for series, path in source_paths.items()}
    report = build_report(labels, sources, mapping, neutral)
    if any(sha256_file(path) != examiner_hashes[series] for series, path in source_paths.items()):
        raise ValueError("Examiner source changed during comparison")
    if sha256_file(mapping_path) != provenance["mapping_sha256"]:
        raise ValueError("Private mapping changed during comparison")
    hashed_paths = [scoring / "run_manifest.json", scoring / "provisional_scores.jsonl",
                    packet / "review_packet_manifest.json", neutral_path,
                    provenance_path, mapping_path, *source_paths.values(), Path(__file__)]
    report["sources"] = [{"path": str(path), "sha256": sha256_file(path)} for path in hashed_paths]
    out.mkdir(parents=True, exist_ok=False)
    atomic_write_json(out / "claude_vs_examiner.json", report)
    atomic_write_text(out / "claude_vs_examiner.md", render_markdown(report))
    rows = csv_rows(report)
    atomic_write_csv(out / "claude_vs_examiner.csv", rows, list(rows[0]))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scoring-dir", type=Path, default=DEFAULT_SCORING)
    parser.add_argument("--private-dir", type=Path, default=DEFAULT_PRIVATE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--examiner-h", type=Path, default=DEFAULT_EXAMINER_H)
    parser.add_argument("--examiner-j", type=Path, default=DEFAULT_EXAMINER_J)
    args = parser.parse_args()
    try:
        report = compare(args.scoring_dir, args.private_dir, args.out_dir, args.examiner_h, args.examiner_j)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Comparison failed: {exc}\n")
    print(f"Compared {report['n_unique_essays']} unique essays; {len(report['source_review_ids_flagged'])} flagged for review.")
    print(args.out_dir / "claude_vs_examiner.md")


if __name__ == "__main__":
    main()
