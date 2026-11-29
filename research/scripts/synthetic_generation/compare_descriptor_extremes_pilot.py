#!/usr/bin/env python3
"""Offline TN14 anchor-wise assessment after all 30 blind records are complete."""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file
from scripts.synthetic_generation import generate_descriptor_extremes_pilot as pilot

CRITERIA = ("TR", "CC", "LR", "GRA")
NATURALNESS = ("Natural", "Fairly natural", "Slightly forced", "Clearly forced")


def validate_scores(scores: dict, expected_ids: set[str]) -> None:
    for key in ("reviewer_id", "assessment_date", "prior_exposure", "assistance"):
        if not isinstance(scores.get(key), str) or not scores[key].strip():
            raise ValueError(f"Record actual reviewer metadata, including explicit none: {key}")
    if scores.get("locked_before_target_disclosure") is not True:
        raise ValueError("All judgments must be finalized before mapping disclosure")
    rows = scores.get("items", [])
    if len(rows) != 30 or {r["review_id"] for r in rows} != expected_ids:
        raise ValueError("Exactly X001–X030 required; preserve and resolve missing/unrateable cases, do not exclude them")
    for row in rows:
        for key in (*CRITERIA, "overall_submitted"):
            value = row.get(key)
            if key == "overall_submitted" and value is None:
                continue
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not 0 <= value <= 9
                    or value * 2 != int(value * 2)):
                raise ValueError(f"Invalid/unresolved score: {row['review_id']} {key}; do not impute")
        if row.get("naturalness") not in NATURALNESS:
            raise ValueError(f"Unresolved naturalness: {row['review_id']}; explicit adjudication needed, no automatic category")
        for evidence in (row.get("naturalness_evidence"),
                         *(row.get("criterion_evidence", {}).get(k) for k in CRITERIA)):
            if not isinstance(evidence, str) or not evidence.strip():
                raise ValueError("Criterion and naturalness evidence required for every response")


def study_rounded_band(value: float) -> float:
    return float((Decimal(str(value)) * 2).quantize(Decimal("1"), rounding=ROUND_HALF_UP) / 2)


def aggregate(rows: list[dict]) -> dict:
    reported = [r for r in rows if r["overall_submitted"] is not None]
    return {"n": len(rows), "mean_observed_component_mean": mean(r["raw_component_mean"] for r in rows),
        "raw_mean_mae_to_anchor": mean(r["absolute_gap_to_anchor"] for r in rows),
        "raw_mean_signed_gap_to_anchor": mean(r["signed_gap_to_anchor"] for r in rows),
        "mean_component_absolute_distance": mean(r["component_absolute_distance"] for r in rows),
        "within_half_band": sum(r["absolute_gap_to_anchor"] <= 0.5 for r in rows),
        "rounded_study_band_mae": mean(abs(r["study_rounded_task2_band"] - r["desired_overall_band"]) for r in rows),
        "mean_component_scores": {k: mean(r["component_scores"][k] for r in rows) for k in CRITERIA},
        "component_signed_gaps": {k: mean(r["component_scores"][k] - r["desired_overall_band"] for r in rows) for k in CRITERIA},
        "naturalness": dict(Counter(r["naturalness"] for r in rows)),
        "natural_or_fairly_natural": sum(r["naturalness"] in NATURALNESS[:2] for r in rows),
        "regex_word_range": [min(r["word_count"] for r in rows), max(r["word_count"] for r in rows)],
        "mean_regex_words": mean(r["word_count"] for r in rows),
        "paragraph_range": [min(r["paragraphs"] for r in rows), max(r["paragraphs"] for r in rows)],
        "at_most_20_words": sum(r["word_count"] <= 20 for r in rows),
        "below_250_words": sum(r["word_count"] < 250 for r in rows),
        "examiner_overall_coverage": len(reported),
        "examiner_overall_mae": mean(abs(r["overall_submitted"] - r["desired_overall_band"]) for r in reported) if reported else None}


def compute_metrics(bundle: dict, scores: dict, candidates: list[dict]) -> dict:
    validate_scores(scores, {a["review_id"] for a in bundle["assignment"]})
    jobs = {j["item_id"]: j for j in bundle["jobs"]}
    outputs = {x["item_id"]: x for x in candidates}
    if len(candidates) != 30 or set(outputs) != set(jobs):
        raise ValueError("All 30 generated outputs required, without duplicates or quality-based exclusions")
    submitted = {r["review_id"]: r for r in scores["items"]}
    rows = []
    for assignment in bundle["assignment"]:
        job, s, out = jobs[assignment["item_id"]], submitted[assignment["review_id"]], outputs[assignment["item_id"]]
        y, anchor = mean(s[k] for k in CRITERIA), job["desired_overall_band"]
        import re
        paragraphs = len([p for p in re.split(r"\n\s*\n", out["essay"]) if p.strip()])
        rows.append({**assignment, **{k: job[k] for k in pilot.JOB_FIELDS},
            "component_scores": {k: s[k] for k in CRITERIA}, "raw_component_mean": y,
            "study_rounded_task2_band": study_rounded_band(y),
            "overall_submitted": s.get("overall_submitted"), "naturalness": s["naturalness"],
            "signed_gap_to_anchor": y - anchor, "absolute_gap_to_anchor": abs(y - anchor),
            "component_absolute_distance": mean(abs(s[k] - anchor) for k in CRITERIA),
            "word_count": out["word_count"], "whitespace_word_count": out["whitespace_word_count"], "paragraphs": paragraphs})
    anchors = {str(b): aggregate([r for r in rows if r["desired_overall_band"] == b]) for b in pilot.BANDS}
    rule = bundle["documents"]["design.json"]["screening"]
    for band, values in anchors.items():
        score = (values["within_half_band"] >= rule["within_half_band_at_least"]
                 and values["mean_component_absolute_distance"] <= rule["mean_component_absolute_distance_at_most"])
        natural = (values["natural_or_fairly_natural"] >= rule["natural_or_fairly_at_least"]
                   and values["naturalness"].get("Clearly forced", 0) <= rule["clearly_forced_max"])
        values["exploratory_score_screen_met"], values["naturalness_guard_met"] = score, natural
        values["exploratory_anchor_screen_met"] = score and natural
    separation = []
    for low, high in ((2, 3), (3, 4), (8, 9)):
        separation.append({"lower_anchor": low, "upper_anchor": high,
            "mean_observed_gap": anchors[str(high)]["mean_observed_component_mean"] - anchors[str(low)]["mean_observed_component_mean"],
            "designed_gap": high - low})
    return {"experiment_id": "TN14", "primary_outcome": "Unrounded component-mean MAE by private integer anchor",
        "assessor_metadata": {k: scores.get(k) for k in ("reviewer_id", "assessment_date", "prior_exposure", "assistance", "locked_before_target_disclosure", "locked_at")},
        "anchors": anchors, "pooled_descriptive_only": aggregate(rows),
        "regions": {"low_2_4": aggregate([r for r in rows if r["desired_overall_band"] <= 4]),
                    "high_8_9": aggregate([r for r in rows if r["desired_overall_band"] >= 8])},
        "question_anchor_cells": [{"pair_id": pair, **aggregate([r for r in rows if r["pair_id"] == pair])} for pair in sorted(bundle["cards"])],
        "neighboring_anchor_separation": separation, "rows": rows,
        "all_anchor_screens_met": all(v["exploratory_anchor_screen_met"] for v in anchors.values()),
        "limitations": ["One designed profile and six responses per anchor; three new topics and one generator setting.",
            "Researcher capability wording and response-form guidance form a new package, not an isolated descriptor or length effect.",
            "Low/high form guidance differs; length observations are descriptive and may confound apparent proficiency control.",
            "No complete empirical 17-feature vector, concurrent baseline, intrinsic-model-cause test or full-spectrum validation.",
            "Scores are independent judgments; private anchors and possible adjacent scores are not training labels."]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=pilot.CONFIG)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    bundle = pilot.load_bundle(args.config)
    run = args.run_dir or pilot.project_path(bundle["config"]["recommended_run_dir"])
    manifest = pilot.read_json(run / "run_manifest.json")
    pilot.verify_run(run, manifest, bundle)
    if any(i["status"] != pilot.gen.CANDIDATE for i in manifest["items"].values()):
        raise ValueError("All 30 candidates required before comparison")
    import json
    outputs = [json.loads(line) for line in (run / "synthetic_candidates.jsonl").read_text().splitlines()]
    metrics = compute_metrics(bundle, pilot.read_json(args.scores), outputs)
    metrics["provenance"] = {"scores_sha256": sha256_file(args.scores),
        "run_manifest_sha256": sha256_file(run / "run_manifest.json"),
        "analysis_script_sha256": sha256_file(Path(__file__)), "api_calls": 0}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output_dir / "comparison_metrics.json", metrics)
    lines = ["# TN14 descriptor-derived extremes: results", "",
        "Primary measure is the unrounded four-component mean's distance to the private anchor. Component distance and naturalness remain separate.", "",
        "| Anchor | n | Observed mean | Goal MAE | Component distance | Within ±0.5 | Natural / Fairly / Slightly / Clearly | Words | Screen |",
        "|---|---:|---:|---:|---:|---:|---|---|---|"]
    for band, v in metrics["anchors"].items():
        cats = " / ".join(str(v["naturalness"].get(c, 0)) for c in NATURALNESS)
        lines.append(f"| {band} | {v['n']} | {v['mean_observed_component_mean']:.4f} | {v['raw_mean_mae_to_anchor']:.4f} | {v['mean_component_absolute_distance']:.4f} | {v['within_half_band']}/6 | {cats} | {v['regex_word_range'][0]}–{v['regex_word_range'][1]} | {v['exploratory_anchor_screen_met']} |")
    lines += ["", "## Observed component means", "", "| Anchor | TR | CC | LR | GRA |", "|---|---:|---:|---:|---:|"]
    for band, v in metrics["anchors"].items():
        lines.append("| " + band + " | " + " | ".join(f"{v['mean_component_scores'][k]:.4f}" for k in CRITERIA) + " |")
    lines += ["", "## Interpretation limits", "", "A passing per-anchor screen is a provisional qualification signal, not a guarantee of target accuracy, production yield, full-spectrum coverage or student-model benefit. Word count/paragraph differences are realization choices and possible confounds. Inspect all per-response and per-question values; do not select a pooled average that hides a failed extreme. Optional examiner overall remains separate. No model calls or new judgments were made by comparison.", ""]
    atomic_write_text(args.output_dir / "comparison_EN.md", "\n".join(lines))
    print("TN14 anchor-wise comparison saved offline; labels/run unchanged; API calls: 0")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Comparison stopped: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
