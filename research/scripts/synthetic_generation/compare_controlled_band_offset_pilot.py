#!/usr/bin/env python3
"""Offline TN13 comparison; 36 finalized blind ratings are required."""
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
from scripts.synthetic_generation import generate_controlled_band_offset_pilot as pilot

CRITERIA = ("TR", "CC", "LR", "GRA")
NATURALNESS = ("Natural", "Fairly natural", "Slightly forced", "Clearly forced")
CONTRASTS = (("OFFSET_MINUS_05", "DIRECT"), ("OFFSET_MINUS_05", "PROFILE_ONLY"),
             ("DIRECT", "PROFILE_ONLY"))


def validate_scores(scores: dict, expected_ids: set[str]) -> None:
    for key in ("reviewer_id", "assessment_date", "prior_exposure", "assistance"):
        if not isinstance(scores.get(key), str) or not scores[key].strip():
            raise ValueError(f"Record actual reviewer metadata, including explicit none: {key}")
    if scores.get("locked_before_target_disclosure") is not True:
        raise ValueError("Finalization before per-essay mapping disclosure must be confirmed")
    rows = scores.get("items", [])
    if len(rows) != 36 or {x["review_id"] for x in rows} != expected_ids:
        raise ValueError("Exactly W001–W036 without duplicates are required")
    for row in rows:
        for key in (*CRITERIA, "overall_submitted"):
            value = row.get(key)
            if key == "overall_submitted" and value is None:
                continue
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not 0 <= value <= 9
                    or value * 2 != int(value * 2)):
                raise ValueError(f"Invalid half-band score: {row['review_id']} {key}")
        if row.get("naturalness") not in NATURALNESS:
            raise ValueError("Every response requires a naturalness category")
        for value in (row.get("naturalness_evidence"),
                      *(row.get("criterion_evidence", {}).get(k) for k in CRITERIA)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Criterion and naturalness evidence are required")


def study_rounded_band(value: float) -> float:
    return float((Decimal(str(value)) * 2).quantize(Decimal("1"), rounding=ROUND_HALF_UP) / 2)


def aggregate(rows: list[dict]) -> dict:
    numerical = [r for r in rows if r["requested_overall_band"] is not None]
    reported = [r for r in rows if r["overall_submitted"] is not None]
    return {"n": len(rows),
        "mean_observed_component_mean": mean(r["raw_component_mean"] for r in rows),
        "raw_mean_mae_to_desired": mean(r["absolute_gap_to_desired"] for r in rows),
        "raw_mean_signed_gap_to_desired": mean(r["signed_gap_to_desired"] for r in rows),
        "numerical_request_coverage": len(numerical),
        "raw_mean_mae_to_request": mean(abs(r["signed_gap_to_request"]) for r in numerical) if numerical else None,
        "raw_mean_signed_gap_to_request": mean(r["signed_gap_to_request"] for r in numerical) if numerical else None,
        "rounded_study_band_mae_to_desired": mean(abs(r["study_rounded_task2_band"] - r["desired_overall_band"]) for r in rows),
        "within_half_band_of_desired": sum(abs(r["signed_gap_to_desired"]) <= 0.5 for r in rows),
        "examiner_overall_coverage": len(reported),
        "examiner_overall_mae_to_desired": mean(abs(r["overall_submitted"] - r["desired_overall_band"]) for r in reported) if reported else None,
        "mean_component_scores": {k: mean(r["component_scores"][k] for r in rows) for k in CRITERIA},
        "source_component_mae": {kind: mean(r[f"{kind}_component_mae"] for r in rows) for kind in ("stored", "fresh")},
        "naturalness": dict(Counter(r["naturalness"] for r in rows)),
        "natural_or_fairly_natural": sum(r["naturalness"] in NATURALNESS[:2] for r in rows)}


def compute_metrics(bundle: dict, scores: dict) -> dict:
    validate_scores(scores, {a["review_id"] for a in bundle["assignment"]})
    submitted = {x["review_id"]: x for x in scores["items"]}
    jobs = {x["item_id"]: x for x in bundle["jobs"]}
    rows = []
    for assignment in bundle["assignment"]:
        s = submitted[assignment["review_id"]]
        job = jobs[assignment["item_id"]]
        card = bundle["cards"][job["pair_id"]]
        y = mean(s[k] for k in CRITERIA)
        goal, request = job["desired_overall_band"], job["requested_overall_band"]
        row = {**assignment, **{k: job[k] for k in pilot.JOB_FIELDS},
               "component_scores": {k: s[k] for k in CRITERIA}, "raw_component_mean": y,
               "study_rounded_task2_band": study_rounded_band(y),
               "overall_submitted": s.get("overall_submitted"), "naturalness": s["naturalness"],
               "signed_gap_to_desired": y - goal, "absolute_gap_to_desired": abs(y - goal),
               "signed_gap_to_request": y - request if request is not None else None}
        for kind in ("stored", "fresh"):
            reference = card[f"{kind}_component_reference"]
            row[f"{kind}_source_reference"] = reference
            row[f"{kind}_component_mae"] = mean(abs(s[k] - reference[k]) for k in CRITERIA)
        rows.append(row)
    arms = {arm: aggregate([r for r in rows if r["condition"] == arm]) for arm in pilot.ARMS}
    blocks = []
    for pair in sorted(bundle["cards"]):
        cell = [r for r in rows if r["pair_id"] == pair]
        blocks.append({"pair_id": pair, "prompt_id": cell[0]["prompt_id"],
            "desired_overall_band": cell[0]["desired_overall_band"],
            "arms": {arm: aggregate([r for r in cell if r["condition"] == arm]) for arm in pilot.ARMS}})
    contrasts = {}
    rule = bundle["documents"]["design.json"]["screening"]
    for treatment, comparator in CONTRASTS:
        card_effects = [{"pair_id": b["pair_id"], "mae_delta_treatment_minus_comparator":
            b["arms"][treatment]["raw_mean_mae_to_desired"] - b["arms"][comparator]["raw_mean_mae_to_desired"]}
            for b in blocks]
        draw_effects = []
        for b in blocks:
            for draw in (1, 2):
                by_arm = {r["condition"]: r for r in rows if r["pair_id"] == b["pair_id"] and r["draw"] == draw}
                a, c = by_arm[treatment], by_arm[comparator]
                draw_effects.append({"pair_id": b["pair_id"], "draw": draw,
                    "treatment_review_id": a["review_id"], "comparator_review_id": c["review_id"],
                    "mae_delta_treatment_minus_comparator": a["absolute_gap_to_desired"] - c["absolute_gap_to_desired"],
                    "score_delta_treatment_minus_comparator": a["raw_component_mean"] - c["raw_component_mean"]})
        improvement = arms[comparator]["raw_mean_mae_to_desired"] - arms[treatment]["raw_mean_mae_to_desired"]
        improved_cards = sum(x["mae_delta_treatment_minus_comparator"] < 0 for x in card_effects)
        contrasts[f"{treatment}_vs_{comparator}"] = {"mae_reduction": improvement,
            "improved_card_means": improved_cards, "card_effects": card_effects,
            "draw_effects": draw_effects, "score_screen_met": improvement >= rule["mae_reduction_at_least"]
                and improved_cards >= rule["improved_card_means_at_least"]}
    offset = arms["OFFSET_MINUS_05"]
    guard = (offset["natural_or_fairly_natural"] >= rule["natural_or_fairly_at_least"]
             and offset["naturalness"].get("Clearly forced", 0) <= rule["clearly_forced_max"]
             and all(offset["natural_or_fairly_natural"] >= arms[a]["natural_or_fairly_natural"]
                     for a in ("PROFILE_ONLY", "DIRECT")))
    score_pass = all(contrasts[f"OFFSET_MINUS_05_vs_{a}"]["score_screen_met"] for a in ("DIRECT", "PROFILE_ONLY"))
    return {"experiment_id": "TN13", "primary_outcome": "Unrounded component-mean MAE to study-selected desired goal",
        "assessor_metadata": {k: scores.get(k) for k in ("reviewer_id", "assessment_date", "prior_exposure", "assistance", "locked_before_target_disclosure", "locked_at")},
        "arms": arms, "blocks": blocks, "contrasts": contrasts, "rows": rows,
        "by_desired_band_and_coupled_profile": {str(t): {a: aggregate([r for r in rows if r["condition"] == a and r["desired_overall_band"] == t]) for a in pilot.ARMS} for t in (5.5, 6.0)},
        "go_forward_signal": {"both_score_contrasts_met": score_pass, "naturalness_guard_met": guard,
            "exploratory_screen_met": score_pass and guard,
            "meaning": "Signal for independent qualification, not mass-generation authorization."},
        "limitations": ["Three reused TN12 questions, two coupled profiles/goals, two independent draws per cell.",
            "No concurrent band-only arms; no offset-by-control interaction or intrinsic-model mechanism is identified.",
            "Source-reference component MAE is a secondary transfer diagnostic, not primary overall-goal MAE.",
            "PROFILE_ONLY has no numerical request: request residuals are null, not zero.",
            "Primary judgments remain locked; adjacent alternatives are not substituted."]}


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
    if any(x["status"] != pilot.gen.CANDIDATE for x in manifest["items"].values()):
        raise ValueError("All 36 generated candidates are required")
    metrics = compute_metrics(bundle, pilot.read_json(args.scores))
    metrics["provenance"] = {"scores_sha256": sha256_file(args.scores),
        "run_manifest_sha256": sha256_file(run / "run_manifest.json"),
        "analysis_script_sha256": sha256_file(Path(__file__)), "api_calls": 0}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output_dir / "comparison_metrics.json", metrics)
    text = ["# TN13 controlled-offset pilot results", "",
        "Primary outcome: unrounded four-component mean MAE to the study-selected desired band. Optional examiner overall remains separate.", "",
        "| Arm | n | Goal MAE | Signed goal gap | Signed request gap | Within ±0.5 | Natural / Fairly / Slightly / Clearly |",
        "|---|---:|---:|---:|---:|---:|---|"]
    for arm, values in metrics["arms"].items():
        residual = values["raw_mean_signed_gap_to_request"]
        request_text = "N/A" if residual is None else f"{residual:.3f}"
        cats = " / ".join(str(values["naturalness"].get(c, 0)) for c in NATURALNESS)
        text.append(f"| {arm} | {values['n']} | {values['raw_mean_mae_to_desired']:.3f} | {values['raw_mean_signed_gap_to_desired']:.3f} | {request_text} | {values['within_half_band_of_desired']}/{values['n']} | {cats} |")
    text += ["", "| Contrast | MAE reduction | Improved cards / 6 | Score screen met |", "|---|---:|---:|---|"]
    for name, values in metrics["contrasts"].items():
        text.append(f"| {name} | {values['mae_reduction']:.3f} | {values['improved_card_means']} | {values['score_screen_met']} |")
    text += ["", "## Card means across both draws", "", "| Card | PROFILE_ONLY goal MAE | DIRECT goal MAE | OFFSET goal MAE |", "|---|---:|---:|---:|"]
    for block in metrics["blocks"]:
        values = " | ".join(f"{block['arms'][a]['raw_mean_mae_to_desired']:.3f}" for a in pilot.ARMS)
        text.append(f"| {block['pair_id']} | {values} |")
    text += ["", "## Secondary source-reference diagnostics", "", "| Arm | Stored component MAE | Fresh component MAE |", "|---|---:|---:|"]
    for arm, values in metrics["arms"].items():
        text.append(f"| {arm} | {values['source_component_mae']['stored']:.3f} | {values['source_component_mae']['fresh']:.3f} |")
    text += ["", f"Exploratory combined screen: **{metrics['go_forward_signal']['exploratory_screen_met']}**. Both score contrasts and the naturalness guard are required.", "",
        "No generation/scoring calls were made for this comparison. Targets were not used as labels. Three reused topics and one small prompt-family study do not establish a universal calibration rule, an intrinsic LLM cause or readiness for mass generation.", ""]
    atomic_write_text(args.output_dir / "comparison_EN.md", "\n".join(text))
    print("TN13 comparison saved offline; judgments/run unchanged; API calls: 0")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Comparison stopped: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
