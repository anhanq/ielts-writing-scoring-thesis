#!/usr/bin/env python3
"""Offline TN12 comparison after all twelve blinded examiner reviews are locked."""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file
from scripts.synthetic_generation import generate_band_offset_pilot as pilot

CRITERIA = ("TR", "CC", "LR", "GRA")
NATURALNESS = ("Natural", "Fairly natural", "Slightly forced", "Clearly forced")


def validate_scores(scores: dict, expected_ids: set[str]) -> None:
    for key in ("reviewer_id", "assessment_date", "prior_exposure", "assistance"):
        if not isinstance(scores.get(key), str) or not scores[key].strip():
            raise ValueError(f"Record actual reviewer metadata, explicitly including none where appropriate: {key}")
    if scores.get("locked_before_target_disclosure") is not True:
        raise ValueError("Blind review finalization before disclosure must be confirmed")
    rows = scores.get("items", [])
    if len(rows) != 12 or {r["review_id"] for r in rows} != expected_ids:
        raise ValueError("Exactly V001–V012 are required, without duplicates")
    for row in rows:
        for key in (*CRITERIA, "overall_submitted"):
            v = row.get(key)
            if key == "overall_submitted" and v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 9 or v * 2 != int(v * 2):
                raise ValueError(f"Invalid half-band score: {row['review_id']} {key}")
        if row.get("naturalness") not in NATURALNESS:
            raise ValueError("Every essay needs a valid naturalness category")
        if not isinstance(row.get("naturalness_evidence"), str) or not row["naturalness_evidence"].strip():
            raise ValueError("Naturalness evidence is required")
        for key in CRITERIA:
            ev = row.get("criterion_evidence", {}).get(key)
            if not isinstance(ev, str) or not ev.strip():
                raise ValueError(f"Criterion evidence missing: {row['review_id']} {key}")


def study_rounded_band(raw_mean: float) -> float:
    return float((Decimal(str(raw_mean)) * 2).quantize(Decimal("1"), rounding=ROUND_HALF_UP) / 2)


def compute_metrics(bundle: dict, scores: dict) -> dict:
    assignments = bundle["assignment"]
    validate_scores(scores, {r["review_id"] for r in assignments})
    jobs = {j["item_id"]: j for j in bundle["jobs"]}
    submitted = {r["review_id"]: r for r in scores["items"]}
    rows = []
    for assignment in assignments:
        s = submitted[assignment["review_id"]]
        job = jobs[assignment["item_id"]]
        y = mean(s[k] for k in CRITERIA)
        goal, request = job["desired_overall_band"], job["requested_overall_band"]
        rows.append({**assignment, **{k: job[k] for k in ("pair_id", "prompt_id", "condition",
            "desired_overall_band", "requested_overall_band", "offset")},
            "component_scores": {k: s[k] for k in CRITERIA}, "raw_component_mean": y,
            "study_rounded_task2_band": study_rounded_band(y),
            "overall_submitted": s.get("overall_submitted"), "naturalness": s["naturalness"],
            "signed_gap_to_desired": y - goal, "absolute_gap_to_desired": abs(y - goal),
            "signed_gap_to_request": y - request, "absolute_gap_to_request": abs(y - request)})

    def aggregate(rs):
        reported = [x for x in rs if x["overall_submitted"] is not None]
        return {"n": len(rs),
            "raw_mean_mae_to_desired": mean(x["absolute_gap_to_desired"] for x in rs),
            "raw_mean_signed_gap_to_desired": mean(x["signed_gap_to_desired"] for x in rs),
            "raw_mean_mae_to_request": mean(x["absolute_gap_to_request"] for x in rs),
            "raw_mean_signed_gap_to_request": mean(x["signed_gap_to_request"] for x in rs),
            "rounded_study_band_mae_to_desired": mean(abs(x["study_rounded_task2_band"] - x["desired_overall_band"]) for x in rs),
            "examiner_overall_coverage": len(reported),
            "examiner_overall_mae_to_desired": mean(abs(x["overall_submitted"] - x["desired_overall_band"]) for x in reported) if reported else None,
            "mean_component_scores": {k: mean(x["component_scores"][k] for x in rs) for k in CRITERIA},
            "component_signed_gaps_to_scalar_desired_not_component_targets": {
                k: mean(x["component_scores"][k] - x["desired_overall_band"] for x in rs) for k in CRITERIA},
            "naturalness": dict(Counter(x["naturalness"] for x in rs)),
            "natural_or_fairly_natural": sum(x["naturalness"] in NATURALNESS[:2] for x in rs)}

    arms = {arm: aggregate([r for r in rows if r["condition"] == arm]) for arm in pilot.ARMS}
    pairs = []
    for pair in sorted({r["pair_id"] for r in rows}):
        by_arm = {x["condition"]: x for x in rows if x["pair_id"] == pair}
        direct, offset = (by_arm[k] for k in pilot.ARMS)
        pairs.append({"pair_id": pair, "prompt_id": direct["prompt_id"],
            "desired_overall_band": direct["desired_overall_band"],
            "direct_review_id": direct["review_id"], "offset_review_id": offset["review_id"],
            "direct_absolute_gap": direct["absolute_gap_to_desired"],
            "offset_absolute_gap": offset["absolute_gap_to_desired"],
            "mae_delta_offset_minus_direct": offset["absolute_gap_to_desired"] - direct["absolute_gap_to_desired"],
            "raw_score_delta_offset_minus_direct": offset["raw_component_mean"] - direct["raw_component_mean"]})
    direct, offset = (arms[k] for k in pilot.ARMS)
    reduction = direct["raw_mean_mae_to_desired"] - offset["raw_mean_mae_to_desired"]
    improved = sum(p["mae_delta_offset_minus_direct"] < 0 for p in pairs)
    rule = bundle["documents"]["design.json"]["go_forward_signal"]
    guard = (offset["natural_or_fairly_natural"] >= direct["natural_or_fairly_natural"]
             and offset["naturalness"].get("Clearly forced", 0) == 0)
    return {"experiment_id": "TN12", "primary_outcome": "Unrounded component-mean MAE to desired overall band",
        "assessor_metadata": {k: scores.get(k) for k in ("reviewer_id", "assessment_date",
            "prior_exposure", "assistance", "locked_before_target_disclosure", "locked_at")},
        "arms": arms, "pairs": pairs, "rows": rows,
        "by_desired_band": {str(t): {arm: aggregate([x for x in rows if x["condition"] == arm
            and x["desired_overall_band"] == t]) for arm in pilot.ARMS} for t in (5.5, 6.0)},
        "go_forward_signal": {"mae_reduction": reduction, "improved_blocks": improved,
            "naturalness_guard_met": guard, "screening_rule_met": reduction >= rule["mae_reduction_at_least"]
                and improved >= rule["improved_blocks_at_least"] and guard,
            "meaning": "Exploratory signal for independent confirmation, not production authorization or proof of a model cause."},
        "limitations": ["Three questions and one draw per cell; no significance/equivalence claim.",
            "Same requested 5.5 appears in independent jobs with different private goals; results are not reused or deduplicated.",
            "No 17-feature or component-score vector was requested. Component gaps to the scalar goal are diagnostics, not component-target MAE.",
            "Study-rounded Task 2 band is a derived study measure, not the four-skill IELTS overall or a substituted examiner judgment."]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=pilot.CONFIG)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    bundle = pilot.load_bundle(args.config)
    run = args.run_dir or pilot.project_path(bundle["config"]["recommended_run_dir"])
    manifest = pilot.read_json(run / "run_manifest.json")
    pilot.verify_run(run, manifest, bundle)
    if any(x["status"] != pilot.gen.CANDIDATE for x in manifest["items"].values()):
        raise ValueError("All twelve generated candidates are required")
    data = compute_metrics(bundle, pilot.read_json(args.scores))
    data["provenance"] = {"scores_sha256": sha256_file(args.scores),
        "run_manifest_sha256": sha256_file(run / "run_manifest.json"),
        "analysis_script_sha256": sha256_file(Path(__file__)), "api_calls": 0}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output_dir / "comparison_metrics.json", data)
    text = "# TN12 band-offset pilot results\n\n"
    text += "All judgments were supplied by the recorded examiner; desired/requested bands were not used as labels.\n\n"
    text += "| Arm | Raw-mean MAE to goal | Raw signed gap to goal | Raw signed gap to request | Natural / Fairly / Slightly / Clearly |\n|---|---:|---:|---:|---|\n"
    for arm, v in data["arms"].items():
        cats = " / ".join(str(v["naturalness"].get(c, 0)) for c in NATURALNESS)
        text += f"| {arm} | {v['raw_mean_mae_to_desired']:.3f} | {v['raw_mean_signed_gap_to_desired']:.3f} | {v['raw_mean_signed_gap_to_request']:.3f} | {cats} |\n"
    text += "\n| Pair | Desired band | Direct absolute gap | Offset absolute gap | Offset − direct |\n|---|---:|---:|---:|---:|\n"
    for p in data["pairs"]:
        text += f"| {p['pair_id']} | {p['desired_overall_band']:.1f} | {p['direct_absolute_gap']:.3f} | {p['offset_absolute_gap']:.3f} | {p['mae_delta_offset_minus_direct']:.3f} |\n"
    signal = data["go_forward_signal"]
    text += (f"\nMAE reduction: {signal['mae_reduction']:.3f}; improved pairs: {signal['improved_blocks']}/6; "
             f"naturalness guard: {signal['naturalness_guard_met']}; exploratory screening rule: {signal['screening_rule_met']}.\n\n")
    text += "A positive signal requires independent confirmation. This pilot does not identify an intrinsic LLM limitation, validate TN11 D, or authorize mass generation.\n"
    atomic_write_text(args.output_dir / "comparison_EN.md", text)
    print("Offline comparison saved; scores and generation records unchanged; API calls: 0")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Comparison stopped: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
