#!/usr/bin/env python3
"""TN15 offline provisional-label/audit comparison with unequal-stratum weights."""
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
from scripts.synthetic_generation import generate_profile_qualification_pool as pilot

CRITERIA = ("TR", "CC", "LR", "GRA")
NATURALNESS = ("Natural", "Fairly natural", "Slightly forced", "Clearly forced")


def validate_scores(document: dict, expected: set[str], *, examiner: bool) -> None:
    for field in ("reviewer_id", "assessment_date", "prior_exposure", "assistance"):
        if not isinstance(document.get(field), str) or not document[field].strip():
            raise ValueError(f"Record actual scorer metadata, including explicit none: {field}")
    if document.get("locked_before_target_disclosure") is not True:
        raise ValueError("Judgments must be finalized before per-essay target/mapping disclosure")
    if examiner and document.get("locked_before_model_scores_disclosure") is not True:
        raise ValueError("Confirm examiner finalization before seeing model scores")
    if not examiner:
        for field in ("scorer_model_id", "scoring_prompt_version"):
            if not isinstance(document.get(field), str) or not document[field].strip():
                raise ValueError(f"Actual provisional scorer configuration required: {field}")
    rows = document.get("items", [])
    if len(rows) != len(expected) or {x["review_id"] for x in rows} != expected:
        raise ValueError("Exactly the required full-pool/audit IDs are needed; keep extra flagged cases separately")
    for row in rows:
        for field in (*CRITERIA, "overall_submitted"):
            value = row.get(field)
            if field == "overall_submitted" and value is None:
                continue
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not 0 <= value <= 9
                    or value * 2 != int(value * 2)):
                raise ValueError(f"Missing/invalid half-band score: {row['review_id']} {field}")
        if row.get("naturalness") not in NATURALNESS:
            raise ValueError("Resolve missing/unrateable naturalness explicitly, without category imputation")
        for evidence in (row.get("naturalness_evidence"),
                         *(row.get("criterion_evidence", {}).get(k) for k in CRITERIA)):
            if not isinstance(evidence, str) or not evidence.strip():
                raise ValueError("Every criterion and naturalness label needs evidence")


def rounded(value: float) -> float:
    return float((Decimal(str(value)) * 2).quantize(Decimal("1"), rounding=ROUND_HALF_UP) / 2)


def compute_metrics(bundle: dict, teacher: dict, examiner: dict) -> dict:
    validate_scores(teacher, {x["review_id"] for x in bundle["assignment"]}, examiner=False)
    validate_scores(examiner, {x["review_id"] for x in bundle["audit"]}, examiner=True)
    taught, human = ({x["review_id"]: x for x in d["items"]} for d in (teacher, examiner))
    jobs = {x["item_id"]: x for x in bundle["jobs"]}
    samples = {x["review_id"]: x for x in bundle["audit"]}
    pool, audit = [], []
    for assignment in bundle["assignment"]:
        rid = assignment["review_id"]
        job, t = jobs[assignment["item_id"]], taught[rid]
        y = mean(t[k] for k in CRITERIA)
        row = {**assignment, **{k: job[k] for k in pilot.JOB_FIELDS},
            "provisional_scores": {k: t[k] for k in CRITERIA}, "provisional_component_mean": y,
            "provisional_study_rounded_task2_band": rounded(y),
            "provisional_goal_absolute_gap": abs(y - job["desired_overall_band"]),
            "provisional_stored_component_distance": mean(abs(t[k] - job["stored_component_reference"][k]) for k in CRITERIA),
            "provisional_naturalness": t["naturalness"], "examiner_overall_submitted": None}
        pool.append(row)
        if rid in human:
            h, sample = human[rid], samples[rid]
            hy = mean(h[k] for k in CRITERIA)
            audit.append({**row, **sample, "examiner_scores": {k: h[k] for k in CRITERIA},
                "examiner_component_mean": hy, "examiner_naturalness": h["naturalness"],
                "examiner_overall_submitted": h.get("overall_submitted"),
                "criterion_signed_errors_model_minus_examiner": {k: t[k] - h[k] for k in CRITERIA},
                "component_mae": mean(abs(t[k] - h[k]) for k in CRITERIA),
                "component_mean_disagreement": abs(y - hy),
                "exact_component_fraction": mean(t[k] == h[k] for k in CRITERIA),
                "within_half_component_fraction": mean(abs(t[k] - h[k]) <= 0.5 for k in CRITERIA),
                "examiner_goal_absolute_gap": abs(hy - job["desired_overall_band"])})
    if not math.isclose(sum(r["expansion_weight"] for r in audit), 120):
        raise ValueError("Audit expansion weights must sum to the full pool size")
    def audit_stats(rows, *, weighted):
        weights = [r["expansion_weight"] if weighted else 1.0 for r in rows]
        total = sum(weights)
        def avg(f): return sum(w * f(r) for w, r in zip(weights, rows)) / total
        return {"audit_n": len(rows), "represented_n": total,
            "criterion_mae": {k: avg(lambda r: abs(r["criterion_signed_errors_model_minus_examiner"][k])) for k in CRITERIA},
            "criterion_signed_bias_model_minus_examiner": {k: avg(lambda r: r["criterion_signed_errors_model_minus_examiner"][k]) for k in CRITERIA},
            "pooled_component_mae": avg(lambda r: r["component_mae"]),
            "component_mean_mae": avg(lambda r: r["component_mean_disagreement"]),
            "exact_component_fraction": avg(lambda r: r["exact_component_fraction"]),
            "within_half_component_fraction": avg(lambda r: r["within_half_component_fraction"]),
            "examiner_goal_mae": avg(lambda r: r["examiner_goal_absolute_gap"]),
            "examiner_natural_or_fairly_fraction": avg(lambda r: r["examiner_naturalness"] in NATURALNESS[:2])}
    strata = {}
    for band in pilot.BAND_COUNTS:
        pr = [x for x in pool if x["desired_overall_band"] == band]
        ar = [x for x in audit if x["desired_overall_band"] == band]
        strata[str(band)] = {"planned_n": len(pr), "audit_n": len(ar),
            "provisional_goal_mae": mean(x["provisional_goal_absolute_gap"] for x in pr),
            "provisional_within_half_goal": sum(x["provisional_goal_absolute_gap"] <= 0.5 for x in pr),
            "provisional_mean_score": mean(x["provisional_component_mean"] for x in pr),
            "provisional_stored_component_distance": mean(x["provisional_stored_component_distance"] for x in pr),
            "provisional_naturalness": dict(Counter(x["provisional_naturalness"] for x in pr)),
            "independent_examiner_audit": audit_stats(ar, weighted=False)}
    return {"experiment_id": "TN15", "label_status": "provisional_model_labels_plus_separate_examiner_audit",
        "scorer_metadata": {name: {k: d.get(k) for k in ("reviewer_id", "assessment_date", "prior_exposure", "assistance", "locked_before_target_disclosure", "locked_before_model_scores_disclosure", "scorer_model_id", "scoring_prompt_version")} for name, d in (("teacher", teacher), ("examiner", examiner))},
        "pool_n": 120, "audit_n": 36, "pool_weighted_teacher_examiner": audit_stats(audit, weighted=True),
        "unweighted_audit_descriptive_only": audit_stats(audit, weighted=False), "target_strata": strata,
        "provisional_observed_study_band_histogram": dict(Counter(str(x["provisional_study_rounded_task2_band"]) for x in pool)),
        "examiner_audit_observed_study_band_histogram": dict(Counter(str(rounded(x["examiner_component_mean"])) for x in audit)),
        "large_disagreement_cases_for_followup": [r["review_id"] for r in audit if any(abs(v) >= 1 for v in r["criterion_signed_errors_model_minus_examiner"].values())],
        "pool_rows": pool, "audit_rows": audit,
        "limitations": ["Unequal target-stratum audit probabilities; primary pool estimates use expansion weights, not a plain 36-case average.",
            "One source vector per stratum; source identity, reported grade and provenance are confounded.",
            "Target-stratified sampling does not guarantee enough audited cases at every observed band.",
            "Provisional model yield is not examiner-validated yield; no labels are overwritten or imputed.",
            "No automatic mass-generation qualification, authenticity claim or downstream student benefit is established."]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=pilot.CONFIG)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--teacher-scores", type=Path, required=True)
    parser.add_argument("--examiner-scores", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    bundle = pilot.load_bundle(args.config)
    run = args.run_dir or pilot.project_path(bundle["config"]["recommended_run_dir"])
    manifest = pilot.read_json(run / "run_manifest.json")
    pilot.verify_run(run, manifest, bundle)
    if any(x["status"] != pilot.gen.CANDIDATE for x in manifest["items"].values()):
        raise ValueError("All 120 generated candidates required")
    metrics = compute_metrics(bundle, pilot.read_json(args.teacher_scores), pilot.read_json(args.examiner_scores))
    metrics["provenance"] = {"teacher_scores_sha256": sha256_file(args.teacher_scores),
        "examiner_scores_sha256": sha256_file(args.examiner_scores),
        "run_manifest_sha256": sha256_file(run / "run_manifest.json"),
        "analysis_script_sha256": sha256_file(Path(__file__)), "api_calls": 0}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output_dir / "comparison_metrics.json", metrics)
    weighted, unweighted = metrics["pool_weighted_teacher_examiner"], metrics["unweighted_audit_descriptive_only"]
    text = ["# TN15 provisional labels and examiner audit", "",
        f"Pool-weighted component MAE: **{weighted['pooled_component_mae']:.4f}**. Unweighted 36-case audit MAE (different composition): **{unweighted['pooled_component_mae']:.4f}**.", "",
        "| Target stratum | Pool n | Audit n | Provisional goal MAE | Provisional within ±0.5 | Audit teacher–examiner component MAE |",
        "|---|---:|---:|---:|---:|---:|"]
    for band, v in metrics["target_strata"].items():
        text.append(f"| {band} | {v['planned_n']} | {v['audit_n']} | {v['provisional_goal_mae']:.4f} | {v['provisional_within_half_goal']}/{v['planned_n']} | {v['independent_examiner_audit']['pooled_component_mae']:.4f} |")
    text += ["", "Actual provisional score distributions and all audited disagreements are in comparison_metrics.json. Requested targets are not observed training labels. Target strata and observed bands differ; a sparse tail requires further checking. Extra flagged cases must not silently replace this prospectively selected audit.", "",
        "No grading/generation calls, score imputation, label replacement or mass-generation authorization were performed by this comparison. This single-profile-per-stratum pool does not establish learner authenticity, complete score coverage or student-model benefit.", ""]
    atomic_write_text(args.output_dir / "comparison_EN.md", "\n".join(text))
    print("TN15 weighted audit comparison saved offline; source labels/run unchanged; API calls: 0")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Comparison stopped: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
