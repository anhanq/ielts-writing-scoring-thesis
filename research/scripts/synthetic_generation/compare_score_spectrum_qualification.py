#!/usr/bin/env python3
"""One TN14 report: 150 provisional labels, 66 independent examiner records."""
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
from scripts.shared.file_io import atomic_write_json, atomic_write_text, atomic_write_csv, sha256_file
from scripts.synthetic_generation import generate_score_spectrum_qualification as study
from scripts.synthetic_generation import compare_descriptor_extremes_pilot as descriptor
from scripts.synthetic_generation import compare_profile_qualification_pool as empirical

CRITERIA = ("TR", "CC", "LR", "GRA")


def study_rounded(value: float) -> float:
    return float((Decimal(str(value)) * 2).quantize(Decimal("1"), rounding=ROUND_HALF_UP) / 2)


def compute_metrics(bundle: dict, teacher: dict, examiner: dict, candidates: list[dict]) -> dict:
    empirical.validate_scores(teacher, {a["review_id"] for a in bundle["assignment"]}, examiner=False)
    empirical.validate_scores(examiner, {a["review_id"] for a in bundle["audit"]}, examiner=True)
    if len(candidates) != 150 or {x["item_id"] for x in candidates} != {j["item_id"] for j in bundle["jobs"]}:
        raise ValueError("All 150 unique generated candidates are required")
    jobs = {j["item_id"]: j for j in bundle["jobs"]}
    teacher_by = {x["review_id"]: x for x in teacher["items"]}
    human_by = {x["review_id"]: x for x in examiner["items"]}
    global_by_child = {(jobs[a["item_id"]]["branch"], jobs[a["item_id"]]["child_item_id"]): a["review_id"]
                       for a in bundle["assignment"]}
    source_results = {}
    for branch in study.BRANCHES:
        child = bundle["children"][branch]
        local_to_global = {a["review_id"]: global_by_child[branch, a["item_id"]] for a in child["assignment"]}
        def convert(document, subset):
            return {**{k: v for k, v in document.items() if k != "items"},
                "items": [{**subset[global_id], "review_id": local_id, "global_review_id": global_id}
                          for local_id, global_id in local_to_global.items() if global_id in subset]}
        if branch == "DESCRIPTOR_DERIVED":
            outputs = [{**x, "item_id": x["child_item_id"]} for x in candidates if x["branch"] == branch]
            result = descriptor.compute_metrics(child, convert(examiner, human_by), outputs)
        else:
            result = empirical.compute_metrics(child, convert(teacher, teacher_by), convert(examiner, human_by))
        def canonical(value):
            if isinstance(value, dict): return {k: canonical(v) for k, v in value.items()}
            if isinstance(value, list): return [canonical(v) for v in value]
            if isinstance(value, str): return local_to_global.get(value, value)
            return value
        result = canonical(result)
        result["experiment_id"], result["branch"] = "TN14", branch
        source_results[branch] = result
    audits = []
    for sample in bundle["audit"]:
        rid = sample["review_id"]
        t, h = teacher_by[rid], human_by[rid]
        errors = {k: t[k] - h[k] for k in CRITERIA}
        audits.append({**sample, "teacher_scores": {k: t[k] for k in CRITERIA},
            "examiner_scores": {k: h[k] for k in CRITERIA},
            "criterion_signed_errors_model_minus_examiner": errors,
            "component_mae": mean(abs(v) for v in errors.values()),
            "component_mean_disagreement": abs(mean(t[k] for k in CRITERIA) - mean(h[k] for k in CRITERIA)),
            "examiner_component_mean": mean(h[k] for k in CRITERIA),
            "teacher_naturalness": t["naturalness"],
            "examiner_naturalness": h["naturalness"],
            "naturalness_exact_agreement": t["naturalness"] == h["naturalness"],
            "teacher_needs_adjudication": t.get("needs_adjudication", False),
            "teacher_uncertainty_note": t.get("uncertainty_note", ""),
            "exact_component_fraction": mean(v == 0 for v in errors.values()),
            "within_half_component_fraction": mean(abs(v) <= 0.5 for v in errors.values())})
    if not math.isclose(sum(r["expansion_weight"] for r in audits), 150):
        raise ValueError("Branch-by-target audit weights must represent all 150 cases")
    def agreement(weighted, rows=None):
        rows = audits if rows is None else rows
        weights = [r["expansion_weight"] if weighted else 1 for r in rows]
        total = sum(weights)
        def avg(f): return sum(w * f(r) for w, r in zip(weights, rows)) / total
        return {"actual_review_n": len(rows), "represented_n": total,
            "pooled_component_mae": avg(lambda r: r["component_mae"]),
            "criterion_mae": {k: avg(lambda r: abs(r["criterion_signed_errors_model_minus_examiner"][k])) for k in CRITERIA},
            "criterion_signed_bias_model_minus_examiner": {k: avg(lambda r: r["criterion_signed_errors_model_minus_examiner"][k]) for k in CRITERIA},
            "component_mean_mae": avg(lambda r: r["component_mean_disagreement"]),
            "exact_component_fraction": avg(lambda r: r["exact_component_fraction"]),
            "within_half_component_fraction": avg(lambda r: r["within_half_component_fraction"]),
            "naturalness_exact_agreement": avg(lambda r: r["naturalness_exact_agreement"])}
    provisional_hist = Counter(str(study_rounded(mean(x[k] for k in CRITERIA))) for x in teacher["items"])
    human_hist = Counter(str(study_rounded(r["examiner_component_mean"])) for r in audits)
    estimated_hist = Counter()
    for row in audits:
        estimated_hist[str(study_rounded(row["examiner_component_mean"]))] += row["expansion_weight"]
    return {"experiment_id": "TN14", "study_name": "Score-spectrum generation and qualification",
        "planned_pool_n": 150, "examiner_n": 66,
        "scorer_metadata": {"teacher": {k: v for k, v in teacher.items() if k != "items"},
                            "examiner": {k: v for k, v in examiner.items() if k != "items"}},
        "pool_weighted_teacher_examiner": agreement(True),
        "unweighted_66_case_description_only": agreement(False),
        "branch_weighted_teacher_examiner": {branch: agreement(True, [r for r in audits if r["branch"] == branch])
                                              for branch in study.BRANCHES},
        "stratum_teacher_examiner": {
            f"{branch}:{target:g}": agreement(False, [r for r in audits if r["branch"] == branch and r["target_stratum"] == target])
            for branch in study.BRANCHES
            for target in sorted({r["target_stratum"] for r in audits if r["branch"] == branch})},
        "provisional_model_study_band_histogram": dict(provisional_hist),
        "examiner_actual_66_case_study_band_histogram": dict(human_hist),
        "examiner_weighted_estimated_pool_histogram_not_census": dict(estimated_hist),
        "branches": source_results, "assessment_rows": audits,
        "large_disagreement_global_ids": [r["review_id"] for r in audits if any(abs(v) >= 1 for v in r["criterion_signed_errors_model_minus_examiner"].values())],
        "naturalness_disagreement_global_ids": [r["review_id"] for r in audits if not r["naturalness_exact_agreement"]],
        "teacher_uncertainty_global_ids": [r["review_id"] for r in audits if r["teacher_needs_adjudication"]],
        "limitations": ["One study with two preserved, nonrandomized generation specifications; no causal branch comparison.",
            "Different questions, source origins, form/acceptance policies and branch sizes remain explicit.",
            "Selected targets across 2–9 do not cover 0/1 or every half-band; observed coverage is an outcome.",
            "Thirty descriptor cases are fully reviewed; empirical labels outside the 36-case audit remain provisional.",
            "A weighted estimate is not an examiner census; no label replacement, imputation or mass-generation approval."]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=study.CONFIG)
    parser.add_argument("--run-dir", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--teacher-scores", type=Path, help="Explicit externally assembled teacher document")
    source.add_argument("--scoring-run", type=Path, help="Verify saved TN14 Claude responses and their teacher export")
    parser.add_argument("--examiner-scores", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    bundle = study.load_bundle(args.config)
    run = args.run_dir or study.dd.project_path(bundle["config"]["recommended_run_dir"])
    manifest = study.read_json(run / "run_manifest.json")
    study.verify_run(run, manifest, bundle)
    if manifest.get("candidate_count") != 150 or manifest.get("export_status") != "complete":
        raise ValueError("All 150 responses and unified exports required")
    teacher_path = args.teacher_scores
    scoring_provenance = None
    if args.scoring_run:
        from scripts.synthetic_generation import score_tn14_essays as scorer
        labels = scorer.load_completed_labels(args.scoring_run)
        neutral = {x["review_id"]: x for x in scorer.read_jsonl(run / "scoring_inputs.jsonl")}
        for label in labels:
            if label["neutral_input_sha256"] != scorer.scoring_helper.input_hash(neutral[label["review_id"]]):
                raise ValueError("Claude scoring input differs from this generation run")
        teacher_path = args.scoring_run / "teacher_scores.json"
        scoring_provenance = {"run_manifest_sha256": sha256_file(args.scoring_run / "run_manifest.json"),
                              "scoring_script_sha256": sha256_file(Path(scorer.__file__)),
                              "raw_labels_verified_against_responses": True}
    data = compute_metrics(bundle, study.read_json(teacher_path), study.read_json(args.examiner_scores),
                           study.collect_outputs(run, bundle))
    data["provenance"] = {"teacher_sha256": sha256_file(teacher_path),
        "examiner_sha256": sha256_file(args.examiner_scores),
        "run_manifest_sha256": sha256_file(run / "run_manifest.json"),
        "analysis_script_sha256": sha256_file(Path(__file__)),
        "branch_analysis_sha256": {"descriptor": sha256_file(Path(descriptor.__file__)),
                                   "empirical": sha256_file(Path(empirical.__file__))},
        "verified_scoring_run": scoring_provenance, "api_calls": 0}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output_dir / "comparison_metrics.json", data)
    csv_rows = []
    teacher_by = {x["review_id"]: x for x in study.read_json(teacher_path)["items"]}
    human_by = {x["review_id"]: x for x in study.read_json(args.examiner_scores)["items"]}
    for row in data["assessment_rows"]:
        rid = row["review_id"]
        csv_rows.append({"review_id": rid, "branch": row["branch"], "private_target": row["target_stratum"],
                        "expansion_weight": row["expansion_weight"],
                        **{f"{who}_{k}": row[f"{who}_scores"][k] for who in ("teacher", "examiner") for k in CRITERIA},
                        **{f"signed_error_{k}": row["criterion_signed_errors_model_minus_examiner"][k] for k in CRITERIA},
                        "component_mae": row["component_mae"],
                        "teacher_naturalness": row["teacher_naturalness"], "examiner_naturalness": row["examiner_naturalness"],
                        "large_disagreement": rid in data["large_disagreement_global_ids"],
                        "teacher_needs_adjudication": row["teacher_needs_adjudication"],
                        "teacher_uncertainty_note": row["teacher_uncertainty_note"]})
    atomic_write_csv(args.output_dir / "paired_scores_PRIVATE.csv", csv_rows, list(csv_rows[0]))
    followup = []
    for row in data["assessment_rows"]:
        rid = row["review_id"]
        reasons = []
        if rid in data["large_disagreement_global_ids"]: reasons.append("At least one component differs by >=1.0")
        if not row["naturalness_exact_agreement"]: reasons.append("Naturalness categories differ")
        if row["teacher_needs_adjudication"]: reasons.append("Claude flagged material uncertainty")
        if reasons:
            followup.append({"review_id": rid, "reasons": reasons,
                             "teacher_original": teacher_by[rid], "examiner_original": human_by[rid]})
    atomic_write_json(args.output_dir / "followup_cases_PRIVATE.json", {"cases": followup,
        "policy": "Reread with evidence; retain original scores. No automatic replacement or sample change."})
    weighted, raw = data["pool_weighted_teacher_examiner"], data["unweighted_66_case_description_only"]
    text = ["# TN14 — combined score-spectrum qualification results", "",
        f"150 provisional model judgments; 66 independent examiner records. Pool-weighted component MAE: **{weighted['pooled_component_mae']:.4f}**. Unweighted 66-case description: **{raw['pooled_component_mae']:.4f}** (different composition).", "",
        "## Claude–examiner agreement", "", "| Criterion | Pool-weighted MAE | Signed bias (Claude minus examiner) |",
        "|---|---:|---:|"]
    for k in CRITERIA:
        text.append(f"| {k} | {weighted['criterion_mae'][k]:.4f} | {weighted['criterion_signed_bias_model_minus_examiner'][k]:+.4f} |")
    text += ["", f"Weighted exact component agreement: {weighted['exact_component_fraction']:.1%}; within ±0.5: {weighted['within_half_component_fraction']:.1%}; exact naturalness-category agreement: {weighted['naturalness_exact_agreement']:.1%}.", "",
        "| Branch | Examiner n | Represented pool n | Weighted component MAE |", "|---|---:|---:|---:|"]
    for branch, v in data["branch_weighted_teacher_examiner"].items():
        text.append(f"| {branch} | {v['actual_review_n']} | {v['represented_n']:g} | {v['pooled_component_mae']:.4f} |")
    text += ["", "## Descriptor-derived anchor results", "", "| Anchor | Human n | Unrounded mean-score MAE | Component distance | Natural/Fairly | Exploratory screen |", "|---|---:|---:|---:|---:|---|"]
    for band, v in data["branches"]["DESCRIPTOR_DERIVED"]["anchors"].items():
        text.append(f"| {band} | {v['n']} | {v['raw_mean_mae_to_anchor']:.4f} | {v['mean_component_absolute_distance']:.4f} | {v['natural_or_fairly_natural']}/6 | {v['exploratory_anchor_screen_met']} |")
    text += ["", "## Seed PROFILE_ONLY target strata", "", "| Target | Pool n | Human audit n | Provisional target MAE | Audit teacher–examiner MAE |", "|---|---:|---:|---:|---:|"]
    for band, v in data["branches"]["EMPIRICAL_PROFILE"]["target_strata"].items():
        text.append(f"| {band} | {v['planned_n']} | {v['audit_n']} | {v['provisional_goal_mae']:.4f} | {v['independent_examiner_audit']['pooled_component_mae']:.4f} |")
    text += ["", "All rows use canonical Z IDs in comparison_metrics.json. Keep fully reviewed descriptor outcomes, model-only provisional empirical yield and weighted audit estimates distinct. Questions, profiles and technical policies differ between branches, including at target 4; no causal prompt-family comparison is supported. Planned targets are not observed labels and this study does not cover all half-bands or authorize mass generation.", "",
        "paired_scores_PRIVATE.csv contains the 66 paired judgments and sampling weights. followup_cases_PRIVATE.json preserves original evidence for component gaps of at least 1.0, naturalness disagreements and audited Claude uncertainty flags. A follow-up flag is a review trigger, not proof that either assessor is wrong. Full-pool Claude uncertainty flags also remain in teacher_scores.json, including the 84 non-audited cases.", "",
        "No model calls, new judgments, score imputation or label replacement occurred during comparison.", ""]
    atomic_write_text(args.output_dir / "comparison_EN.md", "\n".join(text))
    print("Unified TN14 comparison saved offline; input labels/run unchanged; API calls: 0")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Combined comparison stopped: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
