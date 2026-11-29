#!/usr/bin/env python3
"""Offline paired TN14 medium/high comparison; never generates or scores essays."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.shared.file_io import atomic_write_csv, atomic_write_json, atomic_write_text, sha256_file
from scripts.synthetic_generation import compare_score_spectrum_qualification as comparison
from scripts.synthetic_generation import generate_score_spectrum_qualification as study
from scripts.synthetic_generation import score_tn14_essays as scorer
from scripts.synthetic_generation import tn14_scoring_protocol as protocol

CRITERIA = comparison.CRITERIA
BASE = protocol.BASE
EXPECTED_MODEL = "claude-opus-5-5"
LIMITATIONS = [
    "The same prospective 66-case audit is used for configuration selection and evaluation; this is not independent confirmation.",
    "One draw per essay per effort does not isolate effort from sampling stochasticity, time or backend variation.",
    "No automatic winning configuration, per-essay oracle selection, score imputation or label replacement is authorized.",
    "All-150 medium/high differences measure disagreement, not accuracy; only 66 cases have examiner references.",
    "Weighted 66-case estimates represent the planned 150-case pool, not an examiner census or a new independent sample.",
    "Naturalness is a separate categorical judgment, never a criterion-score adjustment or an authorship detector.",
]


def verify_pair(medium_manifest: dict, high_manifest: dict, medium_labels: list[dict],
                high_labels: list[dict], neutral: list[dict]) -> dict:
    """Additional pairing checks after both saved runs pass load_completed_labels."""
    configs = [medium_manifest["config"], high_manifest["config"]]
    if [c.get("effort") for c in configs] != ["medium", "high"]:
        raise ValueError("Expected medium and high runs, in that order")
    if any(c.get("model") != EXPECTED_MODEL for c in configs):
        raise ValueError("Both runs must request Claude Opus 5.5 (claude-opus-5-5)")
    if {k: v for k, v in configs[0].items() if k != "effort"} != {
            k: v for k, v in configs[1].items() if k != "effort"}:
        raise ValueError("Pure-effort comparison requires identical frozen settings, packet and code hashes except effort")
    protocol.validate_inputs(neutral)
    expected = list(protocol.IDS)
    returned_sets = []
    for name, labels in (("medium", medium_labels), ("high", high_labels)):
        if [x["review_id"] for x in labels] != expected:
            raise ValueError(f"Expected all 150 ordered, unique {name} labels")
        returned = [x.get("model_returned") for x in labels]
        if any(not isinstance(x, str) or not x.strip() for x in returned):
            raise ValueError("Every verified label must preserve the returned model ID")
        returned_sets.append(set(returned))
        for label, source in zip(labels, neutral):
            if label["neutral_input_sha256"] != scorer.scoring_helper.input_hash(source):
                raise ValueError(f"{name} neutral input differs from generation run: {label['review_id']}")
    if returned_sets[0] != returned_sets[1]:
        raise ValueError("Returned-model sets differ; this cannot be reported as a pure-effort comparison")
    return {"requested_model": EXPECTED_MODEL, "only_config_difference": "effort",
            "returned_model_ids": {name: dict(Counter(x["model_returned"] for x in labels))
                                   for name, labels in (("medium", medium_labels), ("high", high_labels))},
            "same_returned_model_per_essay_n": sum(m["model_returned"] == h["model_returned"]
                                                  for m, h in zip(medium_labels, high_labels)),
            "neutral_inputs_verified_against_generation_n": 150}


def outcome(delta: float) -> str:
    return "high_better" if delta < 0 else "high_worse" if delta > 0 else "tie"


def outcome_counts(values) -> dict:
    counts = Counter(values)
    return {key: counts[key] for key in ("high_better", "tie", "high_worse")}


def compute_paired_metrics(bundle: dict, medium: dict, high: dict, examiner: dict,
                           candidates: list[dict]) -> dict:
    # Keep the existing full-pool, prospective audit, evidence and lock requirements.
    results = {"medium": comparison.compute_metrics(bundle, medium, examiner, candidates),
               "high": comparison.compute_metrics(bundle, high, examiner, candidates)}
    by = {name: {r["review_id"]: r for r in document["items"]}
          for name, document in (("medium", medium), ("high", high), ("examiner", examiner))}
    paired = []
    for sample in bundle["audit"]:
        rid = sample["review_id"]
        m, h, e = (by[name][rid] for name in ("medium", "high", "examiner"))
        errors = {name: {k: row[k] - e[k] for k in CRITERIA}
                  for name, row in (("medium", m), ("high", h))}
        maes = {name: mean(abs(v) for v in values.values()) for name, values in errors.items()}
        delta = maes["high"] - maes["medium"]
        paired.append({**sample, "medium_component_mae": maes["medium"],
            "high_component_mae": maes["high"], "component_mae_delta_high_minus_medium": delta,
            "component_mae_outcome": outcome(delta),
            "criterion_signed_errors_model_minus_examiner": errors,
            "criterion_mae_delta_high_minus_medium": {k: abs(errors["high"][k]) - abs(errors["medium"][k]) for k in CRITERIA},
            "medium_naturalness_matches_examiner": m["naturalness"] == e["naturalness"],
            "high_naturalness_matches_examiner": h["naturalness"] == e["naturalness"]})

    def summarize(weighted):
        weights = [r["expansion_weight"] if weighted else 1 for r in paired]
        total = sum(weights)
        def avg(fn):
            return sum(w * fn(r) for w, r in zip(weights, paired)) / total
        def changes(fn):
            values = {name: avg(lambda r: fn(r, name)) for name in ("medium", "high")}
            return {**values, "delta_high_minus_medium": values["high"] - values["medium"]}
        return {"actual_review_n": len(paired), "represented_n": total,
            "component_mae": changes(lambda r, name: r[f"{name}_component_mae"]),
            "paired_mean_component_mae_delta_high_minus_medium": avg(lambda r: r["component_mae_delta_high_minus_medium"]),
            "criterion_mae": {k: changes(lambda r, name: abs(r["criterion_signed_errors_model_minus_examiner"][name][k])) for k in CRITERIA},
            "criterion_signed_bias_model_minus_examiner": {k: changes(lambda r, name: r["criterion_signed_errors_model_minus_examiner"][name][k]) for k in CRITERIA},
            "represented_weight_by_component_mae_outcome": {key: sum(w for w, r in zip(weights, paired) if r["component_mae_outcome"] == key)
                                                           for key in ("high_better", "tie", "high_worse")}}

    def naturalness(weighted):
        weights = [r["expansion_weight"] if weighted else 1 for r in paired]
        rates = {name: sum(w * r[f"{name}_naturalness_matches_examiner"] for w, r in zip(weights, paired)) / sum(weights)
                 for name in ("medium", "high")}
        return {**rates, "exact_agreement_delta_high_minus_medium": rates["high"] - rates["medium"]}

    all_differences = [{k: by["high"][rid][k] - by["medium"][rid][k] for k in CRITERIA}
                       for rid in protocol.IDS]
    return {"experiment_id": "TN14", "api_calls": 0, "planned_pool_n": 150, "examiner_n": 66,
        "delta_convention": "high minus medium; negative component-MAE delta favors high on this audit",
        "paired_pool_weighted_150_estimate": summarize(True),
        "paired_unweighted_66_description_only": summarize(False),
        "component_mae_case_counts_66": outcome_counts(r["component_mae_outcome"] for r in paired),
        "criterion_mae_case_counts_66": {k: outcome_counts(outcome(r["criterion_mae_delta_high_minus_medium"][k]) for r in paired) for k in CRITERIA},
        "naturalness_separate": {"pool_weighted_exact_agreement": naturalness(True),
            "unweighted_66_exact_agreement": naturalness(False),
            "case_counts_66": outcome_counts("high_better" if r["high_naturalness_matches_examiner"] and not r["medium_naturalness_matches_examiner"]
                                             else "high_worse" if r["medium_naturalness_matches_examiner"] and not r["high_naturalness_matches_examiner"] else "tie" for r in paired)},
        "all_150_disagreement_not_accuracy": {"n": 150,
            "essays_with_any_criterion_change_n": sum(any(v != 0 for v in r.values()) for r in all_differences),
            "mean_absolute_component_difference": mean(abs(v) for r in all_differences for v in r.values()),
            "criterion_mean_absolute_difference": {k: mean(abs(r[k]) for r in all_differences) for k in CRITERIA},
            "criterion_signed_difference_high_minus_medium": {k: mean(r[k] for r in all_differences) for k in CRITERIA},
            "naturalness_category_changes_n": sum(by["medium"][rid]["naturalness"] != by["high"][rid]["naturalness"] for rid in protocol.IDS)},
        "paired_assessment_rows_PRIVATE": paired,
        "individual_configuration_metrics": results,
        "limitations": LIMITATIONS}


def csv_rows(data: dict, medium: dict, high: dict, examiner: dict,
             medium_labels: list[dict], high_labels: list[dict]) -> list[dict]:
    documents = {name: {r["review_id"]: r for r in doc["items"]}
                 for name, doc in (("medium", medium), ("high", high), ("examiner", examiner))}
    labels = {name: {r["review_id"]: r for r in rows}
              for name, rows in (("medium", medium_labels), ("high", high_labels))}
    audits = {r["review_id"]: r for r in data["paired_assessment_rows_PRIVATE"]}
    rows = []
    for rid in protocol.IDS:
        sample = audits.get(rid, {})
        row = {"review_id": rid, "has_examiner_reference": rid in audits,
               **{k: sample.get(k) for k in ("branch", "target_stratum", "expansion_weight", "inclusion_probability")},
               "neutral_input_sha256": labels["medium"][rid]["neutral_input_sha256"]}
        for name in ("medium", "high", "examiner"):
            record = documents[name].get(rid, {})
            row.update({f"{name}_{k}": record.get(k) for k in (*CRITERIA, "naturalness")})
            if name != "examiner":
                row.update({f"{name}_{k}": labels[name][rid].get(k) for k in ("model_returned", "response_id")})
                row[f"{name}_needs_adjudication"] = record.get("needs_adjudication")
                row[f"{name}_uncertainty_note"] = record.get("uncertainty_note")
        row.update({k: sample.get(k) for k in ("medium_component_mae", "high_component_mae",
                    "component_mae_delta_high_minus_medium", "component_mae_outcome")})
        rows.append(row)
    return rows


def report(data: dict) -> str:
    weighted, raw = (data[k] for k in ("paired_pool_weighted_150_estimate", "paired_unweighted_66_description_only"))
    lines = ["# TN14 — paired Claude Opus 5.5 medium/high comparison", "",
        "Two verified 150-label runs; the frozen configuration differs only in effort. All comparisons were computed offline, retaining original labels and assessor metadata.", "",
        "## Paired examiner-reference agreement", "",
        "Negative MAE delta favors high on this audit. The weighted estimate represents 150 cases; the unweighted result describes the 66 reviewed cases.", "",
        "| Summary | Medium component MAE | High component MAE | Paired delta (high − medium) |",
        "|---|---:|---:|---:|"]
    for name, stats in (("Pool-weighted 150 estimate", weighted), ("Unweighted 66 description", raw)):
        v = stats["component_mae"]
        lines.append(f"| {name} | {v['medium']:.4f} | {v['high']:.4f} | {v['delta_high_minus_medium']:+.4f} |")
    counts = data["component_mae_case_counts_66"]
    lines += ["", "Actual paired case counts by component MAE: " + ", ".join(f"{key}: {counts.get(key, 0)}" for key in ("high_better", "tie", "high_worse")) + ".", "",
        "| Summary | Criterion | Medium MAE | High MAE | MAE delta | Medium signed bias | High signed bias | Bias delta |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, stats in (("Weighted", weighted), ("Unweighted", raw)):
        for k in CRITERIA:
            a, b = stats["criterion_mae"][k], stats["criterion_signed_bias_model_minus_examiner"][k]
            lines.append(f"| {name} | {k} | {a['medium']:.4f} | {a['high']:.4f} | {a['delta_high_minus_medium']:+.4f} | {b['medium']:+.4f} | {b['high']:+.4f} | {b['delta_high_minus_medium']:+.4f} |")
    lines += ["", "Signed bias is model minus examiner.", "", "## Naturalness (separate categorical agreement)", "",
        "| Summary | Medium exact agreement | High exact agreement | Delta (percentage points) |", "|---|---:|---:|---:|"]
    for name, key in (("Weighted", "pool_weighted_exact_agreement"), ("Unweighted", "unweighted_66_exact_agreement")):
        v = data["naturalness_separate"][key]
        lines.append(f"| {name} | {v['medium']:.1%} | {v['high']:.1%} | {100 * v['exact_agreement_delta_high_minus_medium']:+.2f} |")
    all150 = data["all_150_disagreement_not_accuracy"]
    lines += ["", "## All 150: disagreement, not accuracy", "",
        f"{all150['essays_with_any_criterion_change_n']}/150 essays have a criterion-score change. Mean absolute component difference: {all150['mean_absolute_component_difference']:.4f}. Naturalness-category changes: {all150['naturalness_category_changes_n']}/150.", "",
        "## Interpretation limits", "", *[f"- {line}" for line in data["limitations"]], "",
        "paired_scores_PRIVATE.csv contains all 150 paired model judgments, returned model/response IDs, and the 66 examiner references and private expansion weights; the other 84 have no inferred examiner scores. comparison_metrics.json preserves source assessor metadata and each configuration's validated agreement results. No source scores were changed.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=study.CONFIG)
    parser.add_argument("--medium-run", type=Path, default=BASE / "scoring_run_01")
    parser.add_argument("--high-run", type=Path, default=BASE / "scoring_high_run_01")
    parser.add_argument("--examiner-scores", type=Path, default=BASE / "review_run_01/examiner_handoff/examiner_scores.json")
    parser.add_argument("--run-dir", type=Path, default=BASE / "runs/run_01")
    parser.add_argument("--output-dir", type=Path, default=BASE / "effort_comparison_run_01")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        raise FileExistsError(f"Comparison output already exists: {args.output_dir}")
    bundle = study.load_bundle(args.config)
    generation_manifest = scorer.read_json(args.run_dir / "run_manifest.json")
    study.verify_run(args.run_dir, generation_manifest, bundle)
    if generation_manifest.get("candidate_count") != 150 or generation_manifest.get("export_status") != "complete":
        raise ValueError("All 150 generated responses and unified exports are required")
    runs = {"medium": args.medium_run, "high": args.high_run}
    labels = {name: scorer.load_completed_labels(path) for name, path in runs.items()}
    manifests = {name: scorer.read_json(path / "run_manifest.json") for name, path in runs.items()}
    pairing = verify_pair(manifests["medium"], manifests["high"], labels["medium"], labels["high"],
                          scorer.read_jsonl(args.run_dir / "scoring_inputs.jsonl"))
    teachers = {name: scorer.read_json(path / "teacher_scores.json") for name, path in runs.items()}
    examiner = scorer.read_json(args.examiner_scores)
    data = compute_paired_metrics(bundle, teachers["medium"], teachers["high"], examiner,
                                  study.collect_outputs(args.run_dir, bundle))
    data["pairing_verification"] = pairing
    data["provenance"] = {"api_calls": 0, "analysis_script_sha256": sha256_file(Path(__file__)),
        "shared_comparison_script_sha256": sha256_file(Path(comparison.__file__)),
        "generation_manifest_sha256": sha256_file(args.run_dir / "run_manifest.json"),
        "generation_neutral_inputs_sha256": sha256_file(args.run_dir / "scoring_inputs.jsonl"),
        "examiner_scores_sha256": sha256_file(args.examiner_scores),
        "verified_runs": {name: {"path": scorer.portable_path(path),
            "raw_labels_verified_against_responses": True,
            "run_manifest_sha256": sha256_file(path / "run_manifest.json"),
            "teacher_scores_sha256": sha256_file(path / "teacher_scores.json"),
            "created_at": manifests[name].get("created_at"),
            "completed_at": manifests[name].get("completed_at"),
            "config": manifests[name]["config"]} for name, path in runs.items()}}
    rows = csv_rows(data, teachers["medium"], teachers["high"], examiner, labels["medium"], labels["high"])
    text = report(data)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output_dir / "comparison_metrics.json", data)
    atomic_write_csv(args.output_dir / "paired_scores_PRIVATE.csv", rows, list(rows[0]))
    atomic_write_text(args.output_dir / "comparison_EN.md", text)
    print("Paired TN14 effort comparison saved offline; original labels retained; API calls: 0")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Effort comparison stopped: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
