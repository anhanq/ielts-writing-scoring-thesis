#!/usr/bin/env python3
"""Describe verified medium grades against finalized TN14 component references.

This does not complete missing naturalness rationales or replace the stricter
all-fields qualification comparator. No model calls or label edits are made.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.shared.file_io import atomic_write_csv, atomic_write_json, atomic_write_text, sha256_file
from scripts.synthetic_generation import generate_score_spectrum_qualification as study
from scripts.synthetic_generation import score_tn14_essays as scorer
from scripts.synthetic_generation import compare_score_spectrum_qualification as common

BASE = scorer.protocol.BASE
CRITERIA = scorer.CRITERIA


def validate_component_reference(document: dict, expected: set[str]) -> list[str]:
    for field in ("reviewer_id", "assessment_date", "prior_exposure", "assistance"):
        if not isinstance(document.get(field), str) or not document[field].strip():
            raise ValueError(f"Missing reference metadata: {field}")
    for field in ("locked_before_target_disclosure", "locked_before_model_scores_disclosure"):
        if document.get(field) is not True:
            raise ValueError(f"Obtain actual examiner confirmation before reporting this analysis: {field}")
    rows = document.get("items", [])
    if len(rows) != len(expected) or {r["review_id"] for r in rows} != expected:
        raise ValueError("Exactly the prospective 66 examiner cases are required")
    missing_naturalness = []
    for row in rows:
        for k in CRITERIA:
            scorer.scoring_helper.validate_band(row.get(k))
            evidence = row.get("criterion_evidence", {}).get(k)
            if not isinstance(evidence, str) or not evidence.strip():
                raise ValueError(f"Missing component evidence: {row['review_id']} {k}")
        if row.get("naturalness") not in scorer.protocol.NATURALNESS:
            raise ValueError("Naturalness categories cannot be imputed")
        evidence = row.get("naturalness_evidence")
        if not isinstance(evidence, str) or not evidence.strip():
            missing_naturalness.append(row["review_id"])
    return missing_naturalness


def agreement(rows: list[dict], weighted: bool) -> dict:
    weights = [r["expansion_weight"] if weighted else 1 for r in rows]
    denominator = sum(weights)
    def avg(fn):
        return sum(w * fn(r) for w, r in zip(weights, rows)) / denominator
    criteria = {k: {
        "mae": avg(lambda r: abs(r["errors"][k])),
        "bias_model_minus_examiner": avg(lambda r: r["errors"][k]),
        "exact_fraction": avg(lambda r: r["errors"][k] == 0),
        "within_half_fraction": avg(lambda r: abs(r["errors"][k]) <= .5),
        "gap_at_least_one_fraction": avg(lambda r: abs(r["errors"][k]) >= 1),
    } for k in CRITERIA}
    return {"actual_examiner_n": len(rows), "represented_n": denominator,
        "component_mae": avg(lambda r: mean(abs(v) for v in r["errors"].values())),
        "component_signed_bias_model_minus_examiner": avg(lambda r: mean(r["errors"].values())),
        "raw_component_mean_mae": avg(lambda r: abs(r["teacher_mean"] - r["examiner_mean"])),
        "exact_component_fraction": mean(v["exact_fraction"] for v in criteria.values()),
        "within_half_component_fraction": mean(v["within_half_fraction"] for v in criteria.values()),
        "study_rounded_band_exact_fraction": avg(lambda r: r["teacher_study_band"] == r["examiner_study_band"]),
        "study_rounded_band_within_half_fraction": avg(lambda r: abs(r["teacher_study_band"] - r["examiner_study_band"]) <= .5),
        "criteria": criteria}


def naturalness_agreement(rows: list[dict], weighted: bool) -> dict:
    confusion = Counter()
    for row in rows:
        confusion[row["examiner_naturalness"], row["teacher_naturalness"]] += row["expansion_weight"] if weighted else 1
    total = sum(confusion.values())
    human, model = Counter(), Counter()
    for (h, t), count in confusion.items():
        human[h] += count
        model[t] += count
    exact = sum(v for (h, t), v in confusion.items() if h == t) / total
    chance = sum(human[k] * model[k] for k in set(human) | set(model)) / total**2
    recalls = {k: confusion[k, k] / human[k] for k in human}
    return {"actual_n": len(rows), "represented_n": total,
        "exact_category_fraction": exact,
        "always_Natural_baseline_fraction": human["Natural"] / total,
        "nominal_cohen_kappa_descriptive": (exact - chance) / (1 - chance) if chance < 1 else None,
        "recall_by_observed_examiner_category": recalls,
        "balanced_recall_observed_categories_only": mean(recalls.values()),
        "confusion": [{"examiner": h, "teacher": t, "count_or_expanded_weight": v}
                      for (h, t), v in sorted(confusion.items())]}


def analyze(bundle: dict, teacher: dict, examiner: dict, candidates: list[dict], labels: list[dict]) -> dict:
    missing = validate_component_reference(examiner, {r["review_id"] for r in bundle["audit"]})
    taught = {r["review_id"]: r for r in teacher["items"]}
    human = {r["review_id"]: r for r in examiner["items"]}
    if len(taught) != 150 or set(taught) != set(scorer.IDS):
        raise ValueError("All150 unique model records are required")
    jobs = {j["item_id"]: j for j in bundle["jobs"]}
    outputs = {r["item_id"]: r for r in candidates}
    assignment = {a["review_id"]: a for a in bundle["assignment"]}
    paired = []
    for sample in bundle["audit"]:
        rid = sample["review_id"]
        h, t = human[rid], taught[rid]
        hm, tm = (mean(doc[k] for k in CRITERIA) for doc in (h, t))
        paired.append({**sample, "examiner": {k: h[k] for k in CRITERIA},
            "teacher": {k: t[k] for k in CRITERIA}, "errors": {k: t[k] - h[k] for k in CRITERIA},
            "examiner_mean": hm, "teacher_mean": tm,
            "examiner_study_band": common.study_rounded(hm), "teacher_study_band": common.study_rounded(tm),
            "examiner_naturalness": h["naturalness"], "teacher_naturalness": t["naturalness"],
            "examiner_naturalness_confidence": h.get("naturalness_confidence"),
            "examiner_naturalness_evidence_present": rid not in missing})
    if abs(sum(r["expansion_weight"] for r in paired) - 150) > 1e-8:
        raise ValueError("Audit weights must represent150 responses")
    strata = []
    for branch, target in sorted({(r["branch"], r["target_stratum"]) for r in paired}):
        sample = [r for r in paired if r["branch"] == branch and r["target_stratum"] == target]
        pool_ids = [rid for rid, a in assignment.items() if jobs[a["item_id"]]["branch"] == branch
                    and jobs[a["item_id"]]["desired_overall_band"] == target]
        model_means = [mean(taught[rid][k] for k in CRITERIA) for rid in pool_ids]
        strata.append({"branch": branch, "target": target, "pool_n": len(pool_ids), "examiner_n": len(sample),
            "agreement": agreement(sample, False),
            "examiner_mean": mean(r["examiner_mean"] for r in sample),
            "teacher_mean_in_audit": mean(r["teacher_mean"] for r in sample),
            "teacher_mean_in_full_stratum": mean(model_means),
            "examiner_raw_mean_target_mae": mean(abs(r["examiner_mean"] - target) for r in sample),
            "examiner_target_signed_gap": mean(r["examiner_mean"] - target for r in sample),
            "examiner_within_half_target_n": sum(abs(r["examiner_mean"] - target) <= .5 for r in sample),
            "provisional_model_full_stratum_target_mae": mean(abs(v - target) for v in model_means),
            "regex_word_range": [min(outputs[assignment[rid]["item_id"]]["word_count"] for rid in pool_ids),
                                  max(outputs[assignment[rid]["item_id"]]["word_count"] for rid in pool_ids)]})
    uncertain = sorted(x["review_id"] for x in labels if x["needs_adjudication"])
    forced = sorted(x["review_id"] for x in teacher["items"] if x["naturalness"] in ("Slightly forced", "Clearly forced"))
    all_means = [mean(t[k] for k in CRITERIA) for t in taught.values()]
    large = sorted(r["review_id"] for r in paired if any(abs(v) >= 1 for v in r["errors"].values()))
    return {"experiment_id": "TN14", "analysis_status": "finalized_component_reference_with_incomplete_naturalness_documentation",
        "model_effort_analyzed": "medium", "model_n": 150, "examiner_n": 66,
        "pool_weighted_agreement": agreement(paired, True), "unweighted_66_description": agreement(paired, False),
        "branch_weighted_agreement": {b: agreement([r for r in paired if r["branch"] == b], True) for b in study.BRANCHES},
        "target_strata": strata, "paired_records_PRIVATE": paired,
        "component_error_counts_unweighted": dict(Counter(str(v) for r in paired for v in r["errors"].values())),
        "large_gap_ids": large, "max_absolute_component_gap": max(abs(v) for r in paired for v in r["errors"].values()),
        "naturalness": {"weighted": naturalness_agreement(paired, True), "unweighted": naturalness_agreement(paired, False),
            "examiner_counts_unweighted": dict(Counter(r["naturalness"] for r in human.values())),
            "model_counts_all150": dict(Counter(r["naturalness"] for r in taught.values())),
            "missing_examiner_rationale_ids": missing,
            "explicit_low_confidence_ids": sorted(r["review_id"] for r in paired if r["examiner_naturalness_confidence"]),
            "disagreement_ids": [r["review_id"] for r in paired if r["examiner_naturalness"] != r["teacher_naturalness"]],
            "model_forced_ids_outside_audit": sorted(set(forced) - set(human))},
        "model_uncertainty_ids_all150": uncertain, "model_uncertainty_ids_outside_audit": sorted(set(uncertain) - set(human)),
        "provisional_model_study_band_histogram": dict(sorted(Counter(str(common.study_rounded(v)) for v in all_means).items(), key=lambda x: float(x[0]))),
        "examiner_study_band_histogram_audit_only": dict(sorted(Counter(str(r["examiner_study_band"]) for r in paired).items(), key=lambda x: float(x[0]))),
        "provisional_raw_mean_range": [min(all_means), max(all_means)],
        "scorer_metadata": {name: {k: v for k, v in doc.items() if k != "items"}
                            for name, doc in (("teacher", teacher), ("examiner", examiner))},
        "strict_all_fields_comparison_ready": not missing,
        "limitations": ["The reference is human-led with disclosed ChatGPT consultation at uncertain band boundaries; specific affected cases and model version are unknown.",
            "All primary judgments were confirmed finalized before target/mapping and Claude-score disclosure; no exact historical finalization time was supplied.",
            "44 absent naturalness explanations remain absent; category agreement is descriptive and does not validate the naturalness reasoning.",
            "Only66 cases have an examiner reference. Weighted summaries estimate the150-case pool; the84 remaining model labels stay provisional.",
            "One draw per essay and a limited set of topics/profiles; the264 criterion observations are not264 independent essays.",
            "Different generation branches and target strata are not randomized prompt-family comparisons. Requested targets are not training labels.",
            "No new labels, automatic grade adjustment, adjudication, missing-evidence imputation or further generation is performed."]}


def report(data: dict) -> str:
    w, u = data["pool_weighted_agreement"], data["unweighted_66_description"]
    lines = ["# TN14 — examiner results and Claude medium grading assessment", "",
        "**Assessment: useful for traceable provisional labels, with systematic lower ratings and unresolved upper-band calibration. Examiner equivalence across the full spectrum is not established.**", "",
        "## 1. Scope and reference status", "",
        "The completed medium run contains150 verified labels. All raw responses, label hashes, export consistency and neutral-input identities were checked offline. The run records152 attempts:150 accepted responses and two rejected non-verbatim-evidence responses, subsequently retried. No new model calls were made for analysis.", "",
        "The primary examiner reference has66 cases and264 component scores, with criterion evidence. Reviewer huongms assessed these on5November2026 and disclosed consulting ChatGPT at uncertain band boundaries. The researcher confirmed finalization before both private-target/mapping and Claude-score disclosure, with alternatives kept separate. Exact finalization time and affected assistance IDs/model version are unknown.", "",
        "The44 missing naturalness explanations are not filled. The strict all-fields comparator remains incomplete on that requirement; this separate analysis computes finalized component-score agreement and explicitly descriptive naturalness-category agreement. Initial grades and model labels remain unchanged. The incomplete high run is excluded following the user's medium-only cost decision.", "",
        "## 2. Claude–examiner agreement", "",
        "Component MAE averages absolute TR/CC/LR/GRA differences within each essay, then applies the prospective branch-by-target expansion weights. Those weights sum to150. Bias is Claude minus examiner. Raw component-mean MAE is a different quantity; rounded study bands are secondary Task2 summaries, not submitted examiner overall scores or four-skill IELTS overall.", "",
        "| Measure | Weighted150-pool estimate | Unweighted66-case description |", "|---|---:|---:|"]
    for title, key, percent in [("Component MAE", "component_mae", False), ("Signed component bias", "component_signed_bias_model_minus_examiner", False),
        ("Raw component-mean MAE", "raw_component_mean_mae", False), ("Exact component agreement", "exact_component_fraction", True),
        ("Components within ±0.5", "within_half_component_fraction", True), ("Study-rounded bands within ±0.5", "study_rounded_band_within_half_fraction", True)]:
        lines.append(f"| {title} | {w[key]:.2%} | {u[key]:.2%} |" if percent else f"| {title} | {w[key]:.4f} | {u[key]:.4f} |")
    lines += ["", "| Criterion | Weighted MAE | Weighted bias | Exact | Within ±0.5 |", "|---|---:|---:|---:|---:|"]
    for k, v in w["criteria"].items():
        lines.append(f"| {k} | {v['mae']:.4f} | {v['bias_model_minus_examiner']:+.4f} | {v['exact_fraction']:.1%} | {v['within_half_fraction']:.1%} |")
    lines += ["", "LR has the largest disagreement and lowest exact agreement. GRA is usually within a half-band but exact agreement remains limited. The negative bias is present across all four criteria. Across the264 actual component pairs,109 are exact,143 are lower in Claude (114 by0.5 and29 by1.0), and12 are higher (10 by0.5 and2 by1.0).", "",
        f"There are{len(data['large_gap_ids'])} essays with at least one1.0-point criterion gap: " + ", ".join(data["large_gap_ids"]) + ". The largest absolute criterion difference is1.0. A flag does not identify which assessor is correct.", "",
        "## 3. Examiner-assessed generation outcomes, separately from grading agreement", "",
        "The examiner results below use raw four-component means and the original primary scores. Do not interpret grader–examiner MAE as generation-target MAE. Each empirical stratum has only4–6 audited responses; all six responses in each descriptor stratum are reviewed.", "",
        "| Branch | Target | Pool/audit n | Examiner mean | Examiner target MAE | Within target ±0.5 | Grader component MAE |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in data["target_strata"]:
        branch = "Descriptor" if r["branch"] == "DESCRIPTOR_DERIVED" else "PROFILE_ONLY"
        lines.append(f"| {branch} | {r['target']:g} | {r['pool_n']}/{r['examiner_n']} | {r['examiner_mean']:.4f} | {r['examiner_raw_mean_target_mae']:.4f} | {r['examiner_within_half_target_n']}/{r['examiner_n']} | {r['agreement']['component_mae']:.4f} |")
    lines += ["", "Interpretation:", "",
        "- Descriptor targets2/3 match the examiner's primary means exactly. These responses are only35–44 and140–157 words, respectively. This establishes low assessed scores in the chosen form, not realistic low-proficiency writing at a common essay length; the shortest responses have low-confidence naturalness judgments.",
        "- Descriptor target4 is reasonably close on this sample. Both upper specifications yield examiner9/9/9/9 for all12 responses: target8 overshoots, and targets8/9 are not separated by the reference. Claude also separates the two upper-stratum means by only0.125 (8.3333 versus8.4583).",
        "- PROFILE_ONLY targets5.5 and6.5 are closest here. Targets4.5,5,6 and7 overshoot materially, and achieved means are not monotonic in target. One source profile per stratum confounds requested score with profile identity. This is not proof that the generator inherently cannot produce those bands.",
        "- The target7 PROFILE_ONLY audit has the greatest grader discrepancy: examiner mean7.9375 versus Claude7.21875 on the same four cases. The full ten-case Claude mean is7.3000. Do not substitute the full-pool mean for the paired audit mean.", "",
        "## 4. What the actual disagreement rationales show", "",
        "| Case | Examiner TR/CC/LR/GRA | Claude TR/CC/LR/GRA | Interpretation requiring review |", "|---|---|---|---|"]
    examples = {
        "Z065": "Same argument and examples receive different sufficiency judgments. Human LR/GRA alternatives include7.5. Both mention a tense issue, but coordination in 'has become ... and started ...' alone does not establish a tense error; context needs checking.",
        "Z035": "Both note an unresolved compulsory-art position and similar lexical lapses. LR differs by1.0 while GRA differs in the opposite direction; this does not support a uniform upward correction to Claude grades.",
        "Z016": "Claude acknowledges 'wide and sophisticated' vocabulary but withholds9 because it is not 'consistently striking'. That is a weakly operationalized top-band distinction.",
        "Z043": "Claude says cohesion rarely attracts attention, then withholds9 partly because signposts are conventional. Familiar signposts require contextual assessment, not an automatic deduction.",
        "Z122": "Claude cites a brief conclusion, predictable concessions and 'more standard than sophisticated' phrasing. These are not demonstrated errors by themselves; the human9 explanations are also compressed.",
        "Z003": "Claude is more generous on CC/LR despite tangents and malformed wording. Recoverable meaning and disrupted organization are weighted differently by the raters.",
        "Z096": "The human rationale calls 'I think people must have good time for eating' accurate; its article/meaning interpretation merits checking. Human alternatives include Claude's GRA4. The reference cannot simply be assumed error-free.",
    }
    paired = {r["review_id"]: r for r in data["paired_records_PRIVATE"]}
    for rid, note in examples.items():
        r = paired[rid]
        vectors = ["/".join(f"{r[name][k]:g}" for k in CRITERIA) for name in ("examiner", "teacher")]
        lines.append(f"| {rid} | {vectors[0]} | {vectors[1]} | {note} |")
    lines += ["", "These are researcher interpretations of the existing text and rationales, not replacement grades. The pattern suggests stricter model thresholds for lexical range and upper bands. It also exposes uncertainty in the reference. The public rubric emphasizes precise, flexible and natural lexical control and unobtrusive cohesion; neither rhetorical novelty nor unusually striking wording is a standalone scoring rule. A targeted reread or second rater is preferable to automatically privileging either side.", "",
        "## 5. Naturalness: agreement needs a baseline", "",
        "| Measure | Weighted estimate | Unweighted66cases |", "|---|---:|---:|"]
    nat = data["naturalness"]
    for title, key in [("Exact category agreement", "exact_category_fraction"), ("Always predict Natural baseline", "always_Natural_baseline_fraction")]:
        lines.append(f"| {title} | {nat['weighted'][key]:.2%} | {nat['unweighted'][key]:.2%} |")
    lines += ["", "The raw confusion matrix is54 Natural/Natural,4 Natural/Fairly natural,4 Fairly natural/Natural and4 Fairly natural/Fairly natural (examiner/model). Claude identifies only4 of the8 human Fairly natural cases. Its raw overall accuracy equals an always-Natural baseline; the high agreement percentage alone is weak evidence of naturalness-classification skill. Balanced recall across the two observed categories is71.55%, so it does detect some minority cases; this is not a claim that it behaves identically to the baseline.", "",
        "44 human rationales remain missing, and six shortest cases retain low confidence. No human Slightly forced or Clearly forced category is present in the audit, so those categories' detection quality is not validated. All150 model labels comprise131 Natural,16 Fairly natural and3 Slightly forced. The three latter cases—Z013,Z038,Z050—are outside the audit and warrant separate targeted review. The six-case naturalness reread has not been returned.", "",
        "## 6. Consequences for coverage and training labels", "",
        "The150 model raw component means span2.000–8.625; none rounds to a study band9, despite12 examiner all-9 references. Upper-band grade compression could remove intended band9 training coverage. The84 unreviewed model raw means span4.000–7.875, so the all-9 examples diagnose upper calibration without directly describing every unreviewed essay.", "",
        "| Provisional study-rounded Task2 band | Model count, all150 |", "|---|---:|"]
    lines += [f"| {band} | {count} |" for band, count in data["provisional_model_study_band_histogram"].items()]
    lines += ["", "Practical decision:", "",
        "1. Retain medium as a provisional, traceable labeling method under the cost decision. The results support useful screening and weak labels, not unqualified examiner equivalence or silent acceptance of every synthetic label.",
        "2. Resolve representative LR/upper-band disagreements, together with contrasting lower cases such as Z003/Z096, using evidence and preferably an independent second rater. Preserve original references and make any adjudication an explicit overlay.",
        "3. Prioritize supplementary review of the12 unreviewed cases Claude flagged uncertain: " + ", ".join(data["model_uncertainty_ids_outside_audit"]) + ". They already include all three model Slightly forced cases. These are targeted additions, not replacements for the original66or new cases in its weighted estimator.",
        "4. Complete the44 absent naturalness explanations and return the six-case focused reread. Do not substitute model rationales for human evidence.",
        "5. Use observed, audited labels rather than requested targets when constructing training data. Any calibration or prompt revision requires separate evaluation; the average bias is not a justified universal score offset. Student-training gains remain untested.", "",
        "## 7. Limits", "", *[f"- {line}" for line in data["limitations"]], "",
        "No confidence intervals, statistical-significance claims, automatic pass threshold or global score correction are asserted. Comparisons with the earlier narrow H/J calibration are descriptive only because score range, task mix and prompt version differ.", ""]
    return "\n".join(lines)


def polish_report(text: str) -> str:
    """Separate prose counts from words while preserving TN14 and Z-case IDs."""
    identifiers = {"TN", "DD", "EP", "TR", "CC", "LR", "GRA"}
    text = text.replace("5November2026", "5 November 2026")
    for _ in range(2):
        text = re.sub(r"\b([A-Za-z]{2,})(\d+)",
                      lambda m: m[0] if m[1] in identifiers else m[1] + " " + m[2], text)
        text = re.sub(r"\b(\d+(?:\.\d+)?)([A-Za-z]{2,})\b", r"\1 \2", text)
    text = re.sub(r"(?<=[,:;])(?=[A-Za-z0-9])", " ", text)
    return text


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scoring-run", type=Path, default=BASE / "scoring_run_01")
    parser.add_argument("--examiner-scores", type=Path, default=BASE / "review_run_01/examiner_handoff/examiner_scores.json")
    parser.add_argument("--run-dir", type=Path, default=BASE / "runs/run_01")
    parser.add_argument("--output-dir", type=Path, default=BASE / "medium_analysis_run_01")
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        raise ValueError("Analysis output exists; preserve it and select a new directory")
    bundle = study.load_bundle()
    manifest = scorer.read_json(args.run_dir / "run_manifest.json")
    study.verify_run(args.run_dir, manifest, bundle)
    labels = scorer.load_completed_labels(args.scoring_run)
    scoring_manifest = scorer.read_json(args.scoring_run / "run_manifest.json")
    if scoring_manifest["config"]["effort"] != "medium":
        raise ValueError("This selected-protocol analysis uses medium only")
    neutral = {x["review_id"]: x for x in scorer.read_jsonl(args.run_dir / "scoring_inputs.jsonl")}
    for label in labels:
        if label["neutral_input_sha256"] != scorer.scoring_helper.input_hash(neutral[label["review_id"]]):
            raise ValueError("Scoring input differs from generation export")
    teacher = scorer.read_json(args.scoring_run / "teacher_scores.json")
    examiner = scorer.read_json(args.examiner_scores)
    data = analyze(bundle, teacher, examiner, study.collect_outputs(args.run_dir, bundle), labels)
    data["provenance"] = {"api_calls": 0, "analysis_script_sha256": sha256_file(Path(__file__)),
        "scoring_manifest_sha256": sha256_file(args.scoring_run / "run_manifest.json"),
        "teacher_scores_sha256": sha256_file(args.scoring_run / "teacher_scores.json"),
        "examiner_scores_sha256": sha256_file(args.examiner_scores),
        "generation_manifest_sha256": sha256_file(args.run_dir / "run_manifest.json"),
        "audit_selection_sha256": sha256_file(BASE / "audit_selection_PRIVATE.json"),
        "component_reference_validated_separately": True,
        "strict_all_fields_comparator_or_inputs_modified": False,
        "original_metadata_and_missing_evidence_preserved": True}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output_dir / "metrics.json", data)
    atomic_write_text(args.output_dir / "TN14_Examiner_and_Claude_Analysis_EN.md", polish_report(report(data)))
    rows = [{"review_id": r["review_id"], "branch": r["branch"], "private_target": r["target_stratum"],
             "expansion_weight": r["expansion_weight"],
             **{f"{name}_{k}": r[name][k] for name in ("examiner", "teacher") for k in CRITERIA},
             **{f"error_{k}": r["errors"][k] for k in CRITERIA},
             "component_mae": mean(abs(v) for v in r["errors"].values()),
             "examiner_raw_mean": r["examiner_mean"], "teacher_raw_mean": r["teacher_mean"],
             "examiner_naturalness": r["examiner_naturalness"], "teacher_naturalness": r["teacher_naturalness"],
             "examiner_naturalness_evidence_present": r["examiner_naturalness_evidence_present"]}
            for r in data["paired_records_PRIVATE"]]
    atomic_write_csv(args.output_dir / "paired_scores_PRIVATE.csv", rows, list(rows[0]))
    h, t = ({r["review_id"]: r for r in doc["items"]} for doc in (examiner, teacher))
    followup = [{"review_id": rid, "examiner_original": h[rid], "teacher_original": t[rid]}
                for rid in data["large_gap_ids"]]
    atomic_write_json(args.output_dir / "followup_cases_PRIVATE.json", {"reviewed_large_gap_cases": followup,
        "supplementary_uncertain_ids_not_in_primary_estimator": data["model_uncertainty_ids_outside_audit"],
        "no_automatic_adjudication_or_sample_change": True})
    print("Medium-only descriptive analysis saved; source grades and missing evidence unchanged; API calls: 0")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"TN14 medium analysis stopped: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
