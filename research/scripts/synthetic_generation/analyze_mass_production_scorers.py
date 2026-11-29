#!/usr/bin/env python3
"""Offline interim Grok/Jev analysis; no human gold labels or final audit decisions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import atomic_write_csv, atomic_write_json, atomic_write_text, read_json, sha256_file
from scripts.synthetic_generation import run_mass_production as production
from scripts.synthetic_generation import mass_pilot_review as text_review

CRITERIA = production.graders.CRITERIA
SCORERS = ("grok", "jev")
TOL = 1e-9


def agreement(values):
    differences = [a - b for a, b in values]
    return {"n": len(values), "mean_absolute_difference": statistics.mean(abs(x) for x in differences),
            "grok_minus_jev_bias": statistics.mean(differences),
            "within_half_n": sum(abs(x) <= .5 + TOL for x in differences),
            "gap_at_least_one_n": sum(abs(x) >= 1 - TOL for x in differences),
            "qwk_after_half_band_rounding": production.graders.qwk(values)}


def target_alignment(records, scorer):
    difference = [r[f"{scorer}_mean"] - r["target"] for r in records]
    means = [r[f"{scorer}_mean"] for r in records]
    return {"n": len(records), "mean_score": statistics.mean(means),
            "mean_target": statistics.mean(r["target"] for r in records),
            "mean_score_minus_target_bias": statistics.mean(difference),
            "mae_to_requested_target": statistics.mean(abs(x) for x in difference),
            "within_half_target_n": sum(abs(x) <= .5 + TOL for x in difference),
            "below_target_n": sum(x < -TOL for x in difference),
            "exact_target_n": sum(abs(x) <= TOL for x in difference),
            "above_target_n": sum(x > TOL for x in difference),
            "minimum_mean": min(means), "maximum_mean": max(means),
            "criterion_means": {c: statistics.mean(r[f"{scorer}_{c}"] for r in records) for c in CRITERIA},
            "achieved_study_half_band_counts": dict(sorted(Counter(
                str(production.graders.half_band(v)) for v in means).items()))}


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def paired_summary(pairs, scorer):
    field = f"{scorer}_target_mae_improvement_B_minus_C"
    values = [p[field] for p in pairs]
    strata = defaultdict(list)
    for p in pairs:
        strata[p["target"]].append(p[field])
    rng = random.Random(20261119)
    boot = [statistics.mean(rng.choice(v) for v in strata.values() for _ in v) for _ in range(10000)]
    return {"pairs": len(pairs), "mean_target_mae_improvement_B_minus_C": statistics.mean(values),
            "C_closer_n": sum(v > TOL for v in values), "tie_n": sum(abs(v) <= TOL for v in values),
            "B_closer_n": sum(v < -TOL for v in values),
            "stratified_paired_bootstrap_95_percentile_interval": [percentile(boot, .025), percentile(boot, .975)],
            "bootstrap_replicates": len(boot), "bootstrap_seed": 20261119,
            "interval_scope": "Resample question pairs within fixed requested-target strata; no model-run replication or human scoring uncertainty included."}


def analyze(run, out):
    claude_journal = run / "claude/run_manifest.json"
    if ((run / "examiner_scores_PRIVATE.json").exists()
            or (claude_journal.exists() and all(x["status"] == "complete"
                for x in read_json(claude_journal)["items"].values()))):
        raise ValueError("This interim snapshot precedes the completed three-scorer/human audit; use the full analysis workflow now")
    plan = production.load_plan(run)
    rows, requests, packet = production.load_scoring(run, plan)
    labels = {s: production.verified_results(run / s, requests[s], production.scoring_provenance(run, packet, s))
              for s in SCORERS}
    jobs = {j["review_id"]: j for j in plan["jobs"]}
    for s in SCORERS:
        for rid, label in labels[s].items():
            if (label["input_sha256"] != production.graders.stable_hash(rows[rid]) or label["scorer"] != s
                    or label["review_id"] != rid or set(label["scores"]) != set(CRITERIA)
                    or abs(statistics.mean(label["scores"].values()) - label["task2_mean_raw"]) > TOL):
                raise ValueError(f"Label/input or criterion mean mismatch: {s}/{rid}")
    records = []
    for rid in sorted(rows):
        job = jobs[rid]
        record = {"review_id": rid, "pair_id": job["pair_id"], "question_id": job["question_id"],
                  "arm": job["arm"], "target": job["target_band"], "word_count": len(rows[rid]["essay"].split())}
        for s in SCORERS:
            record[f"{s}_mean"] = labels[s][rid]["task2_mean_raw"]
            record.update({f"{s}_{c}": labels[s][rid]["scores"][c] for c in CRITERIA})
        record.update(mean_grok_minus_jev=record["grok_mean"] - record["jev_mean"],
                      max_criterion_gap=max(abs(record[f"grok_{c}"] - record[f"jev_{c}"]) for c in CRITERIA),
                      grok_naturalness=labels["grok"][rid]["naturalness"],
                      grok_needs_adjudication=labels["grok"][rid]["needs_adjudication"])
        records.append(record)
    group_pairs = defaultdict(dict)
    for r in records:
        group_pairs[r["pair_id"]][r["arm"]] = r
    pairs = []
    for pid, group in sorted(group_pairs.items()):
        if set(group) != {"B", "C"} or group["B"]["question_id"] != group["C"]["question_id"] or group["B"]["target"] != group["C"]["target"]:
            raise ValueError(f"Unmatched generation pair: {pid}")
        a, b = group["B"], group["C"]
        item = {"pair_id": pid, "question_id": a["question_id"], "target": a["target"],
                "B_id": a["review_id"], "C_id": b["review_id"]}
        for s in SCORERS:
            item.update({f"{s}_B_mean": a[f"{s}_mean"], f"{s}_C_mean": b[f"{s}_mean"],
                         f"{s}_target_mae_improvement_B_minus_C": abs(a[f"{s}_mean"] - a["target"]) - abs(b[f"{s}_mean"] - b["target"])})
        pairs.append(item)
    intermodel = {c: agreement([(r[f"grok_{c}"], r[f"jev_{c}"]) for r in records]) for c in CRITERIA}
    intermodel["mean"] = agreement([(r["grok_mean"], r["jev_mean"]) for r in records])
    intermodel["pooled_criterion_MAD"] = statistics.mean(abs(r[f"grok_{c}"] - r[f"jev_{c}"]) for r in records for c in CRITERIA)
    arms = {a: {s: target_alignment([r for r in records if r["arm"] == a], s) for s in SCORERS} for a in ("B", "C")}
    by_target = {str(t): {a: {s: target_alignment([r for r in records if r["arm"] == a and r["target"] == t], s)
                            for s in SCORERS} for a in ("B", "C")} for t in sorted({r["target"] for r in records})}
    text_flags = text_review.textual_flags(rows)
    history_path = run / "integrity_PRIVATE.json"
    history = read_json(history_path)
    if history["neutral_sha256"] != production.graders.stable_hash(rows):
        raise ValueError("Historical integrity flags belong to different essays")
    # Lower bound only: never write the frozen three-scorer audit selection.
    preliminary = {}
    for r in records:
        rid = r["review_id"]
        reasons = list(text_flags[rid]) + history["flags"].get(rid, [])
        if r["target"] <= 4.5 or r["target"] >= 8:
            reasons.append("requested_target_boundary")
        for s in SCORERS:
            if r[f"{s}_mean"] < 5 or r[f"{s}_mean"] >= 8:
                reasons.append(f"{s}_observed_boundary")
        if r["max_criterion_gap"] >= 1 - TOL:
            reasons.append("grok_jev_criterion_gap_at_least_one")
        if abs(r["mean_grok_minus_jev"]) > .5 + TOL:
            reasons.append("grok_jev_mean_gap_above_half")
        if r["grok_needs_adjudication"]:
            reasons.append("grok_adjudication")
        if r["grok_naturalness"] not in text_review.PLAUSIBLE:
            reasons.append("grok_naturalness")
        if reasons:
            preliminary[rid] = sorted(set(reasons))
    disagreements = sorted((r for r in records if abs(r["mean_grok_minus_jev"]) > .5 + TOL or r["max_criterion_gap"] >= 1 - TOL),
                           key=lambda r: (-abs(r["mean_grok_minus_jev"]), r["review_id"]))
    metrics = {"status": "interim_two_scorer_analysis_not_final_audit", "n": len(records),
               "human_reference_available": False, "claude_complete": False,
               "intermodel_agreement": intermodel, "arms": arms, "per_target": by_target,
               "paired_comparison": {s: paired_summary(pairs, s) for s in SCORERS},
               "grok_naturalness": {a: dict(Counter(r["grok_naturalness"] for r in records if r["arm"] == a)) for a in ("B", "C")},
               "grok_adjudication_ids": [r["review_id"] for r in records if r["grok_needs_adjudication"]],
               "disagreement_case_ids": [r["review_id"] for r in disagreements],
               "preliminary_mandatory_lower_bound": {"n": len(preliminary), "reasons_by_id": preliminary,
                   "limitation": "Incomplete: Claude, human screen and random sample pending. Not a frozen examiner assignment."},
               "limitations": ["Intermodel MAD and QWK measure agreement, not examiner accuracy.",
                   "Requested targets are generation instructions, not observed gold labels.",
                   "Jev criterion scores are continuous; Grok uses half bands. QWK rounds both to half bands.",
                   "Grok naturalness judgments are model outputs, not completed human screening.",
                   "Single generator response per condition/question; new authored questions; 2 pairs at each upper target.",
                   "No acceptance, final audit, operational gate or training-export decision is made."]}
    lines = ["# Production batch 001: interim Grok–Jev analysis", "",
        "This is an offline analysis of 80 paired-generation essays (40 B conventional, 40 C controlled). Both scorers are complete. Claude and the human screen/examiner references are not complete in this snapshot. All numbers use the unrounded arithmetic mean of TR, CC, LR and GRA unless explicitly marked as rounded.", "",
        "## Main findings", "",
        "Both scorers judge controlled essays closer to the requested target than conventional essays overall. The gain is incomplete: requested low bands still receive much higher scores. Agreement between scorers is stronger on the four-criterion mean than on individual criteria, particularly Task Response. These observations support continuing the labeling audit, not accepting all essays or declaring either scorer accurate.", "",
        "## Agreement between scorers", "",
        "Signed bias below is Grok minus Jev. MAD is mean absolute difference, not error against an examiner. QWK is computed after nearest-half-band rounding (half-up), on the same 0–9 scale.", "",
        "| Outcome | n | MAD | Signed bias | Within 0.5 | QWK |", "|---|---:|---:|---:|---:|---:|"]
    for c in (*CRITERIA, "mean"):
        m = intermodel[c]
        lines.append(f"| {c} | {m['n']} | {m['mean_absolute_difference']:.3f} | {m['grok_minus_jev_bias']:+.3f} | {m['within_half_n']}/{m['n']} | {m['qwk_after_half_band_rounding']:.3f} |")
    lines += ["", f"Pooled criterion MAD (320 comparisons): {intermodel['pooled_criterion_MAD']:.3f}. Lower Grok TR scores are partly offset by higher LR/GRA scores when averaging. A small mean-score difference can therefore conceal criterion disagreement.", "",
        "## Requested-target alignment", "",
        "Target MAE measures generation alignment using model-assigned scores; it is not scorer accuracy. Targets are overall requests, so no criterion-specific target error is inferred.", "",
        "| Scorer | Arm | n | Mean score | Target MAE | Score minus target | Within 0.5 of target |", "|---|---|---:|---:|---:|---:|---:|"]
    for s in SCORERS:
        for a in ("B", "C"):
            m = arms[a][s]
            lines.append(f"| {s} | {a} | {m['n']} | {m['mean_score']:.3f} | {m['mae_to_requested_target']:.3f} | {m['mean_score_minus_target_bias']:+.3f} | {m['within_half_target_n']}/{m['n']} |")
    for s in SCORERS:
        m = metrics["paired_comparison"][s]
        improvement = m["mean_target_mae_improvement_B_minus_C"]
        lo, hi = m["stratified_paired_bootstrap_95_percentile_interval"]
        lines += ["", f"{s}: C is closer on {m['C_closer_n']}/40 pairs, tied on {m['tie_n']}, and farther on {m['B_closer_n']}. Mean paired improvement is {improvement:.3f} ({improvement / arms['B'][s]['mae_to_requested_target']:.1%} of B target MAE). A descriptive stratified paired-bootstrap 95% interval is [{lo:.3f}, {hi:.3f}]. It resamples questions within this fixed target allocation and excludes human-rating and repeated-generation uncertainty."]
    lines += ["", "| Target | Pairs | Grok B | Grok C | Jev B | Jev C |", "|---:|---:|---:|---:|---:|---:|"]
    for t, data in by_target.items():
        lines.append(f"| {float(t):.1f} | {data['B']['grok']['n']} | " + " | ".join(f"{data[a][s]['mean_score']:.3f}" for s in SCORERS for a in ("B", "C")) + " |")
    lines += ["", "No essay has a raw mean below 5 under either scorer in this snapshot. Requested targets should not be used to fill low-band training quotas. The non-monotonic means at some adjacent targets also caution against treating prompts as a reliable numeric calibration function.", "",
        "## Naturalness and cases for review", "",
        "Only Grok supplies naturalness in this two-model comparison. Jev does not independently confirm these judgments.", "",
        "| Arm | Natural | Fairly natural | Other |", "|---|---:|---:|---:|"]
    for a, values in metrics["grok_naturalness"].items():
        lines.append(f"| {a} | {values.get('Natural', 0)} | {values.get('Fairly natural', 0)} | {sum(v for k,v in values.items() if k not in text_review.PLAUSIBLE)} |")
    lines += ["", f"Grok requests adjudication for {len(metrics['grok_adjudication_ids'])}/80 essays. Current evidence already triggers at least {len(preliminary)} mandatory cases under the predeclared policy, before Claude, the human screen and random sampling. This is a lower bound, not the final review packet.", "",
        "| ID | Arm | Grok mean | Jev mean | Grok−Jev | Largest criterion gap |", "|---|---|---:|---:|---:|---:|"]
    for r in disagreements:
        lines.append(f"| {r['review_id']} | {r['arm']} | {r['grok_mean']:.3f} | {r['jev_mean']:.3f} | {r['mean_grok_minus_jev']:+.3f} | {r['max_criterion_gap']:.3f} |")
    lines += ["", "## Decision and next steps", "",
        "Inspect Task Response judgments in N049 (largest criterion gap: Grok 5.5, Jev 6.88), N018 (development and conditional conclusion), and N023 (thin support despite answering both questions). N041 raises the upper-band CC/GRA threshold. Grok supplies rationales; Jev does not, so its reasoning cannot be reconstructed from scores/confidence. These are reviewer questions, not revised labels.", "",
        "Continue the current batch's independent labeling and blind human review. Complete Claude and the 80-essay naturalness screen, then create the frozen examiner sample using the existing runner. Do not average Grok and Jev, replace missing examiner labels with targets, or silently remove Claude from the frozen policy. Retain Grok as the preselected provisional labeler until new examiner evidence supports a versioned change. Neither scorer can be ranked for accuracy from their mutual agreement alone.", "",
        "The downstream question remains whether these observed-score synthetic examples improve a student's performance on held-out real essays. The generation alignment gain does not by itself answer that question. Final public-data eligibility, question-group splitting and achieved-score selection remain pending.", "",
        "## Reproducibility", "", "The companion metrics, per-essay cases and matched-pair files retain unrounded values. Source hashes are recorded in analysis_manifest.json. This analysis does not modify frozen generation/scoring data, request new API calls, select a final examiner sample or export training labels.", ""]
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out / "metrics.json", metrics)
    atomic_write_csv(out / "cases.csv", records, list(records[0]))
    atomic_write_csv(out / "pairs.csv", pairs, list(pairs[0]))
    atomic_write_text(out / "REPORT_EN.md", "\n".join(lines))
    sources = [run / "plan_PRIVATE.json", run / "scorer_protocol.json", run / "scoring_packet/packet_manifest.json",
               history_path, *(run / s / "run_manifest.json" for s in SCORERS), Path(__file__)]
    atomic_write_json(out / "analysis_manifest.json", {
        "status": metrics["status"], "source_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in sources},
        "output_sha256": {p.name: sha256_file(p) for p in (out / "metrics.json", out / "cases.csv", out / "pairs.csv", out / "REPORT_EN.md")},
        "network_calls": 0})
    print(json.dumps({"n": len(records), "intermodel_mean": intermodel["mean"], "component_MAD": intermodel["pooled_criterion_MAD"],
                      "paired": metrics["paired_comparison"], "preliminary_required_n": len(preliminary), "report": str(out / "REPORT_EN.md")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=production.DEFAULT_RUN)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    analyze(args.run.resolve(), args.out.resolve() if args.out else args.run.resolve() / "grok_jev_interim_analysis_PRIVATE")


if __name__ == "__main__":
    main()
