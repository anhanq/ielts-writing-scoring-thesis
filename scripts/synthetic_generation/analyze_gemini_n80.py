#!/usr/bin/env python3
"""Offline Gemini N80 analysis with historical Grok/Jev comparators, not human gold."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import io
import csv
import json
from pathlib import Path
import statistics as stats
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import atomic_write_text, read_json, sha256_file
from scripts.synthetic_generation import score_mass_production_gemini as gemini
from scripts.synthetic_generation import run_mass_production as production
from scripts.synthetic_generation import analyze_mass_production_scorers as previous

CRITERIA = ("TR", "CC", "LR", "GRA")
SCORERS = ("gemini", "grok", "jev")
EPS = 1e-9


def agreement(pairs):
    diffs = [a-b for a, b in pairs]
    return {"n": len(pairs), "mean_absolute_difference": stats.mean(abs(x) for x in diffs),
            "first_minus_second_bias": stats.mean(diffs),
            "exact_n": sum(abs(x) < EPS for x in diffs),
            "within_half_n": sum(abs(x) <= .5+EPS for x in diffs),
            "gap_at_least_one_n": sum(abs(x) >= 1-EPS for x in diffs),
            "qwk_half_band": production.graders.qwk(pairs)}


def csv_text(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def analyze(run, out):
    packet = gemini.load_packet(run)
    g_labels, g_journal = gemini.verified_labels(run, packet)
    if set(g_labels) != set(gemini.IDS):
        raise ValueError("Require all 80 verified Gemini labels")
    source = Path(packet["manifest"]["source_directory"])
    plan = production.load_plan(source)
    rows, requests, scoring_packet = production.load_scoring(source, plan)
    if rows != {r["review_id"]: r for r in packet["rows"]}:
        raise ValueError("Gemini and historical scorers must have exactly the same questions and essays")
    labels = {"gemini": g_labels}
    for scorer in ("grok", "jev"):
        labels[scorer] = production.verified_results(source/scorer, requests[scorer],
                          production.scoring_provenance(source, scoring_packet, scorer))
    jobs = {j["review_id"]: j for j in plan["jobs"]}
    records = []
    for rid in gemini.IDS:
        job = jobs[rid]
        record = {"review_id": rid, "pair_id": job["pair_id"], "question_id": job["question_id"],
                  "arm": job["arm"], "target": job["target_band"],
                  "word_count": len(rows[rid]["essay"].split())}
        for scorer in SCORERS:
            label = labels[scorer][rid]
            if (label["input_sha256"] != gemini.stable_hash(rows[rid]) or label["scorer"] != scorer
                    or label["review_id"] != rid or set(label["scores"]) != set(CRITERIA)
                    or abs(stats.mean(label["scores"].values())-label["task2_mean_raw"]) > EPS):
                raise ValueError(f"Label mismatch: {scorer}/{rid}")
            record[f"{scorer}_mean"] = label["task2_mean_raw"]
            record.update({f"{scorer}_{c}": label["scores"][c] for c in CRITERIA})
            record[f"{scorer}_naturalness"] = label.get("naturalness", "not_assessed")
            record[f"{scorer}_adjudication"] = label.get("needs_adjudication")
        for other in ("grok", "jev"):
            record[f"gemini_minus_{other}_mean"] = record["gemini_mean"]-record[f"{other}_mean"]
            record[f"gemini_{other}_max_criterion_gap"] = max(abs(record[f"gemini_{c}"]-record[f"{other}_{c}"]) for c in CRITERIA)
        records.append(record)
    groups = defaultdict(dict)
    for row in records:
        groups[row["pair_id"]][row["arm"]] = row
    pairs = []
    for pid, arms in sorted(groups.items()):
        if set(arms) != {"B", "C"} or any(arms["B"][k] != arms["C"][k] for k in ("target", "question_id")):
            raise ValueError("Unmatched B/C pair")
        b, c = arms["B"], arms["C"]
        row = {"pair_id": pid, "target": b["target"], "question_id": b["question_id"],
               "B_id": b["review_id"], "C_id": c["review_id"]}
        for scorer in SCORERS:
            row[f"{scorer}_B_mean"] = b[f"{scorer}_mean"]
            row[f"{scorer}_C_mean"] = c[f"{scorer}_mean"]
            row[f"{scorer}_target_mae_improvement_B_minus_C"] = abs(b[f"{scorer}_mean"]-b["target"])-abs(c[f"{scorer}_mean"]-c["target"])
        pairs.append(row)
    comparisons = {}
    for other in ("grok", "jev"):
        result = {c: agreement([(r[f"gemini_{c}"], r[f"{other}_{c}"]) for r in records]) for c in (*CRITERIA, "mean")}
        result["pooled_criteria"] = agreement([(r[f"gemini_{c}"], r[f"{other}_{c}"]) for r in records for c in CRITERIA])
        result["mean_gap_above_half_ids"] = [r["review_id"] for r in records if abs(r[f"gemini_minus_{other}_mean"]) > .5+EPS]
        result["criterion_gap_at_least_one_ids"] = [r["review_id"] for r in records if r[f"gemini_{other}_max_criterion_gap"] >= 1-EPS]
        result["naturalness_comparison"] = dict(Counter(f"{r['gemini_naturalness']} / {r[f'{other}_naturalness']}" for r in records))
        comparisons[other] = result
    usage = Counter()
    for rid, item in g_journal["items"].items():
        for n, attempt in enumerate(item["attempts"], 1):
            _, response = gemini.runtime.attempt_paths(run/"gemini", rid, n)
            if response.exists():
                raw = read_json(response).get("raw_response", {})
                for key, value in raw.get("usageMetadata", {}).items():
                    if key.endswith("TokenCount") and type(value) is int:
                        usage[key] += value
    metrics = {"status": "provisional_model_score_analysis_no_human_gold", "n": 80,
        "model": packet["config"], "actual_model_versions": sorted({r["model_version"] for r in g_labels.values()}),
        "human_reference_available_in_source_batch": (source/"examiner_scores_PRIVATE.json").exists(),
        "claude_results_found_in_source_batch": len(list((source/"claude/results").glob("*.json"))),
        "overall": {s: previous.target_alignment(records, s) for s in SCORERS},
        "arms": {a: {s: previous.target_alignment([r for r in records if r["arm"] == a], s) for s in SCORERS} for a in ("B", "C")},
        "per_target": {str(t): {a: {s: previous.target_alignment([r for r in records if r["arm"] == a and r["target"] == t], s)
            for s in SCORERS} for a in ("B", "C")} for t in sorted({r["target"] for r in records})},
        "paired_comparison": {s: previous.paired_summary(pairs, s) for s in SCORERS},
        "intermodel_agreement": comparisons,
        "gemini_naturalness": {a: dict(Counter(r["gemini_naturalness"] for r in records if r["arm"] == a)) for a in ("B", "C")},
        "gemini_adjudication_ids": [r["review_id"] for r in records if r["gemini_adjudication"]],
        "gemini_fairly_natural_ids": [r["review_id"] for r in records if r["gemini_naturalness"] == "Fairly natural"],
        "gemini_raw_mean_below_5_ids": [r["review_id"] for r in records if r["gemini_mean"] < 5],
        "accounting": {"attempts": sum(len(x["attempts"]) for x in g_journal["items"].values()),
            "retried_ids": [rid for rid, x in g_journal["items"].items() if len(x["attempts"]) > 1],
            "reported_tokens_all_saved_attempts": dict(usage), "invoice_cost_available": False},
        "limitations": ["Targets measure generation alignment, not scoring accuracy.",
            "Grok and Jev are historical diagnostic comparators, not the selected production scoring pair.",
            "The selected pair is Claude and Gemini; no new pair has yet been validated on these essays.",
            "M001-M080 are different texts; their examiner records cannot be joined to N IDs.",
            "Intermodel MAD/QWK measure agreement, not accuracy against an examiner.",
            "QWK uses half-up rounding to the half-band grid 0-9; Jev's continuous means are unchanged for MAD.",
            "The pooled 320 criterion values are not 320 independent essays.",
            "Self-reported uncertainty and naturalness are uncalibrated model judgments.",
            "No training acceptance, automatic label averaging or production-policy change is made."]}
    # Diagnostic review candidates, not a locked production selection or new labels.
    candidates = []
    for r in records:
        reasons = []
        for other in ("grok", "jev"):
            if abs(r[f"gemini_minus_{other}_mean"]) > .5+EPS:
                reasons.append(f"gemini_{other}_mean_gap_above_half")
            if r[f"gemini_{other}_max_criterion_gap"] >= 1-EPS:
                reasons.append(f"gemini_{other}_criterion_gap_at_least_one")
        if r["gemini_naturalness"] != "Natural":
            reasons.append("gemini_naturalness_note")
        if reasons:
            candidates.append({**r, "diagnostic_reasons": ";".join(reasons)})
    metrics["diagnostic_candidate_count"] = len(candidates)
    metrics["provenance"] = {"source_directory": str(source), "gemini_run": str(run),
        "source_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in [Path(__file__),
            Path(previous.__file__), run/"neutral_packet/packet_manifest.json", run/"gemini/run_manifest.json",
            source/"plan_PRIVATE.json", source/"grok/run_manifest.json", source/"jev/run_manifest.json"]},
        "result_sha256": {s: {rid: sha256_file((run/"gemini" if s == "gemini" else source/s)/"results"/f"{rid}.json")
                             for rid in gemini.IDS} for s in SCORERS}}
    report = make_report(metrics, records)
    contents = {"metrics.json": json.dumps(metrics, indent=2, ensure_ascii=False)+"\n", "cases.csv": csv_text(records),
                "pairs.csv": csv_text(pairs), "diagnostic_candidates.csv": csv_text(candidates), "REPORT_EN.md": report}
    for name, body in contents.items():
        if (out/name).exists() and (out/name).read_text(encoding="utf-8") != body:
            raise ValueError(f"Existing analysis differs: {out/name}; choose a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    for name, body in contents.items():
        if not (out/name).exists():
            atomic_write_text(out/name, body)
    print(json.dumps({"report": str(out/"REPORT_EN.md"), "gemini": metrics["overall"]["gemini"],
                      "paired": metrics["paired_comparison"]["gemini"], "comparisons": comparisons}, indent=2))
    return metrics


def make_report(m, records):
    lines = ["# Gemini scoring analysis for 80 production essays", "",
        "Gemini completed all 80 N001–N080 responses independently with gemini-4-neon, thinking high. "
        "It scores more strictly than the historical Grok/Jev runs and also finds better target alignment "
        "for controlled generation. These are provisional model-score findings. No examiner or Claude "
        "scores are available for these same 80 texts in this snapshot, so Gemini's scoring accuracy and "
        "the selected Claude/Gemini pair remain unvalidated.", "",
        "## Scope and verified data", "",
        "This batch contains 40 matched question pairs: B conventional generation and C controlled generation, "
        "both generated by Qwen Max. Requests contain only the question, unedited essay, neutral ID and "
        "shared scoring rubric/schema. Targets, arms and other scores are joined only after scoring. "
        "All request/result/raw-response hashes and exact evidence quotations passed verification. "
        "Technical validation does not certify the correctness of the judgments.", "",
        "All means below are unrounded averages of TR, CC, LR and GRA. Target MAE means distance to the "
        "requested generation anchor, not error against an examiner. Historical M essays are a separate set.", "",
        "## Generation alignment", "",
        "| Scorer | Arm | n | Mean | Target MAE | Bias | Within ±0.5 |", "|---|---|---:|---:|---:|---:|---:|"]
    for s in SCORERS:
        for a in ("B", "C"):
            x = m["arms"][a][s]
            lines.append(f"| {s} | {a} | 40 | {x['mean_score']:.3f} | {x['mae_to_requested_target']:.3f} | {x['mean_score_minus_target_bias']:+.3f} | {x['within_half_target_n']}/40 |")
    p = m["paired_comparison"]["gemini"]
    lo, hi = p["stratified_paired_bootstrap_95_percentile_interval"]
    lines += ["", f"Under Gemini, C is closer on {p['C_closer_n']}/40 pairs, tied on {p['tie_n']}, and farther on {p['B_closer_n']}. "
        f"Mean paired improvement is {p['mean_target_mae_improvement_B_minus_C']:.3f}; the descriptive target-stratified "
        f"paired-bootstrap 95% interval is [{lo:.3f}, {hi:.3f}]. This resamples question pairs and excludes human-rater "
        "and repeated-generation uncertainty.", "",
        "| Requested target | Pairs | Gemini B mean | Gemini C mean | C target MAE | C within ±0.5 |",
        "|---:|---:|---:|---:|---:|---:|"]
    for target, groups in m["per_target"].items():
        b, c = groups["B"]["gemini"], groups["C"]["gemini"]
        lines.append(f"| {target} | {b['n']} | {b['mean_score']:.3f} | {c['mean_score']:.3f} | {c['mae_to_requested_target']:.3f} | {c['within_half_target_n']}/{c['n']} |")
    lines += ["", "Gemini raw-mean scores below 5: " + (", ".join(m["gemini_raw_mean_below_5_ids"]) or "none") + ". "
        "Lower scores than another scorer do not establish better low-band coverage or greater accuracy. "
        "Requested labels must never replace observed scores when selecting training data.", "",
        "## Scorer agreement", "",
        "MAD is mean absolute difference between scorers. Signed bias is Gemini minus the comparator. "
        "QWK is agreement after nearest-half-band rounding on 0–9; it is not examiner reliability. "
        "Jev remains continuous for MAD and bias. Criterion judgments must be inspected separately because "
        "a four-score mean can hide disagreements.", "",
        "| Comparator | Outcome | n | MAD | Bias | Within 0.5 | QWK |", "|---|---|---:|---:|---:|---:|---:|"]
    for s in ("grok", "jev"):
        for c in (*CRITERIA, "mean"):
            x = m["intermodel_agreement"][s][c]
            qwk = "undefined" if x["qwk_half_band"] is None else f"{x['qwk_half_band']:.3f}"
            lines.append(f"| {s} | {c} | {x['n']} | {x['mean_absolute_difference']:.3f} | {x['first_minus_second_bias']:+.3f} | {x['within_half_n']}/{x['n']} | {qwk} |")
    lines += ["", "## Naturalness and review signals", "",
        "| Arm | Natural | Fairly natural | Slightly forced or Forced |", "|---|---:|---:|---:|"]
    for a, counts in m["gemini_naturalness"].items():
        lines.append(f"| {a} | {counts.get('Natural',0)} | {counts.get('Fairly natural',0)} | {counts.get('Slightly forced',0)+counts.get('Forced',0)} |")
    lines += ["", "Gemini Fairly natural: " + ", ".join(m["gemini_fairly_natural_ids"]) + ". "
        f"Gemini requested adjudication on {len(m['gemini_adjudication_ids'])}/80 responses. This does not show that "
        "all labels are safe: the Grok comparison has " + str(len(m["intermodel_agreement"]["grok"]["criterion_gap_at_least_one_ids"])) +
        " essays with at least a one-band criterion gap. Self-flags alone are therefore insufficient to "
        "route a human audit. The diagnostic_candidates.csv file is exploratory, not a locked examiner assignment.", "",
        "## Qualitative checks of selected disagreements", "",
        "These are contextual checks of model rationales against the essays, not new examiner scores. "
        "Scores below are ordered TR / CC / LR / GRA.", "",
        "| Essay | Gemini | Grok | Reviewer question |", "|---|---|---|---|"]
    case_notes = {
        "N068": "Repeated article, agreement and infinitive errors are real, including 'the apartment become smaller' and 'they need wait'. Gemini gives more weight to pervasive errors; Grok gives more credit to recoverable meaning. Check the GRA 5-6 boundary and local coherence.",
        "N063": "Mostly short simple sentences coexist with generally controlled basic grammar. Gemini emphasizes limited range; Grok gives more credit to accuracy. Check whether GRA 4.5 or 5.5 best reflects both dimensions.",
        "N041": "Gemini cites conventional signposting and restrained vocabulary at the upper boundary. Its GRA explanation treats error-free writing as exceeding Band 8's expectation of occasional errors. Absence of errors alone does not establish a higher band; range and flexibility still require separate evaluation.",
        "N077": "A one-band LR disagreement despite broadly accurate topic vocabulary. Check whether lexical range is genuinely insufficient or plain, precise language is being penalized too strongly.",
        "N078": "Gemini gives GRA 4.5 and Fairly natural; Grok gives 5 and Natural while acknowledging 4.5 as plausible. Uneven control and accurate punctuation alone do not establish artificiality."}
    by_id = {r["review_id"]: r for r in records}
    for rid, note in case_notes.items():
        r = by_id[rid]
        display = lambda scorer: " / ".join(f"{r[f'{scorer}_{c}']:g}" for c in CRITERIA)
        lines.append(f"| {rid} | {display('gemini')} | {display('grok')} | {note} |")
    lines += ["",
        "## Interpretation and next step", "",
        "The controlled-generation advantage is reproduced under a third scorer; requested low anchors "
        "still overshoot. Gemini's consistently lower judgments could reflect stricter thresholds, more "
        "sensitive error detection, or under-scoring. This dataset alone cannot distinguish these explanations.", "",
        "Preserve the selected Claude/Gemini scoring direction. Grok/Jev are historical comparators here, "
        "not proposed production replacements. Validate Gemini on an exact-text subset with existing locked "
        "examiner scores, such as the 54 M references, with lower-band R records supplementary and provenance "
        "limitations explicit. Report per-criterion MAE/bias, raw-mean MAE, QWK and within 0.5. Historical "
        "Claude API, GUI single-essay and GUI batch conditions must remain distinct. Complete Claude on "
        "the N essays if paired audit routing is needed; retain a blind random audit of agreeing cases as "
        "well as disagreement cases. Do not automatically average models or select the lower score.", "",
        "## Execution accounting", "",
        f"There were {m['accounting']['attempts']} recorded attempts for 80 valid results; retried IDs: " +
        ", ".join(m["accounting"]["retried_ids"]) + ". Token totals across saved responses: " +
        json.dumps(m["accounting"]["reported_tokens_all_saved_attempts"], sort_keys=True) + ". "
        "No invoice cost is inferred without a verified price/billing record. These results are provisional "
        "and no training data acceptance is performed by this analysis.", "",
        "Companion files retain all unrounded values, question pairs, source/result hashes and limitations. "
        "This analysis made no API calls and did not alter generation, scoring or examiner records.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=gemini.DEFAULT_RUN)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    analyze(run, (args.out or run/"analysis_20261121_PRIVATE").resolve())


if __name__ == "__main__":
    main()
