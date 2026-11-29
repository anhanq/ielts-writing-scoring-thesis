#!/usr/bin/env python3
"""Offline, descriptive analysis of the 12-response low-band prompt pilot.

Requires a final disposition for all twelve responses. Never calls a provider, fills in
missing human decisions, changes labels, or exports training examples.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import Counter
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import atomic_write_text, sha256_file

CRITERIA = ("TR", "CC", "LR", "GRA")
CONDITIONS = ("C00", "C10", "C01", "C11")
NATURALNESS = ("Natural", "Fairly natural", "Slightly forced", "Forced")
CONFIDENCE = {"", "low", "moderate", "high"}


def read_scores(path: Path, expected: set[str]) -> dict[str, dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"review_id", *CRITERIA, "naturalness", "score_confidence",
                "naturalness_confidence", "integrity", "decision", "reason"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("Use the complete final_scores_template.csv column schema")
    out = {}
    for raw in rows:
        row = {k: (v or "").strip() for k, v in raw.items() if k is not None}
        rid = row["review_id"]
        if rid not in expected or rid in out:
            raise ValueError(f"Unexpected or duplicate review ID: {rid}")
        blanks = sum(not row[k] for k in CRITERIA)
        if blanks not in (0, 4):
            raise ValueError(f"{rid}: supply all four scores, or leave all four blank if unassessable")
        if blanks == 4 and (row["decision"].lower() not in {"exclude", "review"} or not row["reason"]):
            raise ValueError(f"{rid}: unassessable text needs exclude/review and a reason")
        for criterion in CRITERIA:
            if blanks == 4:
                row[criterion] = None
                continue
            try:
                value = float(row[criterion])
            except ValueError:
                raise ValueError(f"{rid}: missing/invalid {criterion}") from None
            if not math.isfinite(value) or not 0 <= value <= 9 or value * 2 != int(value * 2):
                raise ValueError(f"{rid}: {criterion} must be a whole or half band from 0 to 9")
            row[criterion] = value
        if row["naturalness"] not in NATURALNESS:
            raise ValueError(f"{rid}: missing/invalid naturalness")
        for field in ("score_confidence", "naturalness_confidence"):
            row[field] = row[field].lower()
            if row[field] not in CONFIDENCE:
                raise ValueError(f"{rid}: invalid {field}")
        row["integrity"] = row["integrity"].lower()
        row["decision"] = row["decision"].lower()
        if row["integrity"] not in {"", "intact", "truncated", "uncertain"}:
            raise ValueError(f"{rid}: invalid integrity")
        if row["decision"] not in {"", "accept", "exclude", "review"}:
            raise ValueError(f"{rid}: invalid decision")
        if (row["naturalness"] != "Natural" or row["decision"] in {"exclude", "review"}
                or row["score_confidence"] == "low" or row["naturalness_confidence"] == "low"
                or row["integrity"] in {"truncated", "uncertain"}) and not row["reason"]:
            raise ValueError(f"{rid}: a reason is required for this review outcome")
        if row["decision"] == "accept" and row["integrity"] in {"truncated", "uncertain"}:
            raise ValueError(f"{rid}: resolve integrity before accepting the text")
        out[rid] = row
    if set(out) != expected:
        raise ValueError(f"Missing scores: {', '.join(sorted(expected - set(out)))}")
    return out


def metadata_gaps(metadata: dict) -> list[str]:
    missing = [key for key in ("reviewer_id", "review_date", "assistance")
               if not isinstance(metadata.get(key), str) or not metadata[key].strip()]
    for key in ("round_a_locked_before_b", "final_scores_locked_before_mapping"):
        if metadata.get(key) is not True:
            missing.append(key)
    if "unresolved_issues" not in metadata or metadata["unresolved_issues"] not in ("", None, []):
        missing.append("unresolved_issues")
    return missing


def case_row(job: dict, scores: dict, result: dict) -> dict:
    mean = statistics.mean(scores[k] for k in CRITERIA) if scores["TR"] is not None else None
    target = job["target"]
    numerical_match = mean is not None and abs(mean - target) <= 0.5
    gaps = []
    if mean is None:
        gaps.append("unassessable_without_criterion_scores")
    if scores["score_confidence"] not in {"moderate", "high"}:
        gaps.append("score_confidence_not_confirmed_nonlow")
    if scores["naturalness_confidence"] not in {"moderate", "high"}:
        gaps.append("naturalness_confidence_not_confirmed_nonlow")
    if scores["integrity"] != "intact":
        gaps.append("intact_text_not_confirmed")
    if scores["decision"] != "accept":
        gaps.append("acceptance_not_confirmed")
    accepted_naturalness = scores["naturalness"] in {"Natural", "Fairly natural"}
    usable = numerical_match and accepted_naturalness and not gaps
    row = {"review_id": job["review_id"], "question_id": job["question_id"],
           "condition_id": job["condition_id"], "target": target,
           **{k: scores[k] for k in CRITERIA}, "mean": mean,
           "signed_target_error": mean - target if mean is not None else None,
           "absolute_target_error": abs(mean - target) if mean is not None else None,
           "numerical_match": numerical_match, "usable_near_target": usable,
           "naturalness": scores["naturalness"],
           "score_confidence": scores["score_confidence"],
           "naturalness_confidence": scores["naturalness_confidence"],
           "integrity": scores["integrity"], "decision": scores["decision"],
           "qualification_issues": ";".join(gaps),
           "word_count": result["word_count"], "below_250_words": result["word_count"] < 250,
           "paragraph_count": result["paragraph_count"],
           "reason": scores["reason"]}
    distances = []
    for k in CRITERIA:
        reference = job["stored_component_reference"][k]
        row[f"source_{k}"] = reference
        row[f"source_{k}_absolute_error"] = abs(scores[k] - reference) if mean is not None else None
        distances.append(row[f"source_{k}_absolute_error"])
    row["source_component_mae"] = statistics.mean(distances) if mean is not None else None
    return row


def available_mean(values) -> float | None:
    available = [x for x in values if x is not None]
    return statistics.mean(available) if available else None


def summarize(cases: list[dict], metadata: dict) -> dict:
    if len(cases) != 12 or Counter(r["condition_id"] for r in cases) != dict.fromkeys(CONDITIONS, 3):
        raise ValueError("Expected three cases per condition, twelve in total")
    question_ids = sorted({r["question_id"] for r in cases})
    by_pair = {(r["question_id"], r["condition_id"]): r for r in cases}
    if len(question_ids) != 3 or len(by_pair) != 12:
        raise ValueError("Expected exactly one response per question and condition")
    aggregates = {}
    gaps = metadata_gaps(metadata)
    for condition in CONDITIONS:
        rows = [r for r in cases if r["condition_id"] == condition]
        aggregates[condition] = {
            "n": len(rows), "scored_n": sum(r["mean"] is not None for r in rows),
            "mean_score": available_mean(r["mean"] for r in rows),
            "target_mae": available_mean(r["absolute_target_error"] for r in rows),
            "target_bias": available_mean(r["signed_target_error"] for r in rows),
            "numerical_matches": sum(r["numerical_match"] for r in rows),
            "usable_near_target": sum(r["usable_near_target"] for r in rows),
            "qualification_incomplete_or_low": sum(bool(r["qualification_issues"]) for r in rows),
            "naturalness": dict(Counter(r["naturalness"] for r in rows)),
            "naturalness_mean_rank": statistics.mean(NATURALNESS.index(r["naturalness"]) for r in rows),
            "word_count_mean": statistics.mean(r["word_count"] for r in rows),
            "word_count_range": [min(r["word_count"] for r in rows), max(r["word_count"] for r in rows)],
            "below_250_words": sum(r["below_250_words"] for r in rows),
            "paragraph_count_range": [min(r["paragraph_count"] for r in rows), max(r["paragraph_count"] for r in rows)],
            "source_component_mae": available_mean(r["source_component_mae"] for r in rows),
            "criterion_means": {k: available_mean(r[k] for r in rows) for k in CRITERIA},
            "source_criterion_mae": {k: available_mean(r[f"source_{k}_absolute_error"] for r in rows)
                                     for k in CRITERIA}}
    paired = []
    for question in question_ids:
        for measure in ("mean", "absolute_target_error", "usable_near_target", "word_count"):
            if any(by_pair[question, arm][measure] is None for arm in CONDITIONS):
                paired.append({"question_id": question, "measure": measure,
                               "notes_effect": None, "format_effect": None, "interaction": None})
                continue
            a, b, c, d = [float(by_pair[question, arm][measure]) for arm in CONDITIONS]
            paired.append({"question_id": question, "measure": measure,
                           "notes_effect": ((b-a)+(d-c))/2,
                           "format_effect": ((c-a)+(d-b))/2,
                           "interaction": d-b-c+a})
    effects = {measure: {name: available_mean(r[name] for r in paired if r["measure"] == measure)
                        for name in ("notes_effect", "format_effect", "interaction")}
               for measure in ("mean", "absolute_target_error", "usable_near_target", "word_count")}
    for measure, item in effects.items():
        item["complete_question_blocks"] = sum(r["notes_effect"] is not None for r in paired if r["measure"] == measure)
    candidates = [arm for arm in CONDITIONS[1:]
                  if aggregates[arm]["usable_near_target"] >= 2
                  and aggregates[arm]["usable_near_target"] > aggregates["C00"]["usable_near_target"]
                  and not any(aggregates[arm]["naturalness"].get(n, 0) for n in NATURALNESS[2:])
                  and aggregates[arm]["naturalness_mean_rank"] <= aggregates["C00"]["naturalness_mean_rank"]]
    return {"conditions": aggregates, "paired_effects_by_question": paired,
            "average_factorial_effects": effects,
            "metadata_gaps": gaps, "qualified_review_provenance": not gaps,
            "local_candidate_arms": candidates if not gaps else [],
            "candidate_hurdle": "At least 2/3 usable and more usable than C00; all three Natural/Fairly natural, "
                "mean ordinal naturalness rank no worse than C00; exploratory follow-up only.",
            "mass_generation_approved": False,
            "interpretation": "Descriptive development pilot; one stochastic draw in each of twelve cells. "
                "Reused questions; topic and task type are confounded. Differences support local prompt "
                "decisions, not statistical significance, unseen-task transfer or an inherent model limitation."}


def csv_text(rows: list[dict]) -> str:
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue()


def report(summary: dict) -> str:
    def fmt(value, signed=False):
        return "—" if value is None else (f"{value:+.3f}" if signed else f"{value:.3f}")
    lines = ["# Low-band prompt polish: descriptive results (PRIVATE)", "",
        "The score is the unrounded arithmetic mean of examiner TR, CC, LR and GRA. "
        "Target MAE compares that mean with 4.5. Source-component MAE separately compares "
        "the four criterion scores with the stored source reference 5 / 5 / 4.5 / 4. "
        "These are different estimands; the ordinal 17-feature vector is not an IELTS band scale.", "",
        "| Arm | Scored / planned | Mean | Target MAE | Bias | Within ±0.5 | Usable near target | Word range | Naturalness |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for arm in CONDITIONS:
        r = summary["conditions"][arm]
        words = "–".join(map(str, r["word_count_range"]))
        nat = "; ".join(f"{k}: {r['naturalness'].get(k, 0)}" for k in NATURALNESS)
        lines.append(f"| {arm} | {r['scored_n']}/3 | {fmt(r['mean_score'])} | {fmt(r['target_mae'])} | "
                     f"{fmt(r['target_bias'], True)} | {r['numerical_matches']}/3 | "
                     f"{r['usable_near_target']}/3 | {words} | {nat} |")
    lines += ["", "C00: original notes + fixed form. C10: revised notes + fixed form. "
        "C01: original notes + flexible form. C11: revised notes + flexible form.", "",
        "Usable near target additionally requires Natural/Fairly natural, moderate/high confidence "
        "in both score and naturalness, intact text, and an explicit accept decision. Blank or unresolved "
        "decisions do not count as successes; this is not equivalent to automatic exclusion. "
        "Unassessable responses remain in the planned denominator and have no invented scores. "
        "Their missing numerical scores are omitted from the explicitly reported scored subset.", "",
        "## Criterion results", "",
        "| Arm | Mean TR | Mean CC | Mean LR | Mean GRA | Source-component MAE | Paragraph range |",
        "|---|---:|---:|---:|---:|---:|---|"]
    for arm in CONDITIONS:
        r = summary["conditions"][arm]
        criterion_values = " | ".join(fmt(r["criterion_means"][k]) for k in CRITERIA)
        paragraph_range = "–".join(map(str, r["paragraph_count_range"]))
        lines.append(f"| {arm} | {criterion_values} | {fmt(r['source_component_mae'])} | {paragraph_range} |")
    lines += ["",
        "## Paired factorial contrasts", "",
        "| Outcome | Complete question blocks / 3 | Notes effect | Format effect | Interaction |",
        "|---|---:|---:|---:|---:|"]
    for measure in ("mean", "absolute_target_error", "usable_near_target", "word_count"):
        r = summary["average_factorial_effects"][measure]
        lines.append(f"| {measure} | {r['complete_question_blocks']}/3 | {fmt(r['notes_effect'], True)} | "
                     f"{fmt(r['format_effect'], True)} | {fmt(r['interaction'], True)} |")
    lines += ["", "Within each question, notes = [(C10−C00)+(C11−C01)]/2; "
        "format = [(C01−C00)+(C11−C10)]/2; interaction = C11−C10−C01+C00. "
        "The table averages question-level contrasts with all four outcomes available; missing blocks "
        "are explicitly counted. A negative MAE contrast is better; "
        "a positive usable-rate contrast is better. A lower mean alone does not establish improvement.", "",
        "## Qualification and next decision", ""]
    if summary["metadata_gaps"]:
        lines += ["Review provenance is not fully qualified: " + ", ".join(summary["metadata_gaps"]) + ". "
            "Scores remain descriptive; no candidate is cleared for follow-up on this file alone."]
    elif summary["local_candidate_arms"]:
        lines += ["Local follow-up candidates: " + ", ".join(summary["local_candidate_arms"]) + ". "
            "Inspect the separate criteria, naturalness, length and each question before choosing. "
            "Meeting this researcher-selected hurdle is not approval for mass generation."]
    else:
        lines += ["No revised arm clears the prespecified local candidate hurdle. Inspect failures and "
            "preserve the null result rather than selecting by mean score alone."]
    if "generation_accounting" in summary:
        g = summary["generation_accounting"]
        lines += ["", f"Technical accounting: {g['attempts']} attempts for 12 planned responses; "
            f"{len(g['retried_ids'])} responses required acknowledged recovery. "
            f"{g['first_attempt_failure_count']}/12 initial attempts did not produce the final accepted "
            f"technical result. Estimated API accounting: ${g['estimated_spend_usd']:.4f}. "
            "All attempts remain in the journal; recovery is not a quality-based redraw."]
    lines += ["", summary["interpretation"], "",
        "If only flexible form helps, investigate whether the effect is mediated by shorter or "
        "incomplete responses. This does not establish more realistic low-proficiency writing. "
        "If a combination helps, repeat it on new questions with additional draws before expansion. "
        "No essays are automatically assigned the requested target as a training label.", ""]
    return "\n".join(lines)


def analyze(run: Path, scores_path: Path, metadata_path: Path, output: Path) -> dict:
    from scripts.synthetic_generation import run_low_band_prompt_polish as pilot
    plan = pilot.load_plan(run)
    check = pilot.verify(run, plan)
    if check["completed"] != 12:
        raise ValueError("All twelve generations must be complete and verified before analysis")
    jobs = plan["jobs"]
    scores = read_scores(scores_path, {j["review_id"] for j in jobs})
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    cases = [case_row(j, scores[j["review_id"]], json.loads(
        (run/"generation"/"results"/f"{j['review_id']}.json").read_text(encoding="utf-8")))
        for j in sorted(jobs, key=lambda x: x["review_id"])]
    summary = summarize(cases, metadata)
    journal = json.loads((run/"generation"/"run_manifest.json").read_text(encoding="utf-8"))
    retried = sorted(rid for rid, item in journal["items"].items() if len(item["attempts"]) > 1)
    summary["generation_accounting"] = {
        "attempts": check["attempts"], "estimated_spend_usd": check["estimated_spend_usd"],
        "retried_ids": retried, "first_attempt_failure_count": len(retried),
        "first_attempt_failure_rate": len(retried)/12}
    summary["provenance"] = {
        "scores_path": str(scores_path.resolve()), "scores_sha256": sha256_file(scores_path),
        "metadata_path": str(metadata_path.resolve()), "metadata_sha256": sha256_file(metadata_path),
        "plan_sha256": sha256_file(run/"plan_PRIVATE.json"),
        "analysis_script_sha256": sha256_file(Path(__file__)),
        "review_metadata": metadata}
    contents = {"cases_PRIVATE.csv": csv_text(cases),
                "paired_effects_PRIVATE.csv": csv_text(summary["paired_effects_by_question"]),
                "metrics_PRIVATE.json": json.dumps(summary, indent=2, ensure_ascii=False)+"\n",
                "REPORT_PRIVATE_EN.md": report(summary)}
    for name, body in contents.items():
        path = output/name
        if path.exists() and path.read_text(encoding="utf-8") != body:
            raise ValueError(f"Refusing to overwrite different analysis: {path}; choose another --output")
    output.mkdir(parents=True, exist_ok=True)
    for name, body in contents.items():
        if not (output/name).exists():
            atomic_write_text(output/name, body)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT/"experiments/low_band_prompt_polish/v1/runs/run_01")
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.run/"analysis_01_PRIVATE"
    summary = analyze(args.run, args.scores, args.metadata, output)
    print(f"Saved descriptive analysis to {output}. No API calls or training-label export.")
    print(f"Local follow-up candidates: {summary['local_candidate_arms'] or 'none'}; mass approval: no.")


if __name__ == "__main__":
    main()
