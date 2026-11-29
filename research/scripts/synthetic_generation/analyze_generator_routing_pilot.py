#!/usr/bin/env python3
"""Analyse all 30 locked examiner ratings for the generator-routing pilot offline."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import atomic_write_text, read_csv, read_json, read_jsonl, sha256_file
from scripts.shared.run_state import exclusive_run_lock

DEFAULT_RUN = ROOT / "experiments/generator_routing_pilot/v1/runs/run_01"
CRITERIA = ("TR", "CC", "LR", "GRA")
NATURALNESS = ("Natural", "Fairly natural", "Slightly forced", "Forced")
CONFIDENCE = ("high", "moderate", "low")
POLICY = {3.0: "gpt", 4.0: "gpt", 4.5: "grok", 5.5: "gpt"}
ROLES = ("primary_policy", "qwen_comparator", "auxiliary")
REQUIRED_COLUMNS = {
    "review_id", *CRITERIA, "naturalness", "score_confidence",
    "naturalness_confidence", "integrity", "decision",
}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def validate_jobs(jobs):
    if len(jobs) != 30 or len({j["review_id"] for j in jobs}) != 30:
        raise ValueError("Expected 30 distinct frozen review IDs")
    questions = {j["question_id"] for j in jobs}
    if len(questions) != 3:
        raise ValueError("Expected three shared question blocks")
    expected = {(q, t, p) for q in questions for t in POLICY
                for p in (("gpt", "qwen") if t in (3, 4) else ("gpt", "grok", "qwen"))}
    if {(j["question_id"], j["target"], j["provider"]) for j in jobs} != expected:
        raise ValueError("Frozen cells differ from the 30-response design")
    for j in jobs:
        expected_role = ("qwen_comparator" if j["provider"] == "qwen" else
                         "primary_policy" if POLICY[j["target"]] == j["provider"] else "auxiliary")
        if j["policy_role"] != expected_role:
            raise ValueError("Primary routing cannot be selected after viewing scores")


def validate_metadata(metadata):
    for field in ("reviewer", "round_a_date", "round_b_date", "assistance", "locked_before_unblinding",
                  "round_a_completed_before_round_b"):
        if field not in metadata:
            raise ValueError(f"Missing reviewer metadata: {field}")
    if not isinstance(metadata["reviewer"], str) or not metadata["reviewer"].strip():
        raise ValueError("Reviewer must be recorded for this review")
    if not isinstance(metadata["assistance"], str) or not metadata["assistance"].strip():
        raise ValueError("Record assistance explicitly, including 'none' when applicable")
    try:
        a, b = (date.fromisoformat(metadata[k]) for k in ("round_a_date", "round_b_date"))
    except (ValueError, TypeError):
        raise ValueError("Review dates must be actual dates in YYYY-MM-DD format") from None
    if b < a:
        raise ValueError("Round B cannot predate Round A")
    if metadata["locked_before_unblinding"] is not True:
        raise ValueError("Confirm locked_before_unblinding=true before the confirmatory comparison")
    if metadata["round_a_completed_before_round_b"] is not True:
        raise ValueError("Confirm round_a_completed_before_round_b=true for this review")
    return dict(metadata)


def validate_scores(rows, jobs):
    """Validate exact coverage; unassessable cases remain in planned denominators."""
    validate_jobs(jobs)
    expected = {j["review_id"] for j in jobs}
    result = {}
    for row in rows:
        if not REQUIRED_COLUMNS.issubset(row):
            raise ValueError(f"Missing score columns: {sorted(REQUIRED_COLUMNS - set(row))}")
        rid = str(row["review_id"]).strip()
        if rid not in expected or rid in result:
            raise ValueError(f"Unexpected or duplicate review ID: {rid}")
        value = {k: str(row[k]).strip() for k in sorted(REQUIRED_COLUMNS - set(CRITERIA))}
        value["review_id"] = rid
        for field in ("score_confidence", "naturalness_confidence"):
            if value[field] not in CONFIDENCE:
                raise ValueError(f"{rid}: {field} must be high, moderate or low")
        if value["integrity"] not in ("intact", "review", "unusable"):
            raise ValueError(f"{rid}: integrity must be intact, review or unusable")
        if value["decision"] not in ("accept", "review", "exclude"):
            raise ValueError(f"{rid}: decision must be accept, review or exclude")
        if value["decision"] == "accept" and value["integrity"] != "intact":
            raise ValueError(f"{rid}: resolve integrity before accepting the essay")
        missing = [row[c] is None or str(row[c]).strip() == "" for c in CRITERIA]
        if any(missing) and not all(missing):
            raise ValueError(f"{rid}: supply all four criteria, or leave all four blank if unassessable")
        if all(missing):
            if (value["decision"] == "accept" or value["score_confidence"] != "low"
                    or value["integrity"] not in ("review", "unusable")):
                raise ValueError(f"{rid}: missing scores require integrity review/unusable, decision review/exclude and low score confidence")
            value.update(dict.fromkeys(CRITERIA))
        else:
            for c in CRITERIA:
                try:
                    number = float(row[c])
                except (ValueError, TypeError):
                    raise ValueError(f"{rid}: invalid {c} score") from None
                if (isinstance(row[c], bool) or not math.isfinite(number)
                        or not 1 <= number <= 9 or not (number * 2).is_integer()):
                    raise ValueError(f"{rid}: {c} must be finite and in 0.5 steps from 1 to 9")
                value[c] = number
        if value["naturalness"] not in NATURALNESS:
            if not (all(missing) and not value["naturalness"]
                    and value["naturalness_confidence"] == "low"):
                raise ValueError(f"{rid}: invalid naturalness category")
            value["naturalness"] = None
        value["notes"] = str(row.get("notes", "") or "").strip()
        if (value["decision"] != "accept" or all(missing)) and not value["notes"]:
            raise ValueError(f"{rid}: record the review/exclusion reason in notes")
        result[rid] = value
    if set(result) != expected:
        raise ValueError(f"Missing final judgments: {sorted(expected - set(result))}")
    return result


def make_case(job, rating):
    scored = rating["TR"] is not None
    raw = mean(rating[c] for c in CRITERIA) if scored else None
    distance = abs(raw - job["target"]) if scored else None
    usable = (scored and rating["decision"] == "accept" and rating["integrity"] == "intact"
              and rating["naturalness"] in NATURALNESS[:2]
              and rating["score_confidence"] != "low" and rating["naturalness_confidence"] != "low")
    return {**{k: job[k] for k in ("review_id", "provider", "target", "question_id", "policy_role")},
            **rating, "raw_mean": raw, "signed_target_error": raw - job["target"] if scored else None,
            "absolute_target_error": distance, "usable": bool(usable),
            "usable_near_target": bool(usable and distance <= .5)}


def summarise(cases):
    scored = [r for r in cases if r["raw_mean"] is not None]
    accepted = [r for r in cases if r["usable"]]
    lengths = [r["word_count"] for r in cases if "word_count" in r]
    n = len(cases)
    return {
        "planned_n": n, "scored_n": len(scored), "unscored_n": n - len(scored),
        "usable_n": len(accepted),
        "usable_near_target_n": sum(r["usable_near_target"] for r in cases),
        "usable_near_target_rate": sum(r["usable_near_target"] for r in cases) / n if n else None,
        "mean_score": mean(r["raw_mean"] for r in scored) if scored else None,
        "target_mae": mean(r["absolute_target_error"] for r in scored) if scored else None,
        "signed_target_bias": mean(r["signed_target_error"] for r in scored) if scored else None,
        "naturalness": dict(Counter(r["naturalness"] or "unassessed" for r in cases)),
        "decisions": dict(Counter(r["decision"] for r in cases)),
        "low_score_confidence_n": sum(r["score_confidence"] == "low" for r in cases),
        "low_naturalness_confidence_n": sum(r["naturalness_confidence"] == "low" for r in cases),
        "mean_criteria": {c: mean(r[c] for r in scored) if scored else None for c in CRITERIA},
        "criterion_distributions": {c: dict(sorted(Counter(str(r[c]) for r in scored).items())) for c in CRITERIA},
        "usable_achieved_raw_mean_counts": dict(sorted(Counter(str(r["raw_mean"]) for r in accepted).items())),
        "word_counts": {"n": len(lengths), "min": min(lengths) if lengths else None,
                        "mean": mean(lengths) if lengths else None, "max": max(lengths) if lengths else None},
    }


def analyse(plan, rows, metadata, neutral_rows=None):
    metadata = validate_metadata(metadata)
    ratings = validate_scores(rows, plan["jobs"])
    cases = [make_case(j, ratings[j["review_id"]]) for j in plan["jobs"]]
    if neutral_rows is not None:
        text_by_id = {r["review_id"]: r for r in neutral_rows}
        if len(neutral_rows) != 30 or set(text_by_id) != set(ratings):
            raise ValueError("Neutral texts must cover exactly the same 30 IDs")
        for case in cases:
            essay = text_by_id[case["review_id"]]["essay"]
            if not isinstance(essay, str) or not essay.strip():
                raise ValueError("Neutral packet has an empty or invalid essay")
            case["word_count"] = len(essay.split())
    cells = defaultdict(dict)
    for r in cases:
        cells[r["question_id"], r["target"]][r["provider"]] = r
    pairs = []
    for (q, t), by_model in sorted(cells.items()):
        primary, base = by_model[POLICY[t]], by_model["qwen"]
        delta = int(primary["usable_near_target"]) - int(base["usable_near_target"])
        pairs.append({"question_id": q, "target": t,
                      "primary_id": primary["review_id"], "primary_model": POLICY[t],
                      "qwen_id": base["review_id"], "primary_usable_near_target": primary["usable_near_target"],
                      "qwen_usable_near_target": base["usable_near_target"],
                      "outcome": "win" if delta > 0 else "loss" if delta < 0 else "tie",
                      "mean_distance_difference": (primary["absolute_target_error"] - base["absolute_target_error"]
                          if primary["raw_mean"] is not None and base["raw_mean"] is not None else None),
                      "criterion_difference_primary_minus_qwen": {
                          c: primary[c] - base[c] if primary[c] is not None and base[c] is not None else None
                          for c in CRITERIA}})
    groups = {role: [r for r in cases if r["policy_role"] == role] for role in ROLES}
    policy, qwen = summarise(groups["primary_policy"]), summarise(groups["qwen_comparator"])
    gain = policy["usable_near_target_n"] - qwen["usable_near_target_n"]
    anchors = {}
    for t in POLICY:
        p = summarise([r for r in groups["primary_policy"] if r["target"] == t])
        b = summarise([r for r in groups["qwen_comparator"] if r["target"] == t])
        n = p["usable_near_target_n"]
        anchors[str(t)] = {"primary_model": POLICY[t], "primary": p, "qwen": b,
                          "anchor_hurdle_met": n >= 2,
                          "screening_decision": "hold" if n == 0 else "targeted_followup" if n == 1 else
                              "eligible_for_limited_expansion_review",
                          "interpretation": "Operational screening only; inspect paired failures, confidence and question dependence."}
    questions = {}
    for q in sorted({r["question_id"] for r in cases}):
        p = summarise([r for r in groups["primary_policy"] if r["question_id"] == q])
        b = summarise([r for r in groups["qwen_comparator"] if r["question_id"] == q])
        questions[q] = {"primary": p, "qwen": b,
                        "usable_near_target_count_gain": p["usable_near_target_n"] - b["usable_near_target_n"]}
    return {
        "measure": "Unrounded mean of locked examiner TR/CC/LR/GRA; usable and within target ±0.5 jointly.",
        "metadata": metadata, "planned_essays": 30, "question_clusters": 3,
        "primary_comparison": {"fixed_policy": {str(t): p for t, p in POLICY.items()},
            "policy": policy, "qwen": qwen, "usable_near_target_count_gain": gain,
            "usable_near_target_percentage_point_gain": gain / 12 * 100,
            "operational_gain_hurdle_met": gain >= 3,
            "paired_outcomes": dict(Counter(p["outcome"] for p in pairs)), "pairs": pairs},
        "anchors": anchors, "by_question": questions,
        "by_target_and_provider": {str(t): {p: summarise([r for r in cases if r["target"] == t and r["provider"] == p])
            for p in sorted({r["provider"] for r in cases if r["target"] == t})} for t in POLICY},
        "auxiliary": {"n": 6, "interpretation": "Exploratory middle-band challenger outputs; never substituted into the fixed primary policy.",
                      "cases": [r["review_id"] for r in groups["auxiliary"]]},
        "limitations": [
            "Three question clusters and one draw per cell; descriptive operational evidence, not statistical certification.",
            "Questions have earlier development use; outputs are new, questions are not wholly unseen.",
            "No validation of target 3.5, continuous range boundaries, scorer reliability or downstream student performance.",
            "Target MAE denominators exclude unscored essays; all planned cells remain in usable-yield denominators.",
            "Component distributions and paired differences are not distances to invented equal-component targets.",
            "Auxiliary or posthoc best-model policies need fresh confirmation.",
        ], "cases": sorted(cases, key=lambda r: r["review_id"]),
    }


def fmt(value):
    return "—" if value is None else f"{value:.3f}"


def report(metrics):
    c = metrics["primary_comparison"]
    lines = ["# Generator routing pilot examiner comparison", "",
        "This report uses all 30 planned cells and the final examiner judgments. The fixed routing policy is GPT at targets 3, 4 and 5.5, and Grok at 4.5. Qwen supplies the 12 matched comparator essays; six challenger outputs remain auxiliary.", "",
        "## Fixed primary comparison", "",
        "| Strategy | Planned | Scored | Usable near target | Target MAE | Signed target bias |",
        "|---|---:|---:|---:|---:|---:|"]
    for title, s in (("Fixed routing policy", c["policy"]), ("Qwen only", c["qwen"])):
        lines.append(f"| {title} | {s['planned_n']} | {s['scored_n']} | {s['usable_near_target_n']}/{s['planned_n']} | {fmt(s['target_mae'])} | {fmt(s['signed_target_bias'])} |")
    lines += ["", f"Usable-near-target gain: **{c['usable_near_target_count_gain']:+d}/12 ({c['usable_near_target_percentage_point_gain']:+.1f} percentage points)**. The study-defined gain hurdle of three additional usable essays is {'met' if c['operational_gain_hurdle_met'] else 'not met'}.",
        f"Paired outcomes: {c['paired_outcomes'].get('win', 0)} wins, {c['paired_outcomes'].get('tie', 0)} ties and {c['paired_outcomes'].get('loss', 0)} losses for the fixed routing policy.",
        "", "Usable near target requires an accepted, intact, scored response; Natural/Fairly natural with non-low rating confidence; and a raw four-criterion mean within ±0.5 of the assigned target. A credible incomplete argument is not technical truncation. Off-target usable essays may still contribute training data under their achieved scores.", "",
        "## Anchor decisions", "", "| Target | Primary model | Primary usable | Qwen usable | Operational screening decision |",
        "|---:|---|---:|---:|---|"]
    for t, x in metrics["anchors"].items():
        lines.append(f"| {t} | {x['primary_model']} | {x['primary']['usable_near_target_n']}/3 | {x['qwen']['usable_near_target_n']}/3 | {x['screening_decision'].replace('_', ' ')} |")
    lines += ["", "At least 2/3 usable responses makes an anchor eligible for limited expansion review, not automatically approved. Check naturalness, confidence, paired Qwen results and question dependence. A qualifying anchor without an overall gain supports local supplementation only. Do not extrapolate between anchors.", "",
        "## Results by provider and target", "", "| Target | Provider | Scored/planned | Mean | MAE | Usable near target | Natural / Fairly / Slightly / Forced / unassessed |",
        "|---:|---|---:|---:|---:|---:|---|"]
    for t, models in metrics["by_target_and_provider"].items():
        for provider, s in models.items():
            counts = " / ".join(str(s["naturalness"].get(n, 0)) for n in (*NATURALNESS, "unassessed"))
            lines.append(f"| {t} | {provider} | {s['scored_n']}/{s['planned_n']} | {fmt(s['mean_score'])} | {fmt(s['target_mae'])} | {s['usable_near_target_n']}/{s['planned_n']} | {counts} |")
    lines += ["", "## Question dependence", "", "| Question | Primary usable | Qwen usable | Gain |", "|---|---:|---:|---:|"]
    for q, s in metrics["by_question"].items():
        lines.append(f"| {q} | {s['primary']['usable_near_target_n']}/4 | {s['qwen']['usable_near_target_n']}/4 | {s['usable_near_target_count_gain']:+d} |")
    lines += ["", "## Reference and limits", "",
        f"Reviewer: {metrics['metadata']['reviewer']}. Round A: {metrics['metadata']['round_a_date']}; Round B: {metrics['metadata']['round_b_date']}. Assistance: {metrics['metadata']['assistance']}. Final judgments were confirmed locked before unblinding.", "",
        *[f"- {x}" for x in metrics["limitations"]], "",
        "The JSON and case table preserve individual four-criterion scores, raw means, confidence, decisions, achieved-score distributions and paired component differences. No criterion-specific target is inferred from the requested overall anchor.", ""]
    return "\n".join(lines)


def write_analysis(out, metrics, provenance):
    out = Path(out)
    columns = ["review_id", "provider", "question_id", "target", "policy_role", *CRITERIA,
               "raw_mean", "signed_target_error", "absolute_target_error", "naturalness",
               "score_confidence", "naturalness_confidence", "integrity", "decision",
               "usable", "usable_near_target", "word_count", "notes"]
    buf = StringIO(newline="")
    writer = csv.DictWriter(buf, columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(metrics["cases"])
    files = {"metrics.json": json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
             "cases.csv": buf.getvalue(), "REPORT_EN.md": report(metrics)}
    manifest = {"provenance": provenance, "files": {
        name: hashlib.sha256(content.encode()).hexdigest() for name, content in files.items()}}
    files["analysis_manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    with exclusive_run_lock(out / "analysis_manifest.json"):
        unknown = {p.name for p in out.iterdir()} - set(files) - {"analysis_manifest.json.lock"}
        if unknown:
            raise ValueError("Choose a separate analysis directory; unrelated files are present")
        for name, content in files.items():
            p = out / name
            if p.exists() and p.read_bytes() != content.encode("utf-8"):
                raise ValueError(f"Existing analysis differs: {name}; use a new --out-dir")
        for name, content in files.items():
            if not (out / name).exists():
                atomic_write_text(out / name, content)
    return metrics


def run_analysis(run, scores_path, metadata_path, out_dir):
    # Lazy import keeps validation/calculation independently testable and offline.
    from scripts.synthetic_generation import run_generator_routing_pilot as runner
    run, scores_path, metadata_path, out_dir = map(Path, (run, scores_path, metadata_path, out_dir))
    plan = runner.load_plan(run)
    runner.verify(run, plan)
    packet = run / "examiner_packet" / "essays.jsonl"
    neutral = read_jsonl(packet)
    if len(neutral) != 30 or {r["review_id"] for r in neutral} != {j["review_id"] for j in plan["jobs"]}:
        raise ValueError("Prepare the complete, verified 30-essay examiner packet first")
    by_id = {r["review_id"]: r for r in neutral}
    for job in plan["jobs"]:
        result = read_json(run / "generation" / "results" / f"{job['review_id']}.json")
        row = by_id[job["review_id"]]
        if row["prompt"] != job["question"] or row["essay"] != result["essay"]:
            raise ValueError(f"Neutral packet differs from verified generation: {job['review_id']}")
    metadata = read_json(metadata_path)
    metrics = analyse(plan, read_csv(scores_path), metadata, neutral)
    provenance = {"run_dir": str(run.resolve()), "plan_digest": digest(plan),
                  "scores_path": str(scores_path.resolve()), "scores_sha256": sha256_file(scores_path),
                  "review_metadata_path": str(metadata_path.resolve()), "review_metadata_sha256": sha256_file(metadata_path),
                  "neutral_packet_sha256": sha256_file(packet), "analysis_script_sha256": sha256_file(Path(__file__))}
    write_analysis(out_dir, metrics, provenance)
    print(f"Analysed 30 final judgments and 12 fixed-policy pairs offline. Report: {out_dir / 'REPORT_EN.md'}")
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--scores", type=Path, required=True, help="Complete final examiner CSV, not model scores")
    parser.add_argument("--review-metadata", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        run_analysis(args.run_dir, args.scores, args.review_metadata, args.out_dir)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Routing analysis stopped: {exc}\n")


if __name__ == "__main__":
    main()
