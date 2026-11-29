"""Offline examiner comparison and review-workload replay for the Grok pilot."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import statistics

from scripts.shared.file_io import atomic_write_csv, atomic_write_json, atomic_write_text
from scripts.synthetic_generation.compare_three_graders import CRITERIA, aggregate, stable_hash

SCORERS = ("claude", "jev", "grok")
REGIONS = ("below_5", "5_to_below_8", "8_or_above")
REVIEW_FRACTIONS = (0, .1, .2, .3, .5)
TOLERANCE = 1e-9
POLICIES = (
    ("claude_with_jev", "claude", ("jev",)),
    ("jev_with_claude", "jev", ("claude",)),
    ("claude_with_jev_grok", "claude", ("jev", "grok")),
    ("jev_with_claude_grok", "jev", ("claude", "grok")),
    ("grok_with_claude_jev", "grok", ("claude", "jev")),
)


def _region(value: float) -> str:
    if value < 5:
        return "below_5"
    if value < 8:
        return "5_to_below_8"
    return "8_or_above"


def _scores(value: dict, review_id: str) -> dict:
    if set(value) != set(CRITERIA):
        raise ValueError(f"Missing or unexpected criterion scores for {review_id}")
    if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 9
           for v in value.values()):
        raise ValueError(f"Invalid criterion score for {review_id}")
    return {c: float(value[c]) for c in CRITERIA}


def _build_cases(rows: list[dict], reference: dict, labels: dict) -> list[dict]:
    ids = [r["review_id"] for r in rows]
    if (len(ids) != 54 or len(set(ids)) != 54 or set(reference["cases"]) != set(ids)
            or any(set(values) != set(ids) for values in labels.values())):
        raise ValueError("Expected the same 54 unique essays for the examiner and all scorers")
    cases = []
    for row in rows:
        rid = row["review_id"]
        if (set(row) != {"review_id", "prompt", "essay"}
                or any(not isinstance(row[k], str) or not row[k].strip() for k in ("prompt", "essay"))):
            raise ValueError(f"Invalid neutral input for {rid}")
        source = reference["cases"][rid]
        human = _scores(source["human_scores"], rid)
        human_mean = statistics.mean(human.values())
        for scorer in SCORERS:
            label = labels[scorer][rid]
            scores = _scores(label["scores"], rid)
            if (label["review_id"] != rid or label["scorer"] != scorer
                    or label["input_sha256"] != stable_hash(row)
                    or not math.isclose(label["task2_mean_raw"], statistics.mean(scores.values()),
                                        abs_tol=TOLERANCE)):
                raise ValueError(f"Prediction is not for the expected neutral essay: {scorer}/{rid}")
            cases.append({
                "review_id": rid, "scorer": scorer, "model": label["model"],
                "question_id": source["question_id"], "pair_id": source["pair_id"],
                "arm": source["arm"], "requested_target_metadata": source["requested_target"],
                "audit_route": source["audit_route"],
                "audit_reasons": json.dumps(source["audit_reasons"], ensure_ascii=False),
                "examiner_naturalness": source["examiner_naturalness"],
                "examiner_decision": source["examiner_decision"],
                "examiner_region": _region(human_mean), "examiner_mean": human_mean,
                "model_mean": statistics.mean(scores.values()), "out_of_range": False,
                **{f"examiner_{c}": human[c] for c in CRITERIA},
                **{f"model_{c}": scores[c] for c in CRITERIA},
            })
    return cases


def _paired(cases: list[dict]) -> dict:
    by_scorer = {s: {r["review_id"]: r for r in cases if r["scorer"] == s} for s in SCORERS}
    comparisons = {}
    for baseline in ("claude", "jev"):
        differences = []
        for rid, row in by_scorer["grok"].items():
            prior = by_scorer[baseline][rid]
            differences.append(abs(row["model_mean"] - row["examiner_mean"])
                               - abs(prior["model_mean"] - prior["examiner_mean"]))
        comparisons[baseline] = {
            "n": len(differences),
            "mean_absolute_error_difference_grok_minus_baseline": statistics.mean(differences),
            "grok_closer": sum(v < -TOLERANCE for v in differences),
            "tie": sum(abs(v) <= TOLERANCE for v in differences),
            "grok_farther": sum(v > TOLERANCE for v in differences),
        }
    return comparisons


def _risk_coverage(cases: list[dict]) -> list[dict]:
    by_scorer = {s: {r["review_id"]: r for r in cases if r["scorer"] == s} for s in SCORERS}
    records = []
    for policy, source, peers in POLICIES:
        own = by_scorer[source]
        risk = {
            rid: max(abs(row[f"model_{c}"] - by_scorer[other][rid][f"model_{c}"])
                     for other in peers for c in CRITERIA)
            for rid, row in own.items()
        }
        order = sorted(own, key=lambda rid: (-risk[rid], rid))
        for fraction in REVIEW_FRACTIONS:
            n_review = math.ceil(len(order) * fraction)
            automatic = [own[rid] for rid in order[n_review:]]
            summary = aggregate(automatic)
            bad_means = sum(abs(r["model_mean"] - r["examiner_mean"]) > .5 + TOLERANCE
                            for r in automatic)
            bad_criteria = sum(any(abs(r[f"model_{c}"] - r[f"examiner_{c}"]) >= 1 - TOLERANCE
                                   for c in CRITERIA) for r in automatic)
            records.append({
                "policy": policy, "label_source": source, "peer_scoring": list(peers),
                "requested_review_fraction": fraction,
                "review_n": n_review, "review_fraction": n_review / len(order),
                "automatic_n": len(automatic), "automatic_fraction": len(automatic) / len(order),
                "automatic_mean_mae": summary["study_mean_mae"],
                "automatic_mean_bias": summary["study_mean_bias"],
                "automatic_within_half": summary["within_half_mean"],
                "automatic_component_mae": summary["component_mae"],
                "automatic_mean_errors_above_half": bad_means,
                "automatic_mean_error_rate_above_half": bad_means / len(automatic),
                "automatic_criterion_errors_at_least_one": bad_criteria,
                "reviewed_ids": order[:n_review],
                "automatic_ids": order[n_review:],
            })
    return records


def _model_provenance(labels: dict) -> dict:
    result = {}
    for scorer, entries in labels.items():
        channels, efforts = Counter(), Counter()
        for label in entries.values():
            provenance = label.get("provenance", {})
            default_channel = "api" if scorer in {"jev", "grok"} else "not_recorded"
            channel = provenance.get("channel", label.get("channel", default_channel))
            default_effort = "not_applicable" if scorer == "jev" else "not_recorded"
            effort = provenance.get("effort", label.get("reasoning_effort", label.get("effort", default_effort)))
            channels[channel] += 1
            efforts[effort] += 1
        result[scorer] = {
            "model_counts": dict(Counter(label["model"] for label in entries.values())),
            "channel_counts": dict(channels), "reasoning_effort_counts": dict(efforts),
        }
    return result


def _number(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def _report(metrics: dict) -> str:
    lines = [
        "# Grok high scoring on the 54 examiner-reviewed mass-pilot essays", "",
        "The comparison reuses the locked examiner, Claude and Jev scores for these same essays. "
        "The arithmetic average of TR, CC, LR and GRA is the study Task 2 mean. "
        "QWK uses the existing half-band rounding convention.", "",
        "| Scorer | Mean MAE | Bias | Component MAE | Within ±0.5 | QWK |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for scorer, item in metrics["overall"].items():
        lines.append(f"| {scorer} | {item['study_mean_mae']:.3f} | {item['study_mean_bias']:+.3f} | "
                     f"{item['component_mae']:.3f} | {item['within_half_mean']:.1%} | "
                     f"{_number(item['qwk_half_band'])} |")
    lines.extend(["", "## Criterion agreement", "",
                  "| Scorer | TR MAE / bias | CC MAE / bias | LR MAE / bias | GRA MAE / bias |",
                  "|---|---:|---:|---:|---:|"])
    for scorer, item in metrics["overall"].items():
        values = [f"{item['criterion_mae'][c]:.3f} / {item['criterion_bias'][c]:+.3f}" for c in CRITERIA]
        lines.append(f"| {scorer} | " + " | ".join(values) + " |")
    for heading, key in (("Examiner band", "by_examiner_region"),
                         ("Audit selection", "by_audit_route"), ("Generation arm", "by_arm")):
        lines.extend(["", f"## {heading}", "",
                      "| Subset | n | Claude mean MAE | Jev mean MAE | Grok mean MAE |",
                      "|---|---:|---:|---:|---:|"])
        for group, scores in metrics[key].items():
            values = [_number(scores[s].get("study_mean_mae")) for s in SCORERS]
            lines.append(f"| {group} | {scores['claude']['n']} | " + " | ".join(values) + " |")
    lines.extend(["", "## Paired Grok comparison", "",
                  "| Baseline | MAE change, Grok minus baseline | Grok closer | Ties | Grok farther |",
                  "|---|---:|---:|---:|---:|"])
    for baseline, item in metrics["paired_grok"].items():
        lines.append(f"| {baseline} | {item['mean_absolute_error_difference_grok_minus_baseline']:+.3f} | "
                     f"{item['grok_closer']} | {item['tie']} | {item['grok_farther']} |")
    lines.extend(["", "## Model and channel provenance", "",
                  "| Scorer | Recorded model | Effort | Channel counts |", "|---|---|---|---|"])
    for scorer in SCORERS:
        configuration = metrics["model_provenance"][scorer]
        model_ids = ", ".join(configuration["model_counts"])
        efforts = ", ".join(configuration["reasoning_effort_counts"])
        channels = ", ".join(f"{channel} ({n})" for channel, n in configuration["channel_counts"].items())
        lines.append(f"| {scorer} | {model_ids} | {efforts} | {channels} |")
    lines.extend(["", "## Exploratory risk–coverage replay", "",
                  "The two-model policies use Claude–Jev disagreement and keep the named source as the label. "
                  "The three-model policies add Grok to the peer comparison or use Grok as the source. "
                  "For each policy, rank these 54 essays by the largest absolute criterion disagreement "
                  "between the proposed source and its named peers. The ranking uses only model predictions. "
                  "Break ties by ascending review ID. Review the first ceil(n × requested fraction) essays "
                  "and calculate label error on the remaining automatically accepted essays. "
                  "Every policy receives the same review budget at each requested fraction. Comparing the "
                  "two Claude-source policies or the two Jev-source policies shows the incremental effect "
                  "of adding Grok to the disagreement ranking.", "",
                  "| Policy | Review n / 54 | Automatic n | Automatic MAE | Automatic mean error >0.5 |",
                  "|---|---:|---:|---:|---:|"])
    for item in metrics["risk_coverage"]:
        lines.append(f"| {item['policy']} | {item['review_n']} | {item['automatic_n']} | "
                     f"{item['automatic_mean_mae']:.3f} | "
                     f"{item['automatic_mean_errors_above_half']}/{item['automatic_n']} |")
    metadata = metrics["review_metadata"]
    lines.extend([
        "", "## Scope and interpretation",
        "",
        "The 54 essays were selected by the original mandatory-routing and stratified-random rules. "
        "Their error rates describe this selected subset. The replay does not estimate savings or "
        "automatically accepted error in a future population. Original boundary, naturalness and "
        "integrity rules are outside the disagreement-only replay. Examiner scores supply the reference "
        "for error calculation. Any new routing policy needs a prospective check on fresh essays.",
        "",
        "A smaller component MAE and a smaller error of the four-criterion mean answer different "
        "questions because criterion errors can offset each other. Review workload depends on the "
        "target being predicted by the student. Compare risk and coverage at the same human review "
        "fraction before selecting a scorer or a referral policy.",
        "",
        f"Review provenance supplied with the benchmark is recorded in metrics.json. "
        f"Reviewer: {metadata.get('reviewer', 'not supplied')}. "
        f"Assessment date: {metadata.get('review_date', 'not supplied')}. "
        f"Assistance: {metadata.get('assistance', 'not supplied')}.",
        "",
        "The compared configurations include the original Claude channel mixture and effort setting. "
        "Model, effort and channel should accompany any performance interpretation. "
        "This offline report writes comparison files and preserves the original labeling records.",
        "",
        "Machine-readable details are in metrics.json, paired_cases.csv and risk_coverage.csv.",
        "",
    ])
    return "\n".join(lines)


def write_comparison(run: Path, rows: list[dict], reference: dict, grok_labels: dict):
    """Write an offline comparison of the three scorers on the frozen 54 cases."""
    labels = {**reference["prior_labels"], "grok": grok_labels}
    if set(labels) != set(SCORERS):
        raise ValueError("Expected exactly Claude, Jev and Grok labels")
    cases = _build_cases(rows, reference, labels)
    metrics = {
        "n": 54, "reference_sha256": stable_hash(reference),
        "neutral_sha256": stable_hash(rows), "grok_labels_sha256": stable_hash(grok_labels),
        "review_metadata": reference["review_metadata"],
        "model_provenance": _model_provenance(labels),
        "case_decisions": dict(Counter(x["examiner_decision"] for x in reference["cases"].values())),
        "overall": {}, "by_examiner_region": {}, "by_audit_route": {}, "by_arm": {},
        "by_question_id": {},
    }
    for scorer in SCORERS:
        own = [row for row in cases if row["scorer"] == scorer]
        metrics["overall"][scorer] = aggregate(own)
        for name, key in (("by_examiner_region", "examiner_region"), ("by_audit_route", "audit_route"),
                          ("by_arm", "arm"), ("by_question_id", "question_id")):
            groups = REGIONS if key == "examiner_region" else sorted({row[key] for row in own})
            for group in groups:
                metrics[name].setdefault(group, {})[scorer] = aggregate([row for row in own if row[key] == group])
    metrics["paired_grok"] = _paired(cases)
    metrics["risk_coverage"] = _risk_coverage(cases)
    out = Path(run) / "comparison_PRIVATE"
    atomic_write_csv(out / "paired_cases.csv", cases, list(cases[0]))
    coverage_csv = [{k: json.dumps(v) if isinstance(v, list) else v for k, v in item.items()}
                    for item in metrics["risk_coverage"]]
    atomic_write_csv(out / "risk_coverage.csv", coverage_csv, list(coverage_csv[0]))
    atomic_write_json(out / "metrics.json", metrics)
    atomic_write_text(out / "COMPARISON_EN.md", _report(metrics))
    print(f"Compared the three scorers on 54 examiner-reviewed essays: {out}")
    return out
