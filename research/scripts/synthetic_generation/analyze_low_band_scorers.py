#!/usr/bin/env python3
"""Offline agreement analysis of four complete LP12 scoring conditions.

No examiner labels are consumed. Score disagreement is not scoring accuracy.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
from itertools import combinations
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file
from scripts.synthetic_generation import score_low_band_prompt_polish_effort as effort
from scripts.synthetic_generation import score_low_band_prompt_polish_gpt as gpt

CRITERIA = ("TR", "CC", "LR", "GRA")
SCORERS = ("claude_medium", "claude_high", "gpt", "gemini")
IDS = effort.IDS
DEFAULT_OUTPUT = effort.DEFAULT_RUN / "analysis_20261121_PRIVATE"


def load_verified(effort_run=effort.DEFAULT_RUN, gpt_run=gpt.DEFAULT_RUN):
    packet, gp = effort.load_packet(effort_run), gpt.load_packet(gpt_run)
    if packet["rows"] != gp["rows"]:
        raise ValueError("Different neutral essays across scorer packets")
    for name in ("scoring_prompt.txt", "scoring_schema.json"):
        if (Path(effort_run)/"neutral_packet"/name).read_bytes() != (Path(gpt_run)/"neutral_packet"/name).read_bytes():
            raise ValueError("Different common scoring instructions or schema: " + name)
    if packet["manifest"]["rubric_sha256"] != gp["manifest"]["rubric_sha256"]:
        raise ValueError("Different official rubric")
    labels, journals = {}, {}
    for name in effort.SCORERS:
        labels[name], journals[name] = effort.verified_labels(effort_run, name, packet)
    labels["gpt"], journals["gpt"], _ = gpt.verify(gpt_run, gp)
    validate_labels(labels, packet["rows"])
    return labels, journals, packet


def validate_labels(labels, rows):
    if set(labels) != set(SCORERS):
        raise ValueError("Expected all four scoring conditions")
    hashes = {r["review_id"]: effort.stable_hash(r) for r in rows}
    if set(hashes) != set(IDS):
        raise ValueError("Expected twelve neutral source IDs")
    for name, group in labels.items():
        if set(group) != set(IDS):
            raise ValueError("Complete all twelve responses before analysis: " + name)
        for rid, label in group.items():
            if label["input_sha256"] != hashes[rid]:
                raise ValueError("Different essay input: " + name + "/" + rid)
            if label["task2_mean_raw"] != statistics.mean(label["scores"][c] for c in CRITERIA):
                raise ValueError("Incorrect raw criterion mean: " + name + "/" + rid)


def pair_metrics(labels, a, b, ids=IDS):
    ids = tuple(ids)
    if not ids:
        raise ValueError("A paired comparison requires at least one essay")
    by_criterion = {c: [labels[a][rid]["scores"][c] - labels[b][rid]["scores"][c] for rid in ids]
                    for c in CRITERIA}
    pooled = [d for ds in by_criterion.values() for d in ds]
    means = [labels[a][rid]["task2_mean_raw"] - labels[b][rid]["task2_mean_raw"] for rid in ids]
    return {"scorer_a": a, "scorer_b": b, "signed_difference_convention": "A minus B",
        "n_essays": len(ids), "n_criterion_ratings": len(pooled),
        "raw_mean_signed_difference": statistics.mean(means),
        "raw_mean_absolute_disagreement": statistics.mean(abs(d) for d in means),
        "raw_mean_exact_count": sum(d == 0 for d in means),
        "raw_mean_within_half_count": sum(abs(d) <= .5 for d in means),
        "criterion_mean_absolute_disagreement": statistics.mean(abs(d) for d in pooled),
        "criterion_exact_count": sum(d == 0 for d in pooled),
        "criterion_within_half_count": sum(abs(d) <= .5 for d in pooled),
        "criterion_at_least_one_band_count": sum(abs(d) >= 1 for d in pooled),
        "essays_with_at_least_one_band_difference": [rid for rid in ids if any(
            abs(labels[a][rid]["scores"][c]-labels[b][rid]["scores"][c]) >= 1 for c in CRITERIA)],
        "max_criterion_difference": max(abs(d) for d in pooled),
        "by_criterion": {c: {"mean_signed_difference": statistics.mean(ds),
            "mean_absolute_disagreement": statistics.mean(abs(d) for d in ds),
            "a_higher": sum(d > 0 for d in ds), "same": sum(d == 0 for d in ds),
            "a_lower": sum(d < 0 for d in ds)} for c, ds in by_criterion.items()}}


def summarize(labels, journals):
    scorers = {}
    for name in SCORERS:
        group = labels[name]
        means = [group[rid]["task2_mean_raw"] for rid in IDS]
        scorers[name] = {"n": len(group), "mean_raw_score": statistics.mean(means),
            "mean_raw_range": [min(means), max(means)],
            "criterion_means": {c: statistics.mean(group[rid]["scores"][c] for rid in IDS) for c in CRITERIA},
            "naturalness": dict(Counter(group[rid]["naturalness"] for rid in IDS)),
            "adjudication_ids": [rid for rid in IDS if group[rid]["needs_adjudication"]],
            "attempts": sum(len(item["attempts"]) for item in journals[name]["items"].values())}
    paired = [pair_metrics(labels, a, b) for a, b in combinations(SCORERS, 2)]
    changes = []
    for rid in IDS:
        left, right = labels["claude_medium"][rid], labels["claude_high"][rid]
        changed = {c: {"medium": left["scores"][c], "high": right["scores"][c],
                       "delta": right["scores"][c]-left["scores"][c]}
                   for c in CRITERIA if left["scores"][c] != right["scores"][c]}
        changes.append({"review_id": rid, "changed_criteria": changed,
                        "mean_delta_high_minus_medium": right["task2_mean_raw"]-left["task2_mean_raw"]})
    return {"scope": "Descriptive agreement among model ratings; no examiner-reference accuracy metrics",
        "scorers": scorers, "pairwise_agreement": paired,
        "claude_high_minus_medium": pair_metrics(labels, "claude_high", "claude_medium"),
        "claude_per_essay_changes": changes,
        "sensitivity_excluding_medium_retry_LP003": pair_metrics(labels, "claude_high", "claude_medium", [r for r in IDS if r != "LP003"]),
        "limitations": ["Twelve essays on three questions in a narrow intended score region.",
            "One accepted response per condition and essay does not establish repeatability.",
            "LP003 medium required a technical retry for four LR quotes; its first response was rejected by the frozen 1-3-quote rule.",
            "GPT generated the essays and is a same-family diagnostic scorer.",
            "Agreement, target proximity and model adjudication flags do not establish accuracy or replace examiner review."]}


def csv_text(rows):
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue()


def usage_by_condition(journals):
    out = {}
    for name in SCORERS:
        folder = gpt.DEFAULT_RUN/"gpt" if name == "gpt" else effort.DEFAULT_RUN/name
        accepted, rejected = [], []
        for rid, item in journals[name]["items"].items():
            for n, attempt in enumerate(item["attempts"], 1):
                _, path = effort.runtime.attempt_paths(folder, rid, n)
                envelope = json.loads(path.read_text())
                raw = envelope["raw_response"]
                usage = raw.get("usage", raw.get("usageMetadata", {}))
                if name == "gemini":
                    fields = {k: usage[k] for k in ("promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount", "totalTokenCount")}
                else:
                    fields = {k: usage[k] for k in ("input_tokens", "output_tokens")}
                    details = usage.get("output_tokens_details", {})
                    fields.update(details)
                    if name == "gpt":
                        fields["cached_input_tokens"] = usage.get("input_tokens_details", {}).get("cached_tokens", 0)
                if "elapsed_seconds" in envelope:
                    fields["elapsed_seconds"] = envelope["elapsed_seconds"]
                record = {"review_id": rid, "attempt": n, "reported_usage": fields}
                if n == len(item["attempts"]):
                    accepted.append(record)
                else:
                    record["validation_error"] = attempt.get("validation_error")
                    rejected.append(record)
        keys = {k for r in accepted for k in r["reported_usage"]}
        out[name] = {"accepted_count": len(accepted),
            "accepted_totals": {k: sum(r["reported_usage"].get(k, 0) for r in accepted) for k in sorted(keys)},
            "accepted_means": {k: statistics.mean(r["reported_usage"][k] for r in accepted if k in r["reported_usage"]) for k in sorted(keys)},
            "earlier_attempts": rejected,
            "note": "Provider-reported token fields retained; tokenization and accounting differ by provider. Sum of request elapsed seconds is not concurrent run wall time. No current price or monetary savings inferred."}
    return out


def analyze(output=DEFAULT_OUTPUT):
    labels, journals, packet = load_verified()
    summary = summarize(labels, journals)
    summary["usage"] = usage_by_condition(journals)
    summary["analysis_script_sha256"] = sha256_file(Path(__file__))
    summary["source_packet_sha256"] = effort.stable_hash(packet["manifest"])
    summary["verified_same_essays_rubric_prompt_schema"] = True
    per_essay, per_criterion = [], []
    for rid in IDS:
        row = {"review_id": rid}
        for name in SCORERS:
            label = labels[name][rid]
            row[name+"_mean"] = label["task2_mean_raw"]
            row[name+"_naturalness"] = label["naturalness"]
        row["claude_high_minus_medium"] = labels["claude_high"][rid]["task2_mean_raw"]-labels["claude_medium"][rid]["task2_mean_raw"]
        per_essay.append(row)
        for criterion in CRITERIA:
            per_criterion.append({"review_id": rid, "criterion": criterion,
                **{name: labels[name][rid]["scores"][criterion] for name in SCORERS},
                "claude_high_minus_medium": labels["claude_high"][rid]["scores"][criterion]-labels["claude_medium"][rid]["scores"][criterion]})
    pairs = []
    for row in summary["pairwise_agreement"]:
        pairs.append({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items() if k != "by_criterion"})
    output = Path(output)
    atomic_write_json(output/"summary.json", summary)
    for name, rows in (("per_essay_scores.csv", per_essay), ("per_criterion_scores.csv", per_criterion), ("pairwise_agreement.csv", pairs)):
        atomic_write_text(output/name, csv_text(rows))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    analyze(args.output)
