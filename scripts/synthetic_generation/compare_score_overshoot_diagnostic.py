#!/usr/bin/env python3
"""Compute the frozen TN10 contrasts from confirmed examiner reviews, offline."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from itertools import product
import json
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.shared.file_io import atomic_write_json, atomic_write_text, sha256_file
from scripts.synthetic_generation import generate_score_overshoot_diagnostic as pilot

BASE = ROOT / "experiments/score_overshoot_diagnostic/v1"
CRITERIA = ("TR", "CC", "LR", "GRA")
ARMS = ("LOCAL", "SCORES", "PROFILE", "FULL")
FEATURES = ("GRA1", "GRA2", "GRA3", "GRA4")


def ref_metrics(rows, reference):
    gaps = {c: [r["observed"][c] - r[reference][c] for r in rows] for c in CRITERIA}
    raw = [r["raw_mean"] - mean(r[reference].values()) for r in rows]
    flat = [v for c in CRITERIA for v in gaps[c]]
    return {"criterion": {c: {"signed_gap": mean(v), "mae": mean(map(abs, v)),
                    "below": sum(x < 0 for x in v), "equal": v.count(0),
                    "above": sum(x > 0 for x in v)} for c, v in gaps.items()},
            "component_mae": mean(map(abs, flat)), "component_signed_gap": mean(flat),
            "raw_mean_signed_gap": mean(raw), "raw_mean_mae": mean(map(abs, raw))}


def language(rows):
    counts = [r["language_counts"] for r in rows]
    n = sum(c["total_sentences"] for c in counts)
    ef = sum(c["error_free_sentences"] for c in counts)
    complex_n = sum(c["complex_sentences_attempted"] for c in counts)
    complex_ok = sum(c["accurate_complex_sentences"] for c in counts)
    errors = sum(c["confirmed_grammar_punctuation_errors"] for c in counts)
    words = sum(c["word_count"] for c in counts)
    return {"total_sentences": n, "error_free_sentences": ef,
            "complex_attempts": complex_n, "accurate_complex": complex_ok,
            "confirmed_errors": errors, "words": words,
            "error_free_sentence_rate": ef / n, "complex_accuracy": complex_ok / complex_n,
            "simple_accuracy": (ef - complex_ok) / (n - complex_n),
            "complex_attempt_share": complex_n / n, "errors_per_100_words": errors * 100 / words}


def summarize(rows):
    profiled = [r for r in rows if r["condition"] in ("PROFILE", "FULL")]
    fidelity = Counter(v["judgment"] for r in profiled for v in r["fidelity"].values())
    return {"n": len(rows), "review_ids": [r["review_id"] for r in rows],
        "observed_mean": {c: mean(r["observed"][c] for r in rows) for c in CRITERIA},
        "raw_mean": mean(r["raw_mean"] for r in rows),
        "stored_reference": ref_metrics(rows, "stored_reference"),
        "fresh_reference": ref_metrics(rows, "fresh_reference"),
        "naturalness": dict(Counter(r["naturalness"] for r in rows)),
        "writing_pattern": dict(Counter(r["writing_pattern"] for r in rows)),
        "language": language(rows), "profile_fidelity": dict(fidelity) if profiled else None}


def contrast_value(row, name):
    if name == "GRA":
        return row["observed"]["GRA"]
    if name == "raw_mean":
        return row["raw_mean"]
    reference, measure = name.split(":")
    ref = row[reference + "_reference"]
    if measure == "component_mae":
        return mean(abs(row["observed"][c] - ref[c]) for c in CRITERIA)
    if measure == "gra_absolute_gap":
        return abs(row["observed"]["GRA"] - ref["GRA"])
    if measure == "gra_signed_gap":
        return row["observed"]["GRA"] - ref["GRA"]
    return abs(row["raw_mean"] - mean(ref.values()))


def paired(rows):
    blocks = {}
    for r in rows:
        blocks.setdefault(r["block_id"], {})[r["condition"]] = r
    specs = {"SCORES-LOCAL": {"SCORES": 1, "LOCAL": -1},
        "FULL-PROFILE": {"FULL": 1, "PROFILE": -1},
        "PROFILE-LOCAL": {"PROFILE": 1, "LOCAL": -1},
        "FULL-SCORES": {"FULL": 1, "SCORES": -1},
        "interaction": {"FULL": 1, "PROFILE": -1, "SCORES": -1, "LOCAL": 1}}
    measures = ["GRA", "raw_mean"] + [f"{ref}:{measure}" for ref in ("stored", "fresh")
        for measure in ("component_mae", "gra_absolute_gap", "gra_signed_gap", "raw_mean_absolute_gap")]
    result = {}
    for name, weights in specs.items():
        result[name] = {}
        for measure in measures:
            values = {block: sum(w * contrast_value(items[arm], measure)
                                 for arm, w in weights.items()) for block, items in blocks.items()}
            v = list(values.values())
            result[name][measure] = {"by_block": values, "mean": mean(v), "median": median(v),
                "min": min(v), "max": max(v), "negative": sum(x < 0 for x in v),
                "zero": v.count(0), "positive": sum(x > 0 for x in v)}
    return result


def compute():
    bundle = pilot.load_bundle()
    run = BASE / "runs/run_01"
    manifest = pilot.read_json(run / "run_manifest.json")
    pilot.verify_run(run, manifest, bundle)
    if manifest["config"] != pilot.frozen_config(bundle, pilot.validate_stage_a(bundle)):
        raise ValueError("Run differs from the frozen settings/code or source review snapshot")
    scores_path = BASE / "review_run_01/scores.json"
    reviews = pilot.read_json(scores_path)
    if not all(reviews.get(k) for k in ("round_a_locked_at", "round_b_locked_at", "round_c_metadata")):
        raise ValueError("Confirm review passes before comparison")
    scores = {r["review_id"]: r for r in reviews["items"]}
    mapping = pilot.read_json(run / "id_mapping_private.json")["items"]
    fresh_by_id = {r["review_id"]: r for r in pilot.read_json(BASE / "source_review/scores.json")["items"]}
    fresh = {m["record_id"]: fresh_by_id[m["review_id"]]
             for m in pilot.read_json(BASE / "source_review/private_mapping.json")["items"]}
    rows = []
    for m in mapping:
        r = scores[m["review_id"]]
        card = bundle["cards"][m["block_id"]]
        observed = {c: r[c] for c in CRITERIA}
        if any(type(v) not in (int, float) or not 0 <= v <= 9 or v * 2 != int(v * 2)
               for v in observed.values()):
            raise ValueError("Invalid submitted component grade")
        if r["round_c_review"]["status"] != "confirmed_2026-10-30":
            raise ValueError("Round C primary judgments need confirmation")
        rows.append({"review_id": m["review_id"], "condition": m["condition"],
            "block_id": m["block_id"], "prompt_id": card["prompt_id"],
            "source_profile": card["source_profile_record_id"], "observed": observed,
            "raw_mean": mean(observed.values()), "overall_submitted": r["overall_submitted"],
            "stored_reference": card["stored_component_reference"],
            "fresh_reference": {c: fresh[card["source_profile_record_id"]][c] for c in CRITERIA},
            "naturalness": r["naturalness"], "writing_pattern": r["round_c_review"]["writing_pattern_judgment"],
            "language_counts": r["round_b_counts"], "gra_features": r["gra_features"],
            "requested_levels": card["target_levels"] if m["condition"] in ("PROFILE", "FULL") else None,
            "fidelity": r["round_c_review"]["requested_profile_fidelity"],
            "focal_reviews": r["round_c_review"]["focal_difficulty_reviews"]})
    if len(rows) != 24 or len(scores) != 24:
        raise ValueError("Expected 24 distinct completed reviews")
    arms = {arm: summarize([r for r in rows if r["condition"] == arm]) for arm in ARMS}
    separation = {}
    for arm in ARMS:
        values = []
        for pid in bundle["design"]["question_ids"]:
            sub = {r["source_profile"]: r for r in rows if r["condition"] == arm and r["prompt_id"] == pid}
            lo, hi = sub["MS_14"], sub["MS_103"]
            values.append({"prompt_id": pid, "GRA": hi["observed"]["GRA"] - lo["observed"]["GRA"],
                "raw_mean": hi["raw_mean"] - lo["raw_mean"]})
        separation[arm] = {"by_question": values, "mean_GRA": mean(v["GRA"] for v in values),
            "mean_raw_mean": mean(v["raw_mean"] for v in values),
            "interpretation": "Sampling variation only" if arm == "LOCAL" else "Observed profile discrimination"}
    profiled = [r for r in rows if r["fidelity"] is not None]
    fidelity = {f: dict(Counter(r["fidelity"][f]["judgment"] for r in profiled)) for f in pilot.gen.FEATURES}
    exact, possible = {}, {}
    for f in FEATURES:
        exact[f] = sum(r["gra_features"][f]["observed_level"] == r["requested_levels"][f] for r in profiled)
        possible[f] = sum(r["requested_levels"][f] in set([r["gra_features"][f]["observed_level"]]
                    + r["gra_features"][f].get("plausible_levels", [])) for r in profiled)
    swaps = []
    for flags in product((False, True), repeat=3):
        altered = copy.deepcopy(rows)
        for pid, swap in zip(bundle["design"]["question_ids"], flags):
            if swap:
                pair = [r for r in altered if r["condition"] == "LOCAL" and r["prompt_id"] == pid]
                for field in ("stored_reference", "fresh_reference"):
                    pair[0][field], pair[1][field] = pair[1][field], pair[0][field]
        local = [r for r in altered if r["condition"] == "LOCAL"]
        swaps.append({"swap_flags": flags, "stored_reference": ref_metrics(local, "stored_reference"),
                      "fresh_reference": ref_metrics(local, "fresh_reference")})
    paths = [scores_path, run / "run_manifest.json", run / "id_mapping_private.json",
        BASE / "source_review/scores.json", BASE / "source_review/private_mapping.json",
        BASE / "generation_cards.json", BASE / "review_run_01/round_c_reviews.json"]
    return {"analysis_date": "2026-10-30", "api_calls": 0,
        "input_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in paths},
        "arms": arms, "paired_contrasts": paired(rows), "profile_separation": separation,
        "source_reference_separation": {"stored_GRA": 1.0, "fresh_GRA": 0.5,
            "stored_raw_mean": 0.75, "fresh_raw_mean": 0.875},
        "profile_fidelity": fidelity, "strict_GRA_exact_matches_of_12": exact,
        "possible_GRA_matches_allowing_declared_alternatives_of_12": possible,
        "writing_pattern_naturalness_crosstab": {judgment: dict(Counter(r["naturalness"] for r in rows
            if r["writing_pattern"] == judgment)) for judgment in ("Met", "Partly met")},
        "local_reference_assignment_sensitivity": swaps,
        "local_question_baseline": {pid: {"raw_mean": mean(r["raw_mean"] for r in rows
            if r["condition"] == "LOCAL" and r["prompt_id"] == pid),
            "GRA": mean(r["observed"]["GRA"] for r in rows if r["condition"] == "LOCAL" and r["prompt_id"] == pid)}
            for pid in bundle["design"]["question_ids"]}, "per_essay": rows}


def tables(result):
    lines = ["# TN10 numerical comparison", "", "Primary reference: stored component scores. Sensitivity reference: fresh source rereads. Raw means are unrounded component averages. LOCAL/PROFILE receive no numerical targets; their reference distances are not numerical-instruction failures.", "",
        "| Arm | n | Raw mean | GRA | Component MAE stored | GRA MAE stored | GRA signed gap stored | Component MAE fresh | GRA signed gap fresh |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, a in result["arms"].items():
        values = [a["raw_mean"], a["observed_mean"]["GRA"], a["stored_reference"]["component_mae"],
            a["stored_reference"]["criterion"]["GRA"]["mae"], a["stored_reference"]["criterion"]["GRA"]["signed_gap"],
            a["fresh_reference"]["component_mae"], a["fresh_reference"]["criterion"]["GRA"]["signed_gap"]]
        lines.append(f"| {arm} | 6 | " + " | ".join(f"{v:.4f}" for v in values) + " |")
    lines += ["", "## Paired effects", "", "| Contrast | Mean GRA change | Mean raw-mean change | GRA negative / zero / positive blocks |", "|---|---:|---:|---|"]
    for name, c in result["paired_contrasts"].items():
        v = c["GRA"]
        lines.append(f"| {name} | {v['mean']:+.4f} | {c['raw_mean']['mean']:+.4f} | {v['negative']} / {v['zero']} / {v['positive']} |")
    lines += ["", "## Observed language and naturalness", "", "| Arm | Natural / Fairly / Slightly / Clearly forced | Writing pattern Met | Error-free sentences | Complex accuracy | Simple accuracy | Errors/100 words |", "|---|---|---:|---:|---:|---:|---:|"]
    for arm, a in result["arms"].items():
        l = a["language"]
        ns = " / ".join(str(a["naturalness"].get(k, 0)) for k in pilot.NATURALNESS)
        lines.append(f"| {arm} | {ns} | {a['writing_pattern'].get('Met',0)}/6 | {l['error_free_sentence_rate']:.1%} | {l['complex_accuracy']:.1%} | {l['simple_accuracy']:.1%} | {l['errors_per_100_words']:.2f} |")
    lines += ["", "## Feature fidelity across 12 profile responses", "", "| Feature | Met | Partly met | Not met | Uncertain |", "|---|---:|---:|---:|---:|"]
    for f, counts in result["profile_fidelity"].items():
        lines.append(f"| {f} | " + " | ".join(str(counts.get(k, 0)) for k in ("Met", "Partly met", "Not met", "Uncertain")) + " |")
    lines += ["", "Full block-level contrasts, assignment sensitivity and per-response records are in metrics.json. Counts are reviewer-reported under the submitted conventions; arithmetic does not independently validate grammar classifications.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=BASE / "comparison_run_01")
    args = parser.parse_args(argv)
    result = compute()
    atomic_write_json(args.output_dir / "metrics.json", result)
    atomic_write_text(args.output_dir / "comparison_tables_EN.md", tables(result))
    print("Computed 24 confirmed reviews, six paired blocks and eight LOCAL-reference assignments; API calls: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
