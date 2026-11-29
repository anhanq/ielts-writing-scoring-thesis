#!/usr/bin/env python3
"""Summarise locked human scores for the three-model generation pilot."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "experiments/upper_band_generator_comparison/v1"
RUN = STUDY / "runs/run_01"
REVIEW = STUDY / "examiner_review"
OLD_SCORES = ROOT / "experiments/score_spectrum_qualification/v1/review_run_01/examiner_scores_received_EN.csv"
CRITERIA = ("TR", "CC", "LR", "GRA")


def csv_by_id(path: Path) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return {row["review_id"]: row for row in csv.DictReader(file)}


def rounded(raw: float) -> float:
    return math.floor(raw * 2 + 0.5) / 2


def make_case(meta: dict, scores: dict) -> dict:
    components = {key: float(scores[key]) for key in CRITERIA}
    raw = mean(components.values())
    return {
        "review_id": meta["review_id"], "provider": meta["provider"],
        "condition": meta["condition"], "target": meta["target"],
        "question_id": meta["question_id"], "draw": meta["draw"],
        **components, "raw_mean": raw, "study_rounded": rounded(raw),
        "signed_error": raw - meta["target"],
        "absolute_error": abs(raw - meta["target"]),
        "naturalness": scores["naturalness"],
    }


def summary(cases: list[dict]) -> dict:
    if not cases:
        raise ValueError("Empty comparison group")
    return {
        "n": len(cases),
        "mean_raw": mean(x["raw_mean"] for x in cases),
        "signed_error": mean(x["signed_error"] for x in cases),
        "mae_raw_mean": mean(x["absolute_error"] for x in cases),
        "within_half_band": sum(x["absolute_error"] <= 0.5 for x in cases),
        "naturalness": dict(Counter(x["naturalness"] for x in cases)),
        "study_rounded": dict(sorted(Counter(str(x["study_rounded"]) for x in cases).items())),
        "mean_components": {key: mean(x[key] for x in cases) for key in CRITERIA},
    }


def main() -> None:
    fresh = csv_by_id(REVIEW / "round_b_final_scores.csv")
    reuse = json.loads((STUDY / "pilot_score_reuse_PRIVATE.json").read_text(encoding="utf-8"))["reused"]
    if len(fresh) != 69 or len(reuse) != 3:
        raise ValueError("Expected 69 fresh and 3 exact reused ratings")
    for item in reuse:
        id_ = item["current_review_id"]
        if id_ in fresh:
            raise ValueError(f"Reused rating overlaps a fresh rating: {id_}")
        fresh[id_] = {**item["scores"], "naturalness": item["naturalness"]}
    mapping = json.loads((RUN / "id_mapping_private.json").read_text(encoding="utf-8"))["items"]
    selected = {item["review_id"]: item for item in mapping if item["human_review"]}
    if len(selected) != 72 or set(fresh) != set(selected):
        raise ValueError("Human ratings do not match the frozen 72-case selection")
    cases = [make_case(meta, fresh[id_]) for id_, meta in selected.items()]
    by_id = {x["review_id"]: x for x in cases}

    historical = csv_by_id(OLD_SCORES)
    existing = defaultdict(dict)
    for meta in selected.values():
        if meta["condition"] != "existing_specification":
            continue
        key = (meta["target"], meta["question_id"])
        existing[key][meta["provider"]] = by_id[meta["review_id"]]
        old_id = meta["historical_gpt_review_id"]
        old_meta = {**meta, "review_id": old_id, "provider": "gpt"}
        old_case = make_case(old_meta, historical[old_id])
        if "gpt" in existing[key] and existing[key]["gpt"] != old_case:
            raise ValueError(f"Inconsistent historical GPT reference: {key}")
        existing[key]["gpt"] = old_case
    if len(existing) != 12 or any(set(group) != {"gpt", "grok", "qwen"} for group in existing.values()):
        raise ValueError("Expected 12 three-model, question-matched existing cells")
    existing_groups = {model: [group[model] for group in existing.values()]
                       for model in ("gpt", "grok", "qwen")}

    wins = Counter()
    versus_gpt = {model: Counter() for model in ("grok", "qwen")}
    for group in existing.values():
        g, q = group["grok"]["absolute_error"], group["qwen"]["absolute_error"]
        wins["grok" if g < q else "qwen" if q < g else "tie"] += 1
        for model in versus_gpt:
            m, base = group[model]["absolute_error"], group["gpt"]["absolute_error"]
            versus_gpt[model]["better" if m < base else "worse" if m > base else "tie"] += 1

    revised = {model: [x for x in cases if x["condition"] == "revised_upper"
                       and x["provider"] == model]
               for model in ("gpt", "grok", "qwen")}
    upper_pairs = {}
    for model, group in revised.items():
        pairs = []
        for question_id in sorted({x["question_id"] for x in group}):
            for draw in (1, 2):
                low = next(x for x in group if x["target"] == 8 and
                           x["question_id"] == question_id and x["draw"] == draw)
                high = next(x for x in group if x["target"] == 9 and
                            x["question_id"] == question_id and x["draw"] == draw)
                pairs.append({"question_id": question_id, "draw": draw,
                              "target_8_id": low["review_id"], "target_9_id": high["review_id"],
                              "raw_gap": high["raw_mean"] - low["raw_mean"],
                              "rounded_gap": high["study_rounded"] - low["study_rounded"]})
        upper_pairs[model] = {
            "pairs": pairs,
            "mean_raw_gap": mean(x["raw_gap"] for x in pairs),
            "positive_raw_pairs": sum(x["raw_gap"] > 0 for x in pairs),
            "positive_rounded_pairs": sum(x["rounded_gap"] > 0 for x in pairs),
        }

    manifest = json.loads((RUN / "run_manifest.json").read_text(encoding="utf-8"))
    costs = defaultdict(list)
    for item in manifest["items"].values():
        if item["status"] != "complete":
            raise ValueError("Run is not complete")
        costs[item["provider"]].append(item["attempts"][-1]["estimated_cost_usd"])
    changes = list(csv.DictReader((REVIEW / "round_b_change_log.csv").open(newline="", encoding="utf-8")))
    if len(changes) != 4:
        raise ValueError("Expected four Round A-to-B field changes")

    output = {
        "measure": "Absolute distance between the unrounded four-criterion mean and the requested target",
        "case_counts": {"new_human": 69, "exact_pilot_reuse": 3, "human_scored_new_run": 72,
                        "historical_gpt_comparators": 12, "unreviewed_new_responses": 24},
        "round_ab_field_changes": changes,
        "all_selected": summary(cases),
        "existing_specification_matched": {
            "by_model": {model: summary(group) for model, group in existing_groups.items()},
            "by_region": {region: {model: summary([x for x in group if condition(x["target"])])
                                   for model, group in existing_groups.items()}
                          for region, condition in {
                              "2_to_3": lambda t: t <= 3,
                              "4_to_7_5": lambda t: 4 <= t <= 7.5,
                              "8_to_9": lambda t: t >= 8,
                          }.items()},
            "grok_vs_qwen_absolute_error_wins": dict(wins),
            "vs_historical_gpt_absolute_error_wins": {k: dict(v) for k, v in versus_gpt.items()},
        },
        "lower_midpoint": {
            model: {str(target): summary([x for x in cases if x["condition"] == "lower_midpoint"
                                          and x["provider"] == model and x["target"] == target])
                    for target in (2.5, 3.5)}
            for model in ("gpt", "grok", "qwen")
        },
        "revised_upper": {
            model: {"all": summary(group),
                    "by_target": {str(target): summary([x for x in group if x["target"] == target])
                                  for target in (8, 8.5, 9)},
                    "paired_8_9": upper_pairs[model]}
            for model, group in revised.items()
        },
        "accepted_response_estimated_api_cost_usd": {
            model: {"calls": len(values), "total": sum(values), "per_call": mean(values)}
            for model, values in costs.items()
        },
    }
    (REVIEW / "human_model_metrics_PRIVATE.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Computed matched human-review metrics for 72 new-run essays and 12 historical GPT comparators.")


if __name__ == "__main__":
    main()
