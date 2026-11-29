"""Compare the four frozen indirect runs against their same-arm direct baseline."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

import train_modernbert_overall as training
from train_trait_overall import MODELS, TRAITS

KEY_SHA = "f3b9a9b264cafc2a22b8368cbca477e67aeb05a35c35879e06c04202428c6558"


def by_id(path):
    rows = training.read_rows(path)
    result = {row["id"]: row for row in rows}
    if len(result) != 52 or len(rows) != 52:
        raise ValueError(f"{path}: expected 52 unique Cambridge IDs.")
    return result


def check_prediction(row, student):
    traits = row["traits"]
    if set(traits) != set(TRAITS) or not all(math.isfinite(x) and 0 <= x <= 9 for x in traits.values()):
        raise ValueError(f"{row['id']}: invalid criterion estimates.")
    if not math.isclose(sum(traits.values())/4, row["predicted"], abs_tol=1e-6):
        raise ValueError(f"{row['id']}: overall must equal the unrounded criterion mean.")
    if student == "gliclass":
        for name in TRAITS:
            probabilities = row["trait_band_probabilities"][name]
            if (set(probabilities) != {str(i/2) for i in range(4, 19)}
                    or any(not 0 <= v <= 1 for v in probabilities.values())
                    or not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-5)
                    or not math.isclose(sum(float(k)*v for k,v in probabilities.items()), traits[name], abs_tol=1e-5)):
                raise ValueError(f"{row['id']}: invalid GLiClass probabilities for {name}")


def compare(bundle, runs, key):
    if sha256(key.read_bytes()).hexdigest() != KEY_SHA:
        raise ValueError("The Cambridge reference key is not the locked release.")
    direct, gold = by_id(bundle / "direct_cambridge.jsonl"), by_id(key)
    ids = sorted(gold)
    if direct.keys() != gold.keys() or len({r["question_group"] for r in direct.values()}) != 52:
        raise ValueError("Expected paired predictions on one essay per Cambridge question.")
    labels = [gold[i]["overall"] for i in ids]
    samples = np.random.default_rng(42).integers(0, len(ids), size=(10000, len(ids)))
    summary = []
    for student, (_, base, revision) in MODELS.items():
        for arm in "BC":
            name = f"{student}_{arm}"
            run = runs / student / f"arm_{arm}_seed42/full"
            cfg = json.loads((run / "config_run.json").read_text())
            best = json.loads((run / "best.json").read_text())
            split = json.loads((bundle / arm / "manifest.json").read_text())
            if (cfg["base"] != base or cfg["revision"] != revision or cfg["traits"] != list(TRAITS)
                    or cfg["mode"] != "full" or cfg["seed"] != 42 or cfg["epochs"] != 3
                    or best["epochs_completed"] != 3 or cfg["train_file"] != split["files"]["train.jsonl"]
                    or cfg["dev_file"] != split["files"]["dev.jsonl"]):
                raise ValueError(f"{name}: training configuration differs from the locked comparison.")
            indirect = by_id(run / "cambridge_predictions.jsonl")
            if indirect.keys() != gold.keys():
                raise ValueError(f"{name}: unpaired predictions.")
            for row in indirect.values():
                check_prediction(row, student)
            a = [direct[i]["direct"][name] for i in ids]
            b = [indirect[i]["predicted"] for i in ids]
            old, new = training.metrics(labels, a), training.metrics(labels, b)
            delta = np.abs(np.subtract(b, labels)) - np.abs(np.subtract(a, labels))
            low, high = np.quantile(delta[samples].mean(axis=1), [.025, .975])
            record = {"student": student, "arm": arm, "n": len(ids), "direct_mae": old["mae"],
                      "indirect_mae": new["mae"], "delta_mae": float(delta.mean()),
                      "delta_ci95_low": float(low), "delta_ci95_high": float(high)}
            for metric in ("qwk", "within_half_band", "bias"):
                record[f"direct_{metric}"], record[f"indirect_{metric}"] = old[metric], new[metric]
            summary.append(record)
    dest = runs / "comparison"
    dest.mkdir(parents=True, exist_ok=True)
    output = dest / "direct_vs_indirect.csv"
    tmp = output.with_suffix(".partial")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    tmp.replace(output)
    print(output.read_text())
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "runs", "key"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    compare(args.bundle, args.runs, args.key)
