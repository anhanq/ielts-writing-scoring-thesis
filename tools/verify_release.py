"""Verify the published files and main-study invariants. Run without model or API access."""
from collections import Counter
import csv
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAITS = {"TR", "CC", "LR", "GRA"}


def require(value, message):
    if not value:
        raise ValueError(message)


def counts(values):
    return Counter(Decimal(str(x)) for x in values)


def main():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / name
        require(path.is_file() and not path.is_symlink(), f"Missing or unexpected file: {name}")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"Checksum mismatch: {name}")
    rows = {}
    for line in (ROOT / "data/synthetic/train.jsonl").read_text().splitlines():
        row = json.loads(line, parse_float=Decimal)
        key = row["id"]
        require(key not in rows and row["prompt"].strip() and row["essay"].strip(), f"Invalid record {key}")
        require(set(row["scores"]) == TRAITS, f"Invalid criterion names for {key}")
        values = list(row["scores"].values())
        require(all(0 <= v <= 9 and v * 2 == int(v * 2) for v in values), f"Invalid band for {key}")
        raw = sum(map(Decimal, values)) / 4
        overall = (2 * raw).to_integral_value(rounding=ROUND_HALF_UP) / 2
        require(raw == row["mean_raw"] and overall == row["overall"], f"Inconsistent band for {key}")
        rows[key] = row
    ids = (ROOT / "data/synthetic/arm_b_ids.txt").read_text().splitlines()
    require(len(rows) == 1245 and len(ids) == len(set(ids)) == 541 and set(ids) <= rows.keys(),
            "Training membership differs")
    splits = json.loads((ROOT / "results/training/splits.json").read_text())
    reference = {Decimal(band): n for band, n in splits["kaggle"]["train"]["bands"].items()}
    require(counts(rows[k]["overall"] for k in ids) == reference, "Arm B band distribution differs from A")
    sources = Counter(r["numerical_label_source"] for r in rows.values())
    require(sources == splits["synthetic_label_sources"], "Numerical label sources differ")
    with (ROOT / "results/construction/synthetic_bands.csv").open() as f:
        bands = {Decimal(r["overall"]): int(r["essays"]) for r in csv.DictReader(f)}
    require(counts(r["overall"] for r in rows.values()) == bands, "Arm C band distribution differs")
    with (ROOT / "results/training/model_scores.csv").open() as f:
        scores = list(csv.DictReader(f))
    expected = {(model, arm, split) for model in ("modernbert", "gliclass", "d1-2b", "qwen3.5-4b")
                for arm in "ABC" for split in ("dev", "cambridge")}
    require(len(scores) == 24 and {(r["model"], r["arm"], r["split"]) for r in scores} == expected,
            "Model comparison is incomplete")
    require(all(int(r["n"]) == (88 if r["split"] == "dev" else 52) for r in scores), "Wrong split sizes")
    print("Verified public files, 1,245 synthetic essays, 541 band-matched IDs and 12 model fits on two splits.")


if __name__ == "__main__":
    main()
