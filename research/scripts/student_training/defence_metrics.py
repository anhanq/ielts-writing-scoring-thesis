"""Locked Cambridge split and lightweight metrics shared by the two defence checks."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "experiments/student_training"
OUTPUT = ROOT / "output/defence_checks"
INPUT_SHA = "10977552400cd55daa159981b7848ecf8f7bfa3abd44974e8a1603fb72508443"
KEY_SHA = "f3b9a9b264cafc2a22b8368cbca477e67aeb05a35c35879e06c04202428c6558"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def cambridge(*, key=False):
    directory = STUDY / "cambridge_test_v1"
    name, digest = ("overall_labels_PRIVATE.jsonl", KEY_SHA) if key else ("inputs_PRIVATE.jsonl", INPUT_SHA)
    path = directory / name
    if sha(path) != digest:
        raise ValueError(f"Frozen Cambridge file changed: {name}")
    rows = read_jsonl(path)
    if len(rows) != 52 or len({r["id"] for r in rows}) != 52:
        raise ValueError("Expected 52 unique Cambridge essays")
    return rows


def metrics(gold, predicted):
    errors = [p-y for y, p in zip(gold, predicted, strict=True)]
    if not errors or not all(map(math.isfinite, errors)):
        raise ValueError("Expected a nonempty set of finite paired scores")
    ref = [math.floor(2*x + 0.5) for x in gold]
    rounded = [math.floor(2*min(9, max(0, x)) + 0.5) for x in predicted]
    observed = sum((x-y)**2 for x, y in zip(ref, rounded))
    expected = sum(n*m*(x-y)**2 for x, n in Counter(ref).items()
                   for y, m in Counter(rounded).items()) / len(ref)
    return {"n": len(ref), "bias": mean(errors), "mae": mean(map(abs, errors)),
            "qwk": 1-observed/expected if expected else None,
            "rounded_exact": mean(x == y for x, y in zip(ref, rounded)),
            "rounded_within_half": mean(abs(x-y) <= 1 for x, y in zip(ref, rounded))}
