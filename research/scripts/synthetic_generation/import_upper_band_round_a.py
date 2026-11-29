#!/usr/bin/env python3
"""Import blind Round A examiner scores without opening the private mapping."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "experiments/upper_band_generator_comparison/v1"
TEMPLATE = STUDY / "examiner_handoff/examiner_round_a_69.csv"
OUT = STUDY / "examiner_review"
CRITERIA = ("TR", "CC", "LR", "GRA")
SCORE = re.compile(r"^(?:(?:TR|CC|LR|GRA)\s+)?(\d(?:\.5)?)(?:\s*\((\d(?:\.5)?)\))?$")
HEADING = re.compile(r"^(Y\d{3})\s*·\s*.+$", re.MULTILINE)


def parse(source: str) -> list[dict]:
    matches = list(HEADING.finditer(source))
    rows = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(source)
        segments = [part.strip() for part in match.group().split("·")]
        if len(segments) != 6:
            raise ValueError(f"Unexpected heading: {match.group()}")
        review_id = segments[0]
        naturalness = segments[-1]
        if naturalness not in ("Natural", "Fairly natural", "Slightly forced", "Forced"):
            raise ValueError(f"Unexpected naturalness for {review_id}: {naturalness}")
        scores = {}
        adjacent = {}
        for criterion, segment in zip(CRITERIA, segments[1:5], strict=True):
            found = SCORE.fullmatch(segment)
            if not found:
                raise ValueError(f"Unexpected {criterion} score for {review_id}: {segment}")
            scores[criterion] = float(found.group(1))
            adjacent[criterion] = float(found.group(2)) if found.group(2) else None
        evidence_lines = [
            line for line in source[start:end].strip().splitlines()
            if not line.startswith("Round A, batch ")
        ]
        rows.append({
            "review_id": review_id,
            "scores": scores,
            "adjacent": adjacent,
            "naturalness": naturalness,
            "evidence": "\n".join(evidence_lines).strip(),
            "original_heading": match.group(),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Examiner's verbatim Round A text")
    args = parser.parse_args()
    source = args.source.read_text(encoding="utf-8")
    parsed = parse(source)
    with TEMPLATE.open(newline="", encoding="utf-8") as file:
        template = list(csv.DictReader(file))
    expected_ids = [row["review_id"] for row in template]
    actual_ids = [row["review_id"] for row in parsed]
    if len(parsed) != 69 or actual_ids != expected_ids:
        raise ValueError(f"Expected 69 IDs in blind packet order; got {len(parsed)}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "round_a_raw.txt").write_text(source, encoding="utf-8")
    (OUT / "round_a_evidence.json").write_text(
        json.dumps(parsed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    fields = [
        "review_id", "TR", "CC", "LR", "GRA", "naturalness",
        "TR_adjacent", "CC_adjacent", "LR_adjacent", "GRA_adjacent", "evidence",
    ]
    with (OUT / "round_a_scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for item in parsed:
            writer.writerow({
                "review_id": item["review_id"],
                **item["scores"],
                "naturalness": item["naturalness"],
                **{f"{key}_adjacent": "" if value is None else value
                   for key, value in item["adjacent"].items()},
                "evidence": item["evidence"],
            })
    counts = {label: sum(row["naturalness"] == label for row in parsed)
              for label in ("Natural", "Fairly natural", "Slightly forced", "Forced")}
    notes = [
        "# Round A examiner review — 69 essays", "",
        "Reviewer: huongms. Assessment date: 13 November 2026.",
        "GPT was consulted when the reviewer was uncertain between two band scores; "
        "the submitted main scores and parenthesised alternatives remain distinct. "
        "The specific model/version and affected IDs were not recorded.", "",
        "The source states that Round A was saved for all 69 essays before Round B. "
        "The examiner subsequently confirmed the same pre-unblinding protocol for Round B, "
        "so the ratings were locked before viewing the model/target mapping. "
        "The imported file is Round A only: no final Round B scores or overall scores "
        "have been inferred. The private mapping was not used in this import.", "",
        f"Completeness: {len(parsed)}/69 blind packet IDs. Naturalness: "
        + ", ".join(f"{label} {count}" for label, count in counts.items()) + ".", "",
        "The exact examiner text is in `round_a_raw.txt`; parsed criterion scores, "
        "alternatives and evidence are in `round_a_scores.csv` and `round_a_evidence.json`.", "",
    ]
    (OUT / "round_a_notes.md").write_text("\n".join(notes), encoding="utf-8")
    print(f"Imported {len(parsed)} Round A records. Naturalness: {counts}")


if __name__ == "__main__":
    main()
