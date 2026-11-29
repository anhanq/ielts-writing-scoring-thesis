#!/usr/bin/env python3
"""Import Round B final ratings and audit changes from blind Round A."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "experiments/upper_band_generator_comparison/v1"
OUT = STUDY / "examiner_review"
CRITERIA = ("TR", "CC", "LR", "GRA")
HEADING = re.compile(r"^(Y\d{3})\s*·\s*(.+)$", re.MULTILINE)
LABELS = ("Slightly forced", "Fairly natural", "Natural", "Forced")


def parse(source: str) -> list[dict]:
    matches = list(HEADING.finditer(source))
    rows = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(source)
        review_id = match.group(1)
        segments = [part.strip() for part in match.group(2).split("·")]
        if len(segments) not in (2, 3):
            raise ValueError(f"Unexpected heading: {match.group()}")
        score_parts = [part.strip() for part in segments[0].split("/")]
        if len(score_parts) != 4 or any(not re.fullmatch(r"\d(?:\.5)?", part) for part in score_parts):
            raise ValueError(f"Unexpected score sequence for {review_id}: {segments[0]}")
        naturalness = next((label for label in LABELS if segments[1].startswith(label)), None)
        if naturalness is None:
            raise ValueError(f"Unexpected naturalness for {review_id}: {segments[1]}")
        header_note = " · ".join(segments[1:])
        evidence_lines = [
            line for line in source[match.end():end].strip().splitlines()
            if not line.startswith("Round B, part ")
        ]
        rows.append({
            "review_id": review_id,
            "scores": dict(zip(CRITERIA, map(float, score_parts), strict=True)),
            "naturalness": naturalness,
            "header_note": header_note,
            "evidence": "\n".join(evidence_lines).strip(),
            "original_heading": match.group(),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Examiner's verbatim Round B text")
    args = parser.parse_args()
    source = args.source.read_text(encoding="utf-8")
    parsed = parse(source)
    with (OUT / "round_a_scores.csv").open(newline="", encoding="utf-8") as file:
        round_a = list(csv.DictReader(file))
    if len(parsed) != 69 or [x["review_id"] for x in parsed] != [x["review_id"] for x in round_a]:
        raise ValueError("Round B must contain the same 69 IDs in Round A order")

    changes = []
    for old, new in zip(round_a, parsed, strict=True):
        for criterion in CRITERIA:
            if float(old[criterion]) != new["scores"][criterion]:
                changes.append({
                    "review_id": new["review_id"], "field": criterion,
                    "round_a": old[criterion], "round_b": new["scores"][criterion],
                    "examiner_note": new["header_note"],
                    "evidence": new["evidence"],
                })
        if old["naturalness"] != new["naturalness"]:
            changes.append({
                "review_id": new["review_id"], "field": "naturalness",
                "round_a": old["naturalness"], "round_b": new["naturalness"],
                "examiner_note": new["header_note"],
                "evidence": new["evidence"],
            })
    changed_ids = sorted({item["review_id"] for item in changes})
    if changed_ids != ["Y015", "Y063", "Y072"] or len(changes) != 4:
        raise ValueError(f"Unexpected changes: {changes}")

    (OUT / "round_b_raw.txt").write_text(source, encoding="utf-8")
    (OUT / "round_b_evidence.json").write_text(
        json.dumps(parsed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (OUT / "round_b_final_scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["review_id", *CRITERIA, "naturalness"])
        writer.writeheader()
        writer.writerows({"review_id": row["review_id"], **row["scores"],
                          "naturalness": row["naturalness"]} for row in parsed)
    with (OUT / "round_b_change_log.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["review_id", "field", "round_a", "round_b", "examiner_note", "evidence"]
        )
        writer.writeheader()
        writer.writerows(changes)

    counts = {label: sum(row["naturalness"] == label for row in parsed)
              for label in ("Natural", "Fairly natural", "Slightly forced", "Forced")}
    notes = [
        "# Round B: final blind examiner ratings — 69 essays", "",
        "This file records the submitted Round B judgments. The Round A record is retained separately. "
        "Reviewer: huongms. Assessment date: 13 November 2026. As in Round A, GPT was "
        "consulted when the reviewer was uncertain between two band scores; the specific "
        "model/version and affected IDs were not recorded. The examiner confirmed that "
        "the final ratings were locked before viewing the model/target mapping.", "",
        "The private model/target mapping was not used during this import. "
        "No overall scores were inferred.", "",
        f"Completeness: {len(parsed)}/69. Naturalness: "
        + ", ".join(f"{label} {count}" for label, count in counts.items()) + ".", "",
        "## Changes from Round A", "",
        "| ID | Field | Round A | Round B |", "|---|---|---:|---:|",
    ]
    notes.extend(
        f"| {item['review_id']} | {item['field']} | {item['round_a']} | {item['round_b']} |"
        for item in changes
    )
    notes.extend(["", "The examiner's exact reasoning is preserved in `round_b_raw.txt` "
                  "and `round_b_evidence.json`; `round_b_change_log.csv` links the four changes "
                  "to their relevant passages.", ""])
    (OUT / "round_b_notes.md").write_text("\n".join(notes), encoding="utf-8")
    print(f"Imported {len(parsed)} Round B records; {len(changes)} field changes in {len(changed_ids)} essays.")
    print(f"Naturalness: {counts}")


if __name__ == "__main__":
    main()
