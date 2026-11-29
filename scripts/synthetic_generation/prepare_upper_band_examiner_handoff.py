#!/usr/bin/env python3
"""Prepare a blind handoff for the as-yet-unrated human-review essays."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "experiments/upper_band_generator_comparison/v1"
RUN = STUDY / "runs/run_01"
PILOT = STUDY / "qwen_max_flash_pilot"
HANDOFF = STUDY / "examiner_handoff"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_text(header: list[str], rows: list[list[str]]) -> str:
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return output.getvalue()


def main() -> None:
    manifest_path = RUN / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if len(manifest["items"]) != 96 or any(
        item["status"] != "complete" for item in manifest["items"].values()
    ):
        raise ValueError("The complete 96-response run is required")

    main_inputs_path = RUN / "examiner_inputs.jsonl"
    main_map_path = RUN / "id_mapping_private.json"
    pilot_inputs_path = PILOT / "runs/run_01/examiner_inputs.jsonl"
    pilot_map_path = PILOT / "runs/run_01/id_mapping_private.json"
    pilot_scores_path = PILOT / "examiner_review/round_b_final_scores.csv"

    main_inputs = read_jsonl(main_inputs_path)
    main_mapping = json.loads(main_map_path.read_text(encoding="utf-8"))["items"]
    pilot_inputs = {row["review_id"]: row for row in read_jsonl(pilot_inputs_path)}
    pilot_mapping = json.loads(pilot_map_path.read_text(encoding="utf-8"))["items"]
    with pilot_scores_path.open(newline="", encoding="utf-8-sig") as file:
        pilot_scores = {row["review_id"]: row for row in csv.DictReader(file)}

    if len(main_inputs) != 72 or len({row["review_id"] for row in main_inputs}) != 72:
        raise ValueError("Expected 72 unique, preselected human-review inputs")
    selected = {row["review_id"]: row for row in main_mapping if row["human_review"]}
    if set(selected) != {row["review_id"] for row in main_inputs}:
        raise ValueError("Examiner inputs do not match the private human-review flags")
    pilot_max = {row["essay_sha256"]: row for row in pilot_mapping if row["model_group"] == "max"}

    to_review: list[dict] = []
    reuse: list[dict] = []
    for row in main_inputs:
        assignment = selected[row["review_id"]]
        old = pilot_max.get(assignment["essay_sha256"])
        if old is None:
            to_review.append(row)
            continue
        old_input = pilot_inputs[old["review_id"]]
        if row["prompt"] != old_input["prompt"] or row["essay"] != old_input["essay"]:
            raise ValueError(f"Pilot reuse is not an exact question-and-essay match: {row['review_id']}")
        score = pilot_scores[old["review_id"]]
        reuse.append({
            "current_review_id": row["review_id"],
            "pilot_review_id": old["review_id"],
            "question_sha256": assignment["question_sha256"],
            "essay_sha256": assignment["essay_sha256"],
            "scores": {criterion: float(score[criterion]) for criterion in ("TR", "CC", "LR", "GRA")},
            "naturalness": score["naturalness"],
            "examiner": "huongms",
            "assessed_on": "2026-11-12",
            "ai_assistance": "none",
            "source_scores": str(pilot_scores_path.relative_to(ROOT)),
        })
    if len(to_review) != 69 or len(reuse) != 3:
        raise ValueError(f"Expected 69 new reviews and 3 exact pilot reuses; got {len(to_review)} and {len(reuse)}")

    lines = [
        "# Blind IELTS Writing Task 2 review: 69 essays", "",
        "## Purpose and materials", "",
        "Assess each response as a candidate essay. The 69 questions and essays below are reproduced verbatim from the frozen examiner inputs. The IDs are anonymous and may be nonconsecutive because this is a selected review packet. Model, target, prompt condition and scores from other raters are withheld. The same question may appear more than once; score each response independently.", "",
        "Use the [official IELTS Writing Task 2 band descriptors, updated May 2023](https://ielts.org/cdn/ielts-guides/ielts-writing-band-descriptors.pdf#page=7). Award separate half-band scores for Task Response (TR), Coherence and Cohesion (CC), Lexical Resource (LR), and Grammatical Range and Accuracy (GRA). Naturalness is a separate research judgment; it does not replace or mechanically change descriptor-based scores.", "",
        "## Review sequence", "",
        "1. **Round A — first reading.** Read the exact question and essay. Assign TR, CC, LR and GRA independently. For each criterion, record concise evidence and any plausible adjacent score. Assign a separate naturalness label with evidence. Complete and save Round A for all 69 essays before beginning Round B.",
        "2. **Round B — evidence check.** Reread each essay. Locate consequential strengths and weaknesses using paragraph/sentence references (for example, P2S3) or short exact quotations. Check whether errors are isolated or recurrent, what the writer controls correctly, copied question wording, idea and paragraph development, and voice consistency. Change a score only with an evidence-based reason; preserve its Round A value.",
        "3. **Lock before unblinding.** Finalise the four scores, naturalness, evidence and remaining uncertainty for all 69 before seeing model identities, target bands, prompt conditions or model-generated scores. Record examiner ID, date, and any human or AI assistance and its role. A reread by the same examiner is not an independent second rating.", "",
        "## Naturalness labels", "",
        "| Label | Operational judgment |", "|---|---|",
        "| Natural | Plausible candidate writing at the level the essay actually demonstrates; voice, errors and development fit together. |",
        "| Fairly natural | Broadly plausible, with a small number of noticeable but credible oddities. |",
        "| Slightly forced | A conspicuous formula, error pattern, register shift or other construction makes part of the essay feel manufactured. |",
        "| Forced | Several strong, pervasive anomalies make the response implausible as ordinary candidate writing. |", "",
        "Consider repeated unusual errors, overly uniform sentence shapes, formulaic language, copied question wording, idiom fit, sudden changes in polish, and the relationship between the writer's ideas and language control. A weak essay can be natural; a strong essay can be forced.", "",
        "## Assessment notes", "",
        "- If an essay is short, assess what it demonstrates under the descriptors. Do not apply an automatic deduction based only on word count; note when shortness leaves insufficient evidence.",
        "- Identify copied or closely repeated question wording. Keep the essay unchanged, and distinguish question-derived language from the writer's own production.",
        "- Record exact spans if text appears corrupted. Do not repair, complete, discard or replace a response before scoring.",
        "- Avoid using another response to infer the intended band or model. Repeated questions do not imply equal scores.", "",
        "## Score overview — complete after independent readings", "",
        "| ID | TR | CC | LR | GRA | Naturalness | Main uncertainty |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    lines.extend(f"| {row['review_id']} |  |  |  |  |  |  |" for row in to_review)
    lines.extend(["", "## Questions, essays and response forms", ""])
    for row in to_review:
        lines.extend([
            f"### {row['review_id']}", "", "**Question — verbatim**", "", row["prompt"], "",
            "**Essay — verbatim**", "", row["essay"], "",
            "**Round A — first reading**", "",
            "| Criterion | Score | Brief reason and evidence | Plausible adjacent score |",
            "|---|---:|---|---:|",
            "| TR |  |  |  |", "| CC |  |  |  |", "| LR |  |  |  |", "| GRA |  |  |  |", "",
            "- Naturalness: ", "- Naturalness evidence: ", "",
            "**Round B — evidence check**", "",
            "| Location / exact short quote | Issue or correct use | Criterion | Impact / explanation |",
            "|---|---|---|---|", "|  |  |  |  |", "",
            "- Recurrent patterns and accurate uses: ",
            "- Ideas, paragraphing, copied text and voice: ",
            "- Final TR / CC / LR / GRA: ",
            "- Final naturalness and evidence: ",
            "- Changes from Round A and reasons: ",
            "- Remaining uncertainty: ", "",
        ])

    HANDOFF.mkdir(parents=True, exist_ok=True)
    packet_path = HANDOFF / "Examiner_Guide_69_EN.md"
    packet_path.write_text("\n".join(lines), encoding="utf-8")
    a_header = ["review_id", "TR", "CC", "LR", "GRA", "naturalness", "evidence", "adjacent_scores", "uncertainty"]
    b_header = ["review_id", "TR", "CC", "LR", "GRA", "naturalness", "evidence", "changes_from_round_a", "uncertainty"]
    blank = [[row["review_id"]] + [""] * (len(a_header) - 1) for row in to_review]
    (HANDOFF / "examiner_round_a_69.csv").write_text(csv_text(a_header, blank), encoding="utf-8")
    (HANDOFF / "examiner_final_69.csv").write_text(csv_text(b_header, blank), encoding="utf-8")

    private = {
        "purpose": "Exact pilot score reuse; keep out of examiner handoff.",
        "main_examiner_inputs_sha256": sha256(main_inputs_path),
        "main_mapping_sha256": sha256(main_map_path),
        "pilot_examiner_inputs_sha256": sha256(pilot_inputs_path),
        "pilot_mapping_sha256": sha256(pilot_map_path),
        "pilot_final_scores_sha256": sha256(pilot_scores_path),
        "selected_for_human_review": 72,
        "already_scored_exact_matches": len(reuse),
        "new_examiner_reviews": len(to_review),
        "reused": reuse,
    }
    (STUDY / "pilot_score_reuse_PRIVATE.json").write_text(
        json.dumps(private, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Prepared {len(to_review)} essays for new blind review; {len(reuse)} pilot scores reused.")
    print(packet_path)


if __name__ == "__main__":
    main()
