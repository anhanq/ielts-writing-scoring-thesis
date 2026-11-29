#!/usr/bin/env python3
"""Apply codebook v2 (8 issue codes) to the reviewed reviewer-note coding.

Decisions this script implements (settled 28/09/2026, see 10_REVIEWER_NOTE_CODEBOOK_V2_DRAFT.md §6):

1. Eight top-level issue codes. ``lexical_control_gap`` (LR1-3) and ``grammatical_control_gap``
   (GRA1-4) stay separate rather than merging into one ``surface_control_gap``.
2. TR3 -> ``task_coverage_gap``, TR5 -> ``paragraph_role_failure``, TR4 -> ``progression_lapse``:
   features are mapped by MECHANISM, not by criterion.
3. ``all_parts_thin`` is its own subtype, not folded into ``incomplete_required_parts``.
4. A subtype proposed after the 16-row gold pilot becomes official at >= 3 rows in its own group,
   counted per (group, subtype); below that it keeps the ``candidate_`` prefix. The gold pilot's
   own subtypes stay official whatever their count in this sample.
5. ``bridging_sentence_false_positive`` is merged into ``paragraphing_false_positive``.
6. The reviewed files are NOT modified. New ``*_codebook_v2.csv`` files are written beside them,
   so the labels the author signed off on stay readable as they were signed off.

Only ``manual_issue_code`` and ``manual_subtype`` change; ``manual_generation_control`` and every
source column are copied verbatim. Two extra columns record what happened per row:
``codebook_v1_issue_code`` and ``codebook_v2_change`` (``issue_regrouped`` / ``subtype_promoted`` /
``subtype_renamed`` / combinations / ``unchanged``).

Outputs (``reviewer_note_rules_v2/codebook_v2/``): the three ``*_codebook_v2.csv`` files,
``codebook_v2_subtype_registry.csv`` (every subtype with its group, status and count),
``codebook_v2_report.md`` / ``.json``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REVIEWED = ROOT / "experiments/reviewer_note_coding/v2/r1_review"
FILES = [
    "reviewer_note_manual_audit_sample_R1_reviewed.csv",
    "reviewer_note_pilot_holdout_sample_R1_reviewed.csv",
    "reviewer_note_nonpilot_stratified_sample_R1_reviewed.csv",
]

PROGRESSION = "progression_lapse"
COHESION = "cohesion_reference_failure"
LEXICAL = "lexical_control_gap"
GRAMMAR = "grammatical_control_gap"
TASK = "task_coverage_gap"
POSITION = "position_development_gap"
PARAGRAPH = "paragraph_role_failure"
TEMPLATE = "template_dependence_assessment"
OOS = "out_of_pilot_scope"

GROUPS = [TASK, POSITION, PARAGRAPH, TEMPLATE, PROGRESSION, COHESION, LEXICAL, GRAMMAR]
GROUP_FEATURES = {
    TASK: "TR1, TR3", POSITION: "TR2", PARAGRAPH: "CC4, TR5", TEMPLATE: "LR4",
    PROGRESSION: "CC1, TR4", COHESION: "CC2, CC3", LEXICAL: "LR1-LR3", GRAMMAR: "GRA1-GRA4",
}

# Decision 2: where each subtype that currently sits in out_of_pilot_scope belongs.
SUBTYPE_GROUP = {
    # CC1 + TR4 -> progression_lapse
    "unrecoverable_sentence_lapses": PROGRESSION, "discourse_level_lapses": PROGRESSION,
    "body_reasoning_unfollowable": PROGRESSION, "no_overall_progression": PROGRESSION,
    "stance_reversal_breaks_progression": PROGRESSION, "templated_but_clear_progression": PROGRESSION,
    "clear_progression_false_positive": PROGRESSION, "thesis_restated_verbatim": PROGRESSION,
    "conventional_restatement_false_positive": PROGRESSION,
    # CC2 + CC3 -> cohesion_reference_failure
    "device_marks_wrong_relation": COHESION, "unpaired_or_stacked_devices": COHESION,
    "cohesion_well_managed_false_positive": COHESION, "reference_without_antecedent": COHESION,
    "verbatim_repetition_no_substitution": COHESION, "inflexible_substitution": COHESION,
    "substitution_adequate_false_positive": COHESION,
    # LR1-3 -> lexical_control_gap
    "restricted_repetitive_range": LEXICAL, "range_blocks_variation": LEXICAL,
    "frequent_inappropriacies_meaning_clear": LEXICAL, "frequent_lapses_obscure_meaning": LEXICAL,
    "single_slip_below_flawless": LEXICAL, "few_slips_false_positive": LEXICAL,
    "imprecision_with_varied_expression_false_positive": LEXICAL,
    # GRA1-4 -> grammatical_control_gap
    "subordination_rare_that_clauses_only": GRAMMAR, "complex_forms_attempted_not_controlled": GRAMMAR,
    "complex_attempts_faulty_simple_clean": GRAMMAR, "errors_impede_meaning": GRAMMAR,
    "sentence_boundary_errors": GRAMMAR, "relative_clause_comma_errors": GRAMMAR,
    "complex_accuracy_holds_false_positive": GRAMMAR, "errors_rarely_impede_false_positive": GRAMMAR,
    "punctuation_clean_false_positive": GRAMMAR,
    # mechanism sits in an existing group even though the feature is new
    "main_ideas_unidentifiable": TASK,
    "section_labels_instead_of_prose": PARAGRAPH,
}
# Two subtype names occur under both surface groups; the feature decides.
SHARED_BY_FEATURE = {
    "error_density_exceeds_level": {"LR": LEXICAL, "GRA": GRAMMAR},
    "range_wider_than_scored_false_positive": {"LR": LEXICAL, "GRA": GRAMMAR},
}
# Decision 5.
RENAME = {"bridging_sentence_false_positive": "paragraphing_false_positive"}
# Decision 4: the gold pilot's own subtypes are official regardless of this sample's counts.
GOLD_PILOT_SUBTYPES = {
    "missing_required_task", "incomplete_required_parts", "uneven_development", "prompt_claim_not_engaged",
    "conclusion_only", "opposing_view_unintegrated", "body_misaligned_with_stance", "stance_inconsistent_or_misdirected",
    "multiple_roles_in_one_paragraph", "unfinished_paragraph", "unclear_central_topic", "new_material_in_conclusion",
    "unfilled_memorised_frame", "ordinary_signposting_false_positive", "fitting_academic_signposting_false_positive",
    "writer_owned_language_false_positive",
}
PROMOTE_THRESHOLD = 3
MANUAL_ISSUE, MANUAL_SUB = "manual_issue_code", "manual_subtype"


def read_csv(p: Path):
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, rows, fields):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def bare(subtype: str) -> str:
    s = subtype[len("candidate_"):] if subtype.startswith("candidate_") else subtype
    return RENAME.get(s, s)


def group_for(subtype_bare: str, issue: str, feature: str) -> str:
    """The issue code a row belongs to under codebook v2."""
    if issue != OOS:
        return issue
    if subtype_bare in SHARED_BY_FEATURE:
        return SHARED_BY_FEATURE[subtype_bare]["GRA" if feature.startswith("GRA") else "LR"]
    return SUBTYPE_GROUP.get(subtype_bare, OOS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviewed-dir", type=Path, default=REVIEWED)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    out = args.out_dir or (args.reviewed_dir.parent / "codebook_v2")
    out.mkdir(parents=True, exist_ok=True)

    # Pass 1: resolve every row's (group, bare subtype) and count per pair.
    loaded, counts = [], Counter()
    for name in FILES:
        rows = read_csv(args.reviewed_dir / name)
        resolved = []
        for r in rows:
            b = bare(r[MANUAL_SUB])
            g = group_for(b, r[MANUAL_ISSUE], r["feature_id"])
            counts[(g, b)] += 1
            resolved.append((r, g, b))
        loaded.append((name, rows, resolved, list(rows[0].keys())))

    # Pass 2: a subtype is official if it is a gold-pilot subtype or has >= 3 rows in its group.
    official = {(g, b) for (g, b), n in counts.items() if b in GOLD_PILOT_SUBTYPES or n >= PROMOTE_THRESHOLD}

    unresolved, changes, out_files = [], Counter(), []
    for name, rows, resolved, fields in loaded:
        newfields = fields + ["codebook_v1_issue_code", "codebook_v2_change"]
        for r, g, b in resolved:
            if g == OOS:
                unresolved.append(f"{r['record_id']}/{r['feature_id']}/{b}")
            tags = []
            if g != r[MANUAL_ISSUE]:
                tags.append("issue_regrouped")
            if bare(r[MANUAL_SUB]) != r[MANUAL_SUB].replace("candidate_", "", 1) if False else (b != r[MANUAL_SUB].removeprefix("candidate_")):
                tags.append("subtype_renamed")
            new_sub = b if (g, b) in official else "candidate_" + b
            if new_sub != r[MANUAL_SUB] and "subtype_renamed" not in tags:
                tags.append("subtype_promoted" if r[MANUAL_SUB].startswith("candidate_") and not new_sub.startswith("candidate_") else "subtype_relabelled")
            r["codebook_v1_issue_code"] = r[MANUAL_ISSUE]
            r["codebook_v2_change"] = "+".join(tags) if tags else "unchanged"
            changes[r["codebook_v2_change"]] += 1
            r[MANUAL_ISSUE], r[MANUAL_SUB] = g, new_sub
        outname = name.replace("_R1_reviewed.csv", "_codebook_v2.csv")
        write_csv(out / outname, rows, newfields)
        out_files.append(outname)

    # Registry of every subtype under codebook v2.
    feat_of = defaultdict(set)
    for _, _, resolved, _ in loaded:
        for r, g, b in resolved:
            feat_of[(g, b)].add(r["feature_id"])
    registry = []
    for (g, b), n in sorted(counts.items(), key=lambda x: (GROUPS.index(x[0][0]) if x[0][0] in GROUPS else 99, -x[1], x[0][1])):
        is_official = (g, b) in official
        registry.append({
            "issue_code": g, "subtype": b if is_official else "candidate_" + b,
            "status": "official" if is_official else "candidate",
            "origin": "gold_pilot" if b in GOLD_PILOT_SUBTYPES else "proposed_2026-09",
            "n_rows": n, "features": ";".join(sorted(feat_of[(g, b)])),
        })
    write_csv(out / "codebook_v2_subtype_registry.csv", registry, list(registry[0]))

    report = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "decisions": {"groups": 8, "lr_gra_merged": False, "tr3_to": TASK, "tr4_to": PROGRESSION, "tr5_to": PARAGRAPH,
                      "all_parts_thin": "separate subtype", "promote_threshold_rows": PROMOTE_THRESHOLD,
                      "promote_unit": "(issue_code, subtype)", "renamed": RENAME,
                      "reviewed_files_modified": False},
        "inputs": {name: sha(args.reviewed_dir / name) for name in FILES},
        "rows": sum(len(rows) for _, rows, _, _ in loaded),
        "changes": dict(changes.most_common()),
        "by_group": {g: sum(n for (gg, _), n in counts.items() if gg == g) for g in GROUPS},
        "subtypes_by_group": {g: {"official": sum(1 for r in registry if r["issue_code"] == g and r["status"] == "official"),
                                  "candidate": sum(1 for r in registry if r["issue_code"] == g and r["status"] == "candidate")} for g in GROUPS},
        "still_out_of_pilot_scope": unresolved,
        "output_hashes": {n: sha(out / n) for n in out_files + ["codebook_v2_subtype_registry.csv"]},
    }
    (out / "codebook_v2_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# Codebook v2 áp dụng lên bộ nhãn đã duyệt", "",
         f"- Sinh lúc (UTC): {report['built_at_utc']}", f"- Dòng: {report['rows']}; file nguồn `*_R1_reviewed.csv` **không bị sửa**.",
         f"- Ngưỡng chính thức hoá: ≥ {PROMOTE_THRESHOLD} dòng, đếm theo cặp (nhóm, subtype); subtype của gold pilot giữ nguyên trạng thái chính thức.", "",
         "## Phân bố theo nhóm", "", "| Issue code | Feature | Dòng | Subtype chính thức | Subtype candidate |", "|---|---|---:|---:|---:|"]
    for g in GROUPS:
        s = report["subtypes_by_group"][g]
        L.append(f"| `{g}` | {GROUP_FEATURES[g]} | {report['by_group'][g]} | {s['official']} | {s['candidate']} |")
    L += ["", "## Thay đổi so với bản đã duyệt", ""]
    for k, v in changes.most_common():
        L.append(f"- `{k}`: {v} dòng")
    L += ["", "Chỉ `manual_issue_code` và `manual_subtype` đổi; generation control và mọi cột nguồn giữ nguyên.", "",
          "## Subtype còn ở trạng thái candidate", ""]
    for r in registry:
        if r["status"] == "candidate":
            L.append(f"- `{r['issue_code']}` / `{r['subtype']}` — {r['n_rows']} dòng ({r['features']})")
    if unresolved:
        L += ["", "## Dòng chưa map được vào nhóm nào", ""] + [f"- {x}" for x in unresolved]
    L += ["", "Đăng ký đầy đủ: `codebook_v2_subtype_registry.csv`.", ""]
    (out / "codebook_v2_report.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"rows": report["rows"], "changes": report["changes"], "by_group": report["by_group"],
                      "unresolved": len(unresolved)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
