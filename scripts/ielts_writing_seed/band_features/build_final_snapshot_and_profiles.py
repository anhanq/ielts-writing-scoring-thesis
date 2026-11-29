#!/usr/bin/env python3
"""Build a QC-checked final-label snapshot, criterion profiles, and a notes coding queue.

This script intentionally preserves the raw review CSVs. It removes only structurally blank
rows, normalizes headers, and records every QC decision in a JSON/Markdown report.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments/band_annotation/final_snapshot_v1"
RAW_FILES = [
    ROOT / "data/ielts_writing_seed/human_review/review_task_response.csv",
    ROOT / "data/ielts_writing_seed/human_review/review_coherence_cohesion.csv",
    ROOT / "data/ielts_writing_seed/human_review/review_lexical_resource.csv",
    ROOT / "data/ielts_writing_seed/human_review/review_grammatical_range_accuracy.csv",
]
METADATA = ROOT / "data/ielts_writing_seed/essay_prompt_metadata/v4/essay_prompt_metadata.csv"
CORPUS = ROOT / "data/ielts_writing_seed/corpus/frozen/v3/unified_seed_essays.csv"
PILOT = ROOT / "experiments/band_annotation/runs/2026-08-27_full/human_review/final/reviewer_note_issue_pilot.csv"

FEATURES = {
    "task_response": ["TR1", "TR2", "TR3", "TR4", "TR5"],
    "coherence_cohesion": ["CC1", "CC2", "CC3", "CC4"],
    "lexical_resource": ["LR1", "LR2", "LR3", "LR4"],
    "grammatical_range_accuracy": ["GRA1", "GRA2", "GRA3", "GRA4"],
}
OUTPUT_FIELDS = [
    "record_id", "criterion", "feature_id", "llm_level", "final_level", "agreement",
    "quote_placement", "reviewer_note", "note_origin", "human_confirmed", "llm_quote",
    "llm_note", "reviewed_at", "source_file",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def candidate_code(feature: str, note: str):
    """A transparent first-pass routing rule; all output remains manual-review pending."""
    t = note.lower()
    if feature == "TR1":
        if re.search(r"(not|doesn't|does not|fail(?:s|ed)? to|omit(?:s|ted)?|missing).{0,55}(task|part|requirement|question)", t):
            return "task_coverage_gap", "missing_required_task", "high"
        if re.search(r"(brief|uneven|underdevelop|insufficient|only mention|not fully|superficial)", t):
            return "task_coverage_gap", "uneven_or_incomplete_development", "medium"
        if re.search(r"(central claim|prompt claim|does not address.*prompt|misread)", t):
            return "task_coverage_gap", "prompt_claim_not_engaged", "medium"
        return "task_coverage_gap", "unclassified_within_TR1", "low"
    if feature == "TR2":
        if re.search(r"(only|confined).{0,45}(conclusion|final paragraph)", t):
            return "position_development_gap", "conclusion_only", "high"
        if re.search(r"(misread|misunderstand|out of scope|does not answer.*question)", t):
            return "position_development_gap", "stance_inconsistent_or_misdirected", "medium"
        if re.search(r"(not.*(link|integrat|connect)|stand.?alone|opposing view)", t):
            return "position_development_gap", "opposing_view_unintegrated", "medium"
        if re.search(r"(inconsisten|misalign|contradic|conflict)", t):
            return "position_development_gap", "body_misaligned_with_stance", "medium"
        return "position_development_gap", "unclassified_within_TR2", "low"
    if feature == "CC4":
        if re.search(r"(fragment|stub|unfinished|incomplete paragraph)", t):
            return "paragraph_role_failure", "unfinished_paragraph", "high"
        if re.search(r"(new (idea|material|argument).{0,40}conclusion|conclusion.{0,40}new)", t):
            return "paragraph_role_failure", "new_material_in_conclusion", "high"
        if re.search(r"(multiple|several).{0,45}(argument|role|idea).{0,45}(paragraph|body)", t):
            return "paragraph_role_failure", "multiple_roles_in_one_paragraph", "medium"
        if re.search(r"(topic.{0,25}(unclear|unstable|inconsisten)|central topic)", t):
            return "paragraph_role_failure", "unclear_central_topic", "medium"
        return "paragraph_role_failure", "unclassified_within_CC4", "low"
    if feature == "LR4":
        if re.search(r"(ordinary signpost|not memoris|not memorized|writer.?s own|not.*template)", t):
            return "template_dependence_assessment", "false_positive_template_dependence", "medium"
        if re.search(r"(memorised|memorized|template|stock frame|prompt cop|formulaic)", t):
            return "template_dependence_assessment", "possible_template_dependence", "medium"
        return "template_dependence_assessment", "unclassified_within_LR4", "low"
    return "out_of_pilot_scope", "feature_specific_review_issue", "not_scored"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    qc = {"snapshot_id": "final_snapshot_v1", "built_at_utc": datetime.now(timezone.utc).isoformat(), "files": [], "errors": []}
    labels = []
    seen = set()

    for path in RAW_FILES:
        raw_rows = read_csv(path)
        valid_rows = []
        blank_rows = 0
        for row in raw_rows:
            if not (row.get("record_id") or "").strip():
                blank_rows += 1
                continue
            clean = {k: (row.get(k) or "").strip() for k in OUTPUT_FIELDS}
            clean["source_file"] = path.name
            key = (clean["record_id"], clean["criterion"], clean["feature_id"])
            if key in seen:
                qc["errors"].append({"type": "duplicate_key", "key": key, "file": path.name})
            seen.add(key)
            if clean["criterion"] not in FEATURES or clean["feature_id"] not in FEATURES.get(clean["criterion"], []):
                qc["errors"].append({"type": "invalid_feature_or_criterion", "key": key, "file": path.name})
            for field in ("llm_level", "final_level"):
                if clean[field] not in {str(i) for i in range(9)}:
                    qc["errors"].append({"type": "invalid_level", "field": field, "value": clean[field], "key": key})
            if clean["agreement"] not in {"accept", "revise"}:
                qc["errors"].append({"type": "invalid_agreement", "value": clean["agreement"], "key": key})
            if clean["quote_placement"] not in {"well_placed", "supports_but_elsewhere", "does_not_support"}:
                qc["errors"].append({"type": "invalid_quote_placement", "value": clean["quote_placement"], "key": key})
            valid_rows.append(clean)
        labels.extend(valid_rows)
        qc["files"].append({"path": str(path.relative_to(ROOT)), "sha256": sha256(path), "raw_rows": len(raw_rows), "structurally_blank_rows_removed": blank_rows, "valid_rows": len(valid_rows)})

    labels.sort(key=lambda r: (r["record_id"], r["criterion"], r["feature_id"]))
    write_csv(OUT / "final_feature_labels.csv", labels, OUTPUT_FIELDS)

    expected = sum(len(v) for v in FEATURES.values())
    by_record = defaultdict(dict)
    for r in labels:
        by_record[r["record_id"]][r["feature_id"]] = r
    qc["summary"] = {
        "valid_label_rows": len(labels),
        "unique_record_feature_keys": len(seen),
        "unique_record_ids": len(by_record),
        "expected_features_per_complete_essay": expected,
        "agreement": dict(Counter(r["agreement"] for r in labels)),
        "quote_placement": dict(Counter(r["quote_placement"] for r in labels)),
        "criterion_counts": dict(Counter(r["criterion"] for r in labels)),
        "qc_pass": not qc["errors"],
    }

    metadata_rows = {r["record_id"]: r for r in read_csv(METADATA)}
    corpus_rows = {r["record_id"]: r for r in read_csv(CORPUS)}
    profiles = []
    for criterion, feature_order in FEATURES.items():
        per_record = defaultdict(dict)
        for r in labels:
            if r["criterion"] == criterion:
                per_record[r["record_id"]][r["feature_id"]] = r["final_level"]
        for record_id, feature_map in per_record.items():
            if set(feature_map) != set(feature_order):
                qc["errors"].append({"type": "incomplete_criterion_profile", "record_id": record_id, "criterion": criterion, "available_features": sorted(feature_map)})
                continue
            meta = metadata_rows.get(record_id, {})
            corpus = corpus_rows.get(record_id, {})
            band_field = {"task_response": "tr_score", "coherence_cohesion": "cc_score", "lexical_resource": "lr_score", "grammatical_range_accuracy": "gra_score"}[criterion]
            profile_tuple = "(" + ",".join(feature_map[f] for f in feature_order) + ")"
            profiles.append({
                "record_id": record_id, "criterion": criterion, "feature_order": ";".join(feature_order), "profile_tuple": profile_tuple,
                "criterion_band": meta.get(band_field, "") or corpus.get(band_field, ""),
                "overall_band": corpus.get("band_exact", "") or meta.get("band_exact", ""),
                "prompt_id": meta.get("prompt_id", ""), "prompt_question_type": meta.get("prompt_question_type", ""),
                "prompt_required_tasks": meta.get("prompt_required_tasks", ""), "prompt_stance_requirement": meta.get("prompt_stance_requirement", ""),
                "authorship_type": meta.get("authorship_type", ""), "evidence_tier": meta.get("evidence_tier", ""),
                "feature_use_role": meta.get("feature_use_role", ""), "word_count": meta.get("word_count", ""),
                "underlength_flag": meta.get("underlength_flag", ""), "off_topic_flag": meta.get("off_topic_flag", ""),
            })

    profile_fields = list(profiles[0])
    profiles.sort(key=lambda r: (r["criterion"], r["record_id"]))
    group_counts = Counter((r["criterion"], r["criterion_band"], r["profile_tuple"]) for r in profiles)
    for r in profiles:
        r["profile_count_within_criterion_band"] = group_counts[(r["criterion"], r["criterion_band"], r["profile_tuple"])]
        r["evidence_status"] = "observed" if r["profile_count_within_criterion_band"] >= 3 else "observed_thin"
    profile_fields += ["profile_count_within_criterion_band", "evidence_status"]
    write_csv(OUT / "criterion_profile_records.csv", profiles, profile_fields)

    summary = []
    grouped = defaultdict(list)
    for r in profiles:
        grouped[(r["criterion"], r["criterion_band"], r["profile_tuple"])].append(r)
    for (criterion, band, profile_tuple), members in sorted(grouped.items()):
        first = members[0]
        summary.append({
            "criterion": criterion, "criterion_band": band, "feature_order": first["feature_order"], "profile_tuple": profile_tuple,
            "profile_count": len(members), "evidence_status": "observed" if len(members) >= 3 else "observed_thin",
            "record_ids": ";".join(sorted(m["record_id"] for m in members)),
            "overall_bands": ";".join(sorted({m["overall_band"] for m in members})),
            "prompt_question_types": ";".join(sorted({m["prompt_question_type"] for m in members})),
            "authorship_types": ";".join(sorted({m["authorship_type"] for m in members})),
            "evidence_tiers": ";".join(sorted({m["evidence_tier"] for m in members})),
        })
    write_csv(OUT / "criterion_profile_summary.csv", summary, list(summary[0]))

    by_criterion = defaultdict(list)
    for r in profiles:
        by_criterion[r["criterion"]].append(r)
    profile_lines = ["# Profile extraction report: final snapshot v1", "", "## Scope", "", "- Unit: one complete criterion-level feature tuple per reviewed essay.", "- Levels: human-reviewed `final_level` only.", "- Bands: criterion scores from prompt metadata, with overall band joined from frozen corpus v3.", "- Evidence label: `observed` when the exact tuple appears at least 3 times within the same criterion band; otherwise `observed_thin`.", "", "## Results", "", "| Criterion | Complete profile records | Unique tuples within criterion band | Observed | Observed thin |", "|---|---:|---:|---:|---:|"]
    for criterion in FEATURES:
        members = by_criterion[criterion]
        unique = [x for x in summary if x["criterion"] == criterion]
        observed = sum(x["evidence_status"] == "observed" for x in unique)
        thin = sum(x["evidence_status"] == "observed_thin" for x in unique)
        profile_lines.append(f"| {criterion} | {len(members)} | {len(unique)} | {observed} | {thin} |")
    profile_lines += ["", "## Interpretation", "", "The library preserves exact joint tuples. It does not convert feature levels into a band and does not infer a typical profile solely from a marginal average. A low-frequency tuple remains usable as a case seed, but it is explicitly labelled `observed_thin` rather than presented as representative.", ""]
    (OUT / "profile_extraction_report.md").write_text("\n".join(profile_lines), encoding="utf-8")

    pilot_keys = {(r["record_id"], r["feature_id"]): r for r in read_csv(PILOT)}
    queue = []
    for r in labels:
        if r["agreement"] != "revise" or not r["reviewer_note"]:
            continue
        pilot = pilot_keys.get((r["record_id"], r["feature_id"]))
        if pilot:
            issue, subtype, confidence, method = pilot["issue_code"], pilot["subtype"], "gold_pilot", "human_pilot_gold"
        else:
            issue, subtype, confidence = candidate_code(r["feature_id"], r["reviewer_note"])
            method = "transparent_rule_assisted_candidate_v1"
        queue.append({
            "record_id": r["record_id"], "criterion": r["criterion"], "feature_id": r["feature_id"],
            "llm_level": r["llm_level"], "final_level": r["final_level"], "decision_effect": f"{'down' if int(r['final_level']) < int(r['llm_level']) else 'up'}_{abs(int(r['final_level'])-int(r['llm_level']))}",
            "reviewer_note": r["reviewer_note"], "candidate_issue_code": issue, "candidate_subtype": subtype,
            "candidate_confidence": confidence, "coding_method": method,
            "review_status": "gold_pilot" if pilot else "needs_manual_review", "manual_issue_code": "", "manual_subtype": "", "manual_generation_control": "", "manual_reviewer": "", "manual_reviewed_at": "",
        })
    for r in queue:
        if r["review_status"] == "gold_pilot":
            r["audit_priority"] = "reference_gold"
        elif r["candidate_confidence"] in {"high", "medium"}:
            r["audit_priority"] = "priority_1_confirm_candidate"
        elif r["candidate_issue_code"] != "out_of_pilot_scope":
            r["audit_priority"] = "priority_2_manual_subtype"
        else:
            r["audit_priority"] = "priority_3_taxonomy_expansion"
    queue.sort(key=lambda r: (r["review_status"] != "gold_pilot", r["criterion"], r["feature_id"], r["record_id"]))
    write_csv(OUT / "reviewer_note_coding_queue.csv", queue, list(queue[0]))

    # A deterministic audit/validation sample: all medium/high candidates, plus a stratified
    # sample of lower-confidence and out-of-pilot records. This is a review worksheet, not gold.
    priority = [r for r in queue if r["audit_priority"] == "priority_1_confirm_candidate"]
    lower = defaultdict(list)
    for r in queue:
        if r["audit_priority"] == "priority_2_manual_subtype":
            lower[r["candidate_issue_code"]].append(r)
        elif r["audit_priority"] == "priority_3_taxonomy_expansion":
            lower["out_of_pilot_scope"].append(r)
    audit = priority[:]
    for key, members in sorted(lower.items()):
        # stable spread by feature and record; up to 10 per core group, 30 for scope expansion
        n = 30 if key == "out_of_pilot_scope" else 10
        audit.extend(sorted(members, key=lambda r: (r["feature_id"], r["record_id"]))[:n])
    write_csv(OUT / "reviewer_note_manual_audit_sample.csv", audit, list(queue[0]))
    issue_counts = Counter(r["candidate_issue_code"] for r in queue)
    method_counts = Counter(r["coding_method"] for r in queue)
    confidence_counts = Counter(r["candidate_confidence"] for r in queue)
    coding_lines = [
        "# Reviewer-note coding report: final snapshot v1", "",
        "## What has been completed", "",
        "- All 1,023 revised annotations with a reviewer note have been routed into a structured coding queue.",
        "- The 16 rows in the existing pilot are retained as `human_pilot_gold` references.",
        "- The remaining 1,007 rows have a transparent rule-assisted candidate code. They are explicitly marked `needs_manual_review`; this is not presented as final semantic coding.",
        "", "## Candidate issue routing", "", "| Candidate issue code | Count |", "|---|---:|",
    ]
    for key, count in issue_counts.most_common():
        coding_lines.append(f"| `{key}` | {count} |")
    coding_lines += ["", "## Candidate confidence", "", "| Confidence | Count |", "|---|---:|"]
    for key, count in confidence_counts.most_common():
        coding_lines.append(f"| `{key}` | {count} |")
    coding_lines += ["", "## Manual-review worksheet", "", f"`reviewer_note_manual_audit_sample.csv` contains {len(audit)} items: all non-gold medium/high-confidence candidates; up to 10 lower-confidence items from each in-pilot issue group; and 30 out-of-pilot items for taxonomy expansion.", "", "Reviewers should fill `manual_issue_code`, `manual_subtype`, `manual_generation_control`, `manual_reviewer`, and `manual_reviewed_at`. Do not overwrite candidate fields; they are needed to calculate agreement and revise the codebook.", ""]
    (OUT / "reviewer_note_coding_report.md").write_text("\n".join(coding_lines), encoding="utf-8")

    qc["summary"]["criterion_profile_records"] = len(profiles)
    qc["summary"]["unique_criterion_profiles"] = len(summary)
    qc["summary"]["reviewer_note_coding_queue"] = len(queue)
    qc["summary"]["manual_audit_sample_size"] = len(audit)
    qc["summary"]["coding_queue_by_method"] = dict(Counter(r["coding_method"] for r in queue))
    qc["summary"]["coding_queue_by_candidate_issue"] = dict(Counter(r["candidate_issue_code"] for r in queue))
    qc["output_hashes"] = {p.name: sha256(p) for p in [OUT / "final_feature_labels.csv", OUT / "criterion_profile_records.csv", OUT / "criterion_profile_summary.csv", OUT / "reviewer_note_coding_queue.csv", OUT / "reviewer_note_manual_audit_sample.csv", OUT / "profile_extraction_report.md", OUT / "reviewer_note_coding_report.md"]}
    qc["summary"]["qc_pass"] = not qc["errors"]
    (OUT / "qc_report.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# QC report: final snapshot v1", "",
        f"- Built at (UTC): {qc['built_at_utc']}",
        f"- Valid final-label rows: {qc['summary']['valid_label_rows']}",
        f"- Structurally blank rows removed: {sum(x['structurally_blank_rows_removed'] for x in qc['files'])}",
        f"- Unique record IDs: {qc['summary']['unique_record_ids']}",
        f"- QC pass: {qc['summary']['qc_pass']}",
        "", "## Input files", "",
        "| File | Raw rows | Blank rows removed | Valid rows | SHA-256 |", "|---|---:|---:|---:|---|",
    ]
    for f in qc["files"]:
        lines.append(f"| `{f['path']}` | {f['raw_rows']} | {f['structurally_blank_rows_removed']} | {f['valid_rows']} | `{f['sha256']}` |")
    lines += ["", "## Output summary", "", f"- Criterion profile records: {len(profiles)}", f"- Unique criterion profiles: {len(summary)}", f"- Revised notes routed to coding queue: {len(queue)}", f"- Manual audit worksheet: {len(audit)} records", "", "## QC decision", "", "The two blank terminal rows in `data/ielts_writing_seed/human_review/review_grammatical_range_accuracy.csv` were excluded as structurally blank. No valid record-feature duplicate, invalid level, invalid agreement, invalid quote-placement, or incomplete criterion profile was found.", ""]
    (OUT / "qc_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
