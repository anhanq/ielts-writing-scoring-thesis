#!/usr/bin/env python3
"""Offline structural/provenance QA, not a semantic or human verification claim."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from code_remaining_reviewer_notes import (
    DEFAULT_OUT, EXTRA, ROOT, key, load_inputs, now, read_csv, save_json, sha,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    out = args.out_dir
    queue, known, _, remaining, allowed, inputs, _, _ = load_inputs()
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["source_hashes"] == inputs
    checks = {}
    checks["seven_source_files_unchanged"] = len(inputs)
    for name, h in manifest["output_hashes"].items():
        assert sha(out / name) == h
    full = read_csv(out / "reviewer_note_full_1023_codebook_v2.csv")
    new = read_csv(out / "reviewer_note_remaining_710_llm_coded.csv")
    qkeys = {key(r): r for r in queue}
    fullkeys = {key(r): r for r in full}
    newkeys = {key(r): r for r in new}
    assert len(full) == len(fullkeys) == 1023 and set(fullkeys) == set(qkeys)
    assert len(new) == len(newkeys) == 710 and set(newkeys) == {key(r) for r in remaining}
    checks["full_unique_rows"] = len(full)
    checks["new_unique_rows"] = len(new)
    immutable = ("record_id", "criterion", "feature_id", "llm_level", "final_level", "decision_effect", "reviewer_note")
    for k, r in fullkeys.items():
        for col in immutable:
            assert r[col] == qkeys[k][col], (k, col, "source changed")
    checks["all_source_notes_and_levels_preserved"] = len(full)
    for k, source in known.items():
        r = fullkeys[k]
        for col in ("manual_issue_code", "manual_subtype", "manual_generation_control"):
            assert r[col] == source[col], (k, col, "frozen label changed")
        assert r["coded_issue_code"] == source["manual_issue_code"]
        assert r["coded_subtype"] == source["manual_subtype"]
        assert r["coded_generation_control"] == source["manual_generation_control"]
    checks["frozen_codebook_sample_rows_preserved"] = len(known)
    for k, r in newkeys.items():
        assert r == fullkeys[k]
        assert r["human_verified_coding"] == "false" and r["human_review_decision"] == "not_reviewed"
        assert all(not r[f] for f in EXTRA if f.startswith("reviewer_"))
        for f in ("manual_issue_code", "manual_subtype", "manual_generation_control"):
            assert r[f] == qkeys[k][f], (k, f, "LLM wrote manual label")
        pair = (r["coded_issue_code"], r["coded_subtype"])
        if pair == ("out_of_pilot_scope", "insufficient_note_for_mechanism"):
            assert not r["coded_generation_control"] and r["manual_review_priority"] == "1"
        else:
            assert pair in allowed
            assert r["codebook_subtype_status"] == allowed[pair]
            assert r["coding_evidence_span"] and r["coding_evidence_span"] in r["reviewer_note"]
            negative = r["decision_effect"].startswith("down" if r["feature_id"] == "LR4" else "up")
            assert r["coded_generation_control"].startswith("Negative control:" if negative else "Positive control:")
    checks["new_labels_not_marked_human_verified"] = len(new)
    checks["frozen_pairs_verbatim_evidence_and_control_polarity"] = len(new)
    new_priority = read_csv(out / "reviewer_note_remaining_manual_review_priority.csv")
    audit = read_csv(out / "reviewer_note_remaining_clear_case_audit_sample.csv")
    expected_priority = {key(r) for r in new if r["manual_review_priority"] in {"1", "2"}}
    assert len(new_priority) == len(expected_priority) and {key(r) for r in new_priority} == expected_priority
    assert len(audit) == len({key(r) for r in audit})
    assert not ({key(r) for r in audit} & expected_priority)
    assert all(r["manual_review_priority"] == "3" and key(r) in newkeys for r in audit)
    strata = Counter((r["feature_id"], r["decision_effect"].split("_", 1)[0]) for r in audit)
    assert max(strata.values(), default=0) <= 3
    checks["new_priority_rows"] = len(new_priority)
    checks["disjoint_clear_case_audit_rows"] = len(audit)
    delivery_manifest = out / "deliverables/DELIVERY_MANIFEST.json"
    if delivery_manifest.exists():
        dm = json.loads(delivery_manifest.read_text())
        for name, info in dm["outputs"].items():
            final = out / "deliverables" / name
            assert sha(final) == info["sha256"]
            assert read_csv(final) == read_csv(out / name), (name, "artifact roundtrip changed CSV values")
        checks["lossless_final_artifact_exports"] = len(dm["outputs"])
    receipt = {"status": "passed", "verified_at_utc": now(), "checks": checks,
               "new_group_counts": dict(Counter(r["coded_issue_code"] for r in new)),
               "new_priority_counts": dict(Counter(r["manual_review_priority"] for r in new)),
               "new_subtype_status_counts": dict(Counter(r["codebook_subtype_status"] for r in new)),
               "human_semantic_verification": False,
               "limitation": "Structural QA is not evidence that every LLM label/control is semantically correct."}
    save_json(out / "verification_receipt.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
