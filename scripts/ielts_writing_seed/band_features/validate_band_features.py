#!/usr/bin/env python3
"""Validate band-feature annotations against the protocol's quality-control list.

Mirrors section 11 of docs/protocols/band_annotation/v1/guidelines.md.
Exit code 0 when valid, 1 otherwise; a JSON report goes to stdout either way.

  --require-all     every eligible essay must be present for every criterion
  --require-human   final_* fields must be complete and human_verified
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ESSAYS = ROOT / "data/ielts_writing_seed/corpus/frozen/v3/unified_seed_essays.csv"
DEFAULT_JOIN = ROOT / "data/ielts_writing_seed/essay_prompt_metadata/v4/essay_prompt_metadata.csv"
DEFAULT_LEVELS = ROOT / "resources/schemas/band_feature_schema/v2/feature_levels.csv"
DEFAULT_RUN = ROOT / "experiments/band_annotation/runs/working"

CRITERIA = ["task_response", "coherence_cohesion", "lexical_resource", "grammatical_range_accuracy"]
SCORE_FIELDS = ("tr_score", "cc_score", "lr_score", "gra_score", "band_raw", "band_exact",
                "band_midpoint", "criterion_mean", "overall_comment", "tr_comment",
                "cc_comment", "lr_comment", "gra_comment")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    for a, b in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("–", "-"), ("—", "-")):
        text = text.replace(a, b)
    return re.sub(r"\s+", " ", text).strip().lower()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--essays", type=Path, default=DEFAULT_ESSAYS)
    parser.add_argument("--join", type=Path, default=DEFAULT_JOIN)
    parser.add_argument("--levels", type=Path, default=DEFAULT_LEVELS)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--require-all", action="store_true")
    parser.add_argument("--require-human", action="store_true")
    args = parser.parse_args()

    review_path = args.run_dir / "human_review/band_features.csv"
    raw_path = args.run_dir / "model_outputs/annotations.jsonl"
    errors_path = args.run_dir / "model_outputs/errors.jsonl"

    errors: list[str] = []
    warnings: list[str] = []

    rows = read_csv(review_path)
    essays = {r["record_id"]: r for r in read_csv(args.essays)}
    join = {r["record_id"]: r for r in read_csv(args.join)}
    levels = read_csv(args.levels)

    allowed: dict[str, dict[str, set[int]]] = {}
    features: dict[str, list[str]] = {}
    for row in levels:
        allowed.setdefault(row["criterion"], {}).setdefault(row["feature_id"], set()).add(
            int(row["level_ordinal"]))
        ids = features.setdefault(row["criterion"], [])
        if row["feature_id"] not in ids:
            ids.append(row["feature_id"])

    # metadata v4 gates in two stages: feature_extraction_status admits the record at
    # all, tr_eligible admits its Task Response label. An off-topic Task 2 essay keeps
    # its CC/LR/GRA annotation and loses only TR.
    eligible = {rid for rid, meta in join.items() if meta["feature_extraction_status"] == "eligible"}
    tr_eligible = {rid for rid in eligible if join[rid].get("tr_eligible") == "True"}
    if any("tr_eligible" not in meta for meta in join.values()):
        errors.append(f"{args.join} has no 'tr_eligible' column — expected metadata v3 or later (v4 current)")
        tr_eligible = set(eligible)

    # 1 — coverage
    seen = {(r["record_id"], r["criterion"]) for r in rows}
    if len(seen) != len(rows):
        errors.append(f"Duplicate (record_id, criterion) pairs: {len(rows) - len(seen)}")
    if args.require_all:
        expected = {(rid, c) for rid in eligible for c in CRITERIA
                    if c != "task_response" or rid in tr_eligible}
        missing = expected - seen
        extra = seen - expected
        if missing:
            errors.append(f"Missing {len(missing)} records, e.g. {sorted(missing)[:5]}")
        if extra:
            errors.append(f"{len(extra)} records outside the eligible set, e.g. {sorted(extra)[:5]}")

    for row in rows:
        rid, criterion = row["record_id"], row["criterion"]
        where = f"{rid}/{criterion}"
        if criterion not in CRITERIA:
            errors.append(f"{where}: unknown criterion")
            continue
        essay = normalise(essays[rid]["essay"]) if rid in essays else ""

        for feature_id in features[criterion]:
            raw_level = row.get(f"llm_{feature_id}", "")
            if raw_level == "":
                errors.append(f"{where}: missing llm_{feature_id}")
                continue
            # 2 — level in schema enum
            if int(raw_level) not in allowed[criterion][feature_id]:
                errors.append(f"{where}: llm_{feature_id}={raw_level} outside "
                              f"{sorted(allowed[criterion][feature_id])}")
            # 3 — quote present
            quote = (row.get(f"llm_{feature_id}_quote") or "").strip()
            if not quote:
                errors.append(f"{where}: empty quote for {feature_id}")
                continue
            # 4 — quote is verbatim
            if quote.lower() != "none" and essay and normalise(quote) not in essay:
                errors.append(f"{where}: {feature_id} quote is not verbatim: {quote[:60]!r}")

        # 5 — tasks_attempted matches the prompt's required_tasks, in order
        if criterion == "task_response":
            required = [t for t in join[rid]["prompt_required_tasks"].split(";") if t]
            given = [p.split("=")[0] for p in (row.get("llm_tasks_attempted") or "").split(";") if p]
            if given != required:
                errors.append(f"{where}: tasks_attempted {given} != required_tasks {required}")

        # 6 — review decision coherent with the final fields
        decision = (row.get("review_decision") or "").strip()
        if decision:
            if decision not in ("accept", "revise"):
                errors.append(f"{where}: review_decision {decision!r} invalid")
            changed = any(
                (row.get(f"final_{f}") or "") not in ("", row.get(f"llm_{f}", ""))
                for f in features[criterion])
            if decision == "accept" and changed:
                errors.append(f"{where}: marked accept but a final level differs")
            if decision == "revise" and not changed:
                errors.append(f"{where}: marked revise but no final level differs")
            if decision == "revise" and not (row.get("review_notes") or "").strip():
                errors.append(f"{where}: revised without a review note")

        # 7 — human review complete
        if args.require_human:
            for feature_id in features[criterion]:
                if not (row.get(f"final_{feature_id}") or "").strip():
                    errors.append(f"{where}: final_{feature_id} not filled")
            if decision not in ("accept", "revise"):
                errors.append(f"{where}: review_decision not set")
            if (row.get("human_verified") or "").strip().lower() != "true":
                errors.append(f"{where}: human_verified not true")
            if not (row.get("reviewed_at") or "").strip():
                errors.append(f"{where}: reviewed_at empty")

    # 8 — no score field ever reached the model
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            blob = json.dumps(record.get("annotation", {})).lower()
            leaked = [f for f in SCORE_FIELDS if f in blob]
            if leaked:
                errors.append(f"{record.get('record_id')}: score field in stored annotation: {leaked}")

    if errors_path.exists() and errors_path.stat().st_size > 0:
        count = sum(1 for line in errors_path.read_text(encoding="utf-8").splitlines() if line.strip())
        warnings.append(f"errors.jsonl is not empty: {count} recorded failures")

    report = {
        "review_rows": len(rows),
        "eligible_essays": len(eligible),
        "tr_eligible_essays": len(tr_eligible),
        "expected_records": len(eligible) * (len(CRITERIA) - 1) + len(tr_eligible),
        "require_all": args.require_all,
        "require_human": args.require_human,
        "valid": not errors,
        "errors": errors[:50],
        "error_count": len(errors),
        "warnings": warnings,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
