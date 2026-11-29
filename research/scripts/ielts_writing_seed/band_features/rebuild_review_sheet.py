#!/usr/bin/env python3
"""Rebuild human_review/band_features.csv from model_outputs/annotations.jsonl.

No API call. Every successful annotation in the run is written to the sheet, and any
human columns already present for a row — final_*, review_decision, review_notes,
human_verified, reviewed_at — are preserved.

Exists because a targeted re-run (`--ids CHI_3`) once rebuilt the sheet from only the
records it had selected, shrinking 1042 rows to 3. The runner no longer does that, but
a sheet damaged before the fix needs restoring, and a rebuild should never require
spending tokens.

  python scripts/.../rebuild_review_sheet.py --run-dir <run>
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("runner", HERE / "annotate_band_features.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)  # type: ignore[union-attr]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--essays", type=Path, default=runner.DEFAULT_ESSAYS)
    parser.add_argument("--join", type=Path, default=runner.DEFAULT_JOIN)
    parser.add_argument("--levels", type=Path, default=runner.DEFAULT_LEVELS)
    args = parser.parse_args()

    raw_path = args.run_dir / "model_outputs/annotations.jsonl"
    review_path = args.run_dir / "human_review/band_features.csv"
    if not raw_path.exists():
        print(f"no annotations at {raw_path}", file=sys.stderr)
        return 2

    essays = runner.read_csv(args.essays)
    join = {r["record_id"]: r for r in runner.read_csv(args.join)}
    levels = runner.read_csv(args.levels)

    every_record, _ = runner.select_records(
        essays, join, argparse.Namespace(ids=None, pilot=False, limit=None, join=args.join))
    lookup = {r["record_id"]: r for r in every_record}

    successes = [r for r in runner.read_jsonl(raw_path) if r.get("status") == "ok"]
    merged = [{"record_id": r["record_id"], "criterion": r["criterion"],
               "annotation": r["annotation"], "model": r["model"],
               "response_id": r["response_id"], "annotated_at": r["annotated_at"]}
              for r in successes if r["record_id"] in lookup]
    dropped = len(successes) - len(merged)

    before = len(runner.read_csv(review_path)) if review_path.exists() else 0
    runner.write_review_csv(review_path, merged, levels, lookup)
    print(f"annotations.jsonl: {len(successes)} ok"
          + (f" ({dropped} outside the eligible set, not written)" if dropped else ""))
    print(f"review sheet: {before} rows -> {len(merged)} rows at {review_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
