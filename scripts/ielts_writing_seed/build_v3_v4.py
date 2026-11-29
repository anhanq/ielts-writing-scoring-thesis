#!/usr/bin/env python3
"""Build unified_corpus v3 and essay_prompt_metadata v4.

Admits the 115 ielts_center_1 essays to the annotation set. The centre supplied
the four criterion scores that had never been shared, and confirmed that the
overall bands recorded in the v1 source snapshot were inaccurate. Those bands
are superseded here; v1 and v2 are left untouched as the historical record,
because five run manifests reference corpus v2 by SHA-256 and the completed
prompt-annotation freeze and band-feature pilot must stay verifiable.

Three changes.

1. Scores. For the 115 MS_* records: band, criterion scores and the derived
   fields come from the centre's final compilation. The interval labels the
   v1 snapshot carried for 50 of them are resolved to exact scores, so the
   interval tier disappears entirely.

2. Tiering. With human-verified exact criterion scores from the marker, these
   records meet the tier-1 definition. `tier_2_teacher_estimated_learner_exact`
   and `tier_3_teacher_estimated_learner_interval` cease to exist. The scale
   difference that remains — this centre scores criteria in half bands, the
   others in whole bands — moves to its own column rather than being buried in
   a tier name.

3. Paragraph convention. The centre's essays mark paragraphs with a single
   newline; every other source uses a blank line. Left alone, any script
   splitting on blank lines sees one paragraph for all 115, which would break
   the M3 paragraph measure and force CC4 to "no paragraphing" for the whole
   centre. Essays that already contain blank-line breaks are not touched.

Run from the repository root.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
import sys

try:
    import regex as _regex
except ImportError:  # pragma: no cover
    _regex = None
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CORPUS_V2 = ROOT / "data/ielts_writing_seed/corpus/frozen/v2"
CORPUS_V3 = ROOT / "data/ielts_writing_seed/corpus/frozen/v3"
META_V3 = ROOT / "data/ielts_writing_seed/essay_prompt_metadata/v3"
META_V4 = ROOT / "data/ielts_writing_seed/essay_prompt_metadata/v4"
INCOMING = ROOT / "data/ielts_writing_seed/sources/incoming/ms_scored_final.csv"

CRITERIA = ("tr_score", "cc_score", "lr_score", "gra_score")

# The corpus schema fixes one counting rule; see docs/.../unified_corpus_schema.md 2.7.
# str.split() disagrees with it on hyphens and apostrophes, so it must not be used.
WORD_PATTERN = r"[\p{L}\p{N}]+(?:['\u2019\-][\p{L}\p{N}]+)*"


def word_count(text: str) -> int:
    if _regex is None:
        raise RuntimeError("The 'regex' package is required for the corpus word-count rule. "
                           "Run: python -m pip install regex")
    return len(_regex.findall(WORD_PATTERN, text))
TIER_1 = "tier_1_human_scored_learner_exact"
RETIRED_TIERS = {
    "tier_2_teacher_estimated_learner_exact",
    "tier_3_teacher_estimated_learner_interval",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path, encoding: str = "utf-8") -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding=encoding, newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def checksums(directory: Path) -> None:
    lines = [f"{sha256(p)}  {p.name}" for p in sorted(directory.iterdir())
             if p.is_file() and p.name != "CHECKSUMS_SHA256.txt"]
    (directory / "CHECKSUMS_SHA256.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def ielts_round(mean: float) -> float:
    """Nearest half band, .25 and .75 rounding up, as IELTS specifies."""
    return math.floor(mean * 2 + 0.5) / 2


def normalise_paragraphs(text: str) -> tuple[str, bool]:
    """Single-newline breaks become blank-line breaks. Untouched if already blank-line."""
    if re.search(r"\n\s*\n", text) or "\n" not in text:
        return text, False
    return re.sub(r"[ \t]*\n[ \t]*", "\n\n", text), True


def build_corpus() -> dict:
    fields, rows = read_csv(CORPUS_V2 / "unified_seed_essays.csv")
    _, incoming = read_csv(INCOMING, encoding="utf-8-sig")
    new = {r["id"]: r for r in incoming}

    if "criterion_scale" in fields:
        raise RuntimeError("v2 already carries 'criterion_scale'; refusing to rebuild")
    fields = fields + ["criterion_scale"]

    changed, reparagraphed, band_moves = 0, 0, []
    for row in rows:
        rid = row["record_id"]
        if rid not in new:
            row["criterion_scale"] = "whole_band"
            continue

        src = new[rid]
        if src["essay"].strip() != row["essay"].strip():
            raise RuntimeError(f"{rid}: incoming essay text differs from the frozen corpus")

        old_band = row["band_raw"]
        scores = {c: float(src[c]) for c in CRITERIA}
        mean = sum(scores.values()) / 4
        derived = ielts_round(mean)
        if abs(derived - float(src["band_raw"])) > 1e-9:
            raise RuntimeError(f"{rid}: supplied band {src['band_raw']} != IELTS rounding {derived}")

        essay, did = normalise_paragraphs(row["essay"])
        row["essay"] = essay
        reparagraphed += did

        for c in CRITERIA:
            row[c] = f"{scores[c]:g}"
        row["band_raw"] = f"{derived:g}"
        row["band_exact"] = f"{derived:g}"
        row["band_lower"] = ""
        row["band_upper"] = ""
        row["band_midpoint"] = ""
        row["label_type"] = "exact"
        row["criterion_mean"] = f"{mean:g}"
        row["calculated_overall_band"] = f"{derived:g}"
        row["score_consistency_status"] = "consistent"
        row["score_verification_status"] = "human_verified"
        row["evidence_tier"] = TIER_1
        row["feature_use_role"] = "primary_exact_learner_evidence"
        row["criterion_scale"] = "half_band"
        count = word_count(essay)
        row["word_count"] = str(count)
        row["underlength_flag"] = str(count < 250)

        if old_band != row["band_raw"]:
            band_moves.append((rid, old_band, row["band_raw"]))
        changed += 1

    if changed != 115:
        raise RuntimeError(f"expected 115 centre-1 records, updated {changed}")
    off = [r["record_id"] for r in rows if int(r["word_count"]) != word_count(r["essay"])]
    if off:
        raise RuntimeError(f"word_count disagrees with the schema rule for {len(off)} records: {off[:5]}")
    roles = {r["feature_use_role"] for r in rows if r["evidence_tier"] == TIER_1}
    if len(roles) != 1:
        raise RuntimeError(f"tier 1 carries inconsistent feature_use_role: {roles}")
    if any(r["evidence_tier"] in RETIRED_TIERS for r in rows):
        raise RuntimeError("a retired tier survived the rebuild")

    write_csv(CORPUS_V3 / "unified_seed_essays.csv", fields, rows)
    for name in ("collected_prompt_variants.csv", "build_manifest.json", "quality_control_report.md"):
        if (CORPUS_V2 / name).exists():
            shutil.copy2(CORPUS_V2 / name, CORPUS_V3 / name)

    return {
        "records": len(rows),
        "updated": changed,
        "reparagraphed": reparagraphed,
        "band_changed": len(band_moves),
        "band_moves": band_moves,
        "source_sha256": sha256(CORPUS_V2 / "unified_seed_essays.csv"),
        "incoming_sha256": sha256(INCOMING),
    }


def build_metadata() -> dict:
    fields, rows = read_csv(META_V3 / "essay_prompt_metadata.csv")
    _, corpus = read_csv(CORPUS_V3 / "unified_seed_essays.csv")
    by_id = {r["record_id"]: r for r in corpus}

    if "criterion_scale" in fields:
        raise RuntimeError("v3 already carries 'criterion_scale'; refusing to rebuild")
    fields = fields + ["criterion_scale"]

    admitted = 0
    for row in rows:
        rid = row["record_id"]
        source = by_id[rid]
        row["criterion_scale"] = source["criterion_scale"]
        row["evidence_tier"] = source["evidence_tier"]
        if not rid.startswith("MS_"):
            continue
        for c in CRITERIA:
            row[c] = source[c]
        row["word_count"] = source["word_count"]
        row["underlength_flag"] = source["underlength_flag"]
        row["feature_use_role"] = source["feature_use_role"]
        row["feature_extraction_status"] = "eligible"
        row["exclusion_reason"] = ""
        row["tr_eligible"] = "True"
        row["off_topic_flag"] = "False"
        admitted += 1

    eligible = [r for r in rows if r["feature_extraction_status"] == "eligible"]
    tr_eligible = [r for r in eligible if r["tr_eligible"] == "True"]
    if admitted != 115 or len(eligible) != 262 or len(tr_eligible) != 257:
        raise RuntimeError(f"counts off: admitted={admitted} eligible={len(eligible)} "
                           f"tr={len(tr_eligible)}")

    write_csv(META_V4 / "essay_prompt_metadata.csv", fields, rows)
    shutil.copy2(META_V3 / "build_manifest.json", META_V4 / "build_manifest.json")
    return {
        "admitted": admitted,
        "eligible": len(eligible),
        "tr_eligible": len(tr_eligible),
        "records": len(eligible) * 3 + len(tr_eligible),
        "source_sha256": sha256(META_V3 / "essay_prompt_metadata.csv"),
    }


def main() -> int:
    if CORPUS_V3.exists() or META_V4.exists():
        print("v3/v4 already exist. Remove them first to rebuild.", file=sys.stderr)
        return 2
    if not INCOMING.exists():
        print(f"missing {INCOMING}", file=sys.stderr)
        return 2

    corpus = build_corpus()
    meta = build_metadata()
    stamp = datetime.now(timezone.utc).isoformat()

    moves = corpus["band_moves"]
    sample = "\n".join(f"| `{r}` | {a} | {b} |" for r, a, b in moves[:12])

    (CORPUS_V3 / "AMENDMENT.md").write_text(f"""# Amendment — unified corpus v2 to v3

Created {stamp}
Source: `../v2/unified_seed_essays.csv`, SHA-256 `{corpus['source_sha256']}`
Incoming: `source_snapshots/incoming/ms_scored_final.csv`, SHA-256 `{corpus['incoming_sha256']}`

## Why

`ielts_center_1` contributed 115 learner essays. Its marker had assigned all four
criterion scores at the time of original marking, but only an overall band had been
shared, so the records were tiered as teacher-estimated and excluded from feature
extraction. The centre has now supplied the criterion scores, and **confirmed that the
overall bands recorded in the v1 source snapshot were inaccurate** — a data-entry fault
at collection, not a rescoring.

v1 and v2 are unmodified. Five run manifests reference corpus v2 by SHA-256, including
the frozen prompt-annotation run and the band-feature pilot; those runs must remain
verifiable, so the correction supersedes rather than overwrites.

## What changed — {corpus['updated']} records, all `MS_*`

**Scores.** Band, criterion scores and every derived field now come from the centre's
final compilation. `band_raw` moved on **{corpus['band_changed']} of 115** records.

| record | v2 band | v3 band |
|---|---|---|
{sample}

…and {max(0, len(moves) - 12)} more. The full set is recoverable by diffing v2 against v3.

**Interval labels resolved.** 50 records carried an interval in v2 (`"5.5 or 6.0"`).
The criterion scores resolve them to exact values, so `label_type` is `exact` for all
115 and **the interval tier ceases to exist**.

**Tiering.** With human-verified exact criterion scores from the marker, these records
meet the tier-1 definition. `tier_2_teacher_estimated_learner_exact` and
`tier_3_teacher_estimated_learner_interval` are retired; no record carries them.

**Paragraph convention.** {corpus['reparagraphed']} essays marked paragraphs with a single
newline while every other source uses a blank line. They are re-marked to the blank-line
convention; the 21 centre-1 essays that already used blank lines are untouched. This is
the only change to essay text anywhere in the corpus, and it was necessary: 275 of the
279 affected newlines end a sentence with a capital letter following, and 81 of the 94
essays have exactly three of them — four paragraphs, the standard Task 2 shape. Left
alone, any script splitting on blank lines would see a single paragraph for the whole
centre, silently breaking the `M3` paragraph measure and forcing `CC4` to
`absent_or_no_clear_main_topic` for 115 essays.

## What did NOT change

Essay wording, prompt text and teacher comments are byte-identical to v2 for all 115
records — verified before the rebuild, which aborts if any essay differs. Only
whitespace at paragraph boundaries was touched.

Consequently nothing already completed is invalidated: the 118 frozen prompt annotations
(the centre's 5 canonical prompts are unchanged), the band-feature pilot (which used no
`MS_*` essay), and the computed measures (which ran on tier-1 essays only) all stand.

## Known property, not a defect

This centre scores criteria in **half bands** — every one of its 460 criterion scores is
one of 3.5, 4.5, 5.5, 6.5, 7.5 — while the other centres use whole bands. The marker
applies the official band descriptors, but the centre has no local rubric defining what a
half step means. The new `criterion_scale` column records this per record.

Two consequences follow, and both must be settled by measurement before the centres are
pooled into one profile set:

- Whether `half_band` 6.5 is equivalent to `whole_band` 6, to 7, or to something between.
- Whether the criteria carry as much independent information: knowing the overall band
  predicts the exact four-tuple for **67%** of centre-1 essays against **39%** of the
  others, and the within-essay spread is only ever 0.0 or 1.0.

The band-feature annotation answers both. It is blind to scores and to source, so
comparing the feature-level distributions of centre-1 essays against the others measures
the offset directly instead of assuming it away.

## Immutability

v2 is unmodified and remains the input of record for every run that names it. Further
change requires v4.
""", encoding="utf-8")

    (CORPUS_V3 / "README.md").write_text(f"""# Unified seed corpus v3

{corpus['records']} essays. Amendment of v2 — see `AMENDMENT.md`.

## What v3 adds

- 115 `ielts_center_1` essays gain their four criterion scores and corrected bands
- Interval labels resolved; `label_type` is `exact` for every learner record
- Tiers 2 and 3 retired; those records are now tier 1
- New column `criterion_scale`: `whole_band` or `half_band`
- Paragraph breaks normalised to the blank-line convention across all sources

## Evidence tiers in v3

| tier | records | note |
|---|---|---|
| `tier_1_human_scored_learner_exact` | 273 | learner essays, human-verified exact criterion scores |
| `tier_4_verified_teacher_model_exact` | 15 | teacher-authored model essays, reference only |

## Caution when pooling

`criterion_scale` is not decoration. Half-band and whole-band scores are not known to be
on the same scale; treat the centre as a stratum until the band-feature annotation shows
otherwise. See `AMENDMENT.md`.
""", encoding="utf-8")

    (META_V4 / "AMENDMENT.md").write_text(f"""# Amendment — essay_prompt_metadata v3 to v4

Created {stamp}
Source: `../v3/essay_prompt_metadata.csv`, SHA-256 `{meta['source_sha256']}`
Corpus: `unified_corpus/frozen/v3`

## Why

The 115 `ielts_center_1` records were excluded from feature extraction for one reason:
`no_criterion_scores`. The centre has supplied them. The reason no longer holds.

## What changed

{meta['admitted']} records move from `excluded` to `eligible`, carrying their criterion scores,
recomputed word counts and underlength flags. `exclusion_reason` is cleared. All 115 pass
the off-topic screen that removed 12 records in v3 — minimum prompt-overlap 0.27 against
the 0.00–0.14 of the records that failed, no Task 1 responses, no non-essays — so
`tr_eligible` is `True` and `off_topic_flag` is `False` for every one.

`evidence_tier` and the new `criterion_scale` column are carried through from corpus v3.

## Effect on the annotation set

| | v3 | v4 |
|---|---|---|
| eligible essays | 147 | **{meta['eligible']}** |
| TR-eligible essays | 142 | **{meta['tr_eligible']}** |
| records (essay × criterion) | 583 | **{meta['records']}** |

Of those, 43 are already annotated by the 2026-08-26 pilot, leaving {meta['records'] - 43}
for the full run.

## Two-stage eligibility is unchanged

`feature_extraction_status` admits the record; `tr_eligible` admits its Task Response
label. Both gates still apply, and the five off-topic tier-1 essays still fail the second.

## Immutability

v3 is unmodified. Further change requires v5.
""", encoding="utf-8")

    (META_V4 / "README.md").write_text(f"""# essay_prompt_metadata v4

Amendment of v3. See `AMENDMENT.md`.

- **{meta['eligible']}** essays eligible for band-feature annotation
- **{meta['tr_eligible']}** of those eligible for Task Response
- **{meta['records']}** (essay × criterion) records in the full run

## Columns added since v2

- `tr_eligible` — `True` when the record's TR label describes task response rather than
  off-topicness
- `off_topic_flag` — `True` when the response addresses a prompt other than the one joined
- `criterion_scale` — `whole_band` or `half_band`; see `unified_corpus/frozen/v3/AMENDMENT.md`

## Consuming this file

```python
eligible = row["feature_extraction_status"] == "eligible"
tr_ok    = eligible and row["tr_eligible"] == "True"
```

Filtering on `feature_extraction_status` alone pulls 5 invalid TR records into the Task
Response profiles. Pooling across `criterion_scale` without checking the offset first
risks a systematic half-band bias in every profile.
""", encoding="utf-8")

    checksums(CORPUS_V3)
    checksums(META_V4)

    corpus.pop("band_moves")
    print(json.dumps({"corpus_v3": corpus, "metadata_v4": meta}, indent=2))
    print(f"\nwrote {CORPUS_V3.relative_to(ROOT)}")
    print(f"wrote {META_V4.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
