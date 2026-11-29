#!/usr/bin/env python3
"""Parse the official IELTS Writing Task 2 band descriptors (public version)
from the reference PDF into a structured CSV.

Task 1 pages are ignored on purpose: Task 1 scores Task Achievement, Task 2
scores Task Response, and the two are not interchangeable.

Verification note: clause counts for all 36 cells were cross-checked against a
visual reading of PDF pages 7-9 and are asserted below, so a layout change in a
future PDF revision fails loudly instead of silently producing different rows.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, re, statistics, sys
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PDF = ROOT / "resources/reference/official_ielts_band_descriptors/v1/ielts_writing_task2_band_descriptors.pdf"
DEFAULT_OUT = ROOT / "resources/shared/ielts_band_descriptors/writing_task2/v1/descriptors.csv"
DEFAULT_MANIFEST = ROOT / "resources/shared/ielts_band_descriptors/writing_task2/v1/extraction_manifest.json"

EXPECTED_SHA256 = "c5955e7155345287ef2ad4e45165d7561fdcefe7eec037ce71e42c1caf8afa43"
DESCRIPTOR_VERSION = "2023-05"

# Table geometry, in PDF points, taken from the ruling lines of pages 7-9
# (0-indexed pages 6-8). rows: (top, bottom, band); cols: 5 x-boundaries.
PAGES = {
    6: {"rows": [(118.3, 246.8, 9), (246.8, 375.4, 8), (375.4, 534.6, 7)],
        "cols": [49.3, 346.9, 555.9, 749.4, 935.7]},
    7: {"rows": [(118.3, 310.4, 6), (310.4, 519.6, 5)],
        "cols": [49.3, 344.0, 555.9, 749.4, 935.7]},
    8: {"rows": [(118.3, 269.3, 4), (269.3, 385.6, 3), (385.6, 455.2, 2), (455.2, 513.6, 1)],
        "cols": [49.3, 298.9, 568.6, 768.6, 935.7]},
}
BAND0_BBOX = (49.3, 516.6, 935.7, 538.6)   # merged cell spanning all four criteria
CRITERIA = ["task_response", "coherence_cohesion", "lexical_resource", "grammatical_range_accuracy"]
CODES = {"task_response": "TR", "coherence_cohesion": "CC",
         "lexical_resource": "LR", "grammatical_range_accuracy": "GRA"}

# Cropping exactly on a ruling line pulls glyph fragments from the row above.
INSET_TOP, INSET_BOTTOM = 3.0, 1.0

# (band, criterion_code) -> printed clause count, from visual inspection.
EXPECTED_CLAUSES = {
    9: (4, 4, 3, 3), 8: (4, 4, 3, 3), 7: (3, 3, 4, 3), 6: (3, 4, 4, 3), 5: (4, 5, 4, 4),
    4: (4, 4, 3, 4), 3: (3, 4, 2, 2), 2: (3, 2, 2, 1), 1: (3, 2, 2, 2),
}

COLUMNS = ["descriptor_id", "task", "criterion", "criterion_code", "band", "clause_index",
           "clause_text", "polarity", "bold_spans", "source_page",
           "descriptor_version", "source_sha256"]


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def bold_spans(crop) -> list[str]:
    """Contiguous runs of bold words. The source legend: bold marks negative
    features that limit a rating."""
    words = sorted(crop.extract_words(x_tolerance=1, extra_attrs=["fontname"]),
                   key=lambda w: (round(w["top"], 1), w["x0"]))
    spans, current = [], []
    for w in words:
        if "Bold" in w["fontname"]:
            current.append(w["text"])
        elif current:
            spans.append(" ".join(current))
            current = []
    if current:
        spans.append(" ".join(current))
    return [norm(s) for s in spans if len(s) > 2]


def iter_cells(pdf):
    for page_no, cfg in PAGES.items():
        page = pdf.pages[page_no]
        for top, bottom, band in cfg["rows"]:
            for i, criterion in enumerate(CRITERIA):
                crop = page.crop((cfg["cols"][i], top + INSET_TOP,
                                  cfg["cols"][i + 1], bottom - INSET_BOTTOM))
                yield band, criterion, page_no + 1, crop


def paragraph_threshold(pdf) -> tuple[float, float]:
    """Measure intra-paragraph line advance across the whole table. Measuring it
    per cell fails where every paragraph is a single line (Band 1 TR)."""
    gaps = []
    for *_, crop in iter_cells(pdf):
        tops = [l["top"] for l in crop.extract_text_lines(x_tolerance=1)]
        gaps += [tops[i + 1] - tops[i] for i in range(len(tops) - 1)]
    advance = statistics.median([g for g in gaps if g < 16])
    return advance, advance * 1.5


def paragraphs(crop, threshold: float) -> list[dict]:
    lines = crop.extract_text_lines(x_tolerance=1)
    if not lines:
        return []
    groups, buf = [], [lines[0]]
    for i in range(1, len(lines)):
        if lines[i]["top"] - lines[i - 1]["top"] > threshold:
            groups.append(buf)
            buf = []
        buf.append(lines[i])
    groups.append(buf)

    out = []
    for group in groups:
        text = norm(" ".join(l["text"] for l in group))
        top = min(l["top"] for l in group) - 1
        bottom = max(l["bottom"] for l in group) + 1
        sub = crop.crop((crop.bbox[0], max(crop.bbox[1], top),
                         crop.bbox[2], min(crop.bbox[3], bottom)))
        out.append({"text": text, "bold": bold_spans(sub)})
    return out


def polarity(text: str, bold: list[str]) -> str:
    if not bold:
        return "positive"
    joined = norm(" ".join(bold))
    return "negative" if len(joined) / max(len(norm(text)), 1) > 0.95 else "mixed"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--allow-source-change", action="store_true",
                    help="Parse even if the PDF checksum differs from the recorded one.")
    args = ap.parse_args()

    sha = hashlib.sha256(args.pdf.read_bytes()).hexdigest()
    if EXPECTED_SHA256 != "SOURCE_SHA_PLACEHOLDER" and sha != EXPECTED_SHA256 and not args.allow_source_change:
        print(f"Source PDF changed.\n  expected {EXPECTED_SHA256}\n  found    {sha}\n"
              "The table geometry below is tied to the May 2023 layout. Re-verify the "
              "row/column boundaries against the new PDF, then re-run with "
              "--allow-source-change.", file=sys.stderr)
        return 1

    with pdfplumber.open(args.pdf) as pdf:
        advance, threshold = paragraph_threshold(pdf)
        cells = [(band, criterion, page, paragraphs(crop, threshold))
                 for band, criterion, page, crop in iter_cells(pdf)]

        errors = []
        counts = {}
        for band, criterion, _, paras in cells:
            counts.setdefault(band, {})[CODES[criterion]] = len(paras)
        for band, expected in EXPECTED_CLAUSES.items():
            got = tuple(counts[band][c] for c in ("TR", "CC", "LR", "GRA"))
            if got != expected:
                errors.append(f"band {band}: got {got}, expected {expected}")
        if errors:
            print("Clause counts do not match the verified layout:\n  " + "\n  ".join(errors),
                  file=sys.stderr)
            return 1

        page9 = pdf.pages[8]
        band0_crop = page9.crop(BAND0_BBOX)
        band0 = {"text": norm((band0_crop.extract_text(x_tolerance=1) or "").replace("\n", " ")),
                 "bold": bold_spans(band0_crop)}

    rows = []
    order = {c: i for i, c in enumerate(CRITERIA)}
    for band, criterion, page, paras in sorted(cells, key=lambda c: (-c[0], order[c[1]])):
        for index, para in enumerate(paras, 1):
            rows.append({
                "descriptor_id": f"T2.{CODES[criterion]}.B{band}.C{index}",
                "task": "writing_task_2", "criterion": criterion,
                "criterion_code": CODES[criterion], "band": band, "clause_index": index,
                "clause_text": para["text"], "polarity": polarity(para["text"], para["bold"]),
                "bold_spans": " || ".join(para["bold"]), "source_page": page,
                "descriptor_version": DESCRIPTOR_VERSION, "source_sha256": sha,
            })
    rows.append({
        "descriptor_id": "T2.ALL.B0.C1", "task": "writing_task_2", "criterion": "all_criteria",
        "criterion_code": "ALL", "band": 0, "clause_index": 1, "clause_text": band0["text"],
        "polarity": polarity(band0["text"], band0["bold"]),
        "bold_spans": " || ".join(band0["bold"]), "source_page": 9,
        "descriptor_version": DESCRIPTOR_VERSION, "source_sha256": sha,
    })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    args.manifest.write_text(json.dumps({
        "source": {"path": str(args.pdf.relative_to(ROOT)), "sha256": sha,
                   "pages_used": [7, 8, 9], "descriptor_version": DESCRIPTOR_VERSION},
        "extraction": {"method": "pdfplumber table-geometry crop + extract_text_lines",
                       "line_advance_pt": round(advance, 2),
                       "paragraph_threshold_pt": round(threshold, 2),
                       "verification": "clause counts asserted against EXPECTED_CLAUSES, "
                                       "derived from visual reading of pages 7-9"},
        "output": {"path": str(args.out.relative_to(ROOT)), "rows": len(rows), "cells": 36,
                   "bands": list(range(10)), "criteria": ["TR", "CC", "LR", "GRA", "ALL"]},
    }, indent=1) + "\n", encoding="utf-8")

    print(f"Wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
