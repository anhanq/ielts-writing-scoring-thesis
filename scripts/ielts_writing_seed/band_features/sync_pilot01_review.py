#!/usr/bin/env python3
"""Sync pilot 01 review edits from the long log into the wide review sheet.

Edit ``pilot01_review_log.csv`` (one row per record x feature: ``final_level``, ``reason``), then run:

    python3 scripts/ielts_writing_seed/band_features/sync_pilot01_review.py [--verified] [--reviewer R1]

What it does:
  * copies ``final_level`` from the log into ``final_<F>`` of ``pilot01_band_features_reviewed.csv``;
  * rebuilds ``review_notes`` per (record, criterion) from ``reason`` of every cell whose level differs from
    the annotator, plus any cell with a non-empty reason (kept as a note even when the level is unchanged);
  * recomputes ``agreement`` / ``delta`` in the log and ``review_decision`` in the sheet;
  * refuses to continue if a changed cell has an empty reason (guideline v1 §10.5: every revision explained);
  * ``--verified`` sets ``human_verified = true`` and ``review_mode = author_consulted_verified`` — use only
    after you have read every essay and every log line yourself;
  * rewrites ``review_sha256`` in ``pilot_manifest_amendment.json`` so the evaluator's provenance stays valid.

Then re-run the three evaluate_pilot_01.py commands in the pilot README (Bước 3).
"""
import argparse, csv, hashlib, json, sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

PILOT = Path("experiments/pilot_01")
HR = PILOT / "annotation_run/human_review"
FEATURES = ["TR1","TR2","TR3","TR4","TR5","CC1","CC2","CC3","CC4","LR1","LR2","LR3","LR4","GRA1","GRA2","GRA3","GRA4"]

def read(p):
    with open(p, newline="", encoding="utf-8") as fh:
        r = csv.DictReader(fh); return list(r), r.fieldnames

def write(p, rows, fields):
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerows(rows)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, default=HR / "pilot01_review_log.csv")
    ap.add_argument("--sheet", type=Path, default=HR / "pilot01_band_features_reviewed.csv")
    ap.add_argument("--amendment", type=Path, default=PILOT / "pilot_manifest_amendment.json")
    ap.add_argument("--verified", action="store_true", help="set human_verified=true (only after reading everything yourself)")
    ap.add_argument("--reviewer", default="R1")
    args = ap.parse_args()

    log, lf = read(args.log); sheet, sf = read(args.sheet)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # 1. validate + normalise the log
    errors = []
    cells = {}
    for i, r in enumerate(log, start=2):
        rid, f = r["record_id"], r["feature"]
        if f not in FEATURES: errors.append(f"line {i}: unknown feature {f}"); continue
        try: llm, fin = int(r["llm_level"]), int(r["final_level"])
        except ValueError: errors.append(f"line {i}: {rid}/{f} final_level must be an integer"); continue
        r["delta"] = fin - llm
        r["agreement"] = "revise" if fin != llm else "accept"
        if fin != llm and not r.get("reason", "").strip():
            errors.append(f"line {i}: {rid}/{f} changed {llm}->{fin} but reason is empty")
        cells[(rid, f)] = r
    if errors:
        print("\n".join(errors)); sys.exit("log not synced — fix the lines above")

    # 2. push into the wide sheet
    notes = defaultdict(list); changed = defaultdict(bool)
    for r in sheet:
        rid = r["record_id"]; key = (rid, r["criterion"])
        for f in FEATURES:
            if f"llm_{f}" not in r or r[f"llm_{f}"] in ("", None): continue
            c = cells.get((rid, f))
            if c is None: sys.exit(f"log has no row for {rid}/{f}")
            r[f"final_{f}"] = str(c["final_level"])
            if c["agreement"] == "revise":
                changed[key] = True
                notes[key].append(f"{f} {c['llm_level']}->{c['final_level']}: {c['reason'].strip()}")
            elif c.get("reason", "").strip():
                notes[key].append(f"{f} kept {c['final_level']}: {c['reason'].strip()}")
        r["review_decision"] = "revise" if changed[key] else "accept"
        r["review_notes"] = " | ".join(notes[key])
        r["reviewed_at"] = now
        if args.verified:
            r["human_verified"] = "true"; r["review_mode"] = "author_consulted_verified"
            r["review_source"] = (r.get("review_source", "") + f" | verified line by line by {args.reviewer} on {now[:10]}").strip(" |")
    for r in log: r["review_mode"] = sheet[0].get("review_mode", r.get("review_mode", ""))
    write(args.log, log, lf); write(args.sheet, sheet, sf)

    # 3. keep provenance in the amendment manifest valid
    am = json.loads(args.amendment.read_text(encoding="utf-8"))
    am["review_sha256"] = hashlib.sha256(args.sheet.read_bytes()).hexdigest()
    am["review_mode"] = sheet[0].get("review_mode", "")
    am["review_last_synced_utc"] = now
    args.amendment.write_text(json.dumps(am, ensure_ascii=False, indent=2), encoding="utf-8")

    n_rev = sum(1 for c in cells.values() if c["agreement"] == "revise")
    print(f"synced {len(cells)} cells, {n_rev} revised, {sum(changed.values())} rows revise; human_verified={sheet[0]['human_verified']}, review_mode={sheet[0].get('review_mode')}")
    print("now re-run the three evaluate_pilot_01.py commands (pilot README, Bước 3)")

if __name__ == "__main__":
    main()
