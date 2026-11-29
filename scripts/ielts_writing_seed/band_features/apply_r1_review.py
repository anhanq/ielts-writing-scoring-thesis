#!/usr/bin/env python3
"""Apply the human review pass over the R1 reviewer-note coding.

The "Bàn duyệt R1" page records, for each of the 313 coded rows, whether the reviewer kept or
edited the label (issue code, subtype, generation control). This script folds that pass back into
the three R1 files without overwriting them:

    final_snapshot_v1/reviewer_note_manual_audit_sample_R1_completed.csv          -> reviewer_note_rules_v2/reviewer_note_manual_audit_sample_R1_reviewed.csv
    reviewer_note_rules_v2/reviewer_note_pilot_holdout_sample_R1_completed.csv    -> reviewer_note_rules_v2/reviewer_note_pilot_holdout_sample_R1_reviewed.csv
    reviewer_note_rules_v2/reviewer_note_nonpilot_stratified_sample_R1_completed.csv -> reviewer_note_rules_v2/reviewer_note_nonpilot_stratified_sample_R1_reviewed.csv

For every reviewed row the five manual columns are set from the review (edited rows get the new
label; kept rows keep the label) and ``manual_reviewer`` / ``manual_reviewed_at`` are stamped with
the reviewer's code and review time, so the files record who took responsibility and when. Rows the
reviewer did not reach are copied unchanged and listed in the report.

Input: ``--review`` (CSV exported from the page) or ``--review-json-dir`` (documents dumped from the
page's database with the ArtifactData tool, one JSON per row).

Outputs (``reviewer_note_rules_v2/r1_review/``): the three ``*_R1_reviewed.csv`` files,
``r1_review_changelog.csv`` (one line per changed field), ``r1_review_report.md`` / ``.json``.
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
SNAPSHOT = ROOT / "experiments/band_annotation/final_snapshot_v1"
RULES_DIR = ROOT / "experiments/reviewer_note_coding/v2"
SOURCES = {
    "audit": ("final_snapshot_v1", "reviewer_note_manual_audit_sample_R1_completed.csv", "reviewer_note_manual_audit_sample_R1_reviewed.csv"),
    "holdout": ("rules_v2", "reviewer_note_pilot_holdout_sample_R1_completed.csv", "reviewer_note_pilot_holdout_sample_R1_reviewed.csv"),
    "nonpilot": ("rules_v2", "reviewer_note_nonpilot_stratified_sample_R1_completed.csv", "reviewer_note_nonpilot_stratified_sample_R1_reviewed.csv"),
}
MANUAL = ("manual_issue_code", "manual_subtype", "manual_generation_control")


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


def load_review_csv(p: Path):
    out = {}
    for r in read_csv(p):
        if r.get("review_decision") in ("kept", "edited"):
            out[(r["record_id"], r["feature_id"])] = {
                "decision": r["review_decision"], "issue_code": r["manual_issue_code"], "subtype": r["manual_subtype"],
                "control": r["manual_generation_control"], "reviewer": r["manual_reviewer"], "reviewed_at": r["manual_reviewed_at"],
                "comment": r.get("review_comment", ""), "source_file": r.get("source_file", ""),
            }
    return out


def load_review_json_dir(d: Path):
    out = {}
    for p in sorted(d.glob("*.json")):
        b = json.loads(p.read_text(encoding="utf-8"))
        if "record_id" not in b:
            b = b.get("data", b)
        if b.get("decision") in ("kept", "edited"):
            out[(b["record_id"], b["feature_id"])] = {k: b.get(k, "") for k in ("decision", "issue_code", "subtype", "control", "reviewer", "reviewed_at", "comment", "source_file")}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--review", type=Path)
    g.add_argument("--review-json-dir", type=Path)
    ap.add_argument("--snapshot-dir", type=Path, default=SNAPSHOT)
    ap.add_argument("--rules-dir", type=Path, default=RULES_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    out = args.out_dir or (args.rules_dir / "r1_review")
    out.mkdir(parents=True, exist_ok=True)
    reviews = load_review_csv(args.review) if args.review else load_review_json_dir(args.review_json_dir)

    changelog, summary, not_reviewed = [], {}, {}
    transitions = Counter()
    for src, (where, name, outname) in SOURCES.items():
        path = (args.snapshot_dir if where == "final_snapshot_v1" else args.rules_dir) / name
        rows = read_csv(path)
        fields = list(rows[0].keys())
        n_kept = n_edit = n_missing = 0
        edits_by_feature = Counter()
        for r in rows:
            k = (r["record_id"], r["feature_id"])
            v = reviews.get(k)
            if not v:
                n_missing += 1
                not_reviewed.setdefault(src, []).append(f"{k[0]}/{k[1]}")
                continue
            if v["decision"] == "edited":
                n_edit += 1
                edits_by_feature[r["feature_id"]] += 1
                for col, newkey in zip(MANUAL, ("issue_code", "subtype", "control")):
                    if r[col] != v[newkey]:
                        changelog.append({"source_file": src, "record_id": k[0], "feature_id": k[1], "field": col, "old": r[col], "new": v[newkey], "comment": v.get("comment", ""), "reviewed_at": v["reviewed_at"]})
                        if col == "manual_subtype":
                            transitions[f"{r[col]} -> {v[newkey]}"] += 1
                        r[col] = v[newkey]
            else:
                n_kept += 1
            r["manual_reviewer"] = v["reviewer"] or r["manual_reviewer"]
            r["manual_reviewed_at"] = v["reviewed_at"] or r["manual_reviewed_at"]
        write_csv(out / outname, rows, fields)
        summary[src] = {"rows": len(rows), "kept": n_kept, "edited": n_edit, "not_reviewed": n_missing,
                        "edits_by_feature": dict(edits_by_feature), "output": outname, "input_sha256": sha(path)}
    write_csv(out / "r1_review_changelog.csv", changelog, ["source_file", "record_id", "feature_id", "field", "old", "new", "comment", "reviewed_at"])

    total = {k: sum(s[k] for s in summary.values()) for k in ("rows", "kept", "edited", "not_reviewed")}
    reviewers = Counter(v["reviewer"] for v in reviews.values())
    times = sorted(v["reviewed_at"] for v in reviews.values() if v["reviewed_at"])
    report = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "review_input": str(args.review or args.review_json_dir), "review_input_sha256": sha(args.review) if args.review else None,
        "totals": total, "reviewers": dict(reviewers), "review_window": [times[0], times[-1]] if times else None,
        "by_source": summary, "subtype_transitions": dict(transitions.most_common()), "changed_fields": len(changelog),
        "not_reviewed": not_reviewed,
        "output_hashes": {n: sha(out / n) for n in [s["output"] for s in summary.values()] + ["r1_review_changelog.csv"]},
    }
    (out / "r1_review_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    L = ["# Bước duyệt R1 (người) trên toàn bộ nhãn reviewer-note coding", "",
         f"- Sinh lúc (UTC): {report['built_at_utc']}", f"- Nguồn: `{report['review_input']}`",
         f"- Người duyệt: {', '.join(f'{k} ({v} dòng)' for k, v in reviewers.items()) or '—'}; khoảng thời gian: {report['review_window']}", "",
         "| Tập | Dòng | Giữ | Sửa | Chưa duyệt | File ra |", "|---|---:|---:|---:|---:|---|"]
    for src, s in summary.items():
        L.append(f"| {src} | {s['rows']} | {s['kept']} | {s['edited']} | {s['not_reviewed']} | `{s['output']}` |")
    L.append(f"| **Tổng** | {total['rows']} | {total['kept']} | {total['edited']} | {total['not_reviewed']} | |")
    L += ["", f"Tỷ lệ sửa trên các dòng đã duyệt: {total['edited']}/{total['kept'] + total['edited']}." if (total['kept'] + total['edited']) else "", "",
          "## Chuyển subtype (cũ → mới)", ""]
    L += [f"- `{k}`: {v}" for k, v in transitions.most_common()] or ["(không có)"]
    L += ["", "## Sửa theo feature", ""]
    ef = Counter()
    for s in summary.values():
        ef.update(s["edits_by_feature"])
    L += [f"- {f}: {n}" for f, n in ef.most_common()] or ["(không có)"]
    if any(not_reviewed.values()):
        L += ["", "## Dòng chưa duyệt", ""] + [f"- {src}: {len(v)} dòng ({', '.join(v[:12])}{'…' if len(v) > 12 else ''})" for src, v in not_reviewed.items() if v]
    L += ["", "## Cách ghi trong luận văn", "",
          "Mã hoá reviewer note do tác giả thực hiện với sự hỗ trợ của LLM (Claude): LLM soạn nhãn và generation control đề xuất theo codebook; tác giả duyệt từng dòng (giữ hoặc sửa), và các nhãn trong file `*_R1_reviewed.csv` là quyết định của tác giả. Tỷ lệ sửa và bảng chuyển subtype ở trên là số liệu cần báo cáo; changelog `r1_review_changelog.csv` là bằng chứng truy vết. Không có reviewer thứ hai; độ tin cậy của codebook được ước lượng bằng kiểm tra rule v2 trên hold-out (tài liệu 08, bước 3b), không phải bằng agreement người–người.", ""]
    (out / "r1_review_report.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps({"totals": total, "reviewers": dict(reviewers), "changed_fields": len(changelog)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
