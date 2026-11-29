#!/usr/bin/env python3
"""Score pilot 01 against the predictions registered in 12_PILOT_01_DESIGN.md §5.

Reads the pilot manifest (which carries the pre-registered prediction for every variant, plus the
sha256 of the frozen design document) and the review sheet the annotation runner writes, then
answers the four registered questions:

  target direction      sign(variant - baseline) matches the predicted direction        (pass >= 7/8)
  target fidelity       |variant - predicted level| <= 1                                (pass >= 6/8)
  non-target stability  |variant - baseline| <= 1 on every feature that is neither the
                        target nor a predicted coupled feature                          (pass >= 80% of cells)
  coupling              did each predicted coupled feature move in the predicted
                        direction — reported, never a pass/fail gate

Baseline fidelity is reported separately: if a baseline did not land on the designed profile, every
fidelity number above is read relative to the baseline that was actually produced, not to the design.

Outputs (``<pilot>/evaluation/``): ``feature_matrix.csv`` (record x feature llm levels),
``pair_deltas.csv`` (one row per pair x feature), ``pilot_01_results.md`` / ``.json``.
"""
from __future__ import annotations

import argparse, csv, hashlib, json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PILOT = ROOT / "experiments/pilot_01"
FEATURES = ["TR1", "TR2", "TR3", "TR4", "TR5", "CC1", "CC2", "CC3", "CC4", "LR1", "LR2", "LR3", "LR4",
            "GRA1", "GRA2", "GRA3", "GRA4"]
THRESH = {"direction": 7, "fidelity": 6, "stability_pct": 80.0}


def read_csv(p):
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows, fields):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def sign(x):
    return 0 if x == 0 else (1 if x > 0 else -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot-dir", type=Path, default=PILOT)
    ap.add_argument("--review", type=Path, default=None, help="band_features.csv from the annotation run")
    ap.add_argument("--levels", choices=["llm", "final"], default="llm",
                    help="score columns to evaluate: llm_* (annotator pass) or final_* (after human review)")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--amendment", type=Path, default=None,
                    help="pilot_manifest_amendment.json (12A): per-control prediction_type named_level/delta; "
                         "fidelity is then computed both ways and written to evaluation_amended/")
    args = ap.parse_args()
    review_path = args.review or (args.pilot_dir / "annotation_run/human_review/band_features.csv")
    out = args.out_dir or (args.pilot_dir / ("evaluation_amended" if args.amendment else
                                              ("evaluation" if args.levels == "llm" else "evaluation_final")))
    out.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((args.pilot_dir / "pilot_manifest.json").read_text(encoding="utf-8"))
    items = {i["record_id"]: i for i in manifest["items"]}
    amend = json.loads(args.amendment.read_text(encoding="utf-8")) if args.amendment else None
    apred = (amend or {}).get("predictions", {})
    rows = read_csv(review_path)
    review_modes = sorted({r.get("review_mode", "") for r in rows if r.get("review_mode", "")})
    human_verified = sorted({r.get("human_verified", "") for r in rows})

    # record -> feature -> llm level (one row per record x criterion; features live in their criterion's row)
    mat = defaultdict(dict)
    for r in rows:
        for f in FEATURES:
            v = r.get(f"{args.levels}_{f}", "")
            if v not in ("", None):
                mat[r["record_id"]][f] = int(v)
    missing = [(rid, f) for rid in items for f in FEATURES if f not in mat.get(rid, {})]

    write_csv(out / "feature_matrix.csv",
              [dict({"record_id": rid, "kind": items[rid]["kind"], "baseline": items[rid]["baseline"]},
                    **{f: mat[rid].get(f, "") for f in FEATURES}) for rid in items],
              ["record_id", "kind", "baseline"] + FEATURES)

    baseline_profile = manifest["baseline_profile"]
    baselines = {rid: mat[rid] for rid, i in items.items() if i["kind"] == "baseline"}
    baseline_fidelity = [{"record_id": rid, "feature": f, "designed": lvl, "actual": mat[rid].get(f),
                          "delta": (mat[rid].get(f) - lvl) if f in mat[rid] else None,
                          "on_target": f in mat[rid] and abs(mat[rid][f] - lvl) <= 1}
                         for rid in baselines for f, lvl in baseline_profile.items()]

    deltas, pair_rows = [], []
    for rid, it in items.items():
        if it["kind"] != "variant":
            continue
        b = it["baseline"]; tgt = it["target_feature"]
        exp_from, exp_to = (int(x) for x in it["expected_shift"].split("->"))
        coupled = set(it["predicted_coupled"])
        for f in FEATURES:
            if f not in mat[rid] or f not in mat[b]:
                continue
            d = mat[rid][f] - mat[b][f]
            role = "target" if f == tgt else ("predicted_coupled" if f in coupled else "non_target")
            pair_rows.append({"pair_id": f"PAIR_{rid}", "variant": rid, "baseline": b, "subtype": it["subtype"],
                              "feature": f, "role": role, "baseline_level": mat[b][f], "variant_level": mat[rid][f],
                              "delta": d, "stable": (abs(d) <= 1) if role == "non_target" else ""})
        tv, bv = mat[rid].get(tgt), mat[b].get(tgt)
        pred_dir = sign(exp_to - exp_from)
        nt = [p for p in pair_rows if p["variant"] == rid and p["role"] == "non_target"]
        cp = [p for p in pair_rows if p["variant"] == rid and p["role"] == "predicted_coupled"]
        deltas.append({
            "variant": rid, "baseline": b, "subtype": it["subtype"], "target_feature": tgt,
            "expected_shift": it["expected_shift"], "baseline_level": bv, "variant_level": tv,
            "delta": (tv - bv) if (tv is not None and bv is not None) else None,
            "delta_str": (f"{tv - bv:+d}" if (tv is not None and bv is not None) else "\u2014"),
            "direction_ok": (tv is not None and bv is not None and sign(tv - bv) == pred_dir),
            "fidelity_ok_registered": (tv is not None and abs(tv - exp_to) <= 1),
            "fidelity_ok": (tv is not None and abs(tv - exp_to) <= 1),
            "nontarget_cells": len(nt), "nontarget_stable": sum(1 for p in nt if p["stable"]),
            "nontarget_moved_1": [f"{p['feature']}{p['delta']:+d}" for p in nt if abs(p["delta"]) == 1],
            "nontarget_drift": [f"{p['feature']}{p['delta']:+d}" for p in nt if not p["stable"]],
            "coupled": [{"feature": p["feature"], "delta": p["delta"],
                         "moved_as_predicted": p["delta"] < 0} for p in cp],
        })
    write_csv(out / "pair_deltas.csv", pair_rows,
              ["pair_id", "variant", "baseline", "subtype", "feature", "role", "baseline_level", "variant_level", "delta", "stable"])

    for d in deltas:
        pr = apred.get(d["subtype"])
        if not pr or d["variant_level"] is None or d["baseline_level"] is None:
            d["prediction_type"] = "registered_absolute" if not pr else "missing"
            d["amended_prediction"] = d["expected_shift"].split("->")[1] if not pr else ""
            d["fidelity_ok_amended"] = None if pr else d["fidelity_ok_registered"]
            continue
        if pr["prediction_type"] == "named_level":
            d["prediction_type"] = "named_level"; d["amended_prediction"] = f"= {pr['predicted_level']}"
            d["fidelity_ok_amended"] = abs(d["variant_level"] - int(pr["predicted_level"])) <= 1
        else:
            d["prediction_type"] = "delta"; d["amended_prediction"] = f"\u0394 {int(pr['predicted_delta']):+d}"
            d["fidelity_ok_amended"] = abs(d["delta"] - int(pr["predicted_delta"])) <= 1
        d["fidelity_ok"] = d["fidelity_ok_amended"]

    n = len(deltas)
    n_dir = sum(d["direction_ok"] for d in deltas)
    n_fid = sum(d["fidelity_ok"] for d in deltas)
    n_fid_reg = sum(d["fidelity_ok_registered"] for d in deltas)
    cells = sum(d["nontarget_cells"] for d in deltas)
    stable = sum(d["nontarget_stable"] for d in deltas)
    pct = round(100 * stable / cells, 1) if cells else 0.0
    by_sub = defaultdict(list)
    for d in deltas:
        by_sub[d["subtype"]].append(d)

    # observed couplings: non-target features that moved in BOTH pairs of a control, same direction
    observed = []
    for s_, v in by_sub.items():
        feats = defaultdict(list)
        for x in v:
            for p_ in pair_rows:
                if p_["variant"] == x["variant"] and p_["role"] != "target":
                    feats[p_["feature"]].append(p_["delta"])
        for f, ds in feats.items():
            if len(ds) == len(v) and all(dd != 0 for dd in ds) and len({sign(dd) for dd in ds}) == 1:
                observed.append({"subtype": s_, "feature": f, "deltas": ds, "min_abs": min(abs(dd) for dd in ds),
                                 "registered_as_coupled": f in set(items[v[0]["variant"]]["predicted_coupled"])})
    observed.sort(key=lambda o: (o["subtype"], -o["min_abs"], o["feature"]))

    res = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "design_sha256_at_build": manifest.get("design_sha256", ""),
        "review_sheet": str(review_path), "review_sha256": hashlib.sha256(review_path.read_bytes()).hexdigest(),
        "review_mode": review_modes, "human_verified_values": human_verified,
        "amendment": ({"path": str(args.amendment), "sha256": hashlib.sha256(args.amendment.read_bytes()).hexdigest(),
                       "amendment_doc_sha256": amend.get("amendment_sha256")} if amend else None),
        "observed_couplings": observed,
        "levels_used": args.levels,
        "annotator_planned": manifest.get("annotator_planned"), "generator": manifest.get("generator"),
        "missing_feature_cells": [f"{a}/{b}" for a, b in missing],
        "baseline_fidelity": baseline_fidelity,
        "registered_thresholds": THRESH,
        "results": {
            "target_direction": {"pass_count": n_dir, "n": n, "threshold": THRESH["direction"], "met": n_dir >= THRESH["direction"]},
            "target_fidelity": {"pass_count": n_fid, "n": n, "threshold": THRESH["fidelity"], "met": n_fid >= THRESH["fidelity"],
                                "rule": "amended (12A §5: named_level / delta)" if amend else "registered (12 §5: absolute level)"},
            "target_fidelity_registered_rule": {"pass_count": n_fid_reg, "n": n, "threshold": THRESH["fidelity"],
                                                "met": n_fid_reg >= THRESH["fidelity"]},
            "non_target_stability": {"stable_cells": stable, "cells": cells, "pct": pct,
                                     "threshold_pct": THRESH["stability_pct"], "met": pct >= THRESH["stability_pct"]},
        },
        "per_pair": deltas,
        "by_subtype": {s: {"n": len(v), "direction_ok": sum(x["direction_ok"] for x in v),
                           "fidelity_ok": sum(x["fidelity_ok"] for x in v),
                           "target_deltas": [x["delta"] for x in v],
                           "coupled": [c for x in v for c in x["coupled"]],
                           "drift": [f for x in v for f in x["nontarget_drift"]],
                           "moved_1": [f for x in v for f in x["nontarget_moved_1"]]} for s, v in by_sub.items()},
    }
    (out / "pilot_01_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# Pilot 01 — kết quả, đối chiếu với dự đoán đăng ký trước", "",
         f"- Sinh lúc (UTC): {res['built_at_utc']}",
         f"- Review sheet: `{review_path.name}` (sha256 `{res['review_sha256'][:16]}…`)",
         f"- Cột điểm: `{args.levels}_*`" + ((" — sau review, review_mode = " + ", ".join(review_modes or ["(không ghi)"]) +
                                             f", human_verified = {', '.join(human_verified)}") if args.levels == "final"
                                            else " — một lượt annotator, chưa có human review"),
         f"- Generator: {manifest['generator']['generator_model']} · Annotator: {manifest['annotator_planned']['model']} (protocol {manifest['annotator_planned']['protocol_version']}, effort {manifest['annotator_planned']['reasoning_effort']})",
         f"- Design đăng ký trước: sha256 `{res['design_sha256_at_build'][:16]}…`"]
    if amend:
        L += [f"- Amendment 12A (hậu nghiệm, soạn sau khi biết kết quả đăng ký): sha256 `{res['amendment']['amendment_doc_sha256'][:16]}…` — "
              "fidelity ở mục 1 tính theo quy tắc 12A §5; dòng \"quy tắc đăng ký\" in kèm để so sánh."]
    L += [""]
    if missing:
        L += [f"> ⚠ Thiếu {len(missing)} ô feature trong review sheet — kết quả bên dưới tính trên phần có dữ liệu.", ""]
    L += ["## 1. Ba ngưỡng đã đăng ký", "", "| Chỉ số | Kết quả | Ngưỡng | Đạt |", "|---|---|---|:-:|",
          f"| Target direction | {n_dir}/{n} pair | ≥ {THRESH['direction']}/8 | {'✅' if res['results']['target_direction']['met'] else '❌'} |",
          f"| Target fidelity (±1{', quy tắc 12A' if amend else ''}) | {n_fid}/{n} pair | ≥ {THRESH['fidelity']}/8 | {'✅' if res['results']['target_fidelity']['met'] else '❌'} |"]
    if amend:
        L += [f"| Target fidelity (±1, quy tắc đăng ký 12 §5) | {n_fid_reg}/{n} pair | ≥ {THRESH['fidelity']}/8 | {'✅' if n_fid_reg >= THRESH['fidelity'] else '❌'} |"]
    L += [
          f"| Non-target stability | {stable}/{cells} ô ({pct}%) | ≥ {THRESH['stability_pct']}% | {'✅' if res['results']['non_target_stability']['met'] else '❌'} |", "",
          "## 2. Baseline có rơi đúng profile thiết kế không?", "",
          "| Bài | Feature | Thiết kế | Thực tế | Lệch |", "|---|---|---:|---:|---:|"]
    for b in baseline_fidelity:
        L.append(f"| {b['record_id']} | {b['feature']} | {b['designed']} | {b['actual']} | {b['delta']:+d} |" if b["delta"] is not None
                 else f"| {b['record_id']} | {b['feature']} | {b['designed']} | — | — |")
    L += ["", "Nếu baseline lệch, mọi con số fidelity ở mục 1 phải đọc tương đối so với baseline thực tế.", "",
          "## 3. Từng matched pair", "", "| Pair | Control | Feature | Baseline → Variant | Δ | Hướng | ±1 | Non-target dịch 1 | Non-target trôi ≥2 |", "|---|---|---|---|---:|:-:|:-:|---|---|"]
    for d in deltas:
        pred = (f"dự đoán {d['expected_shift']}" if not amend else
                f"đăng ký {d['expected_shift']}; 12A {d['prediction_type']} {d['amended_prediction']}")
        L.append(f"| {d['variant']} | `{d['subtype']}` | {d['target_feature']} | {d['baseline_level']} → {d['variant_level']} "
                 f"({pred}) | {d['delta_str']} | {'✅' if d['direction_ok'] else '❌'} | "
                 f"{'✅' if d['fidelity_ok'] else '❌'} | {', '.join(d['nontarget_moved_1']) or '—'} | {', '.join(d['nontarget_drift']) or '—'} |")
    moved1 = sum(len(d["nontarget_moved_1"]) for d in deltas)
    L += ["", f"Ngưỡng stability đã đăng ký là |Δ| ≤ 1, nên cột \"trôi ≥2\" mới là vi phạm. Cột \"dịch 1\" được in riêng vì nó vẫn là chuyển động: tổng {moved1}/{cells} ô feature không mục tiêu dịch đúng 1 level.", "",
          "## 4. Feature được dự đoán kéo theo", "",
          "Đây là phát hiện, không phải ngưỡng đạt/không đạt. Nó quyết định 04 §7 giữ nguyên \"non-target không đổi\" hay đổi thành \"non-target đổi đúng hướng đã dự đoán\".", "",
          "| Pair | Control | Feature kéo theo | Δ | Đúng hướng dự đoán |", "|---|---|---|---:|:-:|"]
    any_c = False
    for d in deltas:
        for c in d["coupled"]:
            any_c = True
            L.append(f"| {d['variant']} | `{d['subtype']}` | {c['feature']} | {c['delta']:+d} | {'✅' if c['moved_as_predicted'] else '❌'} |")
    if not any_c:
        L.append("| — | — | — | — | — |")
    L += ["", "## 4b. Coupling quan sát được (feature không mục tiêu dịch cùng hướng ở cả hai pair của một control)", "",
          "Phát hiện hậu nghiệm, không phải dự đoán; không được dùng để mở rộng tập kéo theo khi tính stability ở mục 1.", "",
          "| Control | Feature | Δ (P1, P2) | Đã dự đoán kéo theo? |", "|---|---|---|:-:|"]
    if observed:
        for o in observed:
            L.append(f"| `{o['subtype']}` | {o['feature']} | {', '.join(f'{dd:+d}' for dd in o['deltas'])} | {'✅' if o['registered_as_coupled'] else '—'} |")
    else:
        L.append("| — | — | — | — |")
    L += ["", "## 5. Theo control (hai prompt cộng lại)", "", "| Control | n | Hướng đúng | Fidelity ±1 | Δ mục tiêu | Non-target trôi |", "|---|---:|---:|---:|---|---|"]
    for s, v in res["by_subtype"].items():
        L.append(f"| `{s}` | {v['n']} | {v['direction_ok']} | {v['fidelity_ok']} | {v['target_deltas']} | {', '.join(v['drift']) or '—'} |")
    L += ["", "## 6. Đọc kết quả này thế nào", ""]
    if args.levels == "llm":
        L += ["Đo bằng **một lượt annotator LLM**, không có human review; đây đúng là lớp đã sinh ra `llm_level` cho corpus thật nên so sánh được, nhưng corpus thật còn một lớp human review nữa. n = 8 pair, không tính được ý nghĩa thống kê. Generator là một model cụ thể; kết quả không tự khái quát sang model sinh khác. Mọi ngưỡng ở mục 1 được chốt trước khi sinh bài (12_PILOT_01_DESIGN.md §5, checksum ở trên).", ""]
    else:
        L += [f"Đo trên `final_*` với review_mode = {', '.join(review_modes or ['(không ghi)'])}, human_verified = {', '.join(human_verified)}. "
              "Nếu review_mode là `author_consulted`, mức cuối do tác giả chốt **sau khi biết dự đoán và kết quả đăng ký**, dựa trên ý kiến của generator: "
              "kết quả này là **khám phá**, không thay thế kết quả đăng ký trong `evaluation/`. n = 8 pair, một generator." +
              (" Quy tắc fidelity ở mục 1 là quy tắc 12A §5 (hậu nghiệm); dòng quy tắc đăng ký in kèm." if amend else ""), ""]
    (out / "pilot_01_results.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps(res["results"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
