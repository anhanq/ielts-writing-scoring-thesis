#!/usr/bin/env python3
"""Compare complete Gemini24 results with frozen Claude medium and examiner references."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.shared import file_io
from scripts.synthetic_generation import score_existing_reference_validation as runner

CRITERIA=("TR","CC","LR","GRA")
def mean(xs):return sum(xs)/len(xs) if xs else None
def forced(value):return value in {"Slightly forced","Forced","Clearly forced"}
def nat(value):return "Clearly forced" if value=="Forced" else value


def qwk(expected,predicted):
    # Fixed half-band criterion scale, never rounded raw overall means.
    a=[round(float(x)*2) for x in expected];b=[round(float(x)*2) for x in predicted]
    n=len(a)
    observed=sum((x-y)**2 for x,y in zip(a,b))/n
    chance=sum((x-y)**2 for x in a for y in b)/(n*n)
    return 1-observed/chance if chance else None


def metrics(rows,scorer):
    error=[float(r[scorer][c])-float(r["examiner"][c]) for r in rows for c in CRITERIA]
    overall=[mean([float(r[scorer][c]) for c in CRITERIA])-mean([float(r["examiner"][c]) for c in CRITERIA]) for r in rows]
    return {"n":len(rows),"criterion_mae":mean([abs(x) for x in error]),"criterion_bias":mean(error),
        "raw_mean_mae":mean([abs(x) for x in overall]),"criterion_within_half":mean([abs(x)<=.5 for x in error]),
        "criterion_error_at_least_one":sum(abs(x)>=1 for x in error),
        "by_criterion":{c:{"mae":mean([abs(r[scorer][c]-r["examiner"][c]) for r in rows]),
            "bias":mean([r[scorer][c]-r["examiner"][c] for r in rows]),
            "qwk":qwk([r["examiner"][c] for r in rows],[r[scorer][c] for r in rows])} for c in CRITERIA},
        "naturalness_exact_matches":sum(nat(r[f"{scorer}_naturalness"])==nat(r["examiner_naturalness"]) for r in rows),
        "forced_reference_count":sum(forced(r["examiner_naturalness"]) for r in rows),
        "forced_reference_detected":sum(forced(r["examiner_naturalness"]) and forced(r[f"{scorer}_naturalness"]) for r in rows)}


def analyze(run=runner.DEFAULT_RUN):
    run=Path(run)
    lock=file_io.read_json(run/"reference_lock_PRIVATE.json")
    for name,key in (("reference_PRIVATE.json","reference_sha256"),("neutral_packet/packet_manifest.json","packet_manifest_sha256")):
        if file_io.sha256_file(run/name)!=lock[key]:raise ValueError("Frozen reference/packet changed")
    reference=file_io.read_json(run/"reference_PRIVATE.json")
    packet=runner.load_packet(run)
    labels,journal=runner.verified_labels(run,packet)
    if set(labels)!=set(runner.IDS):
        raise ValueError(f"Need all 24 valid Gemini labels; currently {len(labels)}. Use scorer status; no partial model ranking is produced.")
    rr=[]
    for item in reference["records"]:
        rid=item["review_id"];g=labels[rid];c=item["claude"]
        human_naturalness=item["naturalness"]
        if not isinstance(human_naturalness,list) or len(human_naturalness)!=1:
            raise ValueError("Expected one unambiguous primary examiner naturalness category")
        row={"review_id":rid,"original_review_id":item["original_review_id"],
            "generator":item["generator_group"],"stratum":item["stratum"],
            "content_id":item["content_id"],"examiner":item["examiner_scores"],
            "claude":c["scores"],"gemini":g["scores"],"examiner_naturalness":human_naturalness[0],
            "claude_naturalness":c["naturalness"],"gemini_naturalness":g["naturalness"],
            "explicit_low_confidence_flag":item["explicit_low_confidence_flag"]}
        disagreement=max(abs(c["scores"][k]-g["scores"][k]) for k in CRITERIA)
        row["pair_max_criterion_difference"]=disagreement
        row["claude_only_flag"]=bool(c["needs_adjudication"] or forced(c["naturalness"]))
        row["pair_flag"]=bool(row["claude_only_flag"] or g["needs_adjudication"] or forced(g["naturalness"]) or disagreement>=1)
        row["claude_has_reference_gap_ge_1"]=any(abs(c["scores"][k]-item["examiner_scores"][k])>=1 for k in CRITERIA)
        rr.append(row)
    groups={"all":rr,**{f"generator:{k}":[r for r in rr if r["generator"]==k] for k in sorted({r["generator"] for r in rr})},
        "sensitivity_without_explicit_low_confidence":[r for r in rr if not r["explicit_low_confidence_flag"]],
        **{f"stratum:{k}":[r for r in rr if r["stratum"]==k] for k in sorted({r["stratum"] for r in rr})},
        **{f"cell:{g}/{s}":[r for r in rr if r["generator"]==g and r["stratum"]==s]
           for g in sorted({r["generator"] for r in rr}) for s in sorted({r["stratum"] for r in rr})}}
    result={"status":"complete_development_diagnostic","n":24,
        "reference_sha256":lock["reference_sha256"],"groups":{name:{s:metrics(rows,s) for s in ("claude","gemini")} for name,rows in groups.items()},
        "triage_rule":"Flag if either scorer asks for adjudication, either flags forced naturalness, or any criterion differs by >=1.0. Exploratory workload diagnostic, not an acceptance rule.",
        "triage":{"claude_only_flags":sum(r["claude_only_flag"] for r in rr),"pair_flags":sum(r["pair_flag"] for r in rr),
            "additional_flags":sum(r["pair_flag"] and not r["claude_only_flag"] for r in rr),
            "additional_flagged_with_claude_gap_ge_1":sum(r["pair_flag"] and not r["claude_only_flag"] and r["claude_has_reference_gap_ge_1"] for r in rr),
            "unflagged_with_claude_gap_ge_1":sum(not r["pair_flag"] and r["claude_has_reference_gap_ge_1"] for r in rr)},
        "limitations":["24existing development essays selected for coverage, not a random population or fresh test sample.",
            "Small cell counts and some assisted examiner references; no claim of uniform independent gold labels.",
            "Model identity and effort both differ; this compares operational configurations, not isolated effort effects.",
            "QWK is descriptive; wide band spread can produce high QWK despite material local errors.",
            "No automatic relabeling, retention decision or training release."]}
    out=run/"analysis_PRIVATE";file_io.atomic_write_json(out/"metrics.json",result)
    flat=[]
    for r in rr:
        row={k:v for k,v in r.items() if k not in {"claude","gemini","examiner"}}
        row.update({f"{s}_{c}":r[s][c] for s in ("examiner","claude","gemini") for c in CRITERIA})
        flat.append(row)
    file_io.atomic_write_csv(out/"paired_scores.csv",flat,list(flat[0]))
    lines=["# Existing24 Claude–Gemini validation results","", "Paired development diagnostic. Both scorer configurations are evaluated on the same 24 frozen examiner references.","",
        "| Subset | n | Claude medium criterion MAE | Gemini high criterion MAE | Claude raw-mean MAE | Gemini raw-mean MAE |",
        "|---|---:|---:|---:|---:|---:|"]
    for name,mm in result["groups"].items():
        c,g=mm["claude"],mm["gemini"]
        lines.append(f"| {name} | {c['n']} | {c['criterion_mae']:.3f} | {g['criterion_mae']:.3f} | {c['raw_mean_mae']:.3f} | {g['raw_mean_mae']:.3f} |")
    lines.extend(["","Primary comparison: criterion MAE. Also inspect per-criterion bias, QWK, large errors, naturalness and the individual paired rows. Overall-mean error can hide opposing criterion errors. Large criterion errors count cells (96 in the pooled set); triage flags count essays (24).","", "## Exploratory review flags", "",result["triage_rule"],""])
    lines.extend(f"- {k}: {v}" for k,v in result["triage"].items())
    lines.extend(["","## Limits","", *[f"- {x}" for x in result["limitations"]],""])
    file_io.atomic_write_text(out/"REPORT_EN.md","\n".join(lines))
    print(f"Compared 24 paired references. Results: {out}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run",type=Path,default=runner.DEFAULT_RUN)
    try:analyze(p.parse_args().run)
    except (OSError,ValueError,KeyError) as exc:raise SystemExit(f"Validation analysis stopped: {exc}")
