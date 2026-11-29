#!/usr/bin/env python3
"""Draft, revise, freeze and run mass batch 006. Only generate --live calls providers."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared import file_io as io
from scripts.shared.run_state import exclusive_run_lock
from scripts.synthetic_generation import plan_mass_batch_006 as planner

five = planner.five
RUN = planner.RUN
routing = five.routing
runner = five.runner


def allocation(plan, initial=None):
    jobs = plan["jobs"]
    questions = {q["id"]:q for q in plan["questions"]}
    stats = plan["planning"]
    obs = stats["batch005_observed"]
    n = stats["batch005_forecast_slots"]
    projected = sum(stats["batch005_expected_candidates_by_band"].values())
    lines = ["# Batch 006 question and target allocation", "",
             f"Planning basis: **{stats['basis']}**. {len(jobs)} essays on {len(questions)} questions.",
             f"Pre-batch-005 candidates: {stats['pre_batch005_candidates']}. "
             f"Batch 005 observed dispositions: {obs}. Unscored slots forecast: {n}. "
             f"Additional candidates expected from those slots: {projected:.1f}.", ""]
    if stats["basis"] == "paired":
        capacity = stats["capacity_before_type_and_target_allocation"]
        lines += [f"The approved bank has {stats['approved_questions']} questions. "
                  f"{stats['questions_with_slots']} have room under the cumulative ceiling of "
                  f"{stats['cumulative_question_limit']} candidates or reserved slots per question. "
                  f"The question-level upper bound is {capacity} new question–target pairs. "
                  "Pending examiner cases reserve space on their questions and contribute zero current labels.",
                  "", "The previous forecast limited each question to five new essays per batch. This allocation "
                  "uses the available space up to the same cumulative ceiling. Expected counts below use the "
                  "provisional or examiner labels available at planning time. Further retentions may increase the yield.", ""]
    if initial:
        def keys(p):
            return {(j["question_id"],j["target"]) for j in p["jobs"]}
        before,after = keys(initial),keys(plan)
        lines.extend(["## Changes from the forecast", "",
                      f"{len(before & after)} question–target pairs retained, {len(after-before)} added and {len(before-after)} removed.",
                      "", "| Change | Question | Target |","|---|---|---:|"])
        for name,changed in (("Added",after-before),("Removed",before-after)):
            lines.extend(f"| {name} | {q} | {t:.1f} |" for q,t in sorted(changed))
        earlier = initial["planning"]
        lines += ["", "| Achieved band | Batch 005 forecast including observed candidates | Batch 005 working candidates at planning |",
                  "|---:|---:|---:|"]
        predicted = Counter()
        for field in ("batch005_expected_candidates_by_band", "batch005_observed_candidates_by_band"):
            predicted.update({float(k):v for k,v in earlier[field].items()})
        observed = stats["batch005_observed_candidates_by_band"]
        for band in sorted(set(planner.BANDS) | set(predicted) | set(observed)):
            lines.append(f"| {band:.1f} | {predicted[band]:.1f} | {observed.get(band,0)} |")
    lines.extend(["","## Requested coverage and expected outcomes","","| Requested target | Requests | Expected candidates at this achieved band |","|---:|---:|---:|"])
    count = Counter(j["target"] for j in jobs)
    prediction = Counter()
    for t,number in count.items():
        for band,rate in stats["expected_candidate_yield_by_target"][t].items():
            prediction[band] += number*rate
    for t in planner.BANDS:
        lines.append(f"| {t:.1f} | {count[t]} | {prediction[t]:.1f} |")
    lines.extend(["","| Question type | Questions | Requests |","|---|---:|---:|"])
    for typ in sorted({q["question_type"] for q in questions.values()}):
        group = {i for i,q in questions.items() if q["question_type"]==typ}
        lines.append(f"| {typ} | {len(group)} | {sum(j['question_id'] in group for j in jobs)} |")
    lines.extend(["","## Exact assignments","","| Bank ID | Question type | Question | Essay ID and requested band |","|---|---|---|---|"])
    for i,q in questions.items():
        text = " ".join(q["question"].split()).replace("|","&#124;")
        slots = ", ".join(f"{j['review_id']} ({j['target']:.1f})" for j in jobs if j["question_id"]==i)
        lines.append(f"| {i} | {q['question_type']} | {text} | {slots} |")
    return "\n".join(lines)+"\n"


def prepare(run, size, inputs, *, paired=False):
    plan = planner.build(size, inputs, paired=paired)
    size = len(plan["jobs"])
    plan["code_sha256"][planner.d.relative(Path(__file__))] = io.sha256_file(Path(__file__))
    mode = plan["planning"]["basis"]
    with exclusive_run_lock(run/"planning"):
        forecast_file = run/"latest_forecast.json"
        initial = None
        if mode in ("actual", "paired") and forecast_file.exists():
            folder = run/io.read_json(forecast_file)["directory"]
            path = folder/"plan_PRIVATE.json"
            if io.sha256_file(path) != io.read_json(folder/"prepare_manifest.json")["files"][path.name]:
                raise ValueError("The original forecast has changed")
            initial = io.read_json(path)
        report = allocation(plan,initial)
        files = {"plan_PRIVATE.json":routing._json(plan),"QUESTION_ALLOCATION_EN.md":report}
        key = routing.digest(files)[:16]
        folder = Path("revisions")/f"{mode}_{size}_{key}"
        routing._freeze_files(run/folder,files,"prepare_manifest.json")
        io.atomic_write_json(run/f"latest_{mode}.json",{"directory":str(folder),"size":size})
    print(f"{mode}: {size} requests. See {run/folder/'QUESTION_ALLOCATION_EN.md'}")


def freeze(run, *, paired=False):
    with exclusive_run_lock(run/"planning"):
        mode = "paired" if paired else "actual"
        pointer = run / f"latest_{mode}.json"
        if not pointer.exists() and paired:
            raise ValueError("Run prepare-paired before freezing the paired plan")
        if not pointer.exists():
            raise ValueError("Run refresh with completed batch 005 scoring ledgers before freezing")
        path = run/io.read_json(pointer)["directory"]
        plan = runner.load(path)
        if plan["planning"]["basis"] != mode or plan["planning"]["batch005_forecast_slots"]:
            raise ValueError("Freezing requires observed dispositions for all 100 prior essays")
        if not (run/"prepare_manifest.json").exists() and (run/"generation").exists():
            raise ValueError("Found a generation directory without its frozen plan")
        files = {f:(path/f).read_text(encoding="utf-8") for f in ("plan_PRIVATE.json","QUESTION_ALLOCATION_EN.md")}
        routing._freeze_files(run,files,"prepare_manifest.json")
    print(f"Frozen {len(plan['jobs'])} requests. Generation requires generate --live.")


def export(run, plan):
    questions = {q["id"]:q["question"] for q in plan["questions"]}
    rows = []
    for s in five.shards(plan):
        with exclusive_run_lock(runner.folder(run,s)/"operation.json"):
            items,_ = runner.inspect_shard(run,plan,s)
            if not all(x["status"]=="complete" for x in items.values()):
                raise ValueError("Complete generation before blind export")
            for i,j in runner.shard_jobs(plan,s).items():
                result = io.read_json(runner.folder(run,s)/"results"/f"{i}.json")
                rows.append({"review_id":i,"prompt":questions[j["question_id"]],"essay":result["essay"]})
    rows.sort(key=lambda r:r["review_id"])
    seen = defaultdict(list)
    prior = [*planner.d.REFERENCE_ESSAYS,planner.d.N80]
    for path in prior:
        for r in io.read_jsonl(path):
            seen[planner.d.norm(r["essay"])].append(r.get("content_id") or r["review_id"])
    for stage in ("pilot","mass"):
        for r in five.frozen_rows(planner.d.RUN/stage):
            seen[planner.d.norm(r["essay"])].append(r["review_id"])
    matches = {}
    for r in rows:
        bucket = seen[planner.d.norm(r["essay"])]
        if bucket:
            matches[r["review_id"]] = list(bucket)
        bucket.append(r["review_id"])
    text,marker,schema = planner.d.PROTOCOL.read_text(encoding="utf-8").rpartition("OUTPUT SCHEMA\n")
    schema = json.loads(schema)
    schema["properties"]["review_id"]["enum"] = [r["review_id"] for r in rows]
    files = {"blind/scoring_inputs.jsonl":"".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),
             "blind/TASK2_PROTOCOL.txt":text+marker+json.dumps(schema,ensure_ascii=False,indent=2),
             "export_checks_PRIVATE.json":routing._json({"count":len(rows),"normalized_exact_matches":matches})}
    with exclusive_run_lock(run/"export_manifest.json"):
        routing._freeze_files(run,files,"export_manifest.json")
    print(f"Exported {len(rows)} blind essays. Exact essay matches flagged: {len(matches)}.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="action",required=True)
    for name in ("draft","refresh","prepare-paired"):
        cmd = subs.add_parser(name)
        cmd.add_argument("--size",type=int,default=None)
        if name=="refresh":
            cmd.add_argument("--results",type=Path,nargs="+",required=True,help="Batch 005 candidate ledger(s), 100 distinct IDs")
    subs.add_parser("freeze").add_argument("--paired",action="store_true",
        help="Use the verified paired review snapshot, with examiner referrals held outside the pool")
    for name in ("status","export"):
        subs.add_parser(name)
    g = subs.add_parser("generate")
    g.add_argument("--live",action="store_true",required=True)
    g.add_argument("--workers",type=int,choices=range(1,6),default=5)
    g.add_argument("--shard",type=int)
    g.add_argument("--limit",type=int)
    g.add_argument("--ack-retry",metavar="ID")
    args = cli.parse_args()
    if args.action=="prepare-paired":
        return prepare(RUN,args.size,[planner.PILOT_LABELS,planner.MASS_LABELS],paired=True)
    if args.action in ("draft","refresh"):
        size = args.size
        if size is None:
            latest = RUN/"latest_forecast.json"
            size = io.read_json(latest)["size"] if args.action=="refresh" and latest.exists() else 150
        return prepare(RUN,size,getattr(args,"results",[]))
    if args.action=="freeze":
        return freeze(RUN,paired=args.paired)
    if not (RUN/"prepare_manifest.json").exists():
        if args.action=="status":
            print("Batch 006 is in planning. No production plan frozen.")
            return
        raise ValueError("Batch 006 is in planning. Refresh with actual batch 005 labels, then freeze.")
    plan = runner.load(RUN)
    if args.action=="generate":
        return five.generate(RUN,plan,args)
    if args.action=="export":
        return export(RUN,plan)
    counts = Counter()
    for s in five.shards(plan):
        with exclusive_run_lock(runner.folder(RUN,s)/"operation.json"):
            items,_ = runner.inspect_shard(RUN,plan,s)
        counts.update(v["status"] for v in items.values())
    print(dict(counts))


if __name__=="__main__":
    try:
        main()
    except (KeyError, ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Batch 006 stopped: {exc}") from None
