#!/usr/bin/env python3
"""Prepare and run consecutive waves of the frozen batch 007 design."""
import argparse
from collections import defaultdict
import json
from math import ceil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared import file_io as io
from scripts.shared.run_state import exclusive_run_lock
from scripts.synthetic_generation import plan_mass_batch_007 as design

six = design.six
p = design.p
RUN = design.RUN


def wave_folder(number):
    if number < 1:
        raise ValueError("Use a positive wave number")
    return RUN / "waves" / f"wave_{number:03d}"


def prepare_wave(number, count, schedule_dir):
    if count < 1:
        raise ValueError("A wave needs at least one slot")
    schedule = schedule_dir / "schedule_PRIVATE.json"
    digest = io.sha256_file(schedule)
    if digest != io.read_json(schedule_dir / "manifest.json")["files"][schedule.name]:
        raise ValueError("Modified schedule")
    data = io.read_json(schedule)
    parent = six.runner.load(six.RUN)
    if io.sha256_file(six.RUN/"plan_PRIVATE.json") != data["batch006_plan_sha256"]:
        raise ValueError("The donor plan changed")
    folder = wave_folder(number)
    with exclusive_run_lock(RUN/"activation"):
        used = 0
        for previous in range(1, number):
            prior = six.runner.load(wave_folder(previous))
            expected = data["slots"][used:used+len(prior["jobs"])]
            for j, slot in zip(prior["jobs"], expected, strict=True):
                if any(j[k] != slot[k] for k in ("review_id","question_id","target","provider","donor_id")):
                    raise ValueError("A previous wave differs from this schedule")
            used += len(expected)
        selected = data["slots"][used:used+count]
        if len(selected) != count:
            raise ValueError(f"Only {len(selected)} unused slots. Shortfall {count-len(selected)}. Extend the bank first.")
        donors = {j["review_id"]:j for j in parent["jobs"]}
        prior_questions = {q["id"]:q["question"] for q in parent["questions"]}
        bank = {q["id"]:q for q in data["questions"]}
        assigned = {s["question_id"] for s in selected}
        costs = [0.] * ceil(count/20)
        jobs = []
        for slot in selected:
            donor = donors[slot["donor_id"]]
            target_question = bank[slot["question_id"]]["question"]
            req = p.old.transfer.transfer_request(donor,prior_questions[donor["question_id"]],target_question)
            if (slot["provider"],slot["target"],slot["recipe"]) != (donor["provider"],donor["target"],donor["recipe"]):
                raise ValueError("Assigned recipe and donor differ")
            shard = min(range(len(costs)),key=costs.__getitem__)
            costs[shard] += p.old.upper.reserve_cost(req,parent["providers"][donor["provider"]])
            jobs.append({**donor,**slot,"request":req,"request_sha256":p.d.digest(req),"shard":shard+1})
        if (max(costs)>parent["shard_budget"] or
                len({j["request_sha256"] for j in jobs}) != len(jobs)):
            raise ValueError("Reservation limit or repeated request in wave")
        plan = {"study_id":f"mass_production_007_wave_{number:03d}","providers":parent["providers"],
                "shard_budget":parent["shard_budget"],"jobs":jobs,
                "questions":[bank[q] for q in sorted(assigned)],"reserved_usd_by_shard":costs,
                "source_sha256":{**parent["source_sha256"],p.d.relative(schedule):digest,
                                 p.d.relative(six.RUN/"plan_PRIVATE.json"):data["batch006_plan_sha256"]},
                "code_sha256":{**parent["code_sha256"],p.d.relative(Path(__file__)):io.sha256_file(Path(__file__))}}
        six.routing._freeze_files(folder,{"plan_PRIVATE.json":six.routing._json(plan)},"prepare_manifest.json")
    print(f"Prepared {count} requests, {jobs[0]['review_id']}–{jobs[-1]['review_id']}. No requests submitted.")


def export(number, folder, plan):
    # Inspect all earlier waves, including batch 006, before checking current texts.
    seen = defaultdict(list)
    for path in (*p.d.REFERENCE_ESSAYS,p.d.N80):
        for r in io.read_jsonl(path):
            seen[p.d.norm(r["essay"])].append(r.get("content_id") or r["review_id"])
    for run in [p.d.RUN/"pilot",p.d.RUN/"mass",six.RUN,*[wave_folder(i) for i in range(1,number)]]:
        for r in six.five.frozen_rows(run):
            seen[p.d.norm(r["essay"])].append(r["review_id"])
    retrieved = {}
    questions = {q["id"]:q["question"] for q in plan["questions"]}
    for shard in six.five.shards(plan):
        stage = six.runner.folder(folder,shard)
        with exclusive_run_lock(stage/"operation.json"):
            items,_ = six.runner.inspect_shard(folder,plan,shard)
            for i,item in items.items():
                if item["status"] != "complete":
                    raise ValueError(f"{i} is incomplete")
                retrieved[i] = io.read_json(stage/"results"/f"{i}.json")["essay"]
    rows, matches = [], {}
    for j in plan["jobs"]:
        i = j["review_id"]
        text = retrieved[i]
        bucket = seen[p.d.norm(text)]
        if bucket:
            matches[i] = sorted(set(bucket))
        bucket.append(i)
        rows.append({"review_id":i,"prompt":questions[j["question_id"]],"essay":text})
    rubric,marker,schema = p.d.PROTOCOL.read_text().rpartition("OUTPUT SCHEMA\n")
    spec = json.loads(schema)
    spec["properties"]["review_id"]["enum"] = [r["review_id"] for r in rows]
    files = {"blind/scoring_inputs.jsonl":"".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),
             "blind/TASK2_PROTOCOL.txt":rubric+marker+json.dumps(spec,ensure_ascii=False,indent=2),
             "export_checks_PRIVATE.json":six.routing._json({"count":len(rows),"normalized_exact_matches":matches})}
    with exclusive_run_lock(folder/"export_manifest.json"):
        six.routing._freeze_files(folder,files,"export_manifest.json")
    print(f"Exported {len(rows)} blind essays. {len(matches)} exact duplicate flags.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action",required=True)
    for action in ("prepare","generate","export"):
        cmd = actions.add_parser(action)
        cmd.add_argument("--wave",type=int,required=True)
        if action=="prepare":
            cmd.add_argument("--count",type=int,required=True)
            cmd.add_argument("--schedule-dir",type=Path,default=design.ACTIVE_DESIGN)
        if action=="generate":
            cmd.add_argument("--live",action="store_true",required=True)
            cmd.add_argument("--workers",type=int,choices=range(1,6),default=5)
            cmd.add_argument("--shard",type=int)
            cmd.add_argument("--limit",type=int)
            cmd.add_argument("--ack-retry",metavar="ID")
    args = cli.parse_args()
    folder = wave_folder(args.wave)
    if args.action=="prepare":
        return prepare_wave(args.wave,args.count,args.schedule_dir)
    plan = six.runner.load(folder)
    if args.action=="generate":
        return six.five.generate(folder,plan,args)
    export(args.wave,folder,plan)


if __name__=="__main__":
    try:
        main()
    except (KeyError, ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Batch 007 stopped: {exc}") from None
