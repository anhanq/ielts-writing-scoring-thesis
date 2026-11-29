#!/usr/bin/env python3
"""Prepare, generate and export the two independent stages of mass batch 005."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.synthetic_generation import route_mass_scorer_pair as pair
from scripts.synthetic_generation import plan_mass_batch_005 as design
from scripts.shared.run_state import exclusive_run_lock
from scripts.shared.file_io import read_json, read_jsonl, sha256_file
from scripts.shared.environment import load_project_environment

old = design.old
runner, routing = old.runner, old.routing
RUN = design.RUN
RECIPES = ("midpoint", "mixed")


def prepare(run):
    with exclusive_run_lock(run / "prepare_manifest.json"):
        if (run / "prepare_manifest.json").exists():
            plan = runner.load(run)
        else:
            if list(run.glob("*/generation/shard_*/run_manifest.json")):
                raise ValueError("Existing generation journals without a frozen batch 005 plan")
            parent = runner.load(old.RUN)
            for shard in old.SHARDS:
                items, _ = runner.inspect_shard(old.RUN, parent, shard)
                if not all(item["status"] == "complete" for item in items.values()):
                    raise ValueError("Historical control generation is incomplete")
            plan = design.build()
            plan["code_sha256"][design.relative(Path(__file__))] = sha256_file(Path(__file__))
            jobs = plan["jobs"]
            checks = {"pilot": 11, "mass": 89, "question_count": len(plan["questions"]),
                      "mass_type_quotas": design.TYPE_QUOTAS, "mass_target_quotas": design.TARGET_QUOTAS,
                      "baseline_pairs": {j["review_id"]: j["control_id"] for j in jobs if "control_id" in j},
                      "request_hashes": {j["review_id"]: j["request_sha256"] for j in jobs},
                      "mass_alternative_hashes": {i: design.digest(req)
                                                  for i, req in plan["mass_mixed_alternatives"].items()}}
            routing._freeze_files(run, {"plan_PRIVATE.json": routing._json(plan),
                                        "request_checks.json": routing._json(checks),
                                        "QUESTION_ALLOCATION_EN.md": design.allocation_text(plan)},
                                  "prepare_manifest.json")
    print(
        f"Verified offline: 11 matched pilot slots and 89 mass slots, {len(plan['questions'])} reused questions.")


def stage_plan(plan, stage, choices=None):
    jobs = []
    for original in plan["jobs"]:
        if ("control_id" in original) != (stage == "pilot"):
            continue
        job = original.copy()
        if stage == "mass" and job["target"] in design.HALVES:
            recipe = choices[str(job["target"])]
            if recipe not in RECIPES:
                raise ValueError("Unknown low-band recipe")
            if recipe == "mixed":
                job["request"] = plan["mass_mixed_alternatives"][job["review_id"]]
                job["request_sha256"] = design.digest(job["request"])
                job["recipe"] = "MIXED_INTEGER_ANCHORS"
        jobs.append(job)
    return {"study_id": plan["study_id"]+"_"+stage, "providers": plan["providers"],
            "shard_budget": plan["shard_budget"], "questions": plan["questions"], "jobs": jobs}


def frozen_rows(folder):
    path = folder / "blind/scoring_inputs.jsonl"
    if not path.exists() or not (folder / "export_manifest.json").exists():
        raise ValueError(f"Complete and export {folder.name} first")
    if sha256_file(path) != read_json(folder / "export_manifest.json")["files"]["blind/scoring_inputs.jsonl"]:
        raise ValueError("Changed blind export")
    return read_jsonl(path)


def get_stage(run, plan, stage):
    if stage == "pilot":
        return stage_plan(plan, stage)
    path = run / "mass/recipe_selection_PRIVATE.json"
    if not path.exists():
        raise ValueError("Mass recipes await select-mass after the pilot. No generation started")
    record = read_json(path)
    manifest = read_json(run / "mass/selection_manifest.json")
    if (sha256_file(path) != manifest["files"][path.name]
            or record["plan_sha256"] != sha256_file(run / "plan_PRIVATE.json")):
        raise ValueError("Frozen mass selection changed")
    return stage_plan(plan, stage, record["recipes"])


def select_mass(run, plan, choices, reason):
    frozen_rows(run / "pilot")
    if any(v not in RECIPES for v in choices.values()) or not reason.strip():
        raise ValueError("Two per-band choices and a brief selection reason are required")
    with exclusive_run_lock(run / "mass/selection_manifest.json"):
        rec = {"plan_sha256": sha256_file(run / "plan_PRIVATE.json"), "recipes": choices, "reason": reason}
        routing._freeze_files(run / "mass", {"recipe_selection_PRIVATE.json": routing._json(rec)},
                              "selection_manifest.json")
    print("Mass configuration verified:", choices)


def shards(plan):
    return sorted({j["shard"] for j in plan["jobs"]})


def generate(folder, plan, args):
    selected = shards(plan)
    if args.ack_retry:
        matches = [j for j in plan["jobs"] if j["review_id"] == args.ack_retry]
        if len(matches) != 1 or args.shard not in (None, matches[0]["shard"]) or args.limit not in (None, 1):
            raise ValueError("Retry exactly one unresolved ID in the selected stage")
        args.shard, args.limit = matches[0]["shard"], 1
    if args.shard is not None:
        if args.shard not in selected:
            raise ValueError(f"Choose a shard from {selected}")
        selected = [args.shard]
    if args.limit is not None and (len(selected) != 1 or args.limit <= 0):
        raise ValueError("--limit requires a single shard and a positive limit")
    load_project_environment()
    keys = set()
    for s in selected:
        with exclusive_run_lock(runner.folder(folder, s)/"operation.json"):
            items, _ = runner.inspect_shard(folder, plan, s)
        unresolved = {i for i, v in items.items() if v["status"] not in ("complete", "pending")}
        if unresolved - {args.ack_retry} or (args.ack_retry and args.ack_retry not in unresolved):
            raise ValueError(f"Inspect unresolved attempts before --ack-retry: {sorted(unresolved)}")
        pending = [args.ack_retry] if args.ack_retry else [
            i for i, v in items.items() if v["status"] == "pending"]
        jobs = runner.shard_jobs(plan, s)
        keys.update(plan["providers"][jobs[i]["provider"]]["api_key_env"] for i in pending[:args.limit])
    missing = sorted(k for k in keys if not os.getenv(k, "").strip())
    if missing:
        raise ValueError("Missing credentials: "+", ".join(missing))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(runner.generate_shard, folder, plan, s,
                               args.limit, args.ack_retry) for s in selected]
        for future in futures:
            future.result()


def export(run, stage, plan):
    folder = run / stage
    questions = {q["id"]: q["question"] for q in plan["questions"]}
    rows = []
    for s in shards(plan):
        with exclusive_run_lock(runner.folder(folder, s)/"operation.json"):
            items, _ = runner.inspect_shard(folder, plan, s)
            if any(v["status"] != "complete" for v in items.values()):
                raise ValueError(f"Complete all {len(plan['jobs'])} {stage} essays before export")
            for i, j in runner.shard_jobs(plan, s).items():
                result = read_json(runner.folder(folder, s)/"results"/f"{i}.json")
                rows.append({"review_id": i, "prompt": questions[j["question_id"]], "essay": result["essay"]})
    rows.sort(key=lambda r: r["review_id"])
    seen = defaultdict(list)
    for path in design.REFERENCE_ESSAYS:
        for r in read_jsonl(path):
            seen[design.norm(r["essay"])].append(r.get("content_id") or r["review_id"])
    if stage == "mass":
        for r in frozen_rows(run/"pilot"):
            seen[design.norm(r["essay"])].append(r["review_id"])
    matches = {}
    for r in rows:
        prior = seen[design.norm(r["essay"])]
        if prior:
            matches[r["review_id"]] = prior.copy()
        prior.append(r["review_id"])
    rubric, marker, schema_text = design.PROTOCOL.read_text(encoding="utf-8").rpartition("OUTPUT SCHEMA\n")
    schema = json.loads(schema_text)
    if not marker or schema["properties"]["review_id"]["enum"] != [f"N{i:03d}" for i in range(173, 273)]:
        raise ValueError("Unexpected reference scoring protocol")
    schema["properties"]["review_id"]["enum"] = [r["review_id"] for r in rows]
    files = {"blind/scoring_inputs.jsonl": "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
             "blind/TASK2_PROTOCOL.txt": rubric + marker + json.dumps(schema, ensure_ascii=False, indent=2),
             "export_checks_PRIVATE.json": routing._json({"rows": len(rows), "normalized_exact_matches": matches})}
    with exclusive_run_lock(folder/"export_manifest.json"):
        routing._freeze_files(folder, files, "export_manifest.json")
    print(f"Exported {len(rows)} blind essays. Exact essay matches flagged: {len(matches)}.")


def compare_pilot(run, plan, claude_file, gemini_file):
    rows = {r["review_id"]: r for r in frozen_rows(run/"pilot")}
    historical = read_json(design.REF004)["comparisons"]
    current = {}
    if sha256_file(claude_file) == sha256_file(gemini_file):
        raise ValueError("Provide two independent scorer returns")
    for scorer, path in (("claude", claude_file), ("gemini", gemini_file)):
        values = {}
        for record in read_jsonl(path):
            label = record.get("rating", record)
            i = label["review_id"]
            if i not in rows or i in values:
                raise ValueError(f"{scorer}: duplicate or unknown ID {i}")
            if "rating" in record and (record.get("scorer") != scorer or record.get("review_id") != i
                                       or record.get("thinking_level", "high") != "high"
                                       or record.get("input_sha256", pair.gemini.stable_hash(rows[i])) != pair.gemini.stable_hash(rows[i])):
                raise ValueError(f"{scorer}: wrong scorer, ID, input or effort for {i}")
            pair.gemini.graders.claude_protocol.validate_label(label, i, rows[i]["essay"])
            values[i] = label
        if set(values) != set(rows):
            raise ValueError(f"{scorer}: incomplete pilot scores")
        current[scorer] = values
    cases = {}
    for j in plan["jobs"]:
        i = j["review_id"]
        if i not in rows:
            continue
        control = historical[j["control_id"]]
        case = {"control_id": j["control_id"], "target": j["target"]}
        for s in current:
            label = current[s][i]
            scores = {f: label["criteria"][f]["band"] for f in design.FIELDS}
            _, overall = pair.core.task2_scores(scores)
            old_overall = control[s]["overall"]
            case[s] = {"control_overall": old_overall, "pilot_overall": overall,
                       "control_absolute_error": abs(old_overall-j["target"]),
                       "pilot_absolute_error": abs(overall-j["target"]),
                       "control_naturalness": control["naturalness"][s],
                       "pilot_naturalness": label["naturalness"]["category"]}
        cases[i] = case
    summary, choices = {}, {}
    forced = {"Slightly forced", "Clearly forced"}
    for b in design.HALVES:
        records = [c for c in cases.values() if c["target"] == b]
        stats = {}
        for s in current:
            rr = [c[s] for c in records]
            n = len(rr)
            wins = sum(x["pilot_absolute_error"] < x["control_absolute_error"] for x in rr)
            before = sum(x["control_naturalness"] in forced for x in rr)
            after = sum(x["pilot_naturalness"] in forced for x in rr)
            base_mae = sum(x["control_absolute_error"] for x in rr)/n
            new_mae = sum(x["pilot_absolute_error"] for x in rr)/n
            stats[s] = {"n": n, "wins": wins, "control_mae": base_mae, "pilot_mae": new_mae,
                        "control_forced": before, "pilot_forced": after,
                        "supports_mixed": wins > n/2 and new_mae < base_mae and after <= before}
        summary[str(b)] = stats
        choices[str(b)] = "mixed" if all(v["supports_mixed"] for v in stats.values()) else "midpoint"
    result = {"cases": cases, "by_target": summary, "recommended_recipes": choices,
              "scorer_file_sha256": {"claude": sha256_file(claude_file), "gemini": sha256_file(gemini_file)}}
    with exclusive_run_lock(run/"pilot/comparison_manifest.json"):
        routing._freeze_files(
            run/"pilot", {"paired_scores_PRIVATE.json": routing._json(result)}, "comparison_manifest.json")
    print("Paired pilot recommendation:", choices)
    return choices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "status"):
        sub.add_parser(action)
    for action in ("generate", "export"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--stage", choices=("pilot", "mass"), required=True)
        if action == "generate":
            cmd.add_argument("--live", required=True, action="store_true")
            cmd.add_argument("--workers", type=int, choices=range(1, 6), default=1)
            cmd.add_argument("--shard", type=int)
            cmd.add_argument("--limit", type=int)
            cmd.add_argument("--ack-retry", metavar="ID")
    cmd = sub.add_parser("compare-pilot")
    cmd.add_argument("--claude", type=Path, required=True)
    cmd.add_argument("--gemini", type=Path, required=True)
    cmd = sub.add_parser("select-mass")
    cmd.add_argument("--from-comparison", action="store_true")
    cmd.add_argument("--band25", choices=RECIPES)
    cmd.add_argument("--band35", choices=RECIPES)
    cmd.add_argument("--reason")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(RUN)
        return
    plan = runner.load(RUN)
    if args.action == "status":
        for name in ("pilot", "mass"):
            if name == "mass" and not (RUN/"mass/selection_manifest.json").exists():
                print("Mass: 89 allocated, recipe choices pending; 0 calls.")
                continue
            active = get_stage(RUN, plan, name)
            counts = Counter()
            for s in shards(active):
                with exclusive_run_lock(runner.folder(RUN/name, s)/"operation.json"):
                    items, _ = runner.inspect_shard(RUN/name, active, s)
                counts.update(v["status"] for v in items.values())
            print(name, dict(counts))
        return
    if args.action == "compare-pilot":
        compare_pilot(RUN, plan, args.claude, args.gemini)
    elif args.action == "select-mass":
        if args.from_comparison:
            if args.band25 or args.band35 or args.reason:
                parser.error("Use either --from-comparison or two manual recipes and a reason")
            path = RUN/"pilot/paired_scores_PRIVATE.json"
            manifest = read_json(RUN/"pilot/comparison_manifest.json")
            if sha256_file(path) != manifest["files"][path.name]:
                raise ValueError("Pilot comparison changed")
            select_mass(RUN, plan, read_json(path)["recommended_recipes"], "Recorded paired pilot rule")
        elif args.band25 and args.band35 and args.reason:
            select_mass(RUN, plan, {"2.5": args.band25, "3.5": args.band35}, args.reason)
        else:
            parser.error("Use --from-comparison or supply --band25, --band35 and --reason")
    elif args.action == "generate":
        generate(RUN/args.stage, get_stage(RUN, plan, args.stage), args)
    else:
        export(RUN, args.stage, get_stage(RUN, plan, args.stage))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Batch 005 stopped: {exc}") from None
