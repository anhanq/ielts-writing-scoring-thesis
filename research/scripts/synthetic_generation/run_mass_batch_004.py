"""Prepare and run the 100-essay mass batch on the November question intake."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.file_io import read_csv, read_json, read_jsonl, sha256_file
from scripts.shared.run_state import exclusive_run_lock
from scripts.synthetic_generation import run_mass_batch_002 as runner
from scripts.synthetic_generation import run_mass_batch_003 as transfer

RUN = ROOT / "experiments/mass_generation/v3/batch_004"
INTAKE = ROOT / "data/external_prompts/intake_20261123.csv"
REUSE = ROOT / "experiments/data_reuse/v1/all_contents_PRIVATE.jsonl"
N92 = ROOT / "experiments/mass_generation/scoring_claude_gemini/n92/neutral/scoring_inputs.jsonl"
DESIGN = RUN / "design.json"
SHARDS = range(1, 6)
RANGES = ({2, 2.5, 3, 3.5}, {4, 5}, {5.5, 6, 6.5, 7, 7.5}, {8, 8.5, 9})
routing, upper, pilot = runner.routing, runner.upper, runner.pilot


def select_questions(design):
    bank = read_csv(INTAKE)
    eligible = {r["id"]: r for r in bank if r["intake_decision"] == "candidate"}
    ids = list(design["schedule"])
    if (len(set(r["id"] for r in bank)) != len(bank) or len(ids) != 25
            or not set(ids) <= eligible.keys() or set(ids) & design["reserved_candidates"].keys()):
        raise ValueError("Invalid or ineligible intake question selection")
    reference_files = {runner.HISTORY: "question", runner.SOURCE: "question",
                       pilot.CAMBRIDGE: "prompt", **runner.SEEDS}
    references = {transfer.full_text(r[field]) for path, field in reference_files.items()
                  for r in read_csv(path) if r[field].strip()}
    references.update(transfer.full_text(r["prompt"]) for r in read_jsonl(N92))
    questions = []
    for qid in ids:
        row = eligible[qid]
        text = transfer.full_text(row["question"])
        if not all(row[k].strip() for k in ("question", "question_type", "task_1", "task_2", "primary_topic")):
            raise ValueError(f"{qid}: incomplete annotation")
        if text in references or any(pilot.near_question(text, ref) for ref in references
                                     if pilot.normalized_question(ref)):
            raise ValueError(f"{qid}: question text or stem overlaps a reference or another selected task")
        if any(t not in allowed for t, allowed in zip(design["schedule"][qid], RANGES, strict=True)):
            raise ValueError(f"{qid}: expected one target from each planned range")
        references.add(text)
        questions.append(dict(row))
    return questions


def build_plan():
    design = read_json(DESIGN)
    parent = runner.load()
    questions = select_questions(design)
    texts = {q["id"]: q["question"] for q in parent["questions"]}
    withheld = {(v["target"], v["source_profile_record_id"], v["error_profile_id"])
                for v in design["withheld_profile_combinations"]}
    donors = defaultdict(list)
    for job in parent["jobs"]:
        origin = job["origin"]
        if (job["target"], origin.get("source_profile_record_id"), origin.get("error_profile_id")) not in withheld:
            donors[job["target"]].append(job)
    rng = random.Random(design["seed"])
    uses, focal_uses = Counter(), Counter()
    order = questions.copy()
    rng.shuffle(order)
    jobs = []
    for i, q in enumerate(order):
        for pos, target in enumerate(design["schedule"][q["id"]]):
            # Rotate eligible focal profiles within each band, then individual source requests.
            def priority(donor):
                key = (target, donor["origin"].get("error_profile_id"))
                return focal_uses[key], uses[donor["review_id"]], rng.random()

            donor = min(donors[target], key=priority)
            uses[donor["review_id"]] += 1
            focal_uses[target, donor["origin"].get("error_profile_id")] += 1
            request = transfer.transfer_request(donor, texts[donor["question_id"]], q["question"])
            provider = "qwen" if target >= 8 else "gpt"
            model, effort, tokens = routing.EXPECTED_MODELS[provider]
            if (donor["provider"] != provider or request["model"] != model or
                    request["reasoning"]["effort"] != effort or request["max_output_tokens"] != tokens):
                raise ValueError("Incorrect provider or reasoning configuration")
            jobs.append({"question_id": q["id"], "target": target, "provider": provider,
                         "recipe": donor["recipe"], "origin": donor["origin"], "donor_id": donor["review_id"],
                         "request": request, "request_sha256": routing.digest(request),
                         "shard": (i + pos) % len(SHARDS) + 1})
    rng.shuffle(jobs)
    for n, job in enumerate(jobs, design["first_id"]):
        job["review_id"] = f"N{n:03d}"
    ids = {j["review_id"] for j in jobs}
    quotas = {float(k): v for k, v in design["requested_counts"].items()}
    if (ids != {f"N{n}" for n in range(173, 273)} or len(jobs) != 100
            or len({j["request_sha256"] for j in jobs}) != len(jobs)
            or Counter(j["target"] for j in jobs) != quotas
            or design["shards"] != len(SHARDS)):
        raise ValueError("ID, request or target inventory mismatch")
    for s in SHARDS:
        shard = [j for j in jobs if j["shard"] == s]
        reserve = sum(upper.reserve_cost(j["request"], parent["providers"][j["provider"]]) for j in shard)
        if (Counter(j["provider"] for j in shard) != {"gpt": 15, "qwen": 5}
                or reserve > design["generation_usd_guard_per_shard"]):
            raise ValueError(f"Invalid model balance or budget for shard {s}")
    return {"study_id": design["study_id"], "providers": parent["providers"], "questions": questions,
            "jobs": jobs, "shard_budget": design["generation_usd_guard_per_shard"],
            "source_sha256": {routing._relative(p): sha256_file(p) for p in
                              (DESIGN, runner.RUN / "plan_PRIVATE.json")},
            "selection_snapshot_sha256": {routing._relative(p): sha256_file(p) for p in
                                          (INTAKE, runner.SOURCE, runner.HISTORY, pilot.CAMBRIDGE, *runner.SEEDS,
                                           REUSE, N92)},
            "code_sha256": {**parent["code_sha256"], **{routing._relative(p): sha256_file(p)
                            for p in (Path(transfer.__file__), Path(__file__))}}}


def allocation(plan):
    lines = ["# Batch 004 · Question and target allocation", "",
             "Question wording comes from the researcher’s intake. Line breaks are displayed as spaces in this table. The frozen requests preserve the original text.", "",
             "| Source ID | Question type | Question | Requested bands |",
             "|---|---|---|---|"]
    for q in plan["questions"]:
        bands = sorted(j["target"] for j in plan["jobs"] if j["question_id"] == q["id"])
        prompt = " ".join(q["question"].split()).replace("|", r"\|")
        lines.append(f"| {q['id']} | {q['question_type']} | {prompt} | " +
                     ", ".join(f"{b:.1f}" for b in bands) + " |")
    return "\n".join(lines) + "\n"


def prepare(run=RUN):
    with exclusive_run_lock(run / "prepare_manifest.json"):
        if (run / "prepare_manifest.json").exists():
            plan = runner.load(run)
        else:
            if any((run / "generation").glob("*/run_manifest.json")):
                raise ValueError("Existing generation journal without frozen plan")
            plan = build_plan()
            jobs = plan["jobs"]
            checks = {"count": len(jobs), "question_count": len(plan["questions"]),
                      "questions_by_type": dict(Counter(q["question_type"] for q in plan["questions"])),
                      "requests_by_target": dict(sorted(Counter(j["target"] for j in jobs).items())),
                      "providers": dict(Counter(j["provider"] for j in jobs)),
                      "reserved_estimated_usd_by_shard": {
                          s: round(sum(upper.reserve_cost(j["request"], plan["providers"][j["provider"]])
                                       for j in jobs if j["shard"] == s), 4) for s in SHARDS},
                      "request_sha256": {j["review_id"]: j["request_sha256"] for j in jobs}}
            routing._freeze_files(run, {"plan_PRIVATE.json": routing._json(plan),
                                        "request_checks.json": routing._json(checks),
                                        "QUESTION_ALLOCATION_EN.md": allocation(plan)}, "prepare_manifest.json")
    print(f"Verified {len(plan['jobs'])} frozen requests offline.")


def export(run, plan):
    questions = {q["id"]: q["question"] for q in plan["questions"]}
    rows = []
    for s in SHARDS:
        with exclusive_run_lock(runner.folder(run, s) / "operation.json"):
            items, _ = runner.inspect_shard(run, plan, s)
            if any(v["status"] != "complete" for v in items.values()):
                raise ValueError("Complete all 100 essays before blind export")
            for rid, job in runner.shard_jobs(plan, s).items():
                result = read_json(runner.folder(run, s) / "results" / f"{rid}.json")
                rows.append({"review_id": rid, "prompt": questions[job["question_id"]], "essay": result["essay"]})
    rows.sort(key=lambda r: r["review_id"])
    seen = defaultdict(list)
    for path, key in [(REUSE, "content_id"), (N92, "review_id")]:
        if sha256_file(path) != plan["selection_snapshot_sha256"][routing._relative(path)]:
            raise ValueError(f"Historical duplicate-check reference changed: {path.name}")
        for r in read_jsonl(path):
            seen[transfer.full_text(r["essay"])].append(r[key])
    matches = {}
    for r in rows:
        earlier = seen[transfer.full_text(r["essay"])]
        if earlier:
            matches[r["review_id"]] = earlier.copy()
        earlier.append(r["review_id"])
    checks = {"verified_rows": len(rows), "under_250_words": sum(len(r["essay"].split()) < 250 for r in rows),
              "normalized_exact_essay_matches_to_earlier_rows": matches}
    with exclusive_run_lock(run / "export_manifest.json"):
        routing._freeze_files(run, {"blind/scoring_inputs.jsonl": "".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            "export_checks_PRIVATE.json": routing._json(checks)}, "export_manifest.json")
    print(f"Exported {len(rows)} neutral rows. Exact text matches flagged for review: {len(matches)}.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for cmd in ("prepare", "status", "export"):
        sub.add_parser(cmd)
    g = sub.add_parser("generate")
    g.add_argument("--live", required=True, action="store_true")
    g.add_argument("--workers", type=int, choices=SHARDS, default=1)
    g.add_argument("--shard", type=int, choices=SHARDS)
    g.add_argument("--limit", type=int, help="Maximum new attempts on a single shard")
    g.add_argument("--ack-retry", metavar="ID", help="Retry one inspected, unresolved attempt")
    args = cli.parse_args()
    if args.action == "prepare":
        prepare()
        return
    plan = runner.load(RUN)
    if args.action == "export":
        export(RUN, plan)
        return
    if args.action == "status":
        total = 0
        for s in SHARDS:
            with exclusive_run_lock(runner.folder(RUN, s) / "operation.json"):
                items, cost = runner.inspect_shard(RUN, plan, s)
            counts = Counter(v["status"] for v in items.values())
            total += counts["complete"]
            blocked = [rid for rid, v in items.items() if v["status"] not in ("complete", "pending")]
            print(f"Shard {s}: {dict(counts)}, estimated USD {cost:.4f}, unresolved: {blocked}")
        print(f"Verified {total}/{len(plan['jobs'])} complete.")
        return
    if args.ack_retry:
        job = next((j for j in plan["jobs"] if j["review_id"] == args.ack_retry), None)
        if not job or args.shard not in (None, job["shard"]) or args.limit not in (None, 1):
            cli.error("Use one valid retry ID on its own shard")
        args.shard, args.limit = job["shard"], 1
    if args.limit is not None and (not args.shard or args.limit < 1):
        cli.error("--limit requires --shard and a positive count")
    shards = [args.shard] if args.shard else SHARDS
    load_project_environment()
    keys = set()
    for s in shards:
        with exclusive_run_lock(runner.folder(RUN, s) / "operation.json"):
            items, _ = runner.inspect_shard(RUN, plan, s)
        pending = [rid for rid, v in items.items() if v["status"] != "complete"]
        if args.ack_retry:
            if items[args.ack_retry]["status"] in ("complete", "pending"):
                cli.error("Only a previously unresolved attempt can be acknowledged")
            pending = [args.ack_retry]
        jobs = runner.shard_jobs(plan, s)
        keys.update(plan["providers"][jobs[rid]["provider"]]["api_key_env"] for rid in pending[:args.limit])
    missing = sorted(key for key in keys if not os.getenv(key, "").strip())
    if missing:
        cli.error("Missing credentials: " + ", ".join(missing))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(runner.generate_shard, RUN, plan, s, args.limit, args.ack_retry) for s in shards]
        for future in futures:
            future.result()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Batch 004 stopped: {exc}") from None
