"""Generate the next mass batch from previously unused question-bank texts."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.file_io import read_csv, read_json, sha256_file
from scripts.shared.run_state import exclusive_run_lock
from scripts.synthetic_generation import run_mass_batch_002 as previous

RUN = ROOT / "experiments/mass_generation/v3/batch_003"
DESIGN = RUN / "design.json"
routing, pilot = previous.routing, previous.pilot


def full_text(text):
    text = text.replace("\\r\\n", "\n").replace("\\n", "\n")
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def select_questions(design, parent):
    bank = {r["id"]: r for r in read_csv(previous.SOURCE)}
    metadata = {r["source_prompt_id"]: r for r in read_json(pilot.QUESTIONS)["records"]}
    counts = {full_text(r["question"]): int(r["distinct_contents"]) for r in read_csv(previous.HISTORY)}
    unused = {key for key, row in bank.items() if not counts.get(full_text(row["question"]))}
    chosen = set(design["schedule"])
    if set(design["question_review"]) != chosen or chosen & set(design["unused_exclusions"]):
        raise ValueError("Eligibility decisions conflict")
    if chosen | set(design["unused_exclusions"]) != unused:
        raise ValueError("Unused question inventory changed; recheck before creating a new batch")
    references = {r["prompt"] for r in read_csv(pilot.CAMBRIDGE)}
    references.update(r["question"] for r in read_csv(previous.HISTORY))
    references.update(q["question"] for q in parent["questions"])
    for path, field in previous.SEEDS.items():
        references.update(r[field] for r in read_csv(path) if r[field].strip())
    questions = {}
    for key in design["schedule"]:
        row, meta = bank[key], metadata[key]
        text = row["question"]
        if (not meta["human_verified"] or meta["review_decision"] not in {"accept", "revise"}
                or full_text(text) != full_text(meta["prompt_text"])):
            raise ValueError(f"{key}: question or verified metadata mismatch")
        if key in pilot.HELD_OUT_VARIANTS or key in pilot.POOL_VARIANTS or any(
                pilot.near_question(text, ref) for ref in references):
            raise ValueError(f"{key}: question-family or held-out overlap")
        references.add(text)
        questions[key] = {"id": key, "question": text, "source": row["source"], "url": row["link"],
                          "question_type": meta["question_type"], "review_decision": meta["review_decision"],
                          "review_notes": meta["review_notes"], "historical_exact_essays": 0,
                          "selection_reason": design["question_review"][key]}
    return questions


def transfer_request(donor, old_question, question):
    """Transfer a frozen task-independent card; change only the verbatim writing task."""
    request = deepcopy(donor["request"])
    if routing.digest(request) != donor["request_sha256"]:
        raise ValueError("Donor request checksum mismatch")
    messages = request["input"]
    if [m["role"] for m in messages] != ["developer", "user"]:
        raise ValueError("Unknown message layout")
    if sum(m["content"].count(old_question) for m in messages) != 1 or old_question not in messages[1]["content"]:
        raise ValueError("Cannot identify the unique donor question")
    messages[1]["content"] = messages[1]["content"].replace(old_question, question, 1)
    if sum(m["content"].count(question) for m in messages) != 1:
        raise ValueError("New question must appear verbatim exactly once")
    return request


def build_plan():
    parent = previous.load()
    design = read_json(DESIGN)
    questions = select_questions(design, parent)
    old_texts = {q["id"]: q["question"] for q in parent["questions"]}
    donors = defaultdict(list)
    for job in parent["jobs"]:
        donors[job["target"]].append(job)
    rng = random.Random(design["random_seed"])
    for pool in donors.values():
        rng.shuffle(pool)
    jobs = []
    for index, (key, targets) in enumerate(design["schedule"].items()):
        for position, target in enumerate(targets):
            donor = donors[target].pop()
            request = transfer_request(donor, old_texts[donor["question_id"]], questions[key]["question"])
            jobs.append({"question_id": key, "target": target, "provider": donor["provider"],
                         "recipe": donor["recipe"], "origin": donor["origin"], "donor_id": donor["review_id"],
                         "request": request, "request_sha256": routing.digest(request),
                         "shard": (index + position) % len(questions) + 1})
    rng.shuffle(jobs)
    for n, job in enumerate(jobs, design["first_review_number"]):
        job["review_id"] = f"N{n:03d}"
    ids = {j["review_id"] for j in jobs}
    if (ids != {f"N{n:03d}" for n in range(161, 173)} or ids & {j["review_id"] for j in parent["jobs"]}
            or len({j["request_sha256"] for j in jobs}) != len(jobs)
            or Counter(j["provider"] for j in jobs) != {"gpt": 9, "qwen": 3}):
        raise ValueError("Unexpected inventory or overlapping review identifiers")
    selection_files = [previous.SOURCE, previous.HISTORY, pilot.CAMBRIDGE, pilot.QUESTIONS, *previous.SEEDS]
    return {"study_id": design["study_id"], "questions": list(questions.values()), "jobs": jobs,
            "providers": parent["providers"], "shard_budget": design["estimated_usd_cap_per_shard"],
            "selection_snapshot_sha256": {routing._relative(p): sha256_file(p) for p in selection_files},
            "source_sha256": {routing._relative(p): sha256_file(p)
                              for p in (DESIGN, previous.RUN / "plan_PRIVATE.json")},
            "code_sha256": {**parent["code_sha256"], routing._relative(__file__): sha256_file(Path(__file__))}}


def prepare(run=RUN):
    with exclusive_run_lock(run / "prepare_manifest.json"):
        if (run / "prepare_manifest.json").exists():
            plan = previous.load(run)
        else:
            if any((run / "generation").glob("*/run_manifest.json")):
                raise ValueError("Existing generation journal without frozen preparation")
            plan = build_plan()
            checks = {"planned": len(plan["jobs"]), "selected_ids": [q["id"] for q in plan["questions"]],
                      "excluded_unused": read_json(DESIGN)["unused_exclusions"],
                      "request_sha256": {j["review_id"]: j["request_sha256"] for j in plan["jobs"]}}
            routing._freeze_files(run, {"plan_PRIVATE.json": routing._json(plan),
                                  "request_checks.json": routing._json(checks)}, "prepare_manifest.json")
    print(f"Verified frozen requests for {len(plan['jobs'])} essays. No API call.")


def export(run, plan):
    questions = {q["id"]: q["question"] for q in plan["questions"]}
    rows = {}
    for shard in sorted({j["shard"] for j in plan["jobs"]}):
        with exclusive_run_lock(previous.folder(run, shard) / "operation.json"):
            items, _ = previous.inspect_shard(run, plan, shard)
            if any(item["status"] != "complete" for item in items.values()):
                raise ValueError("Complete all 12 essays before blind export")
            for rid, job in previous.shard_jobs(plan, shard).items():
                result = read_json(previous.folder(run, shard) / "results" / f"{rid}.json")
                rows[rid] = {"review_id": rid, "prompt": questions[job["question_id"]], "essay": result["essay"]}
    lines = "".join(json.dumps(rows[r], ensure_ascii=False) + "\n" for r in sorted(rows))
    destination = run / "blind"
    with exclusive_run_lock(destination / "manifest.json"):
        routing._freeze_files(destination, {"scoring_inputs.jsonl": lines}, "manifest.json")
    print(f"Exported {len(rows)} essays to {destination / 'scoring_inputs.jsonl'}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for action in ("prepare", "status", "export"):
        sub.add_parser(action)
    g = sub.add_parser("generate")
    g.add_argument("--live", action="store_true", required=True)
    g.add_argument("--workers", type=int, choices=range(1, 4), default=1)
    g.add_argument("--shard", type=int, choices=range(1, 4))
    g.add_argument("--limit", type=int, help="Maximum new calls on a single shard")
    g.add_argument("--ack-retry", metavar="ID", help="Retry the inspected item on its shard")
    args = p.parse_args()
    if args.command == "prepare":
        prepare()
        return
    plan = previous.load(RUN)
    shards = sorted({j["shard"] for j in plan["jobs"]})
    if args.command == "export":
        export(RUN, plan)
    elif args.command == "status":
        total = 0
        for shard in shards:
            with exclusive_run_lock(previous.folder(RUN, shard) / "operation.json"):
                items, spent = previous.inspect_shard(RUN, plan, shard)
            counts = Counter(i["status"] for i in items.values())
            total += counts["complete"]
            print(f"Shard {shard}: {dict(counts)}, estimated USD {spent:.4f}")
            for rid, item in items.items():
                if item["status"] not in ("pending", "complete"):
                    print(f"  {rid}: {item['status']}")
        print(f"Verified {total}/{len(plan['jobs'])} complete.")
    else:
        if args.ack_retry:
            job = next((j for j in plan["jobs"] if j["review_id"] == args.ack_retry), None)
            if job is None or (args.shard and args.shard != job["shard"]):
                p.error("Unknown retry ID or incorrect shard")
            args.shard = job["shard"]
            if args.limit is None:
                args.limit = 1
        if args.limit is not None and (not args.shard or args.limit < 1):
            p.error("--limit requires a single --shard and a positive count")
        shards = [args.shard] if args.shard else shards
        load_project_environment()
        needed = set()
        for shard in shards:
            with exclusive_run_lock(previous.folder(RUN, shard) / "operation.json"):
                items, _ = previous.inspect_shard(RUN, plan, shard)
            pending = [r for r in items if items[r]["status"] != "complete"]
            if args.ack_retry in pending:
                pending.remove(args.ack_retry)
                pending.insert(0, args.ack_retry)
            jobs = previous.shard_jobs(plan, shard)
            needed.update(plan["providers"][jobs[r]["provider"]]["api_key_env"] for r in pending[:args.limit])
        missing = sorted(key for key in needed if not os.getenv(key, "").strip())
        if missing:
            p.error("Missing credentials: " + ", ".join(missing))
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            futures = [workers.submit(previous.generate_shard, RUN, plan, shard, args.limit, args.ack_retry)
                       for shard in shards]
            for future in futures:
                future.result()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Batch 003 stopped: {exc}") from None
