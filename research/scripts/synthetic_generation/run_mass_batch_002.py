"""Prepare, generate and export the second 80-essay production batch."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared.environment import load_project_environment
from scripts.shared.file_io import read_csv, read_json, sha256_file
from scripts.shared.run_state import exclusive_run_lock
from scripts.synthetic_generation import run_generator_routing_pilot as routing
from scripts.synthetic_generation import run_mass_pilot as pilot
from scripts.synthetic_generation import mass_pilot_runtime as runtime

upper, descriptor, profile = routing.upper, routing.descriptor, routing.profile
RUN = ROOT / "experiments/mass_generation/v3/batch_002"
DESIGN = RUN / "design.json"
SOURCE = ROOT / "data/external_prompts/selected_prompts.csv"
FIRST = ROOT / "experiments/mass_generation/v2/questions_batch_001.json"
HISTORY = ROOT / "experiments/data_reuse/v1/exact_question_groups_PRIVATE.csv"
SEEDS = {ROOT / "data/ielts_writing_seed/prompts/frozen/v1/canonical_prompts.csv": "canonical_prompt",
         ROOT / "data/ielts_writing_seed/corpus/frozen/v3/unified_seed_essays.csv": "prompt"}


def select_questions(ids):
    eligible, _ = pilot.question_pool()
    metadata = {r["source_prompt_id"]: r for r in eligible}
    originals = {r["id"]: r for r in read_csv(SOURCE)}
    previous = {r["prompt_text"] for r in read_json(FIRST)["records"]}
    references = set(previous)
    for path, field in SEEDS.items():
        references.update(r[field] for r in read_csv(path) if r[field].strip())
    history = {" ".join(r["question"].split()).casefold(): int(r["distinct_contents"]) for r in read_csv(HISTORY)}
    rows = []
    for number in ids:
        qid = f"OQ_{number}"
        source, meta = originals[qid], metadata[qid]
        question = source["question"]
        if question.strip() != meta["prompt_text"].strip():
            raise ValueError(f"{qid}: source and screened question differ")
        if any(pilot.near_question(question, ref) for ref in references):
            raise ValueError(f"{qid}: overlap with seed questions or preceding batch")
        rows.append({"id": qid, "question": question, "type": meta["question_type"],
                     "source": source["source"], "url": source["link"],
                     "historical_exact_group_essays": history.get(" ".join(question.split()).casefold(), 0)})
    if len(rows) != len(set(ids)) or len(rows) != 20:
        raise ValueError("Expected twenty distinct source questions")
    return rows


def build_plan():
    design = read_json(DESIGN)
    rng = random.Random(design["seed"])
    questions = select_questions(design["question_ids"])
    rng.shuffle(questions)
    db, pb = descriptor.load_bundle(), profile.load_bundle()
    low = db["documents"]["prompt_components.json"]
    middle = pb["documents"]["prompt_components.json"]
    levels_file = profile.CONFIG.parent / "feature_levels.csv"
    levels = profile.gen.load_level_labels(levels_file)
    midpoints = upper.MIDPOINT_PROMPTS.read_text(encoding="utf-8")
    upper_text = upper.UPPER_PROMPTS.read_text(encoding="utf-8")
    cards, uses = defaultdict(list), Counter()
    for card in sorted(pb["cards"].values(), key=lambda x: x["card_id"]):
        cards[card["desired_overall_band"]].append(card)
    for pool in cards.values():
        rng.shuffle(pool)
    providers = {p: read_json(upper.CONFIG_PATH)["providers"][p] for p in ("gpt", "qwen")}
    for name, provider in providers.items():
        if tuple(provider[k] for k in ("model", "reasoning_effort", "max_output_tokens")) != routing.EXPECTED_MODELS[name]:
            raise ValueError(f"{name}: model or effort changed")
    shards = [[] for _ in range(design["shards"])]
    for stratum in design["strata"]:
        targets = [float(band) for band, n in stratum.items() for _ in range(n)]
        rng.shuffle(targets)
        for i, (q, target) in enumerate(zip(questions, targets, strict=True)):
            question, provider = q["question"], "gpt"
            origin = {}
            if target in (2, 3):
                recipe = "DESCRIPTOR_ONLY"
                origin = {"descriptor_profile_id": f"DD_B{int(target)}"}
                messages = descriptor.assemble_request({"prompt_text": question},
                    db["profiles"][origin["descriptor_profile_id"]], low)["input"]
            elif target in (2.5, 3.5):
                recipe = "DESCRIPTOR_MIDPOINT"
                messages = [{"role": "developer", "content": low["developer"]}, {"role": "user",
                    "content": upper.midpoint_request_text(question, target, midpoints, low)}]
            elif target < 8:
                recipe = "PROFILE_ONLY"
                pool = cards[target]
                card = pool[uses[target] % len(pool)]
                uses[target] += 1
                origin = {k: card[k] for k in ("card_id", "source_profile_record_id", "error_profile_id")}
                messages = profile.assemble_request({**card, "prompt_text": question}, middle, levels)["input"]
            else:
                recipe, provider = "UPPER_REVISED", "qwen"
                dev, user = upper.upper_request_text(question, target, upper_text)
                messages = [{"role": "developer", "content": dev}, {"role": "user", "content": user}]
            request = upper.provider_request(provider, messages, {"providers": providers})
            if sum(m["content"].count(question) for m in messages) != 1:
                raise ValueError(f"Question must appear once and verbatim: {q['id']}")
            shards[i % len(shards)].append({"question_id": q["id"], "target": target, "recipe": recipe,
                "provider": provider, "origin": origin, "request": request, "request_sha256": routing.digest(request)})
    jobs = []
    for shard, group in enumerate(shards, 1):
        if Counter(j["provider"] for j in group) != {"gpt": 15, "qwen": 5}:
            raise ValueError("Unbalanced generation shard")
        rng.shuffle(group)
        for job in group:
            job.update(shard=shard, review_id=f"N{design['first_id'] + len(jobs):03d}")
            jobs.append(job)
    if (len(jobs) != 80 or jobs[0]["review_id"] != "N081" or jobs[-1]["review_id"] != "N160"
            or len({j["request_sha256"] for j in jobs}) != 80):
        raise ValueError("Invalid batch inventory")
    files = {DESIGN, SOURCE, FIRST, HISTORY, pilot.QUESTIONS, pilot.CAMBRIDGE, *SEEDS, levels_file,
             upper.CONFIG_PATH, upper.MIDPOINT_PROMPTS, upper.UPPER_PROMPTS}
    return {"study_id": design["study_id"], "providers": providers, "questions": questions, "jobs": jobs,
            "shard_budget": design["max_estimated_generation_usd_per_shard"],
            "source_sha256": routing._source_hashes((db, pb), files),
            "code_sha256": {**routing._code_hashes(), **{routing._relative(p): sha256_file(p)
                            for p in (Path(__file__), Path(pilot.__file__))}}}


def prepare(run=RUN):
    plan = build_plan()
    jobs = plan["jobs"]
    checks = {"count": len(jobs), "question_count": len(plan["questions"]),
              "targets": dict(sorted(Counter(j["target"] for j in jobs).items())),
              "models": dict(Counter(j["provider"] for j in jobs)),
              "request_sha256": {j["review_id"]: j["request_sha256"] for j in jobs}}
    with exclusive_run_lock(run / "prepare_manifest.json"):
        if not (run / "prepare_manifest.json").exists() and (run / "generation").exists():
            raise ValueError("Existing generation journal lacks its frozen preparation")
        routing._freeze_files(run, {"plan_PRIVATE.json": routing._json(plan),
            "request_checks.json": routing._json(checks)}, "prepare_manifest.json")
    print("Prepared 80 requests across four shards (offline).")


def load(run=RUN):
    for name, digest in read_json(run / "prepare_manifest.json")["files"].items():
        if sha256_file(run / name) != digest:
            raise ValueError("Preparation changed: " + name)
    plan = read_json(run / "plan_PRIVATE.json")
    for name, digest in {**plan["source_sha256"], **plan["code_sha256"]}.items():
        if sha256_file(ROOT / name) != digest:
            raise ValueError("Frozen source or implementation changed: " + name)
    return plan


def shard_jobs(plan, shard):
    return {j["review_id"]: j for j in plan["jobs"] if j["shard"] == shard}


def folder(run, shard):
    return run / "generation" / f"shard_{shard:02d}"


def provenance(plan, shard):
    return {"study_id": plan["study_id"], "plan_sha256": routing.digest(plan), "shard": shard}


def inspect_shard(run, plan, shard):
    stage = folder(run, shard)
    jobs = shard_jobs(plan, shard)
    journal = stage / "run_manifest.json"
    items = {rid: {"status": "pending", "attempts": []} for rid in jobs}
    if journal.exists():
        manifest = read_json(journal)
        fingerprint = runtime.stable_hash({"jobs": {rid: j["request"] for rid, j in jobs.items()},
                                           "provenance": provenance(plan, shard)})
        if manifest["fingerprint"] != fingerprint or list(manifest["items"]) != list(jobs):
            raise ValueError("Journal does not match the frozen shard")
        items = manifest["items"]
    files, results, spent = set(), set(), 0.0
    for rid, item in items.items():
        job = jobs[rid]
        settings = plan["providers"][job["provider"]]
        for n, att in enumerate(item["attempts"], 1):
            req, resp = runtime.attempt_paths(stage, rid, n)
            files.add(req)
            if sha256_file(req) != att["request_sha256"] or read_json(req) != job["request"]:
                raise ValueError("Request changed: " + rid)
            cost = upper.reserve_cost(job["request"], settings)
            if att.get("response_sha256"):
                files.add(resp)
                if sha256_file(resp) != att["response_sha256"]:
                    raise ValueError("Response changed: " + rid)
                cost = upper.usage_cost(read_json(resp)["raw_response"].get("usage"), settings, cost)
            elif resp.exists() and item["status"] == "in_flight" and n == len(item["attempts"]):
                files.add(resp)
            spent += cost
        if item["status"] == "complete":
            result = stage / "results" / f"{rid}.json"
            results.add(result)
            _, last = runtime.attempt_paths(stage, rid, len(item["attempts"]))
            if (sha256_file(result) != item["result_sha256"] or
                    read_json(result) != routing._normalize(job, read_json(last), settings)):
                raise ValueError("Result does not match saved response: " + rid)
    if set((stage / "attempts").glob("*.json")) != files or set((stage / "results").glob("*.json")) != results:
        raise ValueError(f"Unregistered attempt or result in shard {shard}; inspect the files")
    return items, spent


def generate_shard(run, plan, shard, limit=None, retry=None):
    jobs = shard_jobs(plan, shard)
    if retry and retry not in jobs:
        raise ValueError("Retry ID is outside the selected shard")
    clients = {}
    def invoke(request):
        name = next(p for p, s in plan["providers"].items() if s["model"] == request["model"])
        if name not in clients:
            clients[name] = upper.client_for(name, plan["providers"][name])
        response = clients[name].responses.create(**request)
        return {"details": upper.response_details(response), "raw_response": response.model_dump(mode="json")}

    def normalize(rid, envelope):
        job = jobs[rid]
        return routing._normalize(job, envelope, plan["providers"][job["provider"]])

    with exclusive_run_lock(folder(run, shard) / "operation.json"):
        items, spent = inspect_shard(run, plan, shard)
        pending = [rid for rid, item in items.items() if item["status"] != "complete"]
        if retry in pending:
            pending.remove(retry)
            pending.insert(0, retry)
        reserve = sum(upper.reserve_cost(jobs[rid]["request"], plan["providers"][jobs[rid]["provider"]])
                      for rid in pending[:limit])
        if spent + reserve > plan["shard_budget"]:
            raise ValueError("Estimated shard budget exceeded; reduce --limit and inspect usage before a new call")
        if not pending and not retry:
            return
        runtime.run_stage(folder(run, shard), {rid: j["request"] for rid, j in jobs.items()},
                          provenance(plan, shard), invoke, normalize, limit=limit, retry=retry)


def export(run, plan):
    rows = []
    questions = {q["id"]: q["question"] for q in plan["questions"]}
    for shard in range(1, 5):
        with exclusive_run_lock(folder(run, shard) / "operation.json"):
            items, _ = inspect_shard(run, plan, shard)
            if any(item["status"] != "complete" for item in items.values()):
                raise ValueError("Complete all 80 items before blind export")
            for rid, job in shard_jobs(plan, shard).items():
                essay = read_json(folder(run, shard) / "results" / f"{rid}.json")["essay"]
                rows.append({"review_id": rid, "prompt": questions[job["question_id"]], "essay": essay})
    with exclusive_run_lock(run / "blind" / "manifest.json"):
        routing._freeze_files(run / "blind", {"scoring_inputs.jsonl": "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in rows)}, "manifest.json")
    print("Exported 80 verified neutral scorer inputs.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("prepare", "status", "export"):
        sub.add_parser(name)
    g = sub.add_parser("generate")
    g.add_argument("--live", action="store_true", required=True)
    g.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    g.add_argument("--shard", type=int, choices=range(1, 5))
    g.add_argument("--limit", type=int, help="Maximum new calls in one selected shard")
    g.add_argument("--ack-retry")
    args = p.parse_args()
    if args.command == "prepare":
        prepare()
        return
    plan = load()
    if args.command == "export":
        export(RUN, plan)
    elif args.command == "status":
        total = 0
        for shard in range(1, 5):
            with exclusive_run_lock(folder(RUN, shard) / "operation.json"):
                items, spent = inspect_shard(RUN, plan, shard)
            counts = Counter(i["status"] for i in items.values())
            total += counts["complete"]
            print(f"Shard {shard}: {dict(counts)}, estimated USD {spent:.4f}")
        print(f"Verified {total}/80 complete.")
    else:
        if args.limit is not None and (not args.shard or args.limit < 1):
            p.error("--limit requires a single --shard and a positive count")
        if args.ack_retry and not args.shard:
            p.error("--ack-retry requires the affected --shard")
        load_project_environment()
        import os
        shards = [args.shard] if args.shard else list(range(1, 5))
        # Validate credentials before reserving an attempt; never display their values.
        needed = {settings["api_key_env"] for settings in plan["providers"].values()}
        missing = [key for key in sorted(needed) if not os.getenv(key, "").strip()]
        if missing:
            p.error("Missing credentials: " + ", ".join(missing))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(generate_shard, RUN, plan, s, args.limit, args.ack_retry) for s in shards]
            for future in futures:
                future.result()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Batch 002 stopped: {exc}") from None
