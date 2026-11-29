"""Plan coverage using fractional expected band counts or the completed batch 005 ledger."""
from collections import Counter, defaultdict
from math import ceil, sqrt
from pathlib import Path
import random

from scripts.shared.file_io import read_csv, read_json, read_jsonl, sha256_file
from scripts.synthetic_generation import run_mass_batch_005 as five

d = five.design
old = d.old
RUN = d.RUN.parent / "batch_006"
LEDGER4 = d.SCORING / "batch_004/examiner_review/candidate_labels_PRIVATE.jsonl"
PILOT = d.SCORING / "batch_005_pilot/routing/comparison_PRIVATE.json"
PILOT_LABELS = PILOT.parent.parent / "examiner_review/candidate_labels_PRIVATE.jsonl"
MASS_ROUTING = d.SCORING / "batch_005_mass/routing"
MASS_LABELS = MASS_ROUTING / "planning_labels_PRIVATE.jsonl"
CUMULATIVE_LIMIT = 11
BANDS = tuple(i / 2 for i in range(4, 19))
START = 373
SEED = 2026112306


def ledger_records(records, jobs, rows, *, paired=False):
    """Validate one disposition per exported essay and retain only planning fields."""
    result = {}
    for r in records:
        i = r["review_id"]
        if i not in jobs or i in result:
            raise ValueError(f"Unexpected or repeated ledger ID: {i}")
        j = jobs[i]
        if (r["question_id"] != j["question_id"] or r["target_for_generation"] != j["target"]
                or r["input_sha256"] != five.pair.gemini.stable_hash(rows[i])):
            raise ValueError(f"Ledger row does not match the frozen generation and essay: {i}")
        state = r["candidate_status"]
        states = ("candidate", "excluded", "retention_pending", "score_pending") if paired else ("candidate", "excluded", "retention_pending")
        if state not in states or r["labels_eligible_for_pool"] is not (state == "candidate"):
            raise ValueError(f"Invalid disposition: {i}")
        if state == "candidate":
            scores = r["scores"]
            if (r["numerical_label_source"] not in ("examiner", "gemini_provisional")
                    or set(scores) != set(d.FIELDS)
                    or any(type(v) not in (int, float) or v not in [n / 2 for n in range(19)] for v in scores.values())
                    or five.pair.core.task2_scores(scores)[1] != r["overall"]):
                raise ValueError(f"Invalid candidate label: {i}")
        result[i] = (state, r["overall"] if state == "candidate" else None)
    if set(result) != set(jobs):
        raise ValueError(f"Missing ledger rows: {sorted(set(jobs) - set(result))}")
    return result


def evidence(parent, jobs5, ledgers, *, paired=False):
    inventory, files = d.achieved_inventory()
    inventory = {k: Counter(v) for k, v in inventory.items()}
    rows4 = {r["review_id"]: r for r in read_jsonl(d.N004)}
    jobs4 = {j["review_id"]: j for j in parent["jobs"]}
    observations4 = ledger_records(read_jsonl(LEDGER4), jobs4, rows4)
    # Replace the entire earlier 85-row provisional slice before adding the updated ledger.
    prior = read_json(d.REF004)
    for i in prior["provisional_gemini_ids_with_two_favourable_naturalness_ratings"]:
        inventory[d.norm(rows4[i]["prompt"])][prior["comparisons"][i]["gemini"]["overall"]] -= 1
    samples = defaultdict(list)
    for i, (state, band) in observations4.items():
        if state == "candidate":
            inventory[d.norm(rows4[i]["prompt"])][band] += 1
        if jobs4[i]["target"] not in d.HALVES:
            samples[jobs4[i]["target"]].append(band)
    prior_count = sum(c.total() for c in inventory.values())
    pilot = read_json(PILOT)
    files += [LEDGER4, PILOT, d.RUN/"mass/recipe_selection_PRIVATE.json", d.RUN/"plan_PRIVATE.json"]
    if ledgers:
        verified = [r for stage in ("pilot", "mass") for r in five.frozen_rows(d.RUN/stage)]
        files += [d.RUN/stage/"blind/scoring_inputs.jsonl" for stage in ("pilot","mass")]
        records = [r for path in ledgers for r in read_jsonl(path)]
        outcomes = ledger_records(records, jobs5, {r["review_id"]: r for r in verified}, paired=paired)
        if paired:
            files += [*ledgers, MASS_ROUTING / "manifest.json", MASS_ROUTING / "comparison_PRIVATE.json"]
            manifest = read_json(MASS_ROUTING / "manifest.json")["files"]
            for path in (MASS_LABELS, MASS_ROUTING / "comparison_PRIVATE.json"):
                if sha256_file(path) != manifest[path.name]:
                    raise ValueError(f"Paired return changed: {path.name}")
            routing = read_json(MASS_ROUTING / "comparison_PRIVATE.json")["comparisons"]
            production = {r["review_id"]:r for r in read_jsonl(MASS_LABELS)}
            if set(routing) != set(production):
                raise ValueError("Incomplete paired routing")
            for i, case in routing.items():
                row = production[i]
                favourable = all(v in ("Natural", "Fairly natural") for v in case["naturalness"].values())
                state = "score_pending" if case["referral_fields"] else "candidate" if favourable else "retention_pending"
                if row["candidate_status"] != state:
                    raise ValueError(f"Routing disagrees with working ledger: {i}")
                if state == "candidate":
                    if (row["numerical_label_source"] != "gemini_provisional" or
                            any(row["scores"][k] != case["gemini"][k] for k in d.FIELDS)):
                        raise ValueError(f"Incorrect provisional label: {i}")
                elif any(row[k] is not None for k in ("scores", "overall", "numerical_label_source")):
                    raise ValueError(f"Pending case has a planning label: {i}")
        for r in records:
            if (r["review_id"] in pilot["mandatory_score_referral_ids"] and r["candidate_status"] == "candidate"
                    and r["numerical_label_source"] != "examiner"):
                raise ValueError(f"Pilot score referral needs the examiner label: {r['review_id']}")
        for i, (_, band) in outcomes.items():
            samples[jobs5[i]["target"]].append(band)
    else:
        outcomes = {}
        for i, case in pilot["comparisons"].items():
            band = case["gemini"]["overall"]
            good = (not case["referral_fields"] and
                    all(c in ("Natural", "Fairly natural") for c in case["naturalness"].values()))
            outcomes[i] = ("candidate", band) if good else ("retention_pending", None)
            samples[jobs5[i]["target"]].append(band)
    rates = {}
    for target, observed in samples.items():
        counts = Counter(v for v in observed if v is not None)
        if target in d.HALVES and not ledgers:
            # Split the forecast vote on referrals. Neither scorer supplies a human label.
            for i in pilot["mandatory_score_referral_ids"]:
                if jobs5[i]["target"] == target:
                    c = pilot["comparisons"][i]
                    counts[c["gemini"]["overall"]] -= .5
                    counts[c["claude"]["overall"]] += .5
        counts[target] += 1  # One on-target pseudo-observation for sparse strata.
        scale = 1 / (len(observed) + 1)
        if target in d.HALVES and not ledgers:
            scale *= sum(s == "candidate" for s, _ in observations4.values()) / len(observations4)
        rates[target] = {k: v * scale for k, v in sorted(counts.items())}
    return inventory, prior_count, outcomes, rates, files


def question_bank(parent, inventory):
    intake = [r for r in read_csv(old.INTAKE) if r["intake_decision"] == "candidate"]
    # The prior screening reserved four candidate intake questions for a later batch.
    extended = {**parent, "questions": intake}
    pool_inventory = {k: list(v.elements()) for k,v in inventory.items()}
    for r in intake:
        pool_inventory.setdefault(d.norm(r["question"]), [])
    bank = d.bank(extended, pool_inventory)
    types = {}
    for path in (old.pilot.QUESTIONS, old.runner.FIRST):
        for r in read_json(path)["records"]:
            types[d.norm(r["prompt_text"])] = r["question_type"]
    types.update({d.norm(r["question"]): r["question_type"] for r in intake})
    types = {k: ("two_part_question" if t == "two_part" else t) for k,t in types.items()}
    if set(inventory) - types.keys() or len({d.norm(q["question"]) for q in bank.values()}) != len(bank):
        raise ValueError("Incomplete question types or duplicate question texts")
    return bank, types


def allocate(bank, by_question, types, load, rates, used, size, per_question_limit=5):
    """Balance achieved-band/type gaps while keeping multiple target ranges represented."""
    rng = random.Random(SEED)
    cell = Counter()
    bands = Counter()
    totals = Counter()
    for text, hist in by_question.items():
        kind = types[text]
        for b,n in hist.items():
            cell[kind,b] += n
            bands[b] += n
            totals[kind] += n
    predicted = {k: v.copy() for k,v in by_question.items()}
    per_type, per_target, per_q = Counter(), Counter(), Counter()
    available = [(i,t) for i in sorted(bank) for t in sorted(rates) if (i,t) not in used]
    tie = {slot:rng.random() for slot in available}
    chosen = []
    for _ in range(size):
        best, best_score = None, None
        for i,t in available:
            q = bank[i]
            text, kind = d.norm(q["question"]), q["question_type"]
            if load[i] + per_q[i] >= CUMULATIVE_LIMIT or per_q[i] >= per_question_limit or per_target[t] >= ceil(size * .15):
                continue
            local = predicted.get(text, {})
            gain = sum(p * (1/sqrt(1+cell[kind,b]) + 0.6/sqrt(1+bands[b]) + 0.3/(1+local.get(b,0)))
                       for b,p in rates[t].items())
            score = (per_type[kind] < size//32, per_target[t] < size//42,
                     gain + 1/sqrt(1+totals[kind]) - 0.025 * per_q[i], -load[i], tie[i,t])
            if best_score is None or score > best_score:
                best, best_score = (i,t), score
        if best is None:
            raise ValueError(f"Bank supports only {len(chosen)} slots under these limits. Try a smaller --size.")
        i,t = best
        available.remove(best)
        text,kind = d.norm(bank[i]["question"]),bank[i]["question_type"]
        per_q[i] += 1
        per_target[t] += 1
        per_type[kind] += 1
        hist = predicted.setdefault(text, Counter())
        for band,p in rates[t].items():
            cell[kind,band] += p
            totals[kind] += p
            bands[band] += p
            hist[band] += p
        chosen.append(best)
    rng.shuffle(chosen)
    return chosen


def build(size, ledger_paths, *, paired=False):
    if size is None and not paired or size is not None and not 1 <= size <= 300:
        raise ValueError("Choose 1–300 slots subject to bank capacity")
    parent = five.runner.load(old.RUN)
    fifth = five.runner.load(d.RUN)
    mass = five.get_stage(d.RUN, fifth, "mass")["jobs"]
    jobs5 = {j["review_id"]:j for j in five.stage_plan(fifth,"pilot")["jobs"] + mass}
    inventory, base, observed, rates, files = evidence(parent, jobs5, ledger_paths, paired=paired)
    bank, types = question_bank(parent, inventory)
    text5 = {q["id"]:d.norm(q["question"]) for q in fifth["questions"]}
    loads = Counter({i:inventory.get(d.norm(q["question"]),Counter()).total() for i,q in bank.items()})
    expected = Counter()
    actual_bands = Counter()
    for i,j in jobs5.items():
        qid,t = j["question_id"],j["target"]
        hist = inventory.setdefault(text5[qid],Counter())
        if i in observed:
            state,band = observed[i]
            if state == "candidate":
                hist[band] += 1
                actual_bands[band] += 1
            if state != "excluded":
                loads[qid] += 1
        else:
            loads[qid] += 1
            hist.update(rates[t])
            expected.update(rates[t])
    previous = set()
    hashes = set()
    for stage in (old.runner.RUN,old.transfer.RUN,old.RUN,d.RUN):
        path = stage/"plan_PRIVATE.json"
        files.append(path)
        for j in read_json(path)["jobs"]:
            previous.add((j["question_id"],j["target"]))
            hashes.add(j["request_sha256"])
    hashes.update(j["request_sha256"] for j in mass)
    per_question_limit = CUMULATIVE_LIMIT if paired else 5
    capacities = {i: min(per_question_limit, max(0, CUMULATIVE_LIMIT - loads[i]),
                         sum((i,t) not in previous for t in rates)) for i in bank}
    capacity = sum(capacities.values())
    if size is None:
        size = min(300, capacity)
    if size == 0 or size > capacity:
        raise ValueError(f"Requested size {size} exceeds available question capacity {capacity}, or no slots remain")
    slots = allocate(bank, inventory, types, loads, rates, previous, size, per_question_limit)
    texts = {q["id"]:q["question"] for q in fifth["questions"]}
    donors = defaultdict(list)
    for j in mass:
        donors[j["target"]].append(j)
    rng = random.Random(SEED)
    for group in donors.values():
        rng.shuffle(group)
    jobs, uses = [], Counter()
    nshards = ceil(size/20)
    shard_cost = [0.] * nshards
    for k,(qid,t) in enumerate(slots,START):
        source = donors[t][uses[t] % len(donors[t])]
        uses[t] += 1
        req = old.transfer.transfer_request(source,texts[source["question_id"]],bank[qid]["question"])
        digest = d.digest(req)
        if digest in hashes:
            raise ValueError(f"Duplicate request for {qid}, {t}")
        hashes.add(digest)
        s = min(range(nshards),key=shard_cost.__getitem__)
        shard_cost[s] += old.upper.reserve_cost(req,fifth["providers"][source["provider"]])
        jobs.append({**source,"review_id":f"N{k:03d}","question_id":qid,"request":req,"request_sha256":digest,
                     "donor_id":source["review_id"],"shard":s+1})
    if max(shard_cost) > fifth["shard_budget"]:
        raise ValueError("Sharded reservation exceeds the existing batch 005 per-shard guard")
    files += [old.INTAKE, old.runner.FIRST, d.PROTOCOL, *d.REFERENCE_ESSAYS]
    selected = sorted({i for i,_ in slots})
    summary = {"basis":"paired" if paired else "actual" if ledger_paths else "forecast","pre_batch005_candidates":base,
               "approved_questions":len(bank), "questions_with_slots":sum(n > 0 for n in capacities.values()),
               "per_question_limit_this_batch":per_question_limit, "cumulative_question_limit":CUMULATIVE_LIMIT,
               "available_slots_by_question":capacities, "initial_load_by_question":dict(loads),
               "capacity_before_type_and_target_allocation":capacity,
               "batch005_observed":dict(Counter(s for s,_ in observed.values())),
               "batch005_forecast_slots":len(jobs5)-len(observed),"batch005_expected_candidates_by_band":dict(sorted(expected.items())),
               "batch005_observed_candidates_by_band":dict(sorted(actual_bands.items())),
               "expected_candidate_yield_by_target":rates,"reserved_usd_by_shard":[round(c,4) for c in shard_cost],
               "batch005_ledger_sha256":sorted(sha256_file(p) for p in ledger_paths)}
    return {"study_id":"mass_production_006","sampling_seed":SEED,"planning":summary,"providers":fifth["providers"],
            "shard_budget":fifth["shard_budget"],"questions":[bank[i] for i in selected],"jobs":jobs,
            "source_sha256":{**fifth["source_sha256"], **{d.relative(p):sha256_file(p) for p in set(files)}},
            "code_sha256":{**fifth["code_sha256"],d.relative(Path(__file__)):sha256_file(Path(__file__))}}
