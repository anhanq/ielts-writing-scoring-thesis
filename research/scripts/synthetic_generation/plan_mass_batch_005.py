"""Build the offline batch 005 allocation from the 632-candidate November snapshot."""
from collections import Counter, defaultdict
from copy import deepcopy
import random
from pathlib import Path

from scripts.shared.file_io import read_csv, read_json, read_jsonl, sha256_file
from scripts.synthetic_generation import run_mass_batch_004 as old

ROOT = old.ROOT
RUN = old.RUN.parent / "batch_005"
SCORING = ROOT / "experiments/mass_generation/scoring_claude_gemini"
N80 = old.runner.FIRST.parent / "batch_001/scoring_packet/scoring_inputs.jsonl"
N004 = old.RUN / "blind/scoring_inputs.jsonl"
REF004 = SCORING / "batch_004/routing/comparison_PRIVATE.json"
PROTOCOL = SCORING / "batch_004/claude_handoff/TASK2_PROTOCOL_BATCH_004.txt"
REFERENCE_ESSAYS = (old.REUSE, old.N92, N004)
PROFILES = old.runner.descriptor.CONFIG.parent / "descriptor_profiles.json"
SEED = 2026112305
TYPE_QUOTAS = {"advantages_disadvantages": 17, "two_part_question": 20,
               "advantages_outweigh_disadvantages": 19, "direct_opinion": 9,
               "positive_negative_development": 9, "causes_solutions": 7,
               "discussion_opinion": 5, "opinion": 3}
TARGET_QUOTAS = {2: 6, 2.5: 8, 3: 4, 3.5: 5, 4: 15, 5: 7, 5.5: 6, 6: 4,
                 6.5: 4, 7: 2, 7.5: 4, 8: 10, 8.5: 10, 9: 4}
HALVES = (2.5, 3.5)
FIELDS = ("TR", "CC", "LR", "GRA")
relative = old.routing._relative
norm = old.transfer.full_text
digest = old.routing.digest


def achieved_inventory():
    """Use the current label source once per eligible essay, before final splits."""
    by_question = defaultdict(list)

    def add(row, band):
        by_question[norm(row["prompt"])].append(float(band))

    reuse = old.REUSE.parent
    hist = [reuse / f for f in ("explicitly_accepted_human_PRIVATE.jsonl",
                                "other_human_nonforced_candidates_PRIVATE.jsonl")]
    for path in hist:
        for row in read_jsonl(path):
            add(row, row["examiner_label"]["study_rounded_band"])
    paired80 = SCORING / "v1/n80_gemini_run_01/paired_mass/paired_review_PRIVATE.json"
    pairs = read_json(paired80)["comparisons"]
    for row in read_jsonl(N80):
        pair = pairs[row["review_id"]]
        if not pair["referral_fields"]:
            add(row, pair["gemini"]["overall"])
    scores92 = SCORING / "n92/exports/gemini_labels.jsonl"
    exam92 = SCORING / "n92/examiner_review/part_a_PRIVATE.json"
    bands = {r["review_id"]: r["task2_overall_provisional"] for r in read_jsonl(scores92)}
    bands.update({r["review_id"]: r["task2_overall_derived"] for r in read_json(exam92)["records"]})
    for row in read_jsonl(old.N92):
        if row["review_id"] not in {"N096", "N135", "N171"}:
            add(row, bands[row["review_id"]])
    paired4 = read_json(REF004)
    keep = set(paired4["provisional_gemini_ids_with_two_favourable_naturalness_ratings"])
    for row in read_jsonl(N004):
        if row["review_id"] in keep:
            add(row, paired4["comparisons"][row["review_id"]]["gemini"]["overall"])
    if (len(by_question), sum(map(len, by_question.values()))) != (115, 632):
        raise ValueError("The intended 632-candidate / 115-question snapshot has changed")
    sources = [*hist, N80, paired80, old.N92, scores92, exam92, REF004, N004,
               SCORING / "n92/examiner_review/part_b_PRIVATE.json"]
    return by_question, sources


def revised(request, target, profiles):
    """Change only the four capability lines of the existing midpoint prompt."""
    request = deepcopy(request)
    text = request["input"][1]["content"]
    prefix, marker, rest = text.partition("WRITER CAPABILITIES\n")
    original, end, suffix = rest.partition("\n\nWHOLE-RESPONSE REALISATION")
    if not marker or not end or [line.partition(": ")[0] for line in original.splitlines()] != list(FIELDS):
        raise ValueError("Unexpected historical midpoint card")
    bands = (int(target), int(target), int(target)+1, int(target)+1)
    lines = [f"{f}: {profiles[v]['capabilities'][f]}" for f, v in zip(FIELDS, bands, strict=True)]
    request["input"][1]["content"] = prefix + marker + "\n".join(lines) + end + suffix
    return request


def bank(parent, inventory):
    raw = {q["id"]: q for q in read_csv(old.runner.SOURCE)}
    questions = {}
    for meta in old.pilot.question_pool()[0]:
        qid = meta["source_prompt_id"]
        if qid.startswith("OQ_"):
            row = raw[qid]
            questions[qid] = {"id": qid, "question": row["question"], "question_type": meta["question_type"],
                              "source": row["source"], "link": row["link"], "source_status": "as_recorded_in_bank"}
    for q in parent["questions"]:
        questions[q["id"]] = {k: q[k]
                              for k in ("id", "question", "question_type", "source", "link", "source_status")}
    held = [r["prompt"] for r in read_csv(old.pilot.CAMBRIDGE)]
    seed_texts = {norm(r[k]) for p, k in old.runner.SEEDS.items() for r in read_csv(p) if r[k].strip()}
    return {i: {**q, "prior_achieved_bands": sorted(inventory[norm(q["question"])])}
            for i, q in questions.items() if norm(q["question"]) in inventory
            and norm(q["question"]) not in seed_texts and i not in old.pilot.HELD_OUT_VARIANTS
            and i not in old.pilot.POOL_VARIANTS and i != "OQ_52"
            and not any(old.pilot.near_question(q["question"], h) for h in held)}


def allocate(questions, prior, trial, rng):
    """Fill both margins while favouring question–band gaps and sparse questions."""
    remaining = Counter(TYPE_QUOTAS)
    bands = [float(b) for b, count in TARGET_QUOTAS.items() for _ in range(count)]
    rng.shuffle(bands)
    # Allocate scarce target bands before the flexible bands consume the last slots.
    availability = {b: sum(b not in prior[i] and len(q["prior_achieved_bands"]) < 11
                           for i, q in questions.items()) for b in TARGET_QUOTAS}
    bands.sort(key=lambda b: availability[b] / TARGET_QUOTAS[b])
    assigned = defaultdict(set)
    trial_load = Counter(j["question_id"] for j in trial)
    slots = []
    for band in bands:
        options = []
        for i, q in questions.items():
            kind = q["question_type"]
            seen = q["prior_achieved_bands"]
            load = len(seen) + trial_load[i] + len(assigned[i])
            if remaining[kind] <= 0 or band in assigned[i] or band in prior[i] or load >= 11:
                continue
            # Prefer empty achieved-band cells. Balance cumulative question load and avoid starving types.
            rank = (band in seen, -remaining[kind]/TYPE_QUOTAS[kind], load, len(assigned[i]), rng.random())
            options.append((rank, i))
        if not options:
            raise ValueError(f"No eligible question for target {band}, remaining types {+remaining}")
        _, i = min(options)
        remaining[questions[i]["question_type"]] -= 1
        assigned[i].add(band)
        slots.append((i, band))
    rng.shuffle(slots)
    return slots


def build():
    parent = old.runner.load(old.RUN)
    inventory, files = achieved_inventory()
    questions = bank(parent, inventory)
    db = {p["anchor_band"]: p for p in read_json(PROFILES)["items"]}
    parents = {q["id"]: q["question"] for q in parent["questions"]}
    donors = defaultdict(list)
    prior = defaultdict(set)
    history_hashes = set()
    for stage in (old.runner.RUN, old.transfer.RUN, old.RUN):
        plan = read_json(stage / "plan_PRIVATE.json")
        files.append(stage / "plan_PRIVATE.json")
        for j in plan["jobs"]:
            prior[j["question_id"]].add(j["target"])
            history_hashes.add(j["request_sha256"])
    trial, production = [], []
    rng = random.Random(SEED)
    for j in parent["jobs"]:
        donors[j["target"]].append(j)
        if j["target"] not in HALVES:
            continue
        if j["recipe"] != "DESCRIPTOR_MIDPOINT" or j["question_id"] not in questions:
            raise ValueError("A matched historical question or midpoint control is missing")
        req = revised(j["request"], j["target"], db)
        trial.append({**j, "review_id": f"N{273+len(trial):03d}", "shard": 1+len(trial) % 3,
                      "recipe": "MIXED_INTEGER_ANCHORS", "control_id": j["review_id"],
                      "control_request_sha256": j["request_sha256"], "request": req, "request_sha256": digest(req)})
    if Counter(j["target"] for j in trial) != {2.5: 8, 3.5: 3}:
        raise ValueError("Expected all eleven historical controls")
    slots = allocate(questions, prior, trial, rng)
    usage = Counter()
    variants = {}
    for index, (qid, band) in enumerate(slots):
        # Rotate the already screened batch 004 cards at a given band.
        choices = sorted(donors[band], key=lambda j: (usage[(band, j["donor_id"])], rng.random()))
        d = choices[0]
        usage[(band, d["donor_id"])] += 1
        req = old.transfer.transfer_request(d, parents[d["question_id"]], questions[qid]["question"])
        rid = f"N{284+index:03d}"
        production.append({**d, "review_id": rid, "question_id": qid, "donor_id": d["review_id"],
                           "request": req, "request_sha256": digest(req)})
        if band in HALVES:
            variants[rid] = revised(req, band, db)
    # Keep providers evenly distributed over five concurrent production workers.
    for provider in ("gpt", "qwen"):
        selected = [j for j in production if j["provider"] == provider]
        for index, j in enumerate(selected):
            j["shard"] = 1 + (index + (0 if provider == "gpt" else 1)) % 5
    jobs = trial+production
    all_hashes = [j["request_sha256"] for j in jobs] + [digest(v) for v in variants.values()]
    if len(set(all_hashes)) != len(all_hashes) or history_hashes.intersection(all_hashes):
        raise ValueError("A request repeats a prior mass payload or another batch 005 payload")
    selected_ids = {j["question_id"] for j in jobs}
    selected = [questions[i] for i in sorted(selected_ids, key=lambda i:int(i.split("_")[1]))]
    for stage, group in (("pilot", trial), ("mass", production)):
        for shard in sorted({j["shard"] for j in group}):
            cost = sum(max(old.upper.reserve_cost(req, parent["providers"][j["provider"]])
                           for req in [j["request"], variants.get(j["review_id"], j["request"])])
                       for j in group if j["shard"] == shard)
            if cost > parent["shard_budget"]:
                raise ValueError(f"{stage} shard {shard} exceeds the generation guard")
    files.extend([PROFILES, PROTOCOL, old.runner.SOURCE, old.pilot.QUESTIONS, old.pilot.CAMBRIDGE, *old.runner.SEEDS,
                  *REFERENCE_ESSAYS, old.RUN/"design.json"])
    return {"study_id": "mass_production_005", "sampling_seed": SEED, "providers": parent["providers"],
            "shard_budget": parent["shard_budget"], "questions": selected, "jobs": jobs,
            "mass_mixed_alternatives": variants,
            "source_sha256": {relative(p): sha256_file(p) for p in sorted(set(files))},
            "code_sha256": {**parent["code_sha256"], relative(Path(__file__)): sha256_file(Path(__file__))}}


def allocation_text(plan):
    qmap = {q["id"]: q for q in plan["questions"]}
    lines = ["# Batch 005 allocation", "", "## Matched pilot", "",
             "| New ID | Batch 004 control | Question | Type | Target |",
             "|---|---|---|---|---:|"]
    for j in plan["jobs"][:11]:
        lines.append(
            f"| {j['review_id']} | {j['control_id']} | {j['question_id']} | {qmap[j['question_id']]['question_type']} | {j['target']:.1f} |")
    lines.extend(["", "## Questions and production slots", "",
                  "Prior bands are the rounded achieved scores of working candidates. Pilot controls are existing essays. Each ID below is one new generation slot.", "",
                  "| Bank ID | Primary type | Exact task (line breaks collapsed) | Prior achieved bands | New pilot IDs | Mass IDs and requested bands |",
                  "|---|---|---|---|---|---|"])
    for q in plan["questions"]:
        jobs = [j for j in plan["jobs"] if j["question_id"] == q["id"]]
        prompt = " ".join(q["question"].split()).replace("|", r"\|")
        hist = ", ".join(f"{b:.1f} ×{n}" for b, n in sorted(Counter(q["prior_achieved_bands"]).items()))
        trial = ", ".join(j["review_id"] for j in jobs if "control_id" in j) or "—"
        slots = ", ".join(
            f"{j['review_id']} ({j['target']:.1f})" for j in jobs if "control_id" not in j) or "—"
        lines.append(f"| {q['id']} | {q['question_type']} | {prompt} | {hist} | {trial} | {slots} |")
    for key in ("question_type", "target"):
        lines.extend(["", f"## Allocation by {key.replace('_',' ')}", "",
                     "| Value | Pilot | Mass | Total |", "|---|---:|---:|---:|"])

        def value(j):
            return j["target"] if key == "target" else qmap[j["question_id"]]["question_type"]
        a, b = [Counter(value(j) for j in group) for group in (plan["jobs"][:11], plan["jobs"][11:])]
        for v in sorted(set(a) | set(b)):
            lines.append(f"| {v} | {a[v]} | {b[v]} | {a[v]+b[v]} |")
    return "\n".join(lines)+"\n"
