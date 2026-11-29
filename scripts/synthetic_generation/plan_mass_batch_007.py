#!/usr/bin/env python3
"""Design batch 007 offline and size the next draw from a verified training count."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_CEILING
from difflib import SequenceMatcher
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.shared import file_io as io
from scripts.shared.run_state import exclusive_run_lock
from scripts.synthetic_generation import run_mass_batch_006 as six

p = six.planner
RUN = six.RUN.parent / "batch_007"
WEB = ROOT / "data/external_prompts/web_candidates_20261123.csv"
SEED = 2026112307
GOAL = 1200
YIELD = Decimal("0.85")
TYPES = set(p.d.TYPE_QUOTAS)
ACTIVE_DESIGN = RUN / "design_corpus_balanced"
STANDARD_CAP, REUSE_CAP = 11, 14
MAIN, FIRST_RESERVE_END, STRESS_END = 310, 341, 438
ROUND_BANDS = (
    (2, 2.5, 3, 3.5), (4, 5, 5.5), (6, 6.5, 7, 7.5), (8, 8.5, 9),
    (2, 2.5, 3, 3.5), (4, 5, 5.5), (6, 6.5, 7, 7.5), (8, 8.5, 9),
    (), (), (),
)


def required_draws(train_count, yield_rate):
    if train_count < 0 or not yield_rate.is_finite() or not 0 < yield_rate <= 1:
        raise ValueError("Use a nonnegative training count and a yield in (0, 1]")
    return int((Decimal(max(0, GOAL-train_count)) / yield_rate).to_integral_value(rounding=ROUND_CEILING))


def released_train_count(path):
    """Count unique released training essays in a synthetic corpus release ledger."""
    if not path.is_file():
        raise ValueError(f"Missing release ledger: {path}")
    train = set()
    ids, splits = {}, {}
    for row in io.read_jsonl(path):
        status = row["training_release"]
        if type(status["released"]) is not bool:
            raise ValueError("A release decision must be true or false")
        split = status["split"]
        if row.get("content_id"):
            decision = (p.d.norm(row["prompt"]), p.d.norm(row["essay"]), status["released"], split)
            if ids.setdefault(row["content_id"], decision) != decision:
                raise ValueError("Conflicting release records for one content ID")
        if split is None and not status["released"]:
            continue
        if split not in ("train", "dev", "validation", "test"):
            raise ValueError(f"Unknown assigned split: {split}")
        role = "dev" if split == "validation" else split
        essay, question = p.d.norm(row["essay"]), p.d.norm(row["prompt"])
        if not essay or not question or not row["content_id"]:
            raise ValueError("Missing essay, question or content identity")
        keys = [("essay",essay), ("question",question)]
        if row.get("question_family_id"):
            keys.append(("family",row["question_family_id"]))
        for key in keys:
            if splits.setdefault(key,role) != role:
                raise ValueError("Essay or question family appears in multiple splits")
        if status["released"] and role == "train":
            train.add(essay)
    return len(train)


def references(plan):
    paths = {p.old.pilot.CAMBRIDGE: "prompt", **p.old.runner.SEEDS,
             p.old.runner.SOURCE: "question", p.old.INTAKE: "question"}
    texts = {r[k] for path,k in paths.items() for r in io.read_csv(path) if r[k].strip()}
    texts.update(r["prompt_text"] for r in io.read_json(p.old.runner.FIRST)["records"])
    for path in (*p.d.REFERENCE_ESSAYS, p.d.N80):
        texts.update(r["prompt"] for r in io.read_jsonl(path))
    for stage in ("pilot", "mass"):
        texts.update(r["prompt"] for r in six.five.frozen_rows(p.d.RUN/stage))
    texts.update(q["question"] for q in plan["questions"])
    return {p.d.norm(t):t for t in texts}


def question_bank(paths, refs):
    def features(text):
        stem = p.old.pilot.normalized_question(text)
        if not stem:
            raise ValueError("Empty question stem")
        return stem, set(stem.split())

    # Same lexical thresholds as the project screen. quick_ratio is an upper bound.
    prior = [features(t) for t in refs.values()]
    bank = {}
    for path in paths:
        for q in io.read_csv(path):
            if q["intake_decision"] != "candidate":
                continue
            key = q["id"]
            if (key in bank or not key or not q["question"].strip() or q["question_type"] not in TYPES
                    or not all(q[field].strip() for field in ("source","source_status","source_locator","wording_status"))):
                raise ValueError(f"Incomplete source or repeated question ID: {key}")
            a, wa = features(q["question"])
            for b, wb in prior:
                matcher = SequenceMatcher(None, a, b, autojunk=False)
                if (len(wa & wb)/len(wa | wb) >= .68 or
                        (matcher.quick_ratio() >= .79 and matcher.ratio() >= .79)):
                    raise ValueError(f"{key}: inspect question overlap with {b[:90]}")
            prior.append((a,wa))
            bank[key] = q
    if not bank:
        raise ValueError("No eligible questions")
    return bank


def observed_and_projected(plan):
    fifth = six.runner.load(p.d.RUN)
    jobs5 = {j["review_id"]:j for j in fifth["jobs"]}
    inventory, baseline, observed, rates, _ = p.evidence(
        six.runner.load(p.old.RUN), jobs5, [p.PILOT_LABELS, p.MASS_LABELS], paired=True)
    _, types = p.question_bank(six.runner.load(p.old.RUN), inventory)
    questions5 = {q["id"]:p.d.norm(q["question"]) for q in fifth["questions"]}
    for i,(state,band) in observed.items():
        if state == "candidate":
            inventory.setdefault(questions5[jobs5[i]["question_id"]], Counter())[band] += 1
    counts = Counter()
    for text,hist in inventory.items():
        for band,n in hist.items():
            counts[types[text],band] += n
    base = baseline + sum(state == "candidate" for state,_ in observed.values())
    assert counts.total() == base
    q6 = {q["id"]:q["question_type"] for q in plan["questions"]}
    projection = 0.
    for j in plan["jobs"]:
        for band, weight in rates[j["target"]].items():
            counts[q6[j["question_id"]],band] += weight
            projection += weight
    return counts, base, projection, rates


def schedule(bank, counts, rates, *, start, seed):
    rng = random.Random(seed)
    bands = Counter()
    for (_, band), n in counts.items():
        bands[band] += n
    used = defaultdict(set)
    draws = Counter()
    slots = []
    for round_no, options in enumerate(ROUND_BANDS, 1):
        ids = sorted(bank)
        rng.shuffle(ids)
        for qid in ids:
            typ = bank[qid]["question_type"]
            candidates = sorted(set(options or rates) - used[qid])
            def priority(t):
                coverage = sum(prob * (1/(1+counts[typ,b])**.5 + .6/(1+bands[b])**.5)
                               for b,prob in rates[t].items())
                return coverage + .08/(1+draws[t])**.5, rng.random()
            target = max(candidates, key=priority)
            slots.append({"review_id":f"N{start+len(slots):03d}", "round":round_no,
                          "question_id":qid, "question_type":typ, "target":target,
                          "provider":"gpt" if target < 8 else "qwen"})
            used[qid].add(target)
            draws[target] += 1
            for b,prob in rates[target].items():
                counts[typ,b] += prob
                bands[b] += prob
    return slots


def historical_use(plan):
    """Count distinct texts through 005 plus every reserved 006 slot. Key by question text."""
    essays, targets = defaultdict(set), defaultdict(set)
    for path in (*p.d.REFERENCE_ESSAYS, p.d.N80):
        for row in io.read_jsonl(path):
            text = p.d.norm(row["prompt"])
            essays[text].add(p.d.norm(row["essay"]))
            for item in row.get("generation_occurrences", []):
                if item.get("target_overall") is not None:
                    targets[text].add(item["target_overall"])
    for stage in ("pilot", "mass"):
        for row in six.five.frozen_rows(p.d.RUN/stage):
            essays[p.d.norm(row["prompt"])].add(p.d.norm(row["essay"]))
    for folder in (p.old.runner.RUN, p.old.transfer.RUN, p.old.RUN, p.d.RUN, six.RUN):
        previous = plan if folder == six.RUN else six.runner.load(folder)
        texts = {q["id"]:p.d.norm(q["question"]) for q in previous["questions"]}
        for j in previous["jobs"]:
            targets[texts[j["question_id"]]].add(j["target"])
    loads = Counter({key:len(group) for key,group in essays.items()})
    current_questions = {q["id"]:p.d.norm(q["question"]) for q in plan["questions"]}
    loads.update(current_questions[j["question_id"]] for j in plan["jobs"])
    return loads, targets


def sourced_reuse(plan, loads):
    originals = {q["id"]:q for q in io.read_csv(p.old.runner.SOURCE)}
    metadata = {q["source_prompt_id"]:q for q in io.read_json(p.old.pilot.QUESTIONS)["records"]}
    intake = {q["id"]:q for q in io.read_csv(p.old.INTAKE)}
    # Include previously screened Liz questions missing from the OQ-only 006 planner.
    allowed = set(plan["planning"]["initial_load_by_question"])
    allowed.update(q["source_prompt_id"] for q in p.old.pilot.question_pool()[0]
                   if q["source_prompt_id"].startswith("IL_"))
    batch3 = six.runner.load(p.old.transfer.RUN)
    allowed.update(q["id"] for q in batch3["questions"] if q["id"].startswith("IL_"))
    bank = {}
    for key in sorted(allowed):
        if key in intake:
            q = intake[key]
            if q["intake_decision"] != "candidate" or q["source_status"] == "not_supplied":
                continue
        else:
            meta = metadata[key]
            q = {**originals[key], "question_type":meta["question_type"], "primary_topic":meta["primary_topic"],
                 "source_status":"practice_question" if key.startswith("IL_") else "as_recorded_in_bank",
                 "review_notes":meta["review_notes"]}
            if not meta["human_verified"] or p.d.norm(meta["prompt_text"]) != p.d.norm(q["question"]):
                raise ValueError(f"Unverified wording or annotation for {key}")
        if q["source"].strip() and loads[p.d.norm(q["question"])] and q["question_type"] in TYPES:
            bank[key] = q
    return bank


def capacity(bank, loads, used, rates, cap):
    capacity_by_type = Counter()
    for q in bank.values():
        text = p.d.norm(q["question"])
        remaining = min(max(0, cap-loads[text]),len(rates.keys()-used.get(text,set())))
        capacity_by_type[q["question_type"]] += remaining
    return capacity_by_type


def type_order(baseline, available, size):
    """For a common yield, the smallest current count has the lowest marginal squared error."""
    allocated = Counter()
    order = []
    for _ in range(size):
        choices = [k for k in sorted(TYPES) if allocated[k] < available[k]]
        if not choices:
            raise ValueError(f"Source bank supports only {len(order)} requested draws")
        typ = min(choices,key=lambda k:baseline[k]+float(YIELD)*allocated[k])
        allocated[typ] += 1
        order.append(typ)
    return order


def corpus_slots(bank, loads, history, rates, cells, start):
    before = {t:sum(n for (k,_),n in cells.items() if k==t) for t in TYPES}
    cap_comparison = {}
    for cap in range(STANDARD_CAP,REUSE_CAP+1):
        seats = capacity(bank,loads,history,rates,cap)
        counts = Counter(type_order(before,seats,MAIN))
        after = {k:before[k]+float(YIELD)*counts[k] for k in TYPES}
        cap_comparison[str(cap)] = {"available":dict(seats),"main_counts":dict(counts),
                                    "projected_range":max(after.values())-min(after.values())}
    available = capacity(bank,loads,history,rates,REUSE_CAP)
    order = type_order(before,available,STRESS_END)
    # Once the optimal counts for each tier are known, interleave types and bands within that tier.
    # This preserves the optimal 310/341/438 cuts while spreading topics across GUI groups and waves.
    rng = random.Random(SEED)
    for left,right in ((0,MAIN),(MAIN,FIRST_RESERVE_END),(FIRST_RESERVE_END,STRESS_END)):
        part = order[left:right]
        rng.shuffle(part)
        order[left:right] = part
    options = {}
    prior = {}
    for qid,q in bank.items():
        text = p.d.norm(q["question"])
        options[qid] = set(rates) - history.get(text,set())
        prior[qid] = loads[text]
    draws, ranges, trait_targets = Counter(), Counter(), Counter()
    bands = Counter()
    for (_,band),n in cells.items():
        bands[band] += n
    slots = []
    strata = {t:r for r,group in enumerate(ROUND_BANDS[:4]) for t in group}
    for typ in order:
        eligible = [i for i in sorted(bank) if bank[i]["question_type"]==typ and options[i]
                    and prior[i]+draws[i] < REUSE_CAP]
        # Cross eleven only once all usable seats below eleven in this type have been filled.
        def priority(pair):
            i,t = pair
            credit = sum(w * (1/(1+cells[typ,b])**.5 + .5/(1+bands[b])**.5)
                         for b,w in rates[t].items())
            return (prior[i]+draws[i] < STANDARD_CAP, -draws[i], -max(STANDARD_CAP,prior[i]+draws[i]),
                    -ranges[typ,strata[t]], credit + .10/(1+trait_targets[typ,t])**.5, rng.random())
        qid,t = max(((i,t) for i in eligible for t in sorted(options[i])),key=priority)
        slots.append({"review_id":f"N{start+len(slots):03d}", "question_id":qid,"question_type":typ,
                      "target":t,"provider":"gpt" if t<8 else "qwen"})
        options[qid].remove(t)
        draws[qid] += 1
        ranges[typ,strata[t]] += 1
        trait_targets[typ,t] += 1
        for b,w in rates[t].items():
            cells[typ,b] += w
            bands[b] += w
    return slots, before, cap_comparison


def design(extra=None):
    parent = six.runner.load(six.RUN)
    start = max(int(j["review_id"][1:]) for j in parent["jobs"]) + 1
    refs = references(parent)
    paths = [WEB] + ([extra] if extra is not None else [])
    fresh = question_bank(paths, refs)
    web = {r["id"]:fresh[r["id"]] for r in io.read_csv(WEB) if r["intake_decision"]=="candidate"}
    loads, used = historical_use(parent)
    old = sourced_reuse(parent,loads)
    if fresh.keys() & old.keys():
        raise ValueError("A new question ID overlaps the reuse bank")
    bank = {**web, **old}
    if len({p.d.norm(q["question"]) for q in bank.values()}) != len(bank):
        raise ValueError("Duplicate question text in allocation bank")
    cells, base, expected, rates = observed_and_projected(parent)
    slots, before, sensitivity = corpus_slots(bank,loads,used,rates,cells,start)
    for index,(qid,q) in enumerate((k,v) for k,v in fresh.items() if k not in web):
        bank[qid] = q
        slots.extend(schedule({qid:q}, cells, rates, start=start+len(slots), seed=SEED+1+index))
    donors = defaultdict(list)
    for job in parent["jobs"]:
        donors[job["target"]].append(job)
    rng = random.Random(SEED)
    for group in donors.values():
        rng.shuffle(group)
    uses = Counter()
    for slot in slots:
        t = slot["target"]
        donor = donors[t][uses[t] % len(donors[t])]
        uses[t] += 1
        slot.update(donor_id=donor["review_id"],recipe=donor["recipe"])
        if donor["provider"] != slot["provider"]:
            raise ValueError("Donor provider mismatch")
    questions = [{**q,"allocation_source":"reused" if key in old else "new",
                  "prior_texts_and_reservations":loads[p.d.norm(q["question"])],
                  "previous_known_targets":sorted(used.get(p.d.norm(q["question"]),set()))}
                 for key,q in bank.items()]
    question_sources = [p.old.runner.SOURCE,p.old.pilot.QUESTIONS,p.old.INTAKE,*paths]
    return {"study_id":"mass_production_007","allocation_objective":"balance_cumulative_training_question_types",
            "seed":SEED,"goal_released_train":GOAL,"baseline_working_candidates":base,
            "batch006_forecast_candidates":expected,"projected_before_by_type":dict(sorted(before.items())),
            "yield_for_allocation":str(YIELD),"preferred_question_cap":STANDARD_CAP,"maximum_question_cap":REUSE_CAP,
            "capacity_sensitivity":sensitivity, "batch006_plan_sha256":io.sha256_file(six.RUN/"plan_PRIVATE.json"),
            "question_sources":[{"file":path.name,"sha256":io.sha256_file(path)} for path in question_sources],
            "historical_reference_texts":len(refs),"questions":questions,"slots":slots}


def save_plan(extra):
    plan = design(extra)
    slots = plan["slots"]
    bank = {q["id"]:q for q in plan["questions"]}
    lines = ["# Batch 007 · Cumulative question-type balance", "",
             "The baseline combines recorded candidates through batch 005 with a forecast for the 233 batch 006 assignments. "
             "The projected totals below apply a common 85% train-release yield to batch 007 draws. "
             "The three cuts use N606–N915, N916–N946 and N947–N1043 respectively.", "",
             "| Question type | Pre-007 estimate | Main draws | Projected after main | Next 31 | Next 97 |",
             "|---|---:|---:|---:|---:|---:|"]
    tiers = (slots[:MAIN], slots[MAIN:FIRST_RESERVE_END], slots[FIRST_RESERVE_END:STRESS_END])
    ct = [Counter(j["question_type"] for j in tier) for tier in tiers]
    for t,baseline in sorted(plan["projected_before_by_type"].items()):
        lines.append(f"| {t} | {baseline:.1f} | {ct[0][t]} | {baseline+float(YIELD)*ct[0][t]:.1f} | {ct[1][t]} | {ct[2][t]} |")
    lines += ["","## Effect of the cumulative reuse ceiling","",
              "| Ceiling | Projected largest minus smallest type after 310 draws |",
              "|---:|---:|"]
    for cap,metrics in plan["capacity_sensitivity"].items():
        lines.append(f"| {cap} | {metrics['projected_range']:.1f} |")
    lines += ["","## Exact assignments","",
              "| Question | Type | Origin | Prior distinct essays + reservations | Wording | Main IDs and targets | Reserve IDs and targets |",
              "|---|---|---|---:|---|---|---|"]
    for key,q in bank.items():
        group = [j for j in slots if j["question_id"]==key]
        def fmt(jobs):
            return ", ".join(f"{j['review_id']} ({j['target']:.1f})" for j in jobs) or "—"
        text = " ".join(q["question"].split()).replace("|","&#124;")
        cells = [key,q["question_type"],q["allocation_source"],str(q["prior_texts_and_reservations"]),text,
                 fmt([j for j in group if int(j["review_id"][1:])<=915]),
                 fmt([j for j in group if int(j["review_id"][1:])>915])]
        lines.append("| "+" | ".join(cells)+" |")
    for field in ("target","provider"):
        lines += ["",f"| {field} | Main | Next 31 | Next 97 | Further source additions |",
                  "|---|---:|---:|---:|---:|"]
        stats = [Counter(j[field] for j in tier) for tier in (*tiers,slots[STRESS_END:])]
        for key in sorted(set().union(*stats)):
            lines.append("| "+" | ".join([str(key),*[str(g[key]) for g in stats]])+" |")
    folder = ACTIVE_DESIGN if extra is None else RUN/"extensions"/six.routing.digest(plan)[:16]
    with exclusive_run_lock(folder/"manifest.json"):
        six.routing._freeze_files(folder,{"schedule_PRIVATE.json":six.routing._json(plan),
                "QUESTION_ALLOCATION_EN.md":"\n".join(lines)+"\n"},"manifest.json")
    print(f"{len(slots)} slots on {len({j['question_id'] for j in slots})} assigned questions. {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("design")
    prepare.add_argument("--extra-bank",type=Path,help="Screened additional questions in the web intake CSV format")
    size = actions.add_parser("size")
    source = size.add_mutually_exclusive_group(required=True)
    source.add_argument("--released-train", type=int,help="Use a supplied count for a sizing scenario")
    source.add_argument("--release-ledger",type=Path,help="Count distinct released train essays in a synthetic JSONL ledger")
    size.add_argument("--yield-rate",type=Decimal,default=YIELD)
    size.add_argument("--used",type=int,default=0,help="Previously activated slots in batch 007")
    size.add_argument("--extra-bank",type=Path)
    args = parser.parse_args()
    if args.action == "design":
        return save_plan(args.extra_bank)
    capacity = len(design(args.extra_bank)["slots"]) if args.extra_bank else STRESS_END
    if not 0 <= args.used <= capacity:
        raise ValueError("Used slots exceed the designed capacity")
    train_count = released_train_count(args.release_ledger) if args.release_ledger else args.released_train
    need = required_draws(train_count,args.yield_rate)
    remaining = capacity-args.used
    basis = "Ledger count" if args.release_ledger else "Supplied count"
    print(f"{basis}: {train_count}/{GOAL}. Gap: {max(0, GOAL-train_count)}. "
          f"Expected draws needed: {need} at yield {args.yield_rate}. Unused designed slots: {remaining}.")
    if need > remaining:
        print(f"Additional fresh questions at up to 11 slots each: {(need-remaining+10)//11}.")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Batch 007 planning stopped: {exc}") from None
