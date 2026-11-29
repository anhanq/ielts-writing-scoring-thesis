"""Apply the locked Cambridge test to Kaggle and draw the equal-sized synthetic arm."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.student_training.lock_cambridge_test import BASE, SYN, TEST, publish, write_json
from scripts.student_training import prepare_modernbert_kaggle as k
from scripts.student_training.prepare_synthetic_train import essay_pairs, lines, read_json

PARENT = BASE / "modernbert_kaggle_v2"
ARM_A = BASE / "modernbert_kaggle_v3"
ARM_B = BASE / "synthetic_matched_v1"
SEED = 42
# The two pairs of wording variants share the same substantive question.
RESTORED_FAMILIES = {"KQ1406": "KQ0178", "KQ1412": "KQ1389"}


def verified(directory, hash_value):
    if k.digest(directory / "manifest.json") != hash_value:
        raise ValueError(f"Unrecognized release: {directory}")
    manifest = read_json(directory / "manifest.json")
    for name, checksum in manifest["files"].items():
        if k.digest(directory / name) != checksum:
            raise ValueError(f"Input changed: {directory / name}")
    return manifest


def band_counts(rows):
    return dict(sorted(Counter(r["overall"] for r in rows).items()))


def split_stats(rows):
    return dict(rows=len(rows), families=len({r["family_id"] for r in rows}), bands=band_counts(rows))


def sample_matched(pool, targets):
    # Within each band use proportional quotas for the label source, rounded by largest remainder.
    # Across the quotas prefer the least-represented prompt. Use a seeded order to break ties.
    rng = random.Random(SEED)
    cells = defaultdict(list)
    for r in sorted(pool, key=lambda r: r["id"]):
        cells[r["overall"], r["numerical_label_source"]].append(r)
    selected, question_counts = [], Counter()
    for band, target in sorted(targets.items()):
        sources = sorted(src for b, src in cells if b == band)
        capacity = sum(len(cells[band, src]) for src in sources)
        if target > capacity:
            raise ValueError(f"Band {band} has {capacity} candidates for {target} places.")
        quota, remainder = {}, {}
        for src in sources:
            quota[src], remainder[src] = divmod(target * len(cells[band, src]), capacity)
        for src in sorted(sources, key=lambda s: (-remainder[s], s))[:target-sum(quota.values())]:
            quota[src] += 1
        for src in sources:
            candidates = cells[band, src]
            rng.shuffle(candidates)
            for _ in range(quota[src]):
                chosen = min(candidates, key=lambda r: question_counts[r["question_id"]])
                candidates.remove(chosen)
                selected.append(chosen)
                question_counts[chosen["question_id"]] += 1
    return sorted(selected, key=lambda r: r["id"])


def question_types():
    types = {}
    def add(q, t):
        types[k.normalize_prompt(q)] = "two_part_question" if t == "two_part" else t
    for r in read_json(ROOT / "data/external_prompts/snapshot_v1/prompt_metadata_final_v1.json")["records"]:
        add(r["prompt_text"], r["question_type"])
    for r in k.rows(ROOT / "data/external_prompts/intake_20261123.csv"):
        add(r["question"], r["question_type"])
    for num in range(1, 8):
        folder = ROOT / "experiments/mass_generation" / ("v2" if num == 1 else "v3") / f"batch_{num:03}"
        if num == 7:
            folder = folder / "waves/wave_001"
        plan = read_json(folder / "plan_PRIVATE.json")
        for r in plan["jobs" if num == 1 else "questions"]:
            add(r["question"], r.get("question_type") or r["type"])
    return types


def composition(rows, types):
    return dict(**split_stats(rows), questions=len({r["question_id"] for r in rows}),
                question_types=Counter(types[k.normalize_prompt(r["prompt"])] for r in rows),
                label_sources=Counter(r["numerical_label_source"] for r in rows),
                generator_combinations=Counter(" / ".join(sorted(r["generator_models"])) for r in rows))


def build(source, stage_a, stage_b):
    test_manifest = verified(TEST, "6dfffa018749fcdb420f24035025d271da3cb12cd5f30aad2eeced96874f3c06")
    parent = verified(PARENT, "a1a84e1577b3025f6484b9cc52e6fe5f820a5c5b8ac75b9d951269fa67650d30")
    verified(SYN, "5204c98b092ed0723442b338732d9856700589563754940dd48e00d4e96592b0")
    if k.digest(source) != parent["source_sha256"] or k.digest(PARENT/"dev.jsonl") != k.digest(SYN/"dev.jsonl"):
        raise ValueError("Unexpected Kaggle source or shared development split.")
    test, dev = lines(TEST/"inputs_PRIVATE.jsonl"), lines(PARENT/"dev.jsonl")
    protected_ids = set(test_manifest["ids"])
    raw, ledger = k.rows(source), lines(PARENT/"row_audit.jsonl")
    previous, pool = lines(PARENT/"train.jsonl"), lines(SYN/"train.jsonl")
    review, restored = [], []
    for r in ledger:
        if r["decision"] != "equivalent_cambridge_question":
            continue
        overlap = sorted(protected_ids.intersection(r["equivalent_cambridge_ids"]))
        src_id, qid = r["source_row"], r["question_id"]
        item = raw[src_id-1]
        essay_id = f"K{src_id:04}"
        decision = "equivalent_test_question" if overlap else "train"
        if not overlap:
            restored.append(dict(id=essay_id, prompt=k.question(item["Question"]), essay=item["Essay"].strip(),
                                 overall=float(item["Overall"]), question_id=qid,
                                 family_id=RESTORED_FAMILIES.get(qid, qid)))
        review.append(dict(id=essay_id, question_id=qid, prompt=k.question(item["Question"]),
                           reserve_equivalents=r["equivalent_cambridge_ids"], locked_test_equivalents=overlap,
                           equivalent_shared_dev_ids=[], decision=decision))
        r.update(v2_decision=r["decision"], decision=decision, locked_test_equivalents=overlap)
    if len(review) != 59 or len({r["question_id"] for r in review}) != 19:
        raise ValueError("Unexpected set of prompt pairs to review.")
    train = sorted(previous + restored, key=lambda r: r["id"])
    target = band_counts(train)
    matched = sample_matched(pool, target)
    if band_counts(matched) != target or len({r["id"] for r in matched}) != len(train):
        raise ValueError("The matched arm does not meet the Kaggle quotas.")
    for group in (train, pool):
        if len({r["id"] for r in group}) != len(group):
            raise ValueError("Duplicate training IDs.")
        if ({k.normalize_prompt(r["prompt"]) for r in group} &
                {k.normalize_prompt(r["prompt"]) for r in dev + test}):
            raise ValueError("Protected question appears in training.")
    if {r["family_id"] for r in train} & {r["family_id"] for r in dev}:
        raise ValueError("Kaggle family spans training and development.")
    if (essay_pairs(restored, dev, previous, [], [])
            or essay_pairs(test, [], train + dev + pool, [], [])):
        raise ValueError("Review potentially overlapping essays before publishing.")
    qlog = {r["question_id"]: r for r in lines(SYN/"question_family_audit_PRIVATE.jsonl")}
    for q in {r["question_id"] for r in pool}:
        if qlog[q]["shared_dev"]["same_family"] or protected_ids.intersection(qlog[q]["cambridge_reserve"]["same_family"]):
            raise ValueError(f"Protected question family in synthetic pool: {q}")
    arms = dict(kaggle=len(train), matched_synthetic=len(matched), full_synthetic=len(pool),
                shared_dev=len(dev), cambridge_test=len(test))
    common = dict(date="2026-11-25", training_arms=arms, test_release=TEST.name,
                  test_manifest_sha256=k.digest(TEST/"manifest.json"))
    k.write_jsonl(stage_a/"train.jsonl", train)
    k.write_jsonl(stage_a/"row_audit.jsonl", ledger)
    k.write_jsonl(stage_a/"review_59_PRIVATE.jsonl", review)
    shutil.copyfile(PARENT/"dev.jsonl", stage_a/"dev.jsonl")
    manifest_a = dict(**common, version=ARM_A.name, source=parent["source"], source_sha256=k.digest(source),
                      parent_release=PARENT.name, parent_manifest_sha256=k.digest(PARENT/"manifest.json"),
                      review=dict(previous_train=len(previous), reviewed=len(review), restored=len(restored),
                                  excluded=len(review)-len(restored), additional_essay_overlap_flags=0,
                                  review_file_sha256=k.digest(stage_a/"review_59_PRIVATE.jsonl")),
                      dispositions=Counter(r["decision"].split("_of_")[0] for r in ledger),
                      splits=dict(train=split_stats(train), dev=split_stats(dev)),
                      files={n:k.digest(stage_a/n) for n in ("train.jsonl","dev.jsonl","row_audit.jsonl")})
    write_json(stage_a/"manifest.json", manifest_a)
    k.package(stage_a)
    (stage_a/"modernbert_kaggle_colab.zip").rename(stage_a/"modernbert_kaggle_v3_colab.zip")
    k.write_jsonl(stage_b/"train.jsonl", matched)
    shutil.copyfile(PARENT/"dev.jsonl", stage_b/"dev.jsonl")
    types = question_types()
    write_json(stage_b/"manifest.json", dict(**common, version=ARM_B.name, source_release=SYN.name,
        source_train_sha256=k.digest(SYN/"train.jsonl"), kaggle_train_sha256=k.digest(stage_a/"train.jsonl"),
        seed=SEED, selection="Exact overall-band counts, proportional label-source quotas within band, least-represented prompts, seeded tie breaks.",
        splits=dict(train=composition(matched, types), dev=split_stats(dev)), full_pool=composition(pool, types),
        files={n:k.digest(stage_b/n) for n in ("train.jsonl", "dev.jsonl")}))
    return arms


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(dir=BASE) as tmp:
        a, b = Path(tmp)/ARM_A.name, Path(tmp)/ARM_B.name
        a.mkdir()
        b.mkdir()
        sizes = build(args.source, a, b)
        publish(a, ARM_A)
        publish(b, ARM_B)
    print(sizes)
