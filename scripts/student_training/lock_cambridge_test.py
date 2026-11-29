"""Lock every eligible scored Cambridge candidate before allocating training essays."""
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.student_training import prepare_modernbert_kaggle as k
from scripts.student_training.prepare_synthetic_train import SEED, essay_pairs, lines, read_json

BASE = k.DATA.parent
SYN = BASE / "synthetic_release_v2"
TEST = BASE / "cambridge_test_v1"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def publish(stage, destination):
    """Install a complete new release; allow identical rebuilds."""
    if destination.exists():
        for p in stage.iterdir():
            if not (destination / p.name).is_file() or k.digest(p) != k.digest(destination / p.name):
                raise ValueError(f"Frozen file differs: {destination / p.name}")
    else:
        stage.rename(destination)


def lock(stage):
    corpus = k.CAMBRIDGE
    guard_file = SYN / "evaluation_guard_PRIVATE.json"
    dev_path = SYN / "dev.jsonl"
    for path, expected in (
        (corpus, "8aac82f05043449369185578afd92b9312a028e6d54d1edc49def55011612096"),
        (guard_file, "02d30f70439049fd4399df5126eadc37ce3fd3bcc74bd443de99721cb386a4e1"),
        (dev_path, "adc0415cc76ae374a9ec9a3b4245e5b29c48e377d090a1416365d02360cf1f33"),
        (SEED, read_json(BASE / "synthetic_release_v1/manifest.json")["inputs"][str(SEED.relative_to(ROOT))]),
    ):
        if k.digest(path) != expected:
            raise ValueError(f"Input differs: {path}")
    guard = read_json(guard_file)
    audit, examples, labels = [], [], []
    for r in k.rows(corpus):
        i = r["prompt_id"]
        family = guard["cambridge_guard_details"][i]
        if not r["essay"].strip():
            reason = "no_essay"
        elif r["answer_type"].strip() != "candidate_answer" or not r["band_numeric"].strip():
            reason = "no_numeric_candidate_score"
        elif family["shared_dev"]["same_family"]:
            reason = "shared_dev_question"
        elif family["seed"]["same_family"]:
            reason = "seed_question"
        else:
            reason = "test"
            band = float(r["band_numeric"])
            if not r["prompt"].strip() or not 0 <= band <= 9 or band * 2 != int(band * 2):
                raise ValueError(f"Incomplete or invalid evaluation record: {i}")
            examples.append(dict(id=i, prompt=r["prompt"], essay=r["essay"]))
            labels.append(dict(id=i, overall=band))
        audit.append(dict(id=i, answer_type=r["answer_type"].strip(), decision=reason,
                          same_seed_questions=family["seed"]["same_family"],
                          same_dev_questions=family["shared_dev"]["same_family"]))
    ids = [r["id"] for r in examples]
    if len(set(ids)) != len(ids) or sorted(ids) != guard["cambridge_numeric_candidate_ids_after_dev_and_seed_guards"]:
        raise ValueError("Test membership differs from the recorded eligibility screen.")
    if essay_pairs(examples, lines(dev_path), [], [], k.rows(SEED)):
        raise ValueError("Overlapping evaluation or seed essays need review.")
    k.write_jsonl(stage / "inputs_PRIVATE.jsonl", examples)
    k.write_jsonl(stage / "overall_labels_PRIVATE.jsonl", labels)
    k.write_jsonl(stage / "eligibility_audit.jsonl", audit)
    manifest = dict(version=TEST.name, date="2026-11-25", ids=ids, count=len(ids),
                    inclusion="All scored candidate scripts with a response and no equivalent dev or seed prompt.",
                    target="Source-recorded Task 2 overall band", band_counts=dict(sorted(Counter(r["overall"] for r in labels).items())),
                    dispositions=Counter(r["decision"] for r in audit), overlap_flags=0,
                    inputs={str(p.relative_to(ROOT)): k.digest(p) for p in (corpus, guard_file, dev_path, SEED)},
                    files={p.name:k.digest(p) for p in sorted(stage.iterdir())})
    write_json(stage / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    with TemporaryDirectory(dir=BASE) as tmp:
        stage = Path(tmp) / TEST.name
        stage.mkdir()
        manifest = lock(stage)
        publish(stage, TEST)
    print(manifest["count"], manifest["dispositions"], k.digest(TEST / "manifest.json"))
