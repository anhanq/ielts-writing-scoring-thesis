"""Rebuild the reviewed Kaggle training arm using the original shared development split."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.student_training import prepare_modernbert_kaggle as kaggle
from scripts.student_training.prepare_synthetic_train import essay_pairs, lines

RULES = Path(__file__).with_name("kaggle_cambridge_pair_review.json")
PARENT_SHA = "cd93d32f99df43e819f3eb6496d81f2d3aaa72960bd335a24381e286d1a9efe1"
RELEASE = kaggle.DATA.with_name("modernbert_kaggle_v2")
ARCHIVE = "modernbert_kaggle_v2_colab.zip"


def build(source, stage):
    parent = kaggle.DATA
    if kaggle.digest(parent / "manifest.json") != PARENT_SHA:
        raise ValueError("The original split has changed.")
    manifest = json.loads((parent / "manifest.json").read_text())
    for path, expected in [(source, manifest["source_sha256"]),
                           (kaggle.CAMBRIDGE, manifest["reserved_source_sha256"]),
                           *((parent / name, sha) for name, sha in manifest["files"].items())]:
        if kaggle.digest(path) != expected:
            raise ValueError(f"Unexpected input file: {path}")
    raw = kaggle.rows(source)
    cam = {r["prompt_id"]: r for r in kaggle.rows(kaggle.CAMBRIDGE)}
    rules = json.loads(RULES.read_text())
    old_train, dev, audit = (lines(parent / name) for name in
                             ("train.jsonl", "dev.jsonl", "row_audit.jsonl"))
    held = [r for r in audit if r["decision"] == "reserved_question_family"]
    restored = []
    groups = defaultdict(list)
    question_ids = {}
    for record in held:
        i = record["source_row"]
        row = raw[i-1]
        prompt = kaggle.question(row["Question"])
        qid = question_ids.setdefault(kaggle.normalize_prompt(prompt), f"KQ{i:04}")
        verdicts = rules[qid]
        if set(verdicts) != set(record["reserved_prompt_ids"]):
            raise ValueError(f"Cambridge links differ for {qid}")
        matched = [key for key, (equivalent, _) in verdicts.items() if equivalent]
        record.update(previous_decision=record["decision"], question_id=qid,
                      equivalent_cambridge_ids=matched,
                      decision="equivalent_cambridge_question" if matched else "train")
        groups[qid].append(i)
        if not matched:
            # Both fuel-price questions ask for a position on the same environmental policy.
            family = "KQ0274" if qid == "KQ1323" else qid
            restored.append(dict(id=f"K{i:04}", prompt=prompt, essay=row["Essay"].strip(),
                                 overall=float(row["Overall"]), question_id=qid, family_id=family))
    if set(groups) != set(rules) or len(held) != 89:
        raise ValueError("Review coverage differs from the frozen list of 89 essays.")
    train = sorted(old_train + restored, key=lambda r: r["id"])
    if len({r["id"] for r in train}) != len(train):
        raise ValueError("Duplicate Kaggle training ID")
    for field in ("id", "family_id", "prompt", "essay"):
        clean = kaggle.normalize_prompt
        if {clean(r[field]) for r in train} & {clean(r[field]) for r in dev}:
            raise ValueError(f"Exact train/dev overlap in {field}")
    if ({kaggle.normalize_prompt(r["prompt"]) for r in train}
            & {kaggle.normalize_prompt(r["prompt"]) for r in cam.values()}):
        raise ValueError("A Cambridge question occurs verbatim in train.")
    # Reuse the synthetic audit's passage-overlap screen for restored vs. other essays,
    # including every shared dev essay and all Cambridge reference texts.
    hits = essay_pairs(restored, dev, old_train, list(cam.values()), [])
    if hits:
        raise ValueError(f"Review possible overlapping essays: {hits}")
    kaggle.write_jsonl(stage / "train.jsonl", train)
    shutil.copyfile(parent / "dev.jsonl", stage / "dev.jsonl")
    kaggle.write_jsonl(stage / "row_audit.jsonl", audit)

    report = ["# Kaggle–Cambridge prompt review", "",
              "Each entry lists the one-based Kaggle CSV data records that use the prompt. "
              "The decision uses the issue and what the writer must do to answer it. "
              "A second substantive question can change the decision even when the opening claim is shared. "
              "All listed Cambridge links were judged separately. An essay is excluded if any link is equivalent.", ""]
    for qid, ids in groups.items():
        blocked = any(equivalent for equivalent, _ in rules[qid].values())
        report.extend([f"## {qid} · {'Exclude' if blocked else 'Restore to train'}", "",
                       "Kaggle essay IDs " + ", ".join(f"K{i:04}" for i in ids) + ".", "",
                       kaggle.question(raw[ids[0]-1]["Question"]), ""])
        for cid, (equivalent, reason) in rules[qid].items():
            report.extend([f"**{cid} · {'Equivalent' if equivalent else 'Related, distinct task'}**",
                           "", cam[cid]["prompt"].strip(), "", reason, ""])
    report_file = stage / "prompt_pair_review_PRIVATE.md"
    report_file.write_text("\n".join(report), encoding="utf-8")
    manifest.update(
        version=RELEASE.name, parent_manifest_sha256=PARENT_SHA,
        dispositions=dict(Counter(r["decision"].split("_of_")[0] for r in audit)),
        review=dict(held_rows=len(held), kaggle_prompts=len(groups),
                    unique_prompt_pairs=sum(map(len, rules.values())),
                    essay_cambridge_links=sum(len(r["reserved_prompt_ids"]) for r in held),
                    restored_rows=len(restored), retained_exclusions=len(held)-len(restored),
                    dev_prompts_checked=len({r["question_id"] for r in dev}),
                    cambridge_prompts_checked=len(cam), essay_overlap_flags=len(hits),
                    rules_sha256=kaggle.digest(RULES), report_sha256=kaggle.digest(report_file)),
        training_arms=dict(kaggle=len(train), matched_synthetic_target=len(train),
                           full_synthetic_release="synthetic_release_v2"),
        files={name: kaggle.digest(stage / name) for name in manifest["files"]},
    )
    manifest["splits"]["train"] = dict(rows=len(train), families=len({r["family_id"] for r in train}),
        bands=dict(sorted(Counter(r["overall"] for r in train).items())))
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    kaggle.package(stage)
    (stage / "modernbert_kaggle_colab.zip").rename(stage / ARCHIVE)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory(dir=RELEASE.parent) as tmp:
        stage = Path(tmp)
        result = build(args.source, stage)
        RELEASE.mkdir(exist_ok=True)
        for path in stage.iterdir():
            dest = RELEASE / path.name
            if dest.exists() and kaggle.digest(dest) != kaggle.digest(path):
                raise ValueError(f"Conflicting frozen artifact: {dest}")
        for path in stage.iterdir():
            if not (RELEASE / path.name).exists():
                path.replace(RELEASE / path.name)
    print(json.dumps(result["review"], indent=2))
    print(json.dumps(result["splits"], indent=2))
