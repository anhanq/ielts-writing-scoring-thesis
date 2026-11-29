"""Verify the published Colab bundles or package the locked datasets with current training code."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "experiments/student_training"
NOTEBOOKS = ROOT / "notebooks/student_training"
DIRECT_ZIP = NOTEBOOKS / "ielts_student_training_colab.zip"
DIRECT_HASH = "4f52e99be572b61637d7be400ba41722378e4d19ecfe64b0ed9413494b9e5297"
# These are the fingerprints embedded in the released Colab notebooks.
PUBLISHED = {
    DIRECT_ZIP.name: DIRECT_HASH,
    "ielts_trait_overall_bc_colab.zip": "2c34beafa0a040d99489ff11656f5b97f1e6d13ac4a5f7676e97a081a3915dd0",
    "d1_2b_t4_colab.zip": "d56cca1c1703ac4e06d8e1e75f1c930cad8112c526a475b4f67717122d4280e5",
    "d1_2b_c_bands_from_b_t4.zip": "b1e6d7b4a915b9d91065072d530e4e3b9e0efadf89befea409dbedd7f9f58722",
}
ARMS = {"A": "modernbert_kaggle_v3", "B": "synthetic_matched_v1", "C": "synthetic_release_v2"}
FIELDS = ("id", "family_id", "prompt", "essay", "overall")
STUDENTS = ("modernbert", "gliclass")
TRAITS = ("TR", "CC", "LR", "GRA")


def read_release(directory, filename):
    manifest = json.loads((directory / "manifest.json").read_text())
    data = (directory / filename).read_bytes()
    digest = sha256(data).hexdigest()
    if digest != manifest["files"][filename]:
        raise ValueError(f"Release checksum mismatch for {directory / filename}")
    return [json.loads(line) for line in data.splitlines() if line], digest


def jsonlines(rows, fields):
    return "".join(json.dumps({k: r[k] for k in fields}, ensure_ascii=False) + "\n" for r in rows).encode()


def write_bundle(output, contents):
    """Publish a complete ZIP with stable entry order, timestamps and compression."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        temporary = Path(staging) / output.name
        with ZipFile(temporary, "w") as archive:
            for name, data in sorted(contents.items()):
                archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
        digest = sha256(temporary.read_bytes()).hexdigest()
        published_digest = PUBLISHED.get(output.name)
        if published_digest and output.parent.resolve() == NOTEBOOKS.resolve() and digest != published_digest:
            raise ValueError(f"{output.name} differs from the notebook's published checksum. "
                             "Use --output-dir with a separate directory for current training code.")
        temporary.replace(output)
    return digest


def verify_published():
    for name, expected in PUBLISHED.items():
        if sha256((NOTEBOOKS / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Published bundle differs from the notebook's checksum: {name}")
        print(f"OK  {name}")


def build_overall(output_dir=NOTEBOOKS):
    contents = {}
    dev_rows, dev_source_hash = read_release(DATA / ARMS["A"], "dev.jsonl")
    dev = jsonlines(dev_rows, FIELDS)
    arm_bands = {}
    for arm, folder in ARMS.items():
        rows, source_hash = read_release(DATA / folder, "train.jsonl")
        _, other_dev_hash = read_release(DATA / folder, "dev.jsonl")
        if other_dev_hash != dev_source_hash:
            raise ValueError("Development sets differ across arms.")
        train = jsonlines(rows, FIELDS)
        arm_bands[arm] = Counter(row["overall"] for row in rows)
        manifest = {"source_release": folder, "source_train_sha256": source_hash,
                    "source_dev_sha256": dev_source_hash,
                    "splits": {"train": {"rows": len(rows)}, "dev": {"rows": len(dev_rows)}},
                    "files": {"train.jsonl": sha256(train).hexdigest(), "dev.jsonl": sha256(dev).hexdigest()}}
        contents[f"{arm}/train.jsonl"] = train
        contents[f"{arm}/dev.jsonl"] = dev
        contents[f"{arm}/manifest.json"] = json.dumps(manifest, indent=2).encode()
    if arm_bands["A"] != arm_bands["B"] or [sum(v.values()) for v in arm_bands.values()] != [541, 541, 1245]:
        raise ValueError("The bundle must match the locked three-arm design.")
    folder = DATA / "cambridge_test_v1"
    inputs, _ = read_release(folder, "inputs_PRIVATE.jsonl")
    if len(dev_rows) != 88 or len(inputs) != 52 or any(set(r) != {"id", "prompt", "essay"} for r in inputs):
        raise ValueError("Unexpected evaluation split.")
    contents["cambridge_inputs.jsonl"] = (folder / "inputs_PRIVATE.jsonl").read_bytes()
    for script in ("colab_students.py", "train_modernbert_overall.py"):
        contents[script] = (HERE / script).read_bytes()
    output = output_dir / DIRECT_ZIP.name
    print(output.name, write_bundle(output, contents))


def build_d1(output_dir=NOTEBOOKS):
    base = DIRECT_ZIP
    if sha256(base.read_bytes()).hexdigest() != DIRECT_HASH:
        raise ValueError("The three-arm release has changed.")
    with ZipFile(base) as archive:
        payload = {name: archive.read(name) for name in archive.namelist() if not name.endswith(".py")}
    for name in ("colab_students.py", "train_modernbert_overall.py", "train_d1_overall.py", "d1_token_lengths.json"):
        payload[name] = (HERE / name).read_bytes()
    lengths = json.loads(payload["d1_token_lengths.json"])
    for name, record in lengths.items():
        rows = [json.loads(line) for line in payload[name].splitlines()]
        if (len(rows) != record["rows"] or record["longest_id"] not in {r["id"] for r in rows}
                or record["max_pair_tokens"] > 1152 or record["truncated_rows"]):
            raise ValueError(f"Length audit does not match {name}")
    target = output_dir / "d1_2b_t4_colab.zip"
    print(write_bundle(target, payload), target)


def build_traits(output_dir=NOTEBOOKS):
    contents = {}
    if sha256(DIRECT_ZIP.read_bytes()).hexdigest() != DIRECT_HASH:
        raise ValueError("The reference student bundle changed.")
    with ZipFile(DIRECT_ZIP) as previous:
        for arm, count in (("B", 541), ("C", 1245)):
            folder = DATA / ARMS[arm]
            rows, source_sha = read_release(folder, "train.jsonl")
            if len(rows) != count or jsonlines(rows, FIELDS) != previous.read(f"{arm}/train.jsonl"):
                raise ValueError(f"Arm {arm} differs from the direct experiment.")
            for row in rows:
                scores = row["scores"]
                if set(scores) != set(TRAITS) or any(v not in [i/2 for i in range(4,19)] for v in scores.values()):
                    raise ValueError(f"Invalid criterion labels on {row['id']}")
                raw = sum(scores.values())/4
                if raw != row["mean_raw"] or int(raw*2 + .5)/2 != row["overall"]:
                    raise ValueError(f"Criterion mean differs from the achieved label on {row['id']}")
            train = jsonlines(rows, FIELDS + ("scores",))
            dev = previous.read(f"{arm}/dev.jsonl")
            manifest = json.loads(previous.read(f"{arm}/manifest.json"))
            manifest.update(supervision=list(TRAITS), source_train_sha256=source_sha)
            manifest["files"]["train.jsonl"] = sha256(train).hexdigest()
            contents.update({f"{arm}/train.jsonl": train, f"{arm}/dev.jsonl": dev,
                             f"{arm}/manifest.json": json.dumps(manifest, indent=2).encode()})
        contents["cambridge_inputs.jsonl"] = previous.read("cambridge_inputs.jsonl")
    if contents["B/dev.jsonl"] != contents["C/dev.jsonl"]:
        raise ValueError("Expected the same development set.")
    paired = DATA / "locked_student_evaluation_v1/paired_predictions_PRIVATE.jsonl"
    metrics = json.loads((paired.parent / "metrics.json").read_text())
    if sha256(paired.read_bytes()).hexdigest() != metrics["paired_predictions_sha256"]:
        raise ValueError("The historical prediction fingerprint changed.")
    frozen = []
    for line in paired.read_bytes().splitlines():
        r = json.loads(line)
        if r["split"] == "cambridge":
            frozen.append({"id": r["id"], "question_group": r["question_group"],
                           "direct": {f"{s}_{a}": r["predictions"][f"{s}_{a}"] for s in STUDENTS for a in "BC"}})
    ids = {json.loads(line)["id"] for line in contents["cambridge_inputs.jsonl"].splitlines()}
    if len(frozen) != 52 or {r["id"] for r in frozen} != ids or len({r["question_group"] for r in frozen}) != 52:
        raise ValueError("Expected 52 distinct Cambridge essays and questions.")
    contents["direct_cambridge.jsonl"] = jsonlines(frozen, ("id", "question_group", "direct"))
    for name in ("train_modernbert_overall.py", "colab_students.py", "train_trait_overall.py", "compare_trait_overall.py"):
        contents[name] = (HERE / name).read_bytes()
    output = output_dir / "ielts_trait_overall_bc_colab.zip"
    print(write_bundle(output, contents), output)


def main(argv=None, *, default_dir=None):
    from scripts.student_training.package_d1_band_matched import build as build_resampled_d1

    builders = {"overall": build_overall, "traits": build_traits,
                "d1": build_d1, "d1-resampled": build_resampled_d1}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", choices=["verify", *builders])
    parser.add_argument("--output-dir", type=Path, help="Destination for rebuilt files")
    args = parser.parse_args(argv)
    if args.bundle == "verify" and args.output_dir is not None:
        parser.error("verify checks the published bundles in notebooks/student_training")
    try:
        if args.bundle == "verify":
            verify_published()
        else:
            builders[args.bundle](args.output_dir or default_dir or ROOT / "output/student_training/bundles")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
