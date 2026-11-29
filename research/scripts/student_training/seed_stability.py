"""Prepare private multi-seed handoffs and summarize the completed A/B/C replicates."""
import argparse
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from scripts.shared import file_io as io
from scripts.student_training.defence_metrics import INPUT_SHA, ROOT, OUTPUT, STUDY, cambridge, metrics, read_jsonl, sha
from scripts.student_training.seed_worker import SIZES, check_result

BASE = OUTPUT / "seed_stability"
SEEDS = {"modernbert": (42, 43, 44, 45, 46), "gliclass": (42, 43, 44, 45, 46),
         "d1": (42, 43, 44), "qwen35": (42, 43, 44)}
ARCHIVES = {
    "encoder": ("ielts_student_training_colab.zip", "4f52e99be572b61637d7be400ba41722378e4d19ecfe64b0ed9413494b9e5297"),
    "d1": ("d1_2b_t4_colab.zip", "d56cca1c1703ac4e06d8e1e75f1c930cad8112c526a475b4f67717122d4280e5"),
    "qwen35": ("qwen35_h200_handoff.zip", "b25413f4c2b382c516562c71d3e926cadf00b11499e1a346df104c7a2b3235f3")}
CODE = Path(__file__).resolve().parent


def locked(model, arm):
    if model in ("d1", "qwen35"):
        d = STUDY / f"{model}_locked_evaluation_v1"
        config = io.read_json(d / "runs" / arm / "config_run.json")
        path = d / "runs" / arm / "cambridge_predictions.jsonl"
        predictions = {r["id"]: r["predicted"] for r in read_jsonl(path)}
        if len(read_jsonl(path)) != len(predictions):
            raise ValueError(f"Repeated archived ID in {path}")
        recorded = io.read_json(d / "metrics.json")
        stats = recorded["cambridge"][arm] if model == "d1" else recorded["scores"][arm]["cambridge"]
    else:
        d = STUDY / "locked_student_evaluation_v1"
        recorded = io.read_json(d / "metrics.json")
        path = d / "paired_predictions_PRIVATE.jsonl"
        if sha(path) != recorded["paired_predictions_sha256"]:
            raise ValueError("Archived encoder predictions changed")
        name = f"{model}_{arm}"
        config = recorded["provenance"][name]["config"]
        holdout = [r for r in read_jsonl(path) if r["split"] == "cambridge"]
        predictions = {r["id"]: r["predictions"][name] for r in holdout}
        if len(predictions) != len(holdout):
            raise ValueError("Repeated archived Cambridge ID")
        stats = recorded["cambridge"]["scores"][name]
    if config["seed"] != 42 or config["epochs"] != 3:
        raise ValueError("Unexpected historical run")
    return config, predictions, stats


def historical(model, arm, ids, gold):
    cfg, pred, saved = locked(model, arm)
    if set(pred) != set(ids):
        raise ValueError("Historical Cambridge IDs differ")
    res = metrics(gold, [pred[i] for i in ids])
    if any(not math.isclose(saved[k], res[k], abs_tol=1e-9) for k in ("mae", "bias", "qwk")):
        raise ValueError(f"Could not reproduce seed 42: {model} {arm}")
    return cfg, res


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode()


def prepare(model):
    configs = {arm: locked(model, arm)[0] for arm in SIZES}
    archive, digest = ARCHIVES.get(model, ARCHIVES["encoder"])
    path = ROOT / "notebooks/student_training" / archive
    if sha(path) != digest:
        raise ValueError(f"Original handoff differs: {archive}")
    qwen = model == "qwen35"
    root = "qwen35_h200/" if qwen else ""
    data = root + "data/" if qwen else ""
    with ZipFile(path) as z:
        files = {"worker.py": (CODE / "seed_worker.py").read_bytes(),
                 "cambridge_inputs.jsonl": z.read(data + "cambridge_inputs.jsonl")}
        if sha256(files["cambridge_inputs.jsonl"]).hexdigest() != INPUT_SHA:
            raise ValueError("Different Cambridge inputs")
        for arm, cfg in configs.items():
            for f in ("dev.jsonl", "train.jsonl", "manifest.json"):
                n = f"{arm}/{f}"
                files[n] = z.read(data+n)
                if f.endswith("jsonl") and sha256(files[n]).hexdigest() != cfg[f.split(".")[0]+"_file"]:
                    raise ValueError(f"Different {model} split: {n}")
        for f in ("colab_students.py", "train_modernbert_overall.py"):
            files[f] = z.read(root + f)
        if qwen:
            files["qwen35_student.py"] = z.read(root + "qwen35_student.py")
        if model == "d1":
            files["train_d1_overall.py"] = (CODE / "train_d1_overall.py").read_bytes()
            files["d1_token_lengths.json"] = z.read("d1_token_lengths.json")
        cfg = configs["A"]
        deps = [f"{p}=={cfg[p]}" for p in ("transformers", "gliclass", "peft", "accelerate") if p in cfg]
        if model == "d1":
            deps += ["accelerate==1.12.0", "pillow"]
        files["requirements.txt"] = ("\n".join(deps)+"\n").encode()
        files["design.json"] = encoded({"model": model, "new_seeds": SEEDS[model][1:], "configs": configs})
    files["package_hashes.json"] = encoded({n: sha256(b).hexdigest() for n, b in files.items()})
    buffer = BytesIO()
    with ZipFile(buffer, "w") as z:
        for n, b in sorted(files.items()):
            z.writestr(ZipInfo(f"{model}/{n}"), b, compress_type=ZIP_DEFLATED)
    dest = BASE / "handoffs" / f"{model}.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.read_bytes() != buffer.getvalue():
        raise ValueError(f"Existing package differs: archive the old handoff before replacing {dest}")
    if not dest.exists():
        temp = dest.with_suffix(".tmp")
        temp.write_bytes(buffer.getvalue())
        temp.replace(dest)
    print(f"{model}: {len(SEEDS[model][1:])*3} additional fits. {dest}")


def csv_text(records):
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return out.getvalue()


def analyze(models, folder, *, status):
    ids = [r["id"] for r in cambridge()]
    key = {r["id"]: r["overall"] for r in cambridge(key=True)}
    gold = [key[i] for i in ids]
    raw, contrasts, summaries, pending = [], [], [], []
    for model in models:
        results = {}
        for arm in SIZES:
            cfg, baseline = historical(model, arm, ids, gold)
            results[42, arm] = baseline
            for seed in SEEDS[model][1:]:
                path = folder / model / f"seed_{seed:03d}" / f"{arm}.json"
                if not path.exists():
                    pending.append(f"{model}/{seed}/{arm}")
                    continue
                pred = check_result(io.read_json(path), model, arm, seed, cfg, ids)
                results[seed, arm] = metrics(gold, pred)
        print(f"{model}: {len(results)}/{len(SEEDS[model])*3} validated, including three seed-42 fits.")
        if status or len(results) != len(SEEDS[model])*3:
            continue
        raw.extend({"model": model, "arm": arm, "seed": seed, **results[seed, arm]}
                   for seed in SEEDS[model] for arm in SIZES)
        for metric in ("mae", "qwk", "bias", "rounded_exact", "rounded_within_half"):
            for arm in SIZES:
                vals = [results[s, arm][metric] for s in SEEDS[model]]
                summaries.append({"model": model, "arm": arm, "metric": metric, "seeds": len(vals),
                                  "mean": mean(vals), "sample_sd": stdev(vals)})
        for first, second in (("A", "B"), ("B", "C"), ("A", "C")):
            for metric in ("mae", "qwk"):
                ds = [results[s, second][metric] - results[s, first][metric] for s in SEEDS[model]]
                contrasts.append({"model": model, "contrast": f"{second}-{first}", "metric": metric,
                                  "seeds": len(ds), "mean_difference": mean(ds), "sample_sd": stdev(ds),
                                  "seeds_second_better": sum(d < 0 if metric == "mae" else d > 0 for d in ds),
                                  "seed_order": " ".join(map(str, SEEDS[model])),
                                  "per_seed_differences": " ".join(f"{d:.6f}" for d in ds)})
    if status:
        return
    if pending:
        raise ValueError(f"{len(pending)} missing fits. First: {', '.join(pending[:5])}")
    dest = BASE / "reports" / "_".join(models)
    for name, data in (("per_seed", raw), ("mean_sd", summaries), ("paired_contrasts", contrasts)):
        io.atomic_write_text(dest / f"{name}.csv", csv_text(data))
    print(dest)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "status", "summarize"))
    cli.add_argument("--models", nargs="+", choices=SEEDS, default=list(SEEDS))
    cli.add_argument("--returns", type=Path, default=BASE / "returns")
    args = cli.parse_args()
    if len(set(args.models)) != len(args.models):
        cli.error("Duplicate model")
    if args.action == "prepare":
        for model in args.models:
            prepare(model)
    else:
        analyze(args.models, args.returns, status=args.action == "status")


if __name__ == "__main__":
    main()
