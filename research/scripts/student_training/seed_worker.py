"""Portable GPU worker. Use the private per-model handoff produced by seed_stability."""
import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SIZES = {"A": 541, "B": 541, "C": 1245}


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check_result(record, model, arm, seed, cfg, ids):
    if (record["model"], record["arm"], record["seed"]) != (model, arm, seed):
        raise ValueError("Result identity mismatch")
    if record["config"] != dict(cfg, seed=seed):
        raise ValueError("Training configuration differs from seed 42")
    scores = record["dev_epochs"]
    steps = math.ceil(SIZES[arm]/16)
    # The original FP16 D1 trainer skips an optimizer step when GradScaler detects overflow.
    def valid_updates(count):
        return type(count) is int and 1 <= count <= steps and (model == "d1" or count == steps)

    if len(scores) != 3 or any(r["n"] != 88 or r["epoch"] != i or not math.isfinite(r["mae"])
                               or not valid_updates(r["optimizer_updates"])
                               for i, r in enumerate(scores, 1)):
        raise ValueError("Incomplete development history")
    best = record["best"]
    if best["epochs_completed"] != 3 or (best["dev_mae"], best["checkpoint"]) != min(
            (r["mae"], f"epoch_{r['epoch']:03d}") for r in scores):
        raise ValueError("Selection must use the earliest epoch with minimum development MAE")
    predictions = record["predictions"]
    if [r["id"] for r in predictions] != ids or len(ids) != 52 or len(set(ids)) != 52:
        raise ValueError("Unexpected blind prediction IDs")
    if any(not math.isfinite(r["predicted"]) for r in predictions):
        raise ValueError("Nonfinite Cambridge prediction")
    return [r["predicted"] for r in predictions]


def check_package():
    manifest = read(HERE / "package_hashes.json")
    for name, digest in manifest.items():
        if sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed handoff file: {name}")


def environment(cfg, model):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU")
    installed = {p: version(p) for p in ("transformers", "gliclass", "accelerate", "peft") if p in cfg}
    installed["torch"] = str(torch.__version__)
    mismatch = {k: (v, cfg[k]) for k, v in installed.items() if v != cfg[k]}
    if mismatch:
        raise RuntimeError(f"Runtime differs from seed 42 (installed, expected): {mismatch}")
    bf16 = model != "d1" and torch.cuda.is_bf16_supported()
    if cfg["precision"] != ("torch.bfloat16" if bf16 else "torch.float16"):
        raise RuntimeError(f"Select a GPU supporting the recorded precision {cfg['precision']}")
    return {"gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda, "packages": installed}


@contextmanager
def run_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".seed.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def execute(model, arm, seed, spec, output, ids):
    cfg = spec["configs"][arm]
    relative = Path(model) / f"seed_{seed:03d}"
    dest = output / "returns" / relative / f"{arm}.json"
    base = output / "checkpoints" / relative / arm
    with run_lock(base):
        if dest.exists():
            check_result(read(dest), model, arm, seed, cfg, ids)
            print(f"Already complete: {model} {arm} {seed}", flush=True)
            return
        env = environment(cfg, model)
        driver = {"d1": "train_d1_overall.py", "qwen35": "qwen35_student.py"}.get(model, "colab_students.py")
        args = ["--data", str(HERE / arm), "--mode", "full", "--output", str(base), "--seed", str(seed)]
        if model != "d1":
            args += ["--student", "qwen35_4b" if model == "qwen35" else model, "--epochs", "3",
                     "--max-length", str(cfg["max_length"]), "--batch-size", str(cfg["batch_size"]),
                     "--accumulation", str(cfg["accumulation"]), "--lr", str(cfg["learning_rate"])]
        for action in ("train", "verify", "predict"):
            extra = ["--inputs", str(HERE / "cambridge_inputs.jsonl")] if action == "predict" else []
            subprocess.run([sys.executable, "-u", str(HERE / driver), action, *args, *extra], check=True)
        full = base / "full"
        record = {"model": model, "arm": arm, "seed": seed, "environment": env,
                  "config": read(full / "config_run.json"), "best": read(full / "best.json"),
                  "dev_epochs": [read(full / f"epoch_{i:03d}/dev_metrics.json") for i in (1, 2, 3)],
                  "predictions": rows(full / "cambridge_predictions.jsonl")}
        check_result(record, model, arm, seed, cfg, ids)
        dest.parent.mkdir(parents=True, exist_ok=True)
        temporary = dest.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, allow_nan=False) + "\n")
        os.replace(temporary, dest)
        print(f"Return {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run"))
    parser.add_argument("--output", type=Path, default=Path("seed_runs"))
    parser.add_argument("--arms", nargs="+", choices=SIZES, default=list(SIZES))
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    check_package()
    spec = read(HERE / "design.json")
    model = spec["model"]
    seeds = args.seeds or spec["new_seeds"]
    if not set(seeds) <= set(spec["new_seeds"]) or len(set(seeds)) != len(seeds) or len(set(args.arms)) != len(args.arms):
        parser.error("Choose distinct planned seeds and arms. Seed 42 has already been evaluated.")
    ids = [r["id"] for r in rows(HERE / "cambridge_inputs.jsonl")]
    for seed in seeds:
        for arm in args.arms:
            print(f"{model} seed {seed} arm {arm}", flush=True)
            if args.action == "run":
                execute(model, arm, seed, spec, args.output.resolve(), ids)


if __name__ == "__main__":
    main()
