"""Run the locked Qwen IELTS study on one GPU and package the blind predictions."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
ARMS = {"A": 541, "B": 541, "C": 1245}
BASE = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
BLIND_HASH = "10977552400cd55daa159981b7848ecf8f7bfa3abd44974e8a1603fb72508443"
BANDS = [2.0 + 0.5 * i for i in range(15)]
# Counted with the pinned Qwen tokenizer and study prompt on each frozen train split.
TOKENS_PER_EPOCH = {"A": 300525, "B": 285322, "C": 608366}


def read_json(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_dir(arm):
    return RESULTS / "qwen35_4b" / f"arm_{arm}_seed42"


def blind_ids():
    path = DATA / "cambridge_inputs.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != BLIND_HASH:
        raise ValueError("The Cambridge inputs differ from the locked release.")
    records = rows(path)
    ids = [r["id"] for r in records]
    if len(set(ids)) != 52 or len(ids) != 52 or any(set(r) != {"id", "prompt", "essay"} for r in records):
        raise ValueError("Expected 52 blind essays.")
    return ids


def hardware():
    from importlib.metadata import version
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("This run needs one visible CUDA GPU with native BF16. Check the GPU allocation.")
    p = torch.cuda.get_device_properties(0)
    x = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16)
    if (x @ x)[0, 0].item() != 16:
        raise RuntimeError("CUDA BF16 arithmetic failed.")
    return {"gpu": p.name, "vram_gib": round(p.total_memory / 2**30, 2),
            "python": platform.python_version(), "cuda": torch.version.cuda,
            "versions": {name: version(name) for name in ("torch", "transformers", "peft", "accelerate")}}


def run_command(action, arm, mode, log, *extra):
    command = [sys.executable, "-u", str(ROOT / "qwen35_student.py"), action,
               "--student", "qwen35_4b", "--data", str(DATA / arm),
               "--output", str(run_dir(arm)), "--mode", mode, *extra]
    start = time.monotonic()
    with log.open("a") as stream:
        stamp = datetime.now(timezone.utc).isoformat()
        print(f"\n{stamp} {action} arm {arm} ({mode})", file=stream, flush=True)
        print(f"{action} arm {arm} ({mode})", flush=True)
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace") as child:
            for line in child.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
            status = child.wait()
        print(f"Exit {status} after {time.monotonic()-start:.1f} seconds", file=stream)
    if status:
        raise RuntimeError(f"{action} failed for arm {arm}. See {log}")


def check_run(arm, mode):
    directory = run_dir(arm) / mode
    config = read_json(directory / "config_run.json")
    manifest = read_json(DATA / arm / "manifest.json")
    smoke = mode == "smoke"
    epochs, dev_n = (1, 8) if smoke else (3, 88)
    expected = {"base": BASE, "revision": REVISION, "epochs": epochs, "seed": 42, "mode": mode,
                "precision": "torch.bfloat16", "max_length": 896, "learning_rate": 1e-4,
                "batch_size": 1, "accumulation": 4 if smoke else 16, "lora_rank": 8,
                "train_file": manifest["files"]["train.jsonl"], "dev_file": manifest["files"]["dev.jsonl"]}
    if any(config[k] != v for k, v in expected.items()):
        raise ValueError(f"Unexpected training configuration or dataset for arm {arm}.")
    best = read_json(directory / "best.json")
    scores = []
    for i in range(1, epochs + 1):
        epoch = directory / f"epoch_{i:03d}"
        metrics = read_json(epoch / "dev_metrics.json")
        expected_updates = 4 if smoke else math.ceil(ARMS[arm] / 16)
        dev = rows(epoch / "dev_predictions.jsonl")
        valid_mae = math.isclose(sum(abs(r["overall"] - r["predicted"]) for r in dev) / dev_n,
                                 metrics["mae"], abs_tol=1e-6)
        if (len(dev) != dev_n or metrics["n"] != dev_n or metrics["epoch"] != i or
                metrics["optimizer_updates"] != expected_updates or not valid_mae):
            raise ValueError(f"Incomplete epoch or inconsistent metrics in {epoch}.")
        scores.append((metrics["mae"], epoch.name))
    if best["epochs_completed"] != epochs or (best["dev_mae"], best["checkpoint"]) != min(scores):
        raise ValueError(f"Dev checkpoint selection differs for arm {arm}.")
    chosen = directory / best["checkpoint"]
    if not (chosen / "adapter_model.safetensors").stat().st_size or not (chosen / "adapter_config.json").is_file():
        raise ValueError(f"Incomplete selected adapter in {chosen}.")
    return chosen


def check_predictions(path):
    records = rows(path)
    if [r["id"] for r in records] != blind_ids():
        raise ValueError(f"Unexpected Cambridge IDs in {path}.")
    for r in records:
        probs = r["band_probabilities"]
        if set(probs) != {str(b) for b in BANDS}:
            raise ValueError(f"Missing band probabilities for {r['id']}.")
        values = [probs[str(b)] for b in BANDS]
        mean = sum(p*b for p,b in zip(values, BANDS))
        if not (all(0 <= p <= 1 for p in values) and abs(sum(values)-1) < 1e-5
                and abs(mean-r["predicted"]) < 1e-5 and r["rounded"] == math.floor(2*mean+0.5)/2):
            raise ValueError(f"Invalid predicted score for {r['id']}.")


def print_time_estimate(log):
    rates = re.findall(r"Training throughput: ([\d.]+) input tokens/s", log.read_text())
    if rates and float(rates[-1]) > 0:
        speed = float(rates[-1])
        minutes = {arm: 3 * tokens / speed / 60 for arm, tokens in TOKENS_PER_EPOCH.items()}
        parts = ", ".join(f"{arm} {value:.0f} min" for arm, value in minutes.items())
        print(f"At {speed:g} training tokens/s: {parts}; total {sum(minutes.values()):.0f} min "
              "for training alone. Allow extra time for setup, dev, checkpoints and blind predictions.")


def train(arm, mode):
    env = hardware()
    print(json.dumps(env), flush=True)
    directory = run_dir(arm) / mode
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (directory / "environment.jsonl").open("a") as history:
            print(json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(), **env}), file=history)
        log = directory / "console.log"
        run_command("train", arm, mode, log, "--epochs", "3", "--seed", "42", "--lr", "0.0001",
                    "--batch-size", "1", "--accumulation", "4" if mode == "smoke" else "16",
                    "--max-length", "896")
        check_run(arm, mode)
        run_command("verify", arm, mode, log)
        print_time_estimate(log)
        if mode == "smoke":
            print("SMOKE PASSED", flush=True)
            return
        target = directory / "cambridge_predictions.jsonl"
        if not target.exists():
            run_command("predict", arm, mode, log, "--inputs", str(DATA / "cambridge_inputs.jsonl"))
        check_predictions(target)
        print(f"Arm {arm} complete: 52 blind predictions.", flush=True)


def pack():
    files = []
    for arm in ARMS:
        chosen = check_run(arm, "full")
        directory = chosen.parent
        check_predictions(directory / "cambridge_predictions.jsonl")
        files.extend(directory / name for name in ("config_run.json", "best.json", "token_counts.json",
                     "constant_baseline_dev.json", "cambridge_predictions.jsonl", "environment.jsonl", "console.log"))
        for i in range(1, 4):
            epoch = directory / f"epoch_{i:03d}"
            files.extend(epoch / name for name in ("dev_metrics.json", "dev_predictions.jsonl"))
        files.extend(chosen / name for name in ("adapter_config.json", "adapter_model.safetensors"))
    target = ROOT / "qwen35_h200_results.zip"
    with tempfile.NamedTemporaryFile(dir=ROOT, delete=False, suffix=".partial") as handle:
        tmp = Path(handle.name)
    try:
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.relative_to(RESULTS))
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Return {target.name} to the study owner (three adapters and 3 × 52 blind predictions).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("smoke", help="Train and reload a small arm A checkpoint.")
    full = commands.add_parser("full", help="Train, verify and predict. An interrupted epoch is repeated.")
    full.add_argument("arm", nargs="?", choices=[*ARMS, "all"], default="all")
    commands.add_parser("pack", help="Validate all arms and prepare the return ZIP. Runs on CPU.")
    args = parser.parse_args()
    blind_ids()
    if args.command == "pack":
        pack()
    elif args.command == "smoke":
        train("A", "smoke")
    else:
        for arm in (ARMS if args.arm == "all" else [args.arm]):
            train(arm, "full")


if __name__ == "__main__":
    main()
