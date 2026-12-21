"""Run the fixed-step ModernBERT label-source control on the private, blind JST3 packet."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import islice
import json
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

from label_source_sampling import source_draw, source_plan


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "modernbert"))
ARM = "C_source_matched"
SEEDS = (42, 43, 44, 45, 46)
SCHEDULE = 234
WARMUP = 23
RESULT_VERSION = "modernbert_source_balance_v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def result_path(output, seed, arm):
    return output / "returns" / f"seed_{seed:03d}" / f"{arm}.json"


def identity():
    return {name: file_sha(ROOT / name) for name in (
        "modernbert_source_balance.py", "label_source_sampling.py", "label_origin_flags.json",
        "data/C/train.jsonl", "data/C/dev.jsonl", "cambridge_inputs.jsonl",
        "worker.py", "modernbert/train_modernbert_overall.py", "modernbert/design.json",
    )}


def valid_result(data, seed, arm, signature):
    if (data["protocol"], data["seed"], data["arm"], data["inputs"]) != (RESULT_VERSION, seed, arm, signature):
        raise ValueError(f"Saved output does not match this protocol: {seed}, {arm}.")
    if [record["step"] for record in data["evaluations"]] != [SCHEDULE]:
        raise ValueError("Saved output is missing a required comparison point.")
    ids = [json.loads(line)["id"] for line in (ROOT / "cambridge_inputs.jsonl").read_text().splitlines()]
    for item in data["evaluations"]:
        pred = item["cambridge_predictions"]
        if ([row["id"] for row in pred] != ids or len(ids) != 52 or
                any(not 0 <= row["predicted"] <= 9 for row in pred)):
            raise ValueError("Saved output has invalid blind predictions.")
        exposure = item["exposure"]
        if (sum(exposure["band_counts"].values()) != exposure["draws"]
                or exposure["draws"] != 3735 or exposure["gemini_draws"] != 1905):
            raise ValueError("Inconsistent exposure counts.")


def save_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    part.replace(path)


def pack(output, signature):
    count = 0
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for seed in SEEDS:
            path = result_path(output, seed, ARM)
            if path.is_file():
                valid_result(read(path), seed, ARM, signature)
                archive.writestr(path.relative_to(output / "returns").as_posix(), path.read_bytes())
                count += 1
    if count:
        output.mkdir(parents=True, exist_ok=True)
        target = output / "modernbert_source_balance_results.zip"
        part = target.with_suffix(".part")
        part.write_bytes(buffer.getvalue())
        part.replace(target)
        print(f"Packed {count} complete fit(s): {target}", flush=True)
    return count


def train(arm, seed, smoke, signature):
    import torch
    from torch.utils.data import DataLoader
    from transformers import get_linear_schedule_with_warmup
    from worker import environment
    import train_modernbert_overall as original

    configs = read(ROOT / "modernbert" / "design.json")["configs"]
    env = environment(configs["C"], "modernbert")
    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.manual_seed(seed)
    cfg = configs["C"]
    batch_size, accumulation, limit = (cfg[key] for key in ("batch_size", "accumulation", "max_length"))
    (rows_c, dev_c), _ = original.load_data(ROOT / "data/C")
    if len(rows_c) != 1245 or len(dev_c) != 88:
        raise ValueError("Unexpected frozen training or development split.")
    labels_c = [row["overall"] for row in rows_c]
    flags = read(ROOT / "label_origin_flags.json")
    flags_c = flags["gemini_by_c_row"]
    if (flags["c_train_sha256"] != signature["data/C/train.jsonl"] or len(flags_c) != len(rows_c)
            or not all(flag in (0, 1) for flag in flags_c) or sum(flags_c) != 777):
        raise ValueError("Gemini label-source flags do not match the frozen C pool.")
    origins = {row["id"]: flag for row, flag in zip(rows_c, flags_c, strict=True)}
    plan = source_plan(labels_c, flags_c)
    rows, dev_rows = rows_c, dev_c
    if smoke:
        selected = source_draw(labels_c, flags_c, plan, seed, 1)
        rows = [rows_c[index] for index in list(dict.fromkeys(selected))[:16]]
        dev_rows = dev_rows[:8]
    task = original.ModernBertRegression()
    tokenizer, model = task.load(cfg["base"], cfg["revision"], None, device)
    train_features, train_lengths = task.encode(model, tokenizer, rows, limit)
    dev_features, dev_lengths = task.encode(model, tokenizer, dev_rows, limit)
    if train_lengths["truncated_rows"] or dev_lengths["truncated_rows"]:
        raise ValueError("Unexpected input truncation.")
    collate = original.collator(tokenizer)

    def collate_train(batch):
        examples, indices = zip(*batch, strict=True)
        features, label = collate(examples)
        return features, label, indices

    train_data = [((features, row["overall"]), index)
                  for index, (features, row) in enumerate(zip(train_features, rows, strict=True))]
    dev_data = [(features, row["overall"]) for features, row in zip(dev_features, dev_rows, strict=True)]
    dev_loader = DataLoader(dev_data, batch_size=batch_size, collate_fn=collate)
    test_rows = []
    if not smoke:
        test_rows = original.read_rows(ROOT / "cambridge_inputs.jsonl")
        if len(test_rows) != 52 or any(set(row) != {"id", "prompt", "essay"} for row in test_rows):
            raise ValueError("Expected 52 blind Cambridge essays, without bands.")
        test_features, test_lengths = task.encode(model, tokenizer, test_rows, limit)
        if test_lengths["truncated_rows"]:
            raise ValueError("Blind inputs would be truncated.")
        test_loader = DataLoader([(sample, 0.0) for sample in test_features], batch_size=batch_size, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, WARMUP, SCHEDULE)
    stop = 1 if smoke else SCHEDULE
    samples = Counter()
    evaluations = []
    step, epoch = 0, 0
    started = perf_counter()
    while step < stop:
        epoch += 1
        torch.manual_seed(seed + epoch)
        sampler = None if smoke else source_draw(labels_c, flags_c, plan, seed, epoch)
        loader = DataLoader(train_data, batch_size=batch_size, shuffle=smoke, sampler=sampler,
                            generator=torch.Generator().manual_seed(seed + epoch), collate_fn=collate_train)
        stream = iter(loader)
        model.train()
        while step < stop:
            window = list(islice(stream, accumulation))
            if not window:
                break
            total = sum(len(labels) for _, labels, _ in window)
            optimizer.zero_grad(set_to_none=True)
            for inputs, labels, indices in window:
                with original.amp(device, dtype):
                    loss = task.loss_sum(model, inputs.to(device), labels.to(device)) / total
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss before step {step + 1}")
                loss.backward()
                samples.update(indices)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step += 1
            if step in ([1] if smoke else [SCHEDULE]):
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    dev_score = task.predictions(model, dev_loader, device, dtype)
                    dev_stats = original.metrics([row["overall"] for row in dev_rows],
                                                  [item["predicted"] for item in dev_score])
                    if smoke:
                        print(f"Smoke passed: {arm}, one update, dev MAE {dev_stats['mae']:.3f}", flush=True)
                        return
                    score = task.predictions(model, test_loader, device, dtype)
                bands = Counter()
                for index, count in samples.items():
                    bands[str(rows[index]["overall"])] += count
                draws = sum(samples.values())
                gemini = sum(origins[rows[index]["id"]] * count for index, count in samples.items())
                exposure = {"unique": len(samples), "draws": draws, "band_counts": dict(sorted(bands.items())),
                            "gemini_draws": gemini, "gemini_fraction": gemini / draws,
                            "mean_assigned_band": mean(float(band) for band, count in bands.items() for _ in range(count))}
                predictions = [{"id": row["id"], "predicted": item["predicted"]}
                               for row, item in zip(test_rows, score, strict=True)]
                evaluations.append({"step": step, "dev_mae": dev_stats["mae"], "dev_bias": dev_stats["bias"],
                                    "exposure": exposure, "cambridge_predictions": predictions,
                                    "dev_predictions": [{"id": row["id"], "predicted": item["predicted"]}
                                                        for row, item in zip(dev_rows, dev_score, strict=True)]})
                print(f"{arm} seed {seed}, step {step}: dev MAE {dev_stats['mae']:.3f}, "
                      f"Gemini exposure {gemini}/{draws}", flush=True)
                model.train()
        if epoch > 8:
            raise RuntimeError("Update count does not match the planned schedule.")
    if scheduler.last_epoch != SCHEDULE:
        raise RuntimeError("The scheduler did not make exactly 234 updates.")
    settings = {key: value for key, value in cfg.items() if key not in {"seed", "epochs", "mode"}}
    return {"protocol": RESULT_VERSION, "seed": seed, "arm": arm, "inputs": signature,
            "warmup_steps": WARMUP, "scheduler_steps": SCHEDULE, "environment": env,
            "settings": settings, "sampling_plan": plan, "evaluations": evaluations, "seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "pilot", "full", "pack"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new", type=int, default=0)
    args = parser.parse_args()
    if args.max_new < 0:
        parser.error("--max-new must be nonnegative")
    signature = identity()
    if args.mode == "pack":
        print(f"Local complete fits: {pack(args.out, signature)}", flush=True)
        return
    planned = range(42, 43) if args.mode in ("pilot", "smoke") else SEEDS
    new = 0
    for seed in planned:
        path = result_path(args.out, seed, ARM)
        if args.mode != "smoke" and path.exists():
            valid_result(read(path), seed, ARM, signature)
            print(f"Already complete: seed {seed}, {ARM}", flush=True)
            continue
        if args.max_new and new >= args.max_new:
            return
        guard = args.out / "locks" / f"{seed}_{ARM}_{args.mode == 'smoke'}"
        guard.parent.mkdir(parents=True, exist_ok=True)
        try:
            guard.mkdir()
        except FileExistsError:
            raise RuntimeError(f"Run locked; check for another active session before renaming {guard}") from None
        try:
            record = train(ARM, seed, args.mode == "smoke", signature)
            if record is not None:
                valid_result(record, seed, ARM, signature)
                save_json(path, record)
                pack(args.out, signature)
            new += 1
        finally:
            guard.rmdir()
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    print(f"New fits this session: {new}", flush=True)


if __name__ == "__main__":
    main()
