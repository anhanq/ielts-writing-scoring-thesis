"""LoRA training of the pinned Liquid AI decision model on locked IELTS overall bands."""
import argparse
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
import json
from pathlib import Path
import random
import time

from huggingface_hub import snapshot_download
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, PeftModel, get_peft_model

import colab_students as study
import train_modernbert_overall as training

MODEL = "LiquidAI/d1-2B"
REVISION = "a6bce774e6dde338dcc3036ceb5d91f78bf4c19e"
BANDS = study.BANDS
INSTRUCTIONS = study.INSTRUCTION.strip()
# Short project descriptions for overall bands. Half bands interpolate adjacent anchors.
ANCHORS = {
    2: "Offers very little relevant writing. Meaning is often inaccessible.",
    3: "Addresses little of the task. Limited organisation and language obscure meaning.",
    4: "Addresses the task minimally. Connections are weak and frequent errors impede meaning.",
    5: "Addresses the task partially. Development, cohesion and language control are limited.",
    6: "Addresses the main parts. Development is uneven, with generally clear meaning despite errors.",
    7: "Develops a clear position with logical progression. Vocabulary and structures show good control.",
    8: "Develops a well-supported response. Cohesion, vocabulary and grammar are flexible and mostly accurate.",
    9: "Explores the task in depth. Progression is effortless and language is precise, flexible and consistently accurate.",
}
CRITERIA = {
    str(b): f"Band {b:.1f}. " + (ANCHORS[int(b)] if b.is_integer()
                                else f"Between the descriptions for {int(b)} and {int(b) + 1}.")
    for b in map(float, BANDS)
}
TARGETS = r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)"


class DecisionBands:
    def settings(self):
        return {"peft": version("peft"), "rank": 8, "alpha": 16, "dropout": 0.0,
                "lora_targets": TARGETS, "gradient_checkpointing": "non-reentrant",
                "band_order": list(BANDS), "choice_descriptions": CRITERIA, "instruction": INSTRUCTIONS,
                "loss": "cross entropy on native choice logits", "readout": "untempered probability-weighted band"}

    def load(self, base, revision, checkpoint, device):
        # A local model directory is also used by the offline integration test.
        if Path(base).is_dir():
            source = str(base)
        else:
            source = snapshot_download(repo_id=base, revision=revision, allow_patterns=[
                "*.py", "*.json", "*.jinja", "model.safetensors"])
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        model = AutoModel.from_pretrained(source, trust_remote_code=True, dtype=dtype)
        tokenizer = AutoTokenizer.from_pretrained(source)
        tokenizer.padding_side = "right"
        package = type(model).__module__.rsplit(".", 1)[0]
        if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8:
            # The released convolution selects a Triton inference kernel by dtype alone.
            # Its native PyTorch fallback also supports Turing when verifying and predicting.
            import_module(f"{package}.modeling_lfm3").can_use_lfm3_conv = lambda *args: False
        self.prompt = import_module(f"{package}.prompt")
        self.slot_logits = import_module(f"{package}.slots").slot_logits
        cfg = model.config
        if cfg.d1_attention != "set":
            raise ValueError("Expected the released single-question set attention.")
        tokenizer.d1_codes = cfg.d1_codes
        tokenizer.d1_prompt = getattr(cfg, "d1_prompt", 1)
        tokenizer.d1_numbers = cfg.d1_numbers
        question = self.prompt.Choice(INSTRUCTIONS, CRITERIA)
        lead = self.prompt.default_lead(cfg.model_type, tokenizer)
        self.suffix, offsets = self.prompt.suffix_layout(tokenizer, question, lead, "desc")
        if offsets != [0]:
            raise ValueError("Expected one final decision slot.")
        self.suffix_size = len(tokenizer.encode(self.suffix, add_special_tokens=False))
        groups = self.prompt.readout_ids(tokenizer, question)
        if len(groups) != len(BANDS) or any(not g for g in groups):
            raise ValueError("Missing band codes in the pinned tokenizer.")
        if len(set(i for g in groups for i in g)) != sum(map(len, groups)):
            raise ValueError("Two options share one answer token.")
        self.code_ids = torch.tensor([g + [g[0]] * (max(map(len, groups)) - len(g)) for g in groups],
                                     device=device)
        model.config.text_config.use_cache = False
        if checkpoint:
            model = PeftModel.from_pretrained(model, checkpoint / "adapter", is_trainable=True)
        else:
            model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                                                      target_modules=TARGETS, bias="none"))
        backbone = model.get_base_model().model.language_model
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        tuned = [p for n, p in model.named_parameters() if p.requires_grad]
        if not tuned or any(p.dtype != torch.float32 for p in tuned):
            raise ValueError("Expected FP32 trainable adapters on a frozen backbone.")
        return tokenizer, model.to(device)

    def encode(self, model, tokenizer, rows, limit):
        samples = []
        for row in rows:
            state = {"question": row["prompt"], "essay": row["essay"]}
            prefix = self.prompt.prefix_text(tokenizer, state, tokenizer.bos_token or "")
            ids = tokenizer.encode(prefix + self.suffix, add_special_tokens=False)
            if len(ids) > limit:
                raise ValueError(f"{row['id']} requires {len(ids)} tokens with its rubric (limit {limit}).")
            samples.append({"input_ids": ids, "state_len": len(ids) - self.suffix_size})
        lengths = [len(x["input_ids"]) for x in samples]
        return samples, {"max_pair_tokens": max(lengths), "truncated_rows": 0, "encoded_tokens": sum(lengths)}

    def logits(self, model, inputs):
        ids, mask = inputs["input_ids"], inputs["attention_mask"]
        state = inputs["state_len"]
        positions = torch.arange(ids.size(1), device=ids.device)
        question = torch.where((positions >= state[:, None]) & mask.bool(), 1, -1)
        # Keep all projections unfused for gradient flow. The vendor inference runner fuses them.
        codes = self.slot_logits(model, ids, mask, mask.sum(-1) - 1, state, question).codes
        return codes[:, self.code_ids].float().amax(-1)

    def loss_sum(self, model, inputs, bands):
        indices = (bands - BANDS[0]) * 2
        if not torch.all((indices == indices.round()) & (indices >= 0) & (indices < len(BANDS))):
            raise ValueError("Expected a half-band label between 2 and 9.")
        return torch.nn.functional.cross_entropy(self.logits(model, inputs), indices.long(), reduction="sum")

    @torch.inference_mode()
    def predictions(self, model, loader, device, dtype):
        model.eval()
        records = []
        for inputs, _ in loader:
            with training.amp(device, dtype):
                logits = self.logits(model, inputs.to(device))
            for p in logits.softmax(-1).cpu():
                if not torch.isfinite(p).all() or abs(p.sum().item() - 1.0) > 1e-5:
                    raise ValueError("Invalid band probabilities.")
                probs = p.tolist()
                records.append({"band_probabilities": dict(zip(CRITERIA, probs, strict=True)),
                                "predicted": sum(b * v for b, v in zip(BANDS, probs, strict=True))})
        return records

    def save(self, model, tokenizer, directory):
        # All B matrices start at zero. A nonzero finite B proves an actual adapter update.
        b_matrices = [p.detach() for n, p in model.named_parameters() if ".lora_B." in n]
        norms = torch.stack([p.float().norm() for p in b_matrices])
        if not torch.isfinite(norms).all() or norms.max().item() == 0:
            raise RuntimeError("LoRA weights did not update correctly.")
        model.save_pretrained(directory / "adapter", save_embedding_layers=False)
        training.write_json(directory / "adapter_check.json", {"max_lora_B_norm": norms.max().item(),
                            "updated_modules": int((norms > 0).sum())})


def prepare_smoke(source, folder, seed, sampling_counts=None):
    (train, dev), _ = training.load_data(source)
    # Exact longest ID per arm comes from the packaged preflight using the real pinned tokenizer.
    audit = json.loads((source.parent / "d1_token_lengths.json").read_text())[f"{source.name}/train.jsonl"]
    longest = next(row for row in train if row["id"] == audit["longest_id"])
    rng = random.Random(seed)
    selected = [longest]
    if sampling_counts:
        for band in sorted(sampling_counts):
            if band != longest["overall"]:
                selected.append(rng.choice([row for row in train if row["overall"] == band]))
    used = {row["id"] for row in selected}
    train = selected + rng.sample([r for r in train if r["id"] not in used], 16 - len(selected))
    dev = rng.sample(dev, 8)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"splits": {}, "files": {}}
    for name, rows in (("train", train), ("dev", dev)):
        path = folder / f"{name}.jsonl"
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
        path.write_bytes(data)
        manifest["splits"][name] = {"rows": len(rows)}
        manifest["files"][path.name] = sha256(data).hexdigest()
    training.write_json(folder / "manifest.json", manifest)


def verify(task, run, data, device):
    cfg = json.loads((run / "config_run.json").read_text())
    best = json.loads((run / "best.json").read_text())
    if (cfg["revision"] != REVISION or cfg["base"] != MODEL or best["epochs_completed"] != cfg["epochs"]
            or sha256((data / "dev.jsonl").read_bytes()).hexdigest() != cfg["dev_file"]):
        raise ValueError("Run, split or model revision mismatch.")
    checkpoint = run / best["checkpoint"]
    records = training.read_rows(checkpoint / "dev_predictions.jsonl")[:8]
    dev = {r["id"]: r for r in training.read_rows(data / "dev.jsonl")}
    tokenizer, model = task.load(MODEL, REVISION, checkpoint, device)
    features, _ = task.encode(model, tokenizer, [dev[r["id"]] for r in records], cfg["max_length"])
    loader = DataLoader([(x, 0.) for x in features], batch_size=1, collate_fn=training.collator(tokenizer))
    probs = task.predictions(model, loader, device, torch.float16)
    for record, actual in zip(records, probs, strict=True):
        original = record["band_probabilities"]
        if set(original) != set(CRITERIA) or any(abs(original[k] - actual["band_probabilities"][k]) > .002
                                                  for k in CRITERIA) or abs(record["predicted"] - actual["predicted"]) > .01:
            raise ValueError(f"Adapter reload mismatch for {record['id']}")
    print(f"Reload verified for all 15 band probabilities on {len(records)} dev essays.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("train", "verify", "predict", "evaluate"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("smoke", "full"), required=True)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--key", type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sampling-reference", type=Path, help="Frozen B train.jsonl for the C resampling experiment")
    args = p.parse_args()
    args.epochs, args.batch_size, args.max_length = 3, 1, 1152
    args.accumulation = 1 if args.mode == "smoke" else 16
    args.lr, args.compact_final, args.allow_cpu = 1e-4, True, False
    args.compute_dtype, args.measure_training = torch.float16, True
    run = args.output / args.mode
    if args.sampling_reference:
        from d1_band_sampling import reference_counts
        args.sampling_counts = reference_counts(args.data / "train.jsonl", args.sampling_reference)
        if (run / "config_run.json").exists():
            saved = json.loads((run / "config_run.json").read_text()).get("sampling", {})
            if saved.get("reference_counts") != {str(k): v for k, v in args.sampling_counts.items()}:
                raise ValueError("Use a separate output directory for the resampled run.")
    if args.command == "evaluate":
        if args.mode != "full" or not args.key:
            p.error("evaluate requires full mode and the locked Cambridge key.")
        study.evaluate_saved(run, args.key)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU runtime in Colab.")
    if args.mode == "smoke":
        if args.command == "predict":
            p.error("Blind export requires a full run.")
        smoke_data = run / "smoke_inputs"
        prepare_smoke(args.data, smoke_data, args.seed, getattr(args, "sampling_counts", None))
        args.data = smoke_data
    task = DecisionBands()
    if args.command == "train":
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        before = len(list(run.glob("epoch_[0-9][0-9][0-9]")))
        training.train(args, model_name=MODEL, revision=REVISION, task=task)
        if len(list(run.glob("epoch_[0-9][0-9][0-9]"))) > before:
            torch.cuda.synchronize()
            record = {"gpu": torch.cuda.get_device_name(), "elapsed_seconds": round(time.perf_counter() - start, 2),
                      "peak_allocated_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                      "peak_reserved_GiB": round(torch.cuda.max_memory_reserved() / 2**30, 3),
                      "epochs_already_complete_at_start": before}
            training.write_json(run / "runtime_last_session.json", record)
            print(record)
    elif args.command == "verify":
        verify(task, run, args.data, torch.device("cuda"))
    elif args.command == "predict":
        if not args.inputs:
            p.error("predict requires --inputs.")
        study.export_predictions(task, MODEL, REVISION, args)


if __name__ == "__main__":
    main()
