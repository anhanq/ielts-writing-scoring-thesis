"""Train a locked IELTS arm or export blind predictions from its dev-selected checkpoint."""
import argparse
from importlib.metadata import version
from hashlib import sha256
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
import train_modernbert_overall as training


EDGE = "knowledgator/gliclass-v4-edge"
EDGE_REVISION = "885af1af8a07edf4ed34df83ca0d995ed8201283"
BANDS = tuple(2 + index * 0.5 for index in range(15))
BAND_LABELS = [f"IELTS band {band:.1f}" for band in BANDS]
INSTRUCTION = (
    "Select the overall IELTS Writing Task 2 band for the response to the question. "
    "Give equal weight to task response, coherence and cohesion, lexical resource, "
    "and grammatical range and accuracy.\n"
)


class GLiClassDecision:
    def settings(self):
        return {"gliclass": version("gliclass"), "train_last_blocks": 4, "bands": list(BANDS),
                "readout": "probability-weighted band", "loss": "single-label cross entropy",
                "instruction": INSTRUCTION, "label_texts": BAND_LABELS}

    def load(self, base, revision, checkpoint, device):
        from gliclass import GLiClassModel
        tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
        model = GLiClassModel.from_pretrained(base, revision=revision, dtype=torch.float32)
        backbone = model.model.encoder_model
        backbone.requires_grad_(False)
        for block in backbone.encoder.layer[-4:]:
            block.requires_grad_(True)
        if checkpoint:
            state = torch.load(checkpoint / "trainable.pt", map_location="cpu", weights_only=True)
            names = {name for name, p in model.named_parameters() if p.requires_grad}
            if set(state) != names:
                raise ValueError("The saved parameters do not match the selected base and tuning scope.")
            model.load_state_dict(state, strict=False)
        return tokenizer, model.to(device)

    def encode(self, model, tokenizer, rows, limit, *, instruction=INSTRUCTION):
        from gliclass import ZeroShotClassificationPipeline
        pipe = ZeroShotClassificationPipeline(
            model, tokenizer, classification_type="single-label", device=model.device,
            max_length=limit, progress_bar=False).pipe
        texts = [pipe.prepare_input(f"Question:\n{r['prompt']}\n\nEssay:\n{r['essay']}",
                                    BAND_LABELS, prompt=instruction) for r in rows]
        raw = tokenizer(texts, return_length=True, verbose=False)
        encoded = tokenizer(texts, max_length=limit, truncation=True, return_token_type_ids=False)
        samples = [{key: values[i] for key, values in encoded.items()} for i in range(len(rows))]
        for sample in samples:
            if sample["input_ids"].count(model.config.class_token_index) != len(BANDS):
                raise ValueError("The input must retain one label marker for each of the 15 bands.")
        return samples, {"max_pair_tokens": max(raw["length"]),
                         "truncated_rows": sum(n > limit for n in raw["length"]),
                         "encoded_tokens": sum(len(r["input_ids"]) for r in samples)}

    @staticmethod
    def logits(model, inputs):
        logits = model(**inputs, max_num_classes=len(BANDS)).logits.float()
        if logits.shape != (inputs["input_ids"].shape[0], len(BANDS)):
            raise ValueError(f"Unexpected decision logits shape: {logits.shape}")
        return logits

    def loss_sum(self, model, inputs, bands):
        indices = (bands - BANDS[0]) * 2
        if not torch.all((indices == indices.round()) & (indices >= 0) & (indices < len(BANDS))):
            raise ValueError("Expected achieved overall bands from 2.0 to 9.0 in half steps.")
        return torch.nn.functional.cross_entropy(self.logits(model, inputs), indices.long(), reduction="sum")

    @torch.inference_mode()
    def predictions(self, model, loader, device, dtype):
        model.eval()
        output = []
        for inputs, _ in loader:
            with training.amp(device, dtype):
                logits = self.logits(model, inputs.to(device))
            probabilities = logits.softmax(dim=-1).cpu().tolist()
            for probs in probabilities:
                output.append({"predicted": sum(p * b for p, b in zip(probs, BANDS, strict=True)),
                               "band_probabilities": dict(zip(map(str, BANDS), probs, strict=True))})
        return output

    def save(self, model, tokenizer, directory):
        # The frozen tensors and tokenizer are restored from the pinned Hub revision.
        torch.save({name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad},
                   directory / "trainable.pt")


STUDENTS = {
    "modernbert": (training.ModernBertRegression, training.MODEL, training.REVISION),
    "gliclass": (GLiClassDecision, EDGE, EDGE_REVISION),
}


def export_predictions(task, base, revision, args):
    run = args.output / args.mode
    cfg = json.loads((run / "config_run.json").read_text())
    best = json.loads((run / "best.json").read_text())
    if cfg["base"] != base or cfg["revision"] != revision or cfg["epochs"] != best["epochs_completed"]:
        raise ValueError("A completed run for the selected student is required.")
    if sha256((args.data / "dev.jsonl").read_bytes()).hexdigest() != cfg["dev_file"]:
        raise ValueError("The development split differs from the saved run.")
    checkpoint = run / best["checkpoint"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not args.allow_cpu:
        raise RuntimeError("Activate a GPU runtime.")
    dtype = getattr(args, "compute_dtype", None) or (
        torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16)
    tokenizer, model = task.load(base, revision, checkpoint, device)
    if args.command == "verify":
        saved = training.read_rows(checkpoint / "dev_predictions.jsonl")[:cfg["batch_size"]]
        dev = {r["id"]: r for r in training.read_rows(args.data / "dev.jsonl")}
        rows = [dev[r["id"]] for r in saved]
    else:
        if args.mode != "full":
            raise ValueError("Use a full dev-selected run for Cambridge predictions.")
        rows = training.read_rows(args.inputs)
        if not rows or len({r["id"] for r in rows}) != len(rows) or any(set(r) != {"id", "prompt", "essay"} for r in rows):
            raise ValueError("Expected unique blind prediction inputs with just id, prompt and essay.")
    features, stats = task.encode(model, tokenizer, rows, cfg["max_length"])
    loader = DataLoader([(x, 0.) for x in features], batch_size=cfg["batch_size"],
                        collate_fn=getattr(task, "collator", training.collator)(tokenizer))
    predictions = task.predictions(model, loader, device, dtype)
    if args.command == "verify":
        for record, actual in zip(saved, predictions, strict=True):
            if not abs(record["predicted"] - actual["predicted"]) < 0.03:
                raise ValueError(f"Reload check failed for {record['id']}")
            if hasattr(task, "verify_record"):
                task.verify_record(record, actual)
        print("Checkpoint reload verified.", flush=True)
        return
    target = run / "cambridge_predictions.jsonl"
    records = [{"id": row["id"], **pred, "rounded": training.half_index(pred["predicted"]) / 2}
               for row, pred in zip(rows, predictions, strict=True)]
    payload = "".join(json.dumps(r, allow_nan=False) + "\n" for r in records)
    if target.exists() and target.read_text() != payload:
        raise FileExistsError(f"Prediction file already exists with different values: {target}")
    tmp = target.with_suffix(".partial")
    tmp.write_text(payload)
    tmp.replace(target)
    print(f"Saved {len(records)} blind predictions to {target}. Token counts: {stats}")


def evaluate_saved(run, key):
    if sha256(key.read_bytes()).hexdigest() != "f3b9a9b264cafc2a22b8368cbca477e67aeb05a35c35879e06c04202428c6558":
        raise ValueError("The score key differs from the locked Cambridge release.")
    rows = training.read_rows(run / "cambridge_predictions.jsonl")
    gold = {r["id"]: r["overall"] for r in training.read_rows(key)}
    if len(rows) != 52 or len(gold) != 52 or {r["id"] for r in rows} != set(gold):
        raise ValueError("Expected one saved prediction for every locked Cambridge ID.")
    result = training.metrics([gold[r["id"]] for r in rows], [r["predicted"] for r in rows])
    training.write_json(run / "cambridge_metrics.json", result)
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["train", "verify", "predict", "evaluate"])
    p.add_argument("--student", required=True, choices=STUDENTS)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--accumulation", type=int, default=16)
    p.add_argument("--max-length", type=int, default=768)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--key", type=Path)
    p.add_argument("--allow-cpu", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(compact_final=True)
    args = p.parse_args()
    task, base, revision = STUDENTS[args.student]
    if args.command == "evaluate":
        if args.mode != "full" or not args.key:
            p.error("evaluate requires --mode full and --key")
        evaluate_saved(args.output / "full", args.key)
    elif args.command == "train":
        training.train(args, model_name=base, revision=revision, task=task())
    else:
        if args.command == "predict" and not args.inputs:
            p.error("predict requires --inputs")
        export_predictions(task(), base, revision, args)


if __name__ == "__main__":
    main()
