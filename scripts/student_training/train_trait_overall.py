"""Train four IELTS criterion predictions and derive the Task 2 overall on arms B/C."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean

import torch

import colab_students as study
import train_modernbert_overall as training

TRAITS = ("TR", "CC", "LR", "GRA")
QUESTIONS = {
    "TR": "Score task response: coverage of the task, position, development and support.",
    "CC": "Score coherence and cohesion: organisation, progression, paragraphing and linking.",
    "LR": "Score lexical resource: range, precision, appropriacy, spelling and word formation.",
    "GRA": "Score grammatical range and accuracy: sentence forms, grammatical control and punctuation.",
}
BLIND_SHA = "10977552400cd55daa159981b7848ecf8f7bfa3abd44974e8a1603fb72508443"


def get_targets(rows):
    targets = []
    for row in rows:
        scores = row["scores"]
        if set(scores) != set(TRAITS) or any(scores[t] not in study.BANDS for t in TRAITS):
            raise ValueError(f"Missing or invalid criterion label for {row['id']}")
        targets.append([scores[t] for t in TRAITS])
    return targets


def prediction(values):
    traits = dict(zip(TRAITS, values, strict=True))
    return {"traits": traits, "predicted": mean(traits.values())}


def check_traits(record, actual):
    for trait in TRAITS:
        if not abs(record["traits"][trait] - actual["traits"][trait]) < 0.03:
            raise ValueError(f"{record['id']}: checkpoint reload differs on {trait}")


class ModernBertTraits(training.ModernBertRegression):
    num_labels = len(TRAITS)
    training_targets = staticmethod(get_targets)
    verify_record = staticmethod(check_traits)

    def settings(self):
        return {**super().settings(), "traits": list(TRAITS), "loss": "mean scaled MSE across four criteria",
                "readout": "arithmetic mean of continuous trait predictions"}

    def load(self, base, revision, checkpoint, device):
        tokenizer, model = super().load(base, revision, checkpoint, device)
        model.config.id2label = dict(enumerate(TRAITS))
        model.config.label2id = {t: i for i, t in enumerate(TRAITS)}
        return tokenizer, model

    def loss_sum(self, model, inputs, bands):
        logits = model(**inputs).logits.float()
        if logits.shape != bands.shape or logits.size(-1) != len(TRAITS):
            raise ValueError("Expected one four-criterion target per essay.")
        return (logits - (bands - training.CENTER) / training.SCALE).square().mean(-1).sum()

    @torch.inference_mode()
    def predictions(self, model, loader, device, dtype):
        model.eval()
        records = []
        for inputs, _ in loader:
            with training.amp(device, dtype):
                logits = model(**inputs.to(device)).logits.float()
            bands = (logits * training.SCALE + training.CENTER).clamp(0, 9)
            records.extend(prediction(values) for values in bands.cpu().tolist())
        return records


class GLiClassTraits(study.GLiClassDecision):
    training_targets = staticmethod(get_targets)

    def settings(self):
        settings = super().settings()
        settings.pop("instruction")
        return {**settings, "traits": list(TRAITS), "criterion_prompts": QUESTIONS,
                "loss": "mean of four single-label cross entropies",
                "readout": "arithmetic mean of the four within-criterion expected bands"}

    def encode(self, model, tokenizer, rows, limit):
        by_trait, stats = [], {}
        for trait in TRAITS:
            features, stats[trait] = super().encode(model, tokenizer, rows, limit, instruction=QUESTIONS[trait]+"\n")
            by_trait.append(features)
        return list(zip(*by_trait, strict=True)), stats

    @staticmethod
    def collator(tokenizer):
        def collate(items):
            samples, targets = zip(*items)
            by_trait = [tokenizer.pad(list(group), return_tensors="pt", pad_to_multiple_of=8)
                        for group in zip(*samples, strict=True)]
            return by_trait, torch.tensor(targets, dtype=torch.float32)
        return collate

    @staticmethod
    def loss_inputs(inputs, targets):
        if targets.shape != (targets.size(0), len(TRAITS)) or len(inputs) != len(TRAITS):
            raise ValueError("Expected four criterion inputs and targets per essay.")
        for i, features in enumerate(inputs):
            yield features, targets[:, i], 1 / len(TRAITS)

    @torch.inference_mode()
    def predictions(self, model, loader, device, dtype):
        model.eval()
        records = []
        for inputs, _ in loader:
            distributions = []
            for features in inputs:
                with training.amp(device, dtype):
                    logits = self.logits(model, features.to(device))
                distributions.append(logits.softmax(-1).cpu().tolist())
            for groups in zip(*distributions, strict=True):
                record = prediction([sum(p * b for p, b in zip(probs, study.BANDS, strict=True)) for probs in groups])
                record["trait_band_probabilities"] = {t: dict(zip(map(str, study.BANDS), p, strict=True))
                                                     for t, p in zip(TRAITS, groups, strict=True)}
                records.append(record)
        return records

    @staticmethod
    def verify_record(record, actual):
        check_traits(record, actual)
        for trait in TRAITS:
            a, b = (r["trait_band_probabilities"][trait] for r in (record, actual))
            if a.keys() != b.keys() or any(abs(a[k] - b[k]) >= 0.02 for k in a):
                raise ValueError(f"{record['id']}: probability reload differs on {trait}")


MODELS = {"modernbert": (ModernBertTraits, training.MODEL, training.REVISION),
          "gliclass": (GLiClassTraits, study.EDGE, study.EDGE_REVISION)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("train", "verify", "predict"))
    p.add_argument("--student", choices=MODELS, required=True)
    p.add_argument("--arm", choices=("B", "C"), required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    args = p.parse_args()
    args.data = args.bundle / args.arm
    args.output = args.runs / args.student / f"arm_{args.arm}_seed42"
    args.batch_size = 2 if args.student == "modernbert" else 1
    args.accumulation = (16 if args.mode == "full" else 4) // args.batch_size
    args.epochs, args.lr, args.seed, args.max_length = 3, 2e-5, 42, 896
    args.allow_cpu, args.compact_final, args.measure_training = False, True, True
    if not torch.cuda.is_available():
        p.error("Select a GPU runtime in Colab.")
    cls, base, revision = MODELS[args.student]
    if args.command == "train":
        training.train(args, model_name=base, revision=revision, task=cls())
    else:
        args.inputs = args.bundle / "cambridge_inputs.jsonl"
        if args.command == "predict" and sha256(args.inputs.read_bytes()).hexdigest() != BLIND_SHA:
            raise ValueError("The Cambridge inputs differ from the locked release.")
        study.export_predictions(cls(), base, revision, args)


if __name__ == "__main__":
    main()
