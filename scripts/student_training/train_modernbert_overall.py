"""Full fine-tuning of ModernBERT for IELTS Task 2 overall-band regression."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import mean, median
import time

import torch
from torch.utils.data import DataLoader
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

MODEL = "answerdotai/ModernBERT-base"
REVISION = "8949b909ec900327062f0ebf497f51aef5e6f0c8"
CENTER = 6.0
SCALE = 2.0


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    tmp.replace(path)


def load_data(folder):
    manifest = json.loads((folder/"manifest.json").read_text())
    sets = []
    used = {k:set() for k in ("id", "family_id", "prompt", "essay")}
    for name in ("train", "dev"):
        file = folder/(name+".jsonl")
        if sha256(file.read_bytes()).hexdigest() != manifest["files"][file.name]:
            raise ValueError(f"Checksum mismatch in {file.name}")
        rows = read_rows(file)
        ids = [r["id"] for r in rows]
        if len(set(ids)) != len(ids) or len(ids) != manifest["splits"][name]["rows"] or not ids:
            raise ValueError(f"Invalid {name} membership")
        for k in used:
            values = {r[k] for r in rows}
            if values & used[k]:
                raise ValueError(f"Cross-split overlap on {k}")
            used[k].update(values)
        sets.append(rows)
    return sets, manifest


def encode(tokenizer, rows, limit):
    prompts = [r["prompt"] for r in rows]
    essays = [r["essay"] for r in rows]
    raw = tokenizer(prompts, essays, return_length=True, verbose=False)
    encoded = tokenizer(prompts, essays, truncation="only_second", max_length=limit,
                        return_token_type_ids=False)
    examples = [{k:vs[i] for k,vs in encoded.items()} for i in range(len(rows))]
    stats = {"max_pair_tokens":max(raw["length"]), "truncated_rows":sum(n>limit for n in raw["length"]),
             "encoded_tokens":sum(len(x["input_ids"]) for x in examples)}
    return examples, stats


def collator(tokenizer):
    def collate(items):
        samples, labels = zip(*items)
        batch = tokenizer.pad(list(samples), return_tensors="pt", pad_to_multiple_of=8)
        return batch, torch.tensor(labels, dtype=torch.float32)
    return collate


def half_index(x):
    return math.floor(min(9.,max(0.,x))*2+.5)


def metrics(targets, estimates):
    errors = [p-y for y,p in zip(targets, estimates, strict=True)]
    if not all(math.isfinite(e) for e in errors):
        raise ValueError("Non-finite prediction")
    ref = [half_index(y) for y in targets]
    pred = [half_index(p) for p in estimates]
    actual = sum((a-b)**2 for a,b in zip(ref,pred))
    expected = sum(n*m*(a-b)**2 for a,n in Counter(ref).items()
                   for b,m in Counter(pred).items())/len(ref)
    by_band = defaultdict(list)
    for y,e in zip(targets,errors):
        by_band[y].append(e)
    return {"n":len(ref), "mae":mean(map(abs,errors)), "bias":mean(errors),
            "qwk":1-actual/expected if expected else None,
            "within_half_band":mean(abs(a-b)<=1 for a,b in zip(ref,pred)),
            "by_reference_band":{str(k):{"n":len(es),"mae":mean(map(abs,es)),"bias":mean(es)}
                                 for k,es in sorted(by_band.items())}}


def amp(device, dtype):
    if device.type=="cuda":
        return torch.autocast("cuda", dtype=dtype)
    return nullcontext()


@torch.inference_mode()
def predict(model, loader, device, dtype):
    model.eval()
    estimates = []
    for x,_ in loader:
        with amp(device,dtype):
            logits = model(**x.to(device)).logits.flatten().float()
        estimates.extend((logits*SCALE+CENTER).clamp(0,9).cpu().tolist())
    return estimates


class ModernBertRegression:
    num_labels = 1

    def settings(self):
        return {"center": CENTER, "scale": SCALE, "attention": "sdpa"}

    def load(self, base, revision, checkpoint, device):
        source = checkpoint or base
        kwargs = {} if checkpoint else {"revision": revision}
        tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
        model = AutoModelForSequenceClassification.from_pretrained(
            source, num_labels=self.num_labels, problem_type="regression", classifier_pooling="mean",
            attn_implementation="sdpa", reference_compile=False, **kwargs).to(device)
        model.config.ielts_output_center = CENTER
        model.config.ielts_output_scale = SCALE
        return tokenizer, model

    def encode(self, model, tokenizer, rows, limit):
        return encode(tokenizer, rows, limit)

    def loss_sum(self, model, inputs, bands):
        logits = model(**inputs).logits.flatten().float()
        return (logits - (bands - CENTER) / SCALE).square().sum()

    def predictions(self, model, loader, device, dtype):
        return [{"predicted": value} for value in predict(model, loader, device, dtype)]

    def save(self, model, tokenizer, directory):
        model.save_pretrained(directory)
        tokenizer.save_pretrained(directory)


def train(args, *, model_name=MODEL, revision=REVISION, task=None):
    task = task or ModernBertRegression()
    (train_rows, dev_rows), manifest = load_data(args.data)
    rng = random.Random(args.seed)
    if args.mode == "smoke":
        train_rows = rng.sample(train_rows,min(16,len(train_rows)))
        dev_rows = rng.sample(dev_rows,min(8,len(dev_rows)))
    epochs = 1 if args.mode=="smoke" else args.epochs
    if min(epochs,args.batch_size,args.accumulation,args.max_length)<=0 or args.max_length%8:
        raise ValueError("Positive run parameters and a max length divisible by eight are required")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type=="cpu" and not args.allow_cpu:
        raise RuntimeError("Select a GPU runtime in Colab and reconnect")
    dtype = getattr(args, "compute_dtype", None) or (
        torch.bfloat16 if device.type=="cuda" and torch.cuda.is_bf16_supported() else torch.float16)
    output = args.output/args.mode
    output.mkdir(parents=True,exist_ok=True)
    config = {"base":str(model_name), "revision":revision, "mode":args.mode, "seed":args.seed,
              "batch_size":args.batch_size,"accumulation":args.accumulation,"max_length":args.max_length,
              "epochs":epochs,"learning_rate":args.lr,**task.settings(),
              "train_file":manifest["files"]["train.jsonl"],"dev_file":manifest["files"]["dev.jsonl"],
              "torch":str(torch.__version__),"transformers":transformers.__version__,
              "precision":str(dtype) if device.type=="cuda" else "float32"}
    if hasattr(args, "sampling_counts"):
        config["sampling"] = {"method": "within_band_cycles_largest_remainder_v1",
                              "reference_counts": {str(k): v for k, v in sorted(args.sampling_counts.items())}}
    settings = output/"config_run.json"
    if settings.exists() and json.loads(settings.read_text())!=config:
        raise ValueError("Configuration differs from the saved run. Choose a separate output directory.")
    write_json(settings,config)
    # Only completed epoch directories can participate in checkpoint selection or resumption.
    finished = sorted(p for p in output.glob("epoch_[0-9][0-9][0-9]") if p.is_dir())
    if len(finished)>epochs or any(p.name!=f"epoch_{i:03d}" for i,p in enumerate(finished,1)):
        raise ValueError("Incomplete epoch history")
    best_file = output/"best.json"
    def select_best():
        candidates = [(json.loads((p/"dev_metrics.json").read_text())["mae"],p.name) for p in finished]
        score,name = min(candidates)
        write_json(best_file,{"checkpoint":name,"dev_mae":score,"epochs_completed":len(finished)})
    if len(finished)==epochs:
        select_best()
        print("Completed run",best_file.read_text())
        return
    tokenizer, model = task.load(model_name, revision, finished[-1] if finished else None, device)
    train_x, tr_stats = task.encode(model, tokenizer, train_rows, args.max_length)
    dev_x, dv_stats = task.encode(model, tokenizer, dev_rows, args.max_length)
    write_json(output/"token_counts.json",{"train":tr_stats,"dev":dv_stats})
    labels = [r["overall"] for r in train_rows]
    gold = [r["overall"] for r in dev_rows]
    write_json(output/"constant_baseline_dev.json",metrics(gold,[median(labels)]*len(gold)))
    targets = task.training_targets(train_rows) if hasattr(task, "training_targets") else labels
    train_dataset = list(zip(train_x,targets,strict=True))
    collate = getattr(task, "collator", collator)(tokenizer)
    dev_loader = DataLoader(list(zip(dev_x,gold)),batch_size=args.batch_size,collate_fn=collate)
    n_batches = math.ceil(len(train_rows)/args.batch_size)
    n_steps = epochs*math.ceil(n_batches/args.accumulation)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in trainable):,}", flush=True)
    optimizer = torch.optim.AdamW(trainable,lr=args.lr,weight_decay=.01)
    scheduler = get_linear_schedule_with_warmup(optimizer,int(.1*n_steps),n_steps)
    scaler = torch.amp.GradScaler("cuda",init_scale=512.,enabled=device.type=="cuda" and dtype==torch.float16)
    if finished:
        state = torch.load(finished[-1]/"resume.pt",map_location="cpu",weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        del state
    for epoch in range(len(finished)+1,epochs+1):
        torch.manual_seed(args.seed+epoch)
        model.train()
        sampler = None
        if hasattr(args, "sampling_counts"):
            from d1_band_sampling import epoch_sample
            sampler = epoch_sample(train_rows, args.sampling_counts, args.seed, epoch)
            write_json(output / f"sampling_epoch_{epoch:03d}.json", {
                "epoch": epoch, "unique_essays": len(set(sampler)),
                "counts": dict(sorted(Counter(labels[i] for i in sampler).items())),
                "ids_in_draw_order": [train_rows[i]["id"] for i in sampler]})
        loader = DataLoader(train_dataset,batch_size=args.batch_size,shuffle=sampler is None,sampler=sampler,
                            generator=torch.Generator().manual_seed(args.seed+epoch),collate_fn=collate)
        updates = 0
        optimizer.zero_grad(set_to_none=True)
        timed = getattr(args, "measure_training", False)
        if timed:
            torch.cuda.synchronize()
            epoch_start = time.perf_counter()
        for i,(x,band) in enumerate(loader):
            # Weight each sample equally, including the last (possibly short) accumulation window.
            start = (i//args.accumulation)*args.accumulation*args.batch_size
            window = min(len(train_rows)-start, args.accumulation*args.batch_size)
            # Some students read the same essay once per criterion. Accumulate the four
            # gradients before stepping so only one criterion's graph needs GPU memory.
            parts = task.loss_inputs(x, band) if hasattr(task, "loss_inputs") else [(x, band, 1.)]
            for inputs, target, weight in parts:
                with amp(device,dtype):
                    loss = task.loss_sum(model, inputs.to(device), target.to(device)) * weight / window
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")
                scaler.scale(loss).backward()
            if (i+1)%args.accumulation==0 or i+1==n_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale()>=previous_scale:
                    scheduler.step()
                    updates += 1
                optimizer.zero_grad(set_to_none=True)
        if not updates:
            raise RuntimeError("Training made no optimizer updates")
        if timed:
            torch.cuda.synchronize()
            train_seconds = time.perf_counter() - epoch_start
        predictions = task.predictions(model,dev_loader,device,dtype)
        estimates = [r["predicted"] for r in predictions]
        result = {**metrics(gold,estimates),"optimizer_updates":updates,"epoch":epoch}
        if timed:
            result.update(training_seconds=train_seconds, training_essays_per_second=len(train_rows)/train_seconds)
        dest = output/f"epoch_{epoch:03d}"
        tmp = output/(dest.name+".partial")
        tmp.mkdir(exist_ok=True)
        task.save(model, tokenizer, tmp)
        if args.mode=="full" and (epoch < epochs or not getattr(args, "compact_final", False)):
            torch.save({"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),
                        "scaler":scaler.state_dict()},tmp/"resume.pt")
        write_json(tmp/"dev_metrics.json",result)
        with (tmp/"dev_predictions.jsonl").open("w") as f:
            for r,prediction in zip(dev_rows,predictions,strict=True):
                print(json.dumps({"id":r["id"],"overall":r["overall"],**prediction,
                                  "rounded":half_index(prediction["predicted"])/2}),file=f)
        tmp.rename(dest)
        if finished:
            (finished[-1]/"resume.pt").unlink(missing_ok=True)
        finished.append(dest)
        select_best()
        print(f"Epoch {epoch}/{epochs} | dev MAE {result['mae']:.3f} | QWK {result['qwk']} | {updates} updates",flush=True)
    print("Best checkpoint",best_file.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--mode",choices=("smoke","full"),default="smoke")
    parser.add_argument("--epochs",type=int,default=3)
    parser.add_argument("--batch-size",type=int,default=2)
    parser.add_argument("--accumulation",type=int,default=8)
    parser.add_argument("--max-length",type=int,default=768)
    parser.add_argument("--lr",type=float,default=2e-5)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--allow-cpu",action="store_true")
    train(parser.parse_args())
