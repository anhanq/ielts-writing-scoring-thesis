"""Build a T4 notebook and a blind C-versus-C resampling handoff from the original D1 release."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NB = ROOT / "notebooks/student_training"
BASE = NB / "d1_2b_t4_colab.zip"
NAME = "d1_2b_c_bands_from_b_t4"
CONTROL = ROOT / "experiments/student_training/d1_locked_evaluation_v1/runs/C"

if not __package__:
    sys.path.insert(0, str(ROOT))
from scripts.student_training.bundles import write_bundle


def build(output_dir=NB):
    if sha256(BASE.read_bytes()).hexdigest() != "d56cca1c1703ac4e06d8e1e75f1c930cad8112c526a475b4f67717122d4280e5":
        raise ValueError("The original D1 release has changed")
    with ZipFile(BASE) as original:
        selected = ["C/train.jsonl", "C/dev.jsonl", "C/manifest.json", "B/train.jsonl",
                    "cambridge_inputs.jsonl", "d1_token_lengths.json", "colab_students.py"]
        files = {key: original.read(key) for key in selected}
    for key in ["train_modernbert_overall.py", "train_d1_overall.py", "d1_band_sampling.py"]:
        files[key] = (HERE / key).read_bytes()
    files["control_C_predictions.jsonl"] = (CONTROL / "cambridge_predictions.jsonl").read_bytes()
    if sha256(files["control_C_predictions.jsonl"]).hexdigest() != "9ddd2d3cdfd68c63e6e94ae6825fd869a24cb23e60c9b52ad44685033344a61e":
        raise ValueError("The locked C control predictions have changed")
    target = output_dir / (NAME + ".zip")
    digest = write_bundle(target, files)
    base_nb = json.loads((NB / "d1_2b_locked_arms_t4_colab.ipynb").read_text())
    cells = []

    def cell(kind, content):
        value = {"cell_type": kind, "metadata": {}, "source": content.strip().splitlines(keepends=True)}
        if kind == "code":
            value.update(outputs=[], execution_count=None)
        cells.append(value)

    cell("markdown", """# Does the training band distribution explain D1-2B’s downward shift?
Compare one new fit with the frozen D1-2B control trained on C. Both use the same training pool, base model, FP16 LoRA settings, seed 42, 88 development essays and 52 blind Cambridge inputs. Only the training sampler changes. The endpoint is exploratory because earlier Cambridge scores motivated this comparison.

1. Upload the accompanying ZIP to My Drive. Select **Python 3 / T4 GPU** and run all cells with **MODE = smoke**.
2. After the adapter reload check passes, change **MODE** to **full** and rerun sections 3–5. Each completed epoch is saved to a separate Drive directory dedicated to this experiment.
3. The last cell optionally compares the frozen predictions with the original C fit. Supply the Cambridge key only after the blind export. The original A/B/C runs do not need to be repeated.""")
    cell("markdown", "## 1. Set up the same CUDA environment as the original D1 fit")
    cell("code", "".join(base_nb["cells"][2]["source"]))
    cell("markdown", """## 2. Verify the bundle and preview the sampling plan
Each full epoch contains 1,245 draws. Multiply each B band proportion by 1,245, take integer floors and allocate the remaining draws to the largest fractional remainders. Within each band, draw essays from C in shuffled cycles. Each eligible essay in a band is used once before a second pass through that band. Bands absent from B (2.0 and 2.5) have zero draws. The number of unique essays can therefore be lower than 1,245. The dev and test sets are never resampled.""")
    setup = "".join(base_nb["cells"][4]["source"]).split("RUNS =")[0]
    setup = setup.replace(BASE.name, target.name).replace("d56cca1c1703ac4e06d8e1e75f1c930cad8112c526a475b4f67717122d4280e5", digest)
    cell("code", setup + """
RUNS = DRIVE / "ielts_aes/d1_c_bands_from_b_v1/seed42"
sys.path.insert(0, str(WORK))
from collections import Counter
from d1_band_sampling import reference_counts, quotas, epoch_sample
pool = [json.loads(s) for s in (WORK / "C/train.jsonl").read_text().splitlines()]
counts = reference_counts(WORK / "C/train.jsonl", WORK / "B/train.jsonl")
plan = quotas(counts, len(pool))
assert len(pool) == 1245 and sum(counts.values()) == 541
print("Band | B rows | C pool | draws per full epoch")
pool_counts = Counter(r["overall"] for r in pool)
for band in sorted(pool_counts):
    print(band, counts[band], pool_counts[band], plan.get(band, 0), sep=" | ")
for epoch in range(1, 4):
    sample = epoch_sample(pool, counts, 42, epoch)
    assert Counter(pool[i]["overall"] for i in sample) == +Counter(plan)
    print(f"Epoch {epoch}: {len(sample)} draws, {len(set(sample))} distinct essays")
""")
    cell("markdown", """## 3. Choose smoke or full
Smoke uses a small stratified pool, 16 draws and eight dev essays to verify the sampler, updates and adapter reload. Full starts a fresh fit with three epochs, 78 scheduled updates per epoch and minimum dev MAE for checkpoint selection. Automatic FP16 overflow handling can skip a step. The original C run recorded 78, 77 and 78 successful updates.""")
    code = "".join(base_nb["cells"][6]["source"])
    helper = code[code.index("def run_phase"):code.index('print("Arms')]
    helper = helper.replace("def run_phase(phase, arm, *extra):", "def run_phase(phase, *extra):").replace("arm_output(arm)", "RUNS").replace("str(WORK / arm)", 'str(WORK / "C")').replace('"--mode", MODE,', '"--sampling-reference", str(WORK / "B/train.jsonl"), "--mode", MODE,').replace("phase, arm, MODE", "phase, MODE")
    cell("code", 'MODE = "smoke"  # @param ["smoke", "full"]\n' + helper + '\nprint("Results:", RUNS / MODE)')
    cell("markdown", "## 4. Train, reload and audit the actual exposure")
    cell("code", """run_phase("train")
run_phase("verify")
run = RUNS / MODE
best = json.loads((run / "best.json").read_text())
for epoch in range(1, best["epochs_completed"] + 1):
    sample = json.loads((run / f"sampling_epoch_{epoch:03d}.json").read_text())
    metrics = json.loads((run / f"epoch_{epoch:03d}/dev_metrics.json").read_text())
    draws = len(sample["ids_in_draw_order"])
    assert draws == (1245 if MODE == "full" else 16) and metrics["optimizer_updates"] > 0
    expected = quotas(counts, draws)
    assert {float(k): v for k, v in sample["counts"].items()} == dict(+Counter(expected))
    print(epoch, "| draws", draws, "| unique", sample["unique_essays"], "| successful updates",
          metrics["optimizer_updates"], "| dev MAE", round(metrics["mae"], 4))
print("Dev-selected checkpoint:", best["checkpoint"])
""")
    cell("markdown", "## 5. Export blind Cambridge predictions")
    cell("code", """if MODE == "full":
    run_phase("predict", "--inputs", WORK / "cambridge_inputs.jsonl")
    print("Return this file for analysis:", run / "cambridge_predictions.jsonl")
else:
    print("Smoke complete. Select full in section 3, then run sections 3–5.")
""")
    cell("markdown", """## 6. Optional paired evaluation after export
Provide the locked Cambridge key only for this cell. Positive changes in MAE mean greater error under resampling. Report the overall paired difference, MAE and signed bias in both prespecified band ranges, and the selected epoch. The 95% interval resamples questions, conditional on the two fitted models. It does not capture variability across training seeds.""")
    cell("code", """SCORE_TEST = False  # @param {type:"boolean"}
if SCORE_TEST:
    if MODE != "full" or not (run / "cambridge_predictions.jsonl").is_file():
        raise ValueError("Export full blind predictions first.")
    key = DRIVE / "overall_labels_PRIVATE.jsonl"
    if not key.is_file():
        uploaded = files.upload()
        if len(uploaded) != 1:
            raise ValueError("Choose the locked Cambridge reference file.")
        key = WORK / "overall_labels_PRIVATE.jsonl"
        key.write_bytes(next(iter(uploaded.values())))
    run_phase("evaluate", "--key", key)
    import numpy as np
    def keyed(path, field):
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        result = {r["id"]: r[field] for r in rows}
        assert len(rows) == len(result) == 52
        return result
    gold = keyed(key, "overall")
    old = keyed(WORK / "control_C_predictions.jsonl", "predicted")
    new = keyed(run / "cambridge_predictions.jsonl", "predicted")
    assert old.keys() == new.keys() == gold.keys()
    def vector(values):
        return np.array([values[i] for i in sorted(gold)])
    y = vector(gold)
    r0, r1 = vector(old) - y, vector(new) - y
    diff = np.abs(r1) - np.abs(r0)
    rng = np.random.default_rng(42)
    paired = rng.choice(diff, size=(10000, len(diff))).mean(axis=1)
    report = {"contrast": "resampled C minus original C", "mean_mae_change": float(diff.mean()),
              "paired_95_ci": np.quantile(paired, [0.025, 0.975]).tolist(), "groups": {}}
    for name, mask in [("all", np.ones(52, dtype=bool)), ("4.0–6.0", y <= 6), ("6.5–8.0", y >= 6.5)]:
        report["groups"][name] = {"n": int(mask.sum()), "mae_control": float(np.abs(r0[mask]).mean()),
                                 "mae_resampled": float(np.abs(r1[mask]).mean()),
                                 "bias_control": float(r0[mask].mean()), "bias_resampled": float(r1[mask].mean())}
    output = json.dumps(report, indent=2, allow_nan=False)
    (run / "comparison_with_original_C.json").write_text(output)
    print(output)
""")
    base_nb["cells"] = cells
    base_nb["nbformat_minor"] = 4
    base_nb["metadata"].get("colab", {}).pop("name", None)
    (output_dir / (NAME + ".ipynb")).write_text(json.dumps(base_nb, indent=1, ensure_ascii=False) + "\n")
    print(target, digest)


if __name__ == "__main__":
    from scripts.student_training.bundles import main
    main(["d1-resampled", *sys.argv[1:]], default_dir=NB)
