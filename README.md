# IELTS Writing Task 2 essays and automated scoring

This repository accompanies a study of synthetic essays for automated essay scoring. The dataset contains **1,245 synthetic essays** with scores for Task Response (TR), Coherence and Cohesion (CC), Lexical Resource (LR) and Grammatical Range and Accuracy (GRA). The four models in the main experiment predict the overall band directly.

| To find | Open |
|---|---|
| Essays, questions and achieved labels | [Full synthetic training set, arm C](data/synthetic/train.jsonl) |
| The 541 synthetic essays matched to Kaggle’s band distribution | [Arm B IDs](data/synthetic/arm_b_ids.txt), in the frozen training order |
| Evidence for a result in the thesis | [Guide to Chapters 4–5 and Appendix A](docs/evidence.md) |
| Construction and scoring results | [Construction](results/construction/), [generation pilots](results/generation/pilots.json), [scorer calibration](results/scoring/calibration.json) |
| Four models on all three training arms | [MAE, QWK and bias](results/training/model_scores.csv), [paired Cambridge comparisons](results/training/paired_mae.json) |
| JST DSAI follow-up analyses | [Aggregate results and supplementary tables](results/jst_dsai/), [ModernBERT notebooks](notebooks/followups/) |
| The training workflows | [Four primary notebooks](notebooks/overall/), [secondary and pilot notebooks](notebooks/followups/) |
| The research implementation | [Code by stage of the study](research/README.md), [feature annotation](research/scripts/ielts_writing_seed/), [generation and scoring](research/scripts/synthetic_generation/), [production batches](research/scripts/mass/), [training](research/scripts/student_training/), [analysis](research/thesis/scripts/) |

## Use the data

Each JSON line contains one essay. `scores` holds the four component bands. `mean_raw` is their arithmetic mean. `overall` is that mean rounded to the nearest half band, with midpoint ties rounded upwards. `numerical_label_source` distinguishes 468 study-rater labels from 777 provisional Gemini labels. Where the two production scorers differed by at least one band on a criterion or on the rounded overall, the protocol called for human review.

Run from the repository root with Python 3.9 or newer. This check uses only the standard library.

```sh
python3 tools/verify_release.py
```

```python
import json
from pathlib import Path

data = Path("data/synthetic")
arm_c = [json.loads(line) for line in (data / "train.jsonl").read_text().splitlines()]
by_id = {row["id"]: row for row in arm_c}
arm_b = [by_id[i] for i in (data / "arm_b_ids.txt").read_text().splitlines()]
```

## Reproducing the comparisons

Arm A used 541 Kaggle essays. Arm B used 541 synthetic essays matched by achieved band, and arm C used the full synthetic set. The models shared 88 Kaggle development essays and 52 Cambridge test scripts. The [split summary](results/training/splits.json) gives their counts and band distributions. Re-running the historical notebooks requires the separately prepared training bundles and the evaluation inputs specified in their setup cells.

The files under `research/` retain the original Python package layout. Historical scripts resolve paths relative to a research workspace and may require private manifests, source corpora, reference scripts or provider credentials. The release provides the final synthetic data and aggregate evidence. Seed essays, original human reviews, raw provider logs, and the Kaggle and Cambridge essay texts stay in the research archive.
