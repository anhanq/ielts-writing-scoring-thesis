# IELTS Writing Task 2 · synthetic essays and automated scoring

The public training set contains 1,245 synthetic IELTS Task 2 essays. Each JSON Lines record in [train.jsonl](data/synthetic/train.jsonl) contains a question, an essay, four study criterion scores (TR, CC, LR and GRA), their raw mean, the achieved overall band and the source of the numerical label. The label source distinguishes study-rater scores from Gemini scores accepted under the study protocol.

[Arm B](data/synthetic/arm_b_ids.txt) selects 541 of those essays by ID, with the same overall-band counts as the 541-essay Kaggle training arm A. Arm C uses all 1,245 essays. [Overall-band counts](results/synthetic_bands.csv) describe arm C. [Aggregate model scores](results/model_scores.csv) give MAE, quadratic weighted kappa and signed bias (prediction minus reference) on the shared development and Cambridge test sets.

```python
import json
from pathlib import Path

folder = Path("data/synthetic")
essays = [json.loads(line) for line in (folder / "train.jsonl").read_text().splitlines()]
matched_ids = set((folder / "arm_b_ids.txt").read_text().splitlines())
arm_b = [essay for essay in essays if essay["id"] in matched_ids]
assert (len(essays), len(arm_b)) == (1245, 541)
```

[Generation and scoring code](scripts/synthetic_generation/), [mass workflow](scripts/mass/), [training code](scripts/student_training/) and [Colab notebooks](notebooks/student_training/) document the experiments. Historical runs and the original Colab notebooks require separate research inputs, including the Kaggle and Cambridge splits, frozen batch manifests or notebook bundles. The JSONL and aggregate CSVs above can be used directly.
