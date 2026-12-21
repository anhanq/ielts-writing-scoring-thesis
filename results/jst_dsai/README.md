# JST DSAI analysis outputs

This directory holds aggregate results for the study of prediction bias under two synthetic training distributions. The `table_S*.csv` files are the summary tables from the review supplement. `followups_summary.json` records the multi-seed and Gemini audit summaries; `group_a_summary.json` records the fixed-update ModernBERT comparisons.

The associated follow-up notebooks are in `notebooks/followups/`. The label-source sampler and ModernBERT training script are in `research/scripts/student_training/`. These workflows require separately prepared training and evaluation inputs.

This public release does not include Cambridge or Kaggle essay text, seed-corpus text, individual examiner notes, raw API logs, per-essay predictions, reviewer correspondence, or submission manuscripts. The 1,245 synthetic training essays remain in `data/synthetic/train.jsonl`.
