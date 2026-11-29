# Reading the thesis alongside the repository

Paths in Appendix A are relative to this repository’s root. The JSON keys E01–E21 follow the evidence identifiers used in the appendix. Each shared result comes from an experiment record, an aggregate produced by the study’s analysis, or a calculation on the frozen splits. The SHA-256 [inventory](../SHA256SUMS) covers the public files.

| Thesis evidence | Public file | What can be checked |
|---|---|---|
| E01–E06 · Sources and review | [Source review](../results/construction/source_review.json) | Source counts, Cambridge reference distribution, question annotation agreement, 17-feature review, reviewer-note codes and profile counts |
| E07–E11 · Early generation comparisons | [Pilot results](../results/generation/pilots.json) | Initial and reviewed control outcomes, two scored external revisions, reference examples, fresh questions and component bounds |
| E12–E13, E15–E18 · Prompt refinement | [Pilot results](../results/generation/pilots.json) | Error tendencies, lexical and structural controls, profile realisation and target offsets |
| E10, E14 and E19 · Scorer comparisons | [Calibration](../results/scoring/calibration.json) | Fresh-pilot score differences, the original human-score comparison on 30 essays and weighted agreement in the 66-essay audit |
| E20–E21 · Profile stability and generator choice | [Pilot results](../results/generation/pilots.json) | Within-question contrasts, upper-band generator evaluations, the routing comparison and the target-4.5 trial |
| E21 · Production scorer choice | [Calibration](../results/scoring/calibration.json) | Scores on 24 essays and the number below the referral threshold with a remaining one-band Gemini discrepancy |
| Final synthetic corpus | [Essays](../data/synthetic/train.jsonl), [arm B membership](../data/synthetic/arm_b_ids.txt), [achieved bands](../results/construction/synthetic_bands.csv) | All four criterion labels, rounding and numerical label source for each released synthetic essay |
| Appendix A.3–A.4 | [Production and rounding](../results/construction/production.json), [writing diagnostics](../results/construction/writing_diagnostics.json) | Production retention, rounding sensitivity, sentence length, lexical overlap, source discrimination and surface markers |
| Chapter 5 | [Split counts](../results/training/splits.json), [model scores](../results/training/model_scores.csv), [paired MAE](../results/training/paired_mae.json) | Shared splits, all 12 main fits and the paired Cambridge intervals for B−A, C−B and C−A |

The full seed texts and the original annotation and adjudication records are held privately. Source counts and score summaries describe those records. Independent re-scoring, overlap checks against the seed, and case-by-case audit require the originals. The Cambridge scores are external published references. Signed bias in the model score table is prediction minus reference.

The [four overall notebooks](../notebooks/overall/) implement the primary training task. The [follow-up notebooks](../notebooks/followups/) include criterion-based scoring, sampling sensitivity and earlier setup experiments. Their presence documents the protocols; completed main-study outcomes appear in the model score table.
