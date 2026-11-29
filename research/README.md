# Code by stage of the study

Run historical commands from this directory. The package and module names match the research implementation. The final dataset and aggregate results are one directory above, and can be checked with the [public verifier](../tools/verify_release.py).

| Stage | Entry point | Supporting code or outcome |
|---|---|---|
| Annotate source writing | [Feature annotation](scripts/ielts_writing_seed/band_features/) | [Reviewed feature counts](../results/construction/source_review.json) |
| Compare generation prompts | [Bounds pilot](scripts/synthetic_generation/generate_prompt_bounds_pilot.py), [full-spectrum qualification](scripts/synthetic_generation/generate_score_spectrum_qualification.py) | [Pilot outcomes](../results/generation/pilots.json) |
| Compare generators | [Upper-band comparison](scripts/synthetic_generation/generate_upper_band_model_comparison.py), [generator routing](scripts/synthetic_generation/run_generator_routing_pilot.py) | See E21 in the pilot outcomes |
| Generate and score production essays | [Batch selection](scripts/mass/__main__.py), [Gemini batch scoring](scripts/mass/gemini_batch.py), [referral decisions](scripts/synthetic_generation/route_mass_scorer_pair.py) | [Calibration results](../results/scoring/calibration.json) |
| Build the training arms | [Synthetic selection](scripts/student_training/finalize_synthetic_train.py), [Kaggle selection](scripts/student_training/finalize_kaggle_train.py) | [Training and evaluation splits](../results/training/splits.json) |
| Train scoring models | [Training code](scripts/student_training/) and [four primary notebooks](../notebooks/overall/) | [All twelve fits](../results/training/model_scores.csv) |
| Analyse the results | [Student diagnostics](thesis/scripts/student_diagnostics.py), [additional analyses](thesis/scripts/review3_diagnostics.py) | [Paired model comparisons](../results/training/paired_mae.json) |

To inspect the production command list offline, run `python3 -m scripts.mass --help` here. Running a historical study requires the corresponding research inputs. Project files containing source essays or verbatim examples were withheld from the public code.
