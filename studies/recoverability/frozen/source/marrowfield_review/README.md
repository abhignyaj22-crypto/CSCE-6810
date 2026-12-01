# MarrowField matched human-results review

This is an export-only audit, not a new trained model. It checks the new MarrowField archive against the earlier MarrowFlow human results, matches target values and grouped folds, independently reproduces all specimen and pair metrics, and creates descriptive paired bootstrap contrasts. The audit does not access raw DAPI or original transcript matrices. All reported observations are from the repeatedly used development cohort; patient identity remains provisional.

Run with Python 3 and numpy, pandas, scipy:

```bash
python -m pip install numpy pandas scipy
python -m unittest discover -s tests -v
python audit.py /path/to/logs_results_marrowfield.zip /path/to/logs_results_marrow_.zip fresh_results
```

The output directory must not already exist. Included `results/` is the actual execution against the attached archives. Positive `mean_gain` means smaller error for the named model; 10,000 seeded specimen bootstrap draws quantify variation conditional on existing OOF predictions, not independent replication, training uncertainty, or multiplicity-adjusted significance. The oracle analysis fits one nonnegative scale in [0,1] per held-out specimen, endpoint, model and distance using the observed outcomes. It is intentionally optimistic, not deployable and not a prediction ceiling for other model families. Any practical scaling must be learned within training-only nested folds and evaluated once on the untouched outer fold.

No code changes to the original model or GitHub repository are made. No new human-model training is claimed. The results cannot establish morphology beyond composition or treatment resistance.
