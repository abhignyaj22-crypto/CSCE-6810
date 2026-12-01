# MarrowFlow human-result audit

Read-only companion to the previous source release. No model retraining or human raw files required.

```bash
python -m pip install numpy pandas scipy
python -m unittest discover -s tests -v
python audit.py /path/to/logs_results_marrow_.zip fresh_audit
```

The script checks OOF keys, common measured support, target agreement and group assignments; recomputes point and interval metrics; and compares exported generative CRPS with a patient-balanced empirical distribution fitted exclusively to each outer fold's training labels. It calculates interval scores, mean within-specimen SD ratios and median offsets. The original draws are not included, so reported neural CRPS is averaged from exported values, not rederived. No raw-data or checkpoint-level verification, independent biological validation, or confirmatory inference is claimed. 256 µm parent bins include partially occupied image-defined regions; the original score is conditional on the selected fine support, not on complete physical squares. These exploratory results must not determine an external validation endpoint after unblinding.

`results/` contains the executed audit of the uploaded archive. `empirical_train` is the exact weighted empirical marginal law, not a learned model or simulated human outcome. Its CRPS is calculated analytically; neural CRPS is the original finite-sample estimate. The new diagnostic is not an independent cohort. The archive itself is not redistributed here.
