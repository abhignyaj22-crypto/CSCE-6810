# Marrow molecular recoverability — frozen research closeout

**Status: exploratory retrospective study complete; no validated clinical or resistance predictor.**

Read `docs/FINAL_FINDINGS.md` for the scientific conclusion. The active root entry point reproduces both human export audits on the embedded human-run archives. The two research model implementations and their original audit implementations are preserved separately in `source/`; no new model is trained by the closeout. The earlier MarrowFlow Git bundle is included unchanged.

```bash
python -m pip install -r requirements.txt
python main.py verify
OUT=runs/closeout bash scripts/reproduce.sh
```

Use Python 3.11 or later; exact tested environment in `verification/environment.txt`. Output must be new. No CUDA, source images, external downloads or original molecular matrices needed for this audit. Training recipes are in the individual source READMEs and require the original reviewed data and model-specific dependencies. The archive is intended for private research use: review data licensing and contents (including checkpoints and specimen identifiers) before public redistribution.

## Structure

- `main.py`, `scripts/reproduce.sh`: frozen verification and reproduction
- `source/marrowflow`, `source/marrowfield`: original model pipelines, YAML, scripts, tests
- `source/marrowflow_result_audit`, `source/marrowfield_review`: unchanged human audit implementations and original outputs
- `evidence/inputs`: two human-run archives embedded in the latest upload; the MarrowFlow subset contains 54/54 matching files of the original 115 non-metadata files
- `evidence/server_review`: latest server CSV tables and execution/test logs
- `evidence/closeout_receipt.json`: comparison of latest server outputs and original inputs, including original and subset SHA-256 values
- `evidence/SHA256SUMS`: immutable packaged evidence and source hashes
- `docs/FINAL_FINDINGS.md`: final scientific conclusion and claim boundaries
- `verification`: actual closeout execution log, environment and verification receipt

The complete earlier GitHub marrowp repository and its Phase 10 raw-data workflow are not duplicated here. See https://github.com/Abhignya-Jagathpally/marrowp for the earlier frozen measurement study. No remote GitHub changes. The original raw data and provenance review are still required for raw-data replication; the archive does not reconstruct missing predictive draws, re-evaluate neural CRPS from draws, or independently validate patient linkage. All outputs are development-cohort evidence.
