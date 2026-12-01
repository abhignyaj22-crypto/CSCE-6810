# MarrowFlow — experimental multiscale molecular recoverability

A separate exploratory implementation for the `marrowp` project. No human-data performance claim, independent-agent claim, or clinical release. The existing GitHub repository was not changed. The Git history contains four real local workstream branches, integrated into main; all code was written and tested in this session, not by four independent agents. See `docs/RESEARCH.md` for formulation, literature, limitations and proposed experiments.

## Run

Python 3.10+ (manifest hashing helper needs 3.11+), PyTorch 2.2+ (tested with 2.10 CPU). Install in an isolated environment. The human configuration requests CUDA; edit to CPU only if resources allow. No pretrained weights or raw data are bundled.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
CONFIG=configs/smoke.yaml OUT=runs/smoke bash scripts/run.sh
```

For the original server, preserve the existing `marrowp` checkout and raw input. Prepare a *new* manifest from the original reviewed manifest. Paths are resolved relative to the original file. Hashes establish integrity, not biological or registration validity; do not set review flags unless independently reviewed.

```bash
python scripts/prepare_manifest.py /path/to/original/manifest.json /path/to/reviewed_hashed.json
CONFIG=configs/human.yaml MANIFEST=/path/to/reviewed_hashed.json \
 FROZEN_COUNTS=/path/to/marrowp/evidence/phase10/region_counts.csv.gz \
 OUT=runs/human_exploratory bash scripts/run.sh
```

Human manifest entries require slide, patient, registration_reviewed=true, coordinate_source, pixel_um, origin_um, image (numeric 2D DAPI npy), matrix (10x feature-barcode H5), cells (CSV/Parquet: cell_id, x_centroid, y_centroid) and sha256 entries for image/matrix/cells. Strict exact barcode-set match; if your coordinate export contains a subset, reconcile and document rather than silently relax. The human adapter is not yet tested on your actual original files. Optional FROZEN_COUNTS verifies exact region keys, numerator and denominator against Phase 10 before fitting; omitting it disallows a matched-support claim. The input must be the 10 reviewed NDMM specimens, not all 21, for matching the original Phase 10 experiment. The supplied panel is the original 336-gene universe. The preparation and extraction stages do not download GEO automatically. Raw images may need significant host RAM/disk; the current implementation uses memmapped inputs and materializes only resized patches per slide, then trains whole-slide graphs. GPU peak memory and throughput are not benchmarked; use lower width/patch resolution only in a new recorded development config.

Outputs: `receipt.json`, `folds.json`, per-fold checkpoints, `predictions.csv.gz`, `specimen_metrics.csv`, `patient_metrics.csv`, `summary.csv`, `paired_gains.csv`, `split_repeatability.csv`, `displacement.csv`. Each run requires a fresh output path. Compare at fixed scale and target support. The smoke run is engineering verification only; simple Ridge may outperform deep models. Do not select a new winner using external test labels.

Image-only exploratory prediction from a trusted human fold checkpoint (not a final all-training model):

```bash
python -m scripts.infer --checkpoint runs/human_exploratory/fold0_joint_flow.pt \
 --image /path/to/dapi.npy --pixel-um 0.425 --out runs/inference
```

One-step means one average-velocity evaluation per Monte Carlo sample; 64 samples require 64 evaluations. Output intervals are uncalibrated. The exported checkpoint has not been independently validated. No drug response or H&E claim. A final fitted-and-frozen production model, external validation workflow, image-composition diagnostics, registered longitudinal data, and published-method reproductions are outstanding.

## Branch history

`research/data`, `research/geometry`, `research/flow`, `research/evaluation` each contain their own workstream commit. The integrated `main` adds orchestration, diagnostics, tests, and documentation. To reproduce worktrees after cloning the supplied git bundle, use `git branch research/data origin/research/data` (and analogous branches) if needed, then `git worktree add ../marrow-data research/data`. `git worktree list` shows active local checkouts. Do not treat these as independent peer reviews.
