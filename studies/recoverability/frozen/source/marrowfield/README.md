# MarrowField: controlled spatial recoverability experiment

Exploratory follow-up to MarrowFlow and the Phase 10 frozen development cohort. This is a new compact experiment, not a trained human model, a clinical predictor, or a novel validated algorithm. It deliberately suspends generative modeling. Existing Xenium count reader and frozen-count checker are adapted from MarrowFlow commit 23426007c25c6a190d6e068d64c9ccfa706bec8e. Original artifacts remain unchanged.

## Question

Does native-resolution image texture improve estimation of within-specimen molecular variation over the same descriptors on a reduced 64x64 pixel tile, and does graph context add value? Use the same 128 µm image-defined support, endpoint counts, 336-gene denominator, and five outer folds as the original human run. Coordinates assign RNA to supervision only. The model does not use assay-derived composition, cells, depth, or measured specimen means at inference. Geometry includes image-grid coordinates and adjacency degree. Identity and registration review remain user-provided prerequisites.

## Execution

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
CONFIG=configs/smoke.yaml OUT=runs/smoke bash scripts/run.sh
CONFIG=configs/human.yaml \
MANIFEST=/absolute/path/to/original_reviewed_hashed_manifest.json \
FROZEN_COUNTS=/absolute/path/to/marrowp/evidence/phase10/region_counts.csv.gz \
FOLDS=resources/original_folds.json \
OUT=runs/human_field bash scripts/run.sh 2>&1 | tee human_field.log
```

Run from repository root. Original manifest byte hash, frozen counts, folds and panel must match the original human-run receipt/reference; each raw file hash is checked again. If paths have changed, do not bypass this gate: review the original file hashes and document any path-only migration first. New output paths are required. CPU-only; no GPU or new public downloads. Native features are generated directly from image arrays, so human raw inputs are required. Feature extraction can be computationally expensive. No fitted model export or deployment is included; this is grouped evaluation only.

Reproduce additional archived human pair diagnostics (no raw data):

```bash
python scripts/archived_pairs.py /path/to/logs_results_marrow_.zip runs/archived_pairs
```

Use the original human prediction ZIP or the nested `logs_results_marrow.zip` from the audit reproduction archive, not the outer audit ZIP.

## Mathematical specification

For each tile, compute intensity distribution, Gaussian-smoothed standard deviation and high-pass RMS at 1, 2, 4, 8 µm; summarize full tile and quadrants. The reduced branch uses identical descriptors on the previous 64x64 resampling (linear interpolation, not an anti-aliased acquisition simulation). This is segmentation-free texture, not validated nuclear chromatin or cell morphology measurement. Graph context consists of lazy grid diffusion differences and fourth-step low-pass features. All views include the same geometry. No RNA inputs enter these views.

For target `y = log1p(10000 * numerator / denominator)`, fit centered Ridge on measured training rows within each slide. For squared loss, centered regression equals all-pairs squared-difference regression up to normalization: `(1/n^2) sum_{i<j}(e_i-e_j)^2 = (1/n) sum_i(e_i-mean(e))^2`. The implementation uses patient-balanced row weights; regularization is selected using inner grouped CV centered MAE. Inference centers the image features over all eligible image regions, not measured test RNA. A training-only patient-balanced population median provides the absolute intercept. This is not a learned patient-specific global abundance model. Centered MAE uses evaluation-only mean centering (not the previous median-centered metric); no oracle intercept enters exported absolute predictions. A constant comparator, geometry, reduced/local, native/local, reduced/context and native/context are evaluated.

Distance metrics enumerate horizontal and vertical positive-offset pairs at 1, 2, 4, 8 tiles, requiring measured targets at both positions. Pair difference MAE includes ties; directional concordance excludes observed ties and assigns half credit to predicted ties. Pairs are dependent, do not use them as independent samples. Summaries give equal patient weight; all analyses remain retrospective and exploratory. Absolute prediction is clipped to nonnegative abundance; relative metrics use unclipped centered predictions. No p-values or significance guarantee.

## Outputs

`specimen_metrics.csv`, `pair_metrics.csv`, `summary.csv`, `pair_summary.csv`, `predictions.csv.gz`, `tuning.csv`, `folds.json`, `receipt.json`. Human raw files never copied into outputs. `verification/` holds actual synthetic smoke output and archived human pair diagnostics. Synthetic geometry is deliberately informative; its results are not evidence of real biology. Human native texture model is unexecuted. No uncertainty, CLIP, MeanFlow, H&E transfer, independent composition adjustment or drug-response evaluation is claimed.

Decision: compare native vs reduced and geometry on the same patients, then context vs local. A gain only in ordering is not quantitative recovery. If no reliable improvement in difference MAE and centered error, do not add flow or hierarchical latent complexity on the same cohort merely to chase performance. A future confirmatory cohort must have independently verified patient identities and a prospectively frozen endpoint, model and contrast.
