# MarrowP — proposal-aligned molecular recoverability

Final retrospective development-cohort release, 2026-12-01. The original hypothesis is not established. Neighborhood-level fixed Wnt/adhesion recovery is promising exploratory evidence; the marker studies are distinct. This is not a clinical application.

Read [scientific report](docs/FINAL_REPORT.md), [mathematical protocol](docs/METHODOLOGY.md), [literature map](docs/LITERATURE_MAP.md), and [branch reconciliation](docs/BRANCH_AUDIT.md). The unchanged submitted proposal is retained privately. `verification/final/` holds computed results.

## Reproduction without raw assays or GPU

Python 3.11+ in a fresh environment:

```sh
python -m pip install -r requirements-final.txt
python main.py verify
python -m unittest discover -s tests -v
OUT=runs/report bash scripts/run_final.sh
```

Use a new output directory. No rerun or log upload is required to read the supplied results. Historical training retains separate dependencies.

## Assemble the complete Git repository

The ZIP contains the executable evidence pipeline and previous marker-study code and data. The nine GitHub branch snapshots are pinned in `resources/branches.json`, not embedded. The assembler clones the source, tags all nine snapshots under `frozen/*`, selects geometric-field as base, retains its entry point as `branch_main.py`, and overlays the final pipeline. It rejects unexpected differences or collisions. Network cloning was blocked here; fixture assembly passed. No remote commit or push is made.

```sh
python scripts/assemble.py --target ../marrowp_final_repository
# Or use a complete local clone:
# python scripts/assemble.py --source /absolute/path/to/marrowp --target ../marrowp_final_repository
cd ../marrowp_final_repository
python main.py verify
```

Keep the repository private unless the proposal and all human-derived artifacts are cleared for release. Review previously tracked evidence as well as ignored files.

## Optional raw-data analysis (not necessary for closeout)

After assembly, historical commands remain available: `program-screen`, `human-research`, `geometric`, `research-smoke`, `final-report`, `verify-evidence`, `matched-reliability`. Use `--help` for the exact interface, the upstream dependencies and a reviewed 21-biopsy manifest. After constructing the full-panel cache through `human-research`, run the amended matched-control benchmark:

```sh
python main.py program-benchmark --cache /path/to/reviewed_full_panel_cache \
  --config configs/program_benchmark.yaml --out runs/program_benchmark
```

This rejects provisional identities and invalid cohort/counts. Its tests are synthetic, not human performance. The freeze decision is not conditional on running it.

Root `main.py` dispatches research tasks. `marrow_final/` contains data contracts, fold-local transformations, models, validation and reporting. `configs/` and `resources/` freeze settings and identity. `studies/recoverability/` preserves MarrowFlow, MarrowField and SODT. `evidence/` holds source-linked extracts. Historical `marrow/` modules are retained intact after assembly.
