# Marrow Research — final development-cohort release

Unified entry point for frozen MarrowFlow and MarrowField pipelines, their original audits, and a final spatial ordinal distribution transport experiment on the existing human OOF archives. This is a research prototype, not a clinically validated algorithm. Development is closed; do not tune on these ten patients again.

## Quick reference

```bash
python -m pip install -r requirements.txt
python main.py verify
python -m unittest discover -s tests -v
OUT=runs/final bash scripts/run.sh
python main.py reproduce --out runs/frozen_audits
```

The actual completed results are in `verification/ordinal/`, plus frozen evidence and prior tests. Verification and final analysis require no GPU, raw inputs, or new server execution. Use a new output path for each run. The YAML configuration is JSON-compatible YAML. The original training workflows are accessible through a single root dispatcher while their implementations and original evidence remain immutable:

```bash
python -m pip install -r frozen/source/marrowfield/requirements.txt
python main.py field --config configs/smoke.yaml --out runs/field_smoke
python -m pip install -r frozen/source/marrowflow/requirements.txt
python main.py flow --config configs/smoke.yaml --out runs/flow_smoke
```

Human training requires original checksummed data and appropriate raw input flags, as specified in each frozen README. This final experiment does not retrain models. No recommendation to run another human experiment on this cohort. The original Phase 10 repository remains a separate upstream reference, not copied into the local release. Four previous real research worktrees are preserved as `frozen/source/marrowflow_worktrees.bundle`; independent research agents were unavailable. Historical implementations are not rewritten or falsely claimed to be a single training architecture. The final new module uses `EmpiricalLaw`, `OrdinalTransport`, `FrozenPredictions`, and `Study` classes with a single CLI. See [method](docs/METHOD.md), [literature](docs/LITERATURE.md), [findings](docs/FINAL_DECISION.md), and [frozen findings](frozen/docs/FINAL_FINDINGS.md).

## GitHub integration

No remote mutation was performed. The source/evidence archive is self-contained; local Git history is in the companion bundle. To integrate into an existing checkout, import the bundle into a fresh local branch, inspect data permissions and decide whether to retain evidence in a private location. Do not replace or force-push the existing main branch. A safe subtree command is documented in `docs/INTEGRATION.md`. No patient archives were published remotely.
