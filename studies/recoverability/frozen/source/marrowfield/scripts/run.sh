#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
args=(--config "${CONFIG:-configs/smoke.yaml}" --out "${OUT:?set OUT}")
if [[ -n "${MANIFEST:-}" ]]; then args+=(--manifest "$MANIFEST" --frozen-counts "${FROZEN_COUNTS:?}" --folds "${FOLDS:?}"); fi
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python main.py "${args[@]}"
