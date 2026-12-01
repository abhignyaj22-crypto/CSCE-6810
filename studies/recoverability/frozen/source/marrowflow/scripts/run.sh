#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=${CONFIG:-configs/smoke.yaml}
OUT=${OUT:-runs/$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$(dirname "$OUT")"
args=(--config "$CONFIG" --out "$OUT")
if [[ -n "${MANIFEST:-}" ]]; then args+=(--manifest "$MANIFEST"); fi
if [[ -n "${FROZEN_COUNTS:-}" ]]; then args+=(--frozen-counts "$FROZEN_COUNTS"); fi
python -u main.py "${args[@]}" 2>&1 | tee "${OUT}.log"
