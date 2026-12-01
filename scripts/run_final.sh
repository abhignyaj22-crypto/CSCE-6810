#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OUT:?Set OUT to a new output directory}"
python -u main.py verify
python -u main.py report --config "${CONFIG:-configs/final.yaml}" --out "$OUT"
