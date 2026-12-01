#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python main.py verify
python -m unittest discover -s tests -v
python main.py ordinal --config "${CONFIG:-configs/ordinal.yaml}" --out "${OUT:-runs/ordinal}"
