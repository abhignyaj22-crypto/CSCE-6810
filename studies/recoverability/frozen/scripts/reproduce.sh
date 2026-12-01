#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python main.py reproduce --out "${OUT:-runs/closeout}"
