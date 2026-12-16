#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ML_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ML_DIR"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
"$ML_DIR/.venv/bin/python" -m app.retrain --horizons 1d,1h,15min --source daily_cron_1705_ny
