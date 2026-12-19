#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="$ROOT/../ml-service/.venv/bin/python"

echo "Starting Independent EUR/USD ML Service on :8002..."
OMP_NUM_THREADS=1 PYTHONPATH="$ROOT/ml-service" "$PY" -m uvicorn app.main:app --app-dir "$ROOT/ml-service" --host 127.0.0.1 --port 8002 &
ML_PID=$!

echo "Starting Independent EUR/USD Gateway + UI on http://localhost:3001..."
npm --prefix "$ROOT/gateway" run dev &
GW_PID=$!

trap "kill $ML_PID $GW_PID 2>/dev/null || true" EXIT
wait
