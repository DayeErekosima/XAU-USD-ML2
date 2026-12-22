#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="$ROOT/../ml-service/.venv/bin/python"
echo "Starting GBP/JPY ML Service (:8003) & Pulsefolio Gateway (:3002)..."
(cd "$ROOT/ml-service" && "$PY" -m uvicorn app.main:app --host 127.0.0.1 --port 8003) &
ML_PID=$!
(cd "$ROOT/gateway" && node server.mjs) &
GW_PID=$!
trap "kill $ML_PID $GW_PID 2>/dev/null || true" EXIT
wait
