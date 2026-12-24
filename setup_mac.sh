#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
echo "=== Setting up Aurum on macOS in $ROOT_DIR ==="

# 1. Python venv at ml-service/.venv
PY_BIN="$(command -v python3.11 || command -v python3)"
echo "Using Python: $PY_BIN"
mkdir -p "$ROOT_DIR/ml-service"
if [ ! -d "$ROOT_DIR/ml-service/.venv" ]; then
  "$PY_BIN" -m venv "$ROOT_DIR/ml-service/.venv"
fi
"$ROOT_DIR/ml-service/.venv/bin/pip" install --upgrade pip
"$ROOT_DIR/ml-service/.venv/bin/pip" install numpy pandas scikit-learn joblib lightgbm xgboost

# 2. Node dependencies for aurum
echo "Installing Node dependencies in aurum/..."
npm --prefix "$ROOT_DIR/aurum" install

# 3. Create clean local journal files if missing
mkdir -p "$ROOT_DIR/aurum/server/config"
[ -f "$ROOT_DIR/aurum/server/config/demo_executions.json" ] || echo "[]" > "$ROOT_DIR/aurum/server/config/demo_executions.json"
[ -f "$ROOT_DIR/aurum/server/config/rule_trade_meta.json" ] || echo "{}" > "$ROOT_DIR/aurum/server/config/rule_trade_meta.json"

# 4. Template aurum/.env if missing
if [ ! -f "$ROOT_DIR/aurum/.env" ]; then
  cat << 'EOF' > "$ROOT_DIR/aurum/.env"
OANDA_ENV=practice
OANDA_API_TOKEN=PASTE_YOUR_OANDA_PRACTICE_TOKEN_HERE
OANDA_ACCOUNT_ID=PASTE_YOUR_OANDA_PRACTICE_ACCOUNT_ID_HERE
OANDA_STREAM_ENABLED=true
EOF
  echo ""
  echo "Created aurum/.env — add your OANDA Practice API token & Account ID before starting!"
fi

echo ""
echo "=== Setup complete! ==="
echo "1) Edit aurum/.env with your OANDA Practice credentials"
echo "2) Start Aurum: npm --prefix \"$ROOT_DIR/aurum\" run dev"
echo "3) Open http://localhost:3000"
