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
PORT=3000
CAPITAL_ENV=demo
CAPITAL_API_KEY=PASTE_YOUR_CAPITAL_COM_API_KEY_HERE
CAPITAL_IDENTIFIER=PASTE_YOUR_CAPITAL_COM_LOGIN_EMAIL_HERE
CAPITAL_PASSWORD=PASTE_YOUR_CAPITAL_COM_API_KEY_CUSTOM_PASSWORD_HERE
AUTO_TRADE_ON_BOOT=false
EOF
  echo ""
  echo "Created aurum/.env — add your Capital.com Demo API key, email, and API custom password before starting!"
fi

echo ""
echo "=== Aurum Capital.com Edition setup complete! ==="
echo "1) Edit aurum/.env with your Capital.com Demo API credentials"
echo "   (Capital.com -> Settings -> API integrations -> Generate new key)"
echo "2) Start Aurum: npm --prefix \"$ROOT_DIR/aurum\" run dev"
echo "3) Open http://localhost:3000"
