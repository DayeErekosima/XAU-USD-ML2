#!/usr/bin/env bash
# Packs GOLD PREDICTOR cleanly for transfer to Windows (excludes Mac node_modules & .venv, keeps .env & trained models)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_ZIP="$HOME/Desktop/AURUM_FOR_WINDOWS.zip"

rm -f "$OUT_ZIP"
cd "$(dirname "$ROOT_DIR")"
zip -r "$OUT_ZIP" "$(basename "$ROOT_DIR")" \
  -x "*/node_modules/*" \
  -x "*/.venv/*" \
  -x "*/__pycache__/*" \
  -x "*/.pytest_cache/*" \
  -x "*/dist/*" \
  -x "*.DS_Store"

echo "Created: $OUT_ZIP ($(du -h "$OUT_ZIP" | awk '{print $1}'))"
echo "Copy this zip to your Windows PC, unzip it, and run scripts\\windows_setup.ps1"
