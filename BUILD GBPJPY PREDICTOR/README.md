# BUILD GBPJPY PREDICTOR

Modular, strictly causal **GBP/JPY 1H Carry-Breakout + Selective LightGBM** trading research and evaluation engine.

- **Human-readable setup & commands:** see [HOW_TO_USE.md](HOW_TO_USE.md)
- **Full quantitative & architectural rationale:** see [DESIGN_CHOICES.md](DESIGN_CHOICES.md)

## Quick Start

```bash
PY="/Users/daye/Documents/CODE WORK/GOLD PREDICTOR/ml-service/.venv/bin/python"
$PY -m pytest tests/test_system.py -v -p no:cacheprovider   # 1. Verify causality & risk rules
$PY -m src.models.evaluate_oos                              # 2. Train <=2024 & run locked 2025-2026 OOS
```
