# Data Validation (Step 2)

Pure, deterministic candle validation (`validateCandle`) enforcing AURUM's data honesty invariants:

- Strict `XAU/USD` symbol lock and `15min`/`1d` stored timeframe lock.
- UTC ISO-8601 `"Z"` timestamp alignment (`:00/:15/:30/:45` for `15min`, `:00` for `1d`).
- Explicit completion verification (`is_complete === true` and close time `<= now`).
- Positive finite OHLC bounds (`high >= max(open, close)`, `low <= min(open, close)`, `high >= low`).
- Flags >3% single-bar jumps as `SUSPECT_MOVE` without rejecting or fabricating data.
