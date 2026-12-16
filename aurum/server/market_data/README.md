# Market Data Engine (Step 2)

Owns all external XAU/USD market data ingestion and aggregation for the AURUM gateway:

- `oanda.ts`: Primary OANDA v20 (`XAU_USD` -> `XAU/USD`, `price=MBA`, M15 & 17:00 NY D candles + live bid/ask pricing).
- `twelvedata.ts`: Fallback Twelve Data connector with HTTP-200 JSON error detection and `ASSUMED_SPREAD_USD` disclosure.
- `budget.ts`: Per-minute & daily credit quota tracking persisted in `provider_usage`.
- `manager.ts`: 5-failure / 5-minute circuit breaker and deterministic failover with `PROVIDER_FAILOVER` logging.
- `calendar.ts` & `holidays.json`: DST-safe `America/New_York` gold trading calendar and global session detector.
- `aggregation.ts`: Deterministic local aggregation of `1h`, `4h`, and fallback `1d` bars from stored `15min` candles.
- `ingestion.ts`: Advisory-locked tick scheduler, historical backfill, and gap detection/repair.
