# AURUM Gateway REST & WebSocket API Reference (Steps 6, 8 & 9)

All `/api/*` and `/internal/*` endpoints return a canonical JSON envelope with UTC ISO-8601 timestamps ending in `"Z"`.
Any `?symbol=` query parameter other than `XAU/USD` returns `HTTP 400 VALIDATION_ERROR`.

## Response Envelopes

### Success
```json
{
  "ok": true,
  "data": {},
  "meta": {
    "symbol": "XAU/USD",
    "data_status": "LIVE",
    "source": "oanda",
    "as_of": "2026-12-15T12:00:00.000Z",
    "generated_at": "2026-12-15T12:00:00.000Z",
    "notes": []
  }
}
```

### Error
```json
{
  "ok": false,
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Unsupported symbol \"EUR/USD\". AURUM supports \"XAU/USD\" exclusively.",
    "retryable": false
  },
  "meta": {
    "symbol": "XAU/USD",
    "data_status": "NOT_CONFIGURED",
    "source": "gateway",
    "as_of": "2026-12-15T12:00:00.000Z",
    "generated_at": "2026-12-15T12:00:00.000Z",
    "notes": []
  }
}
```

### Error Codes
`NOT_CONFIGURED` (503) | `NOT_IMPLEMENTED` (501) | `PROVIDER_ERROR` (502) | `RATE_LIMITED` (429) | `VALIDATION_ERROR` (400) | `NOT_FOUND` (404) | `UNAVAILABLE` (503) | `UNAUTHORIZED` (401) | `INTERNAL` (500)

---

## WebSocket Endpoint (`WS /ws`)

Mounted on the same HTTP server as the REST API (max 500 concurrent clients, 25s ping/pong liveness and heartbeat).

### Wire Envelope
Every server-to-client message uses:
```json
{ "type": "price", "ts": "2026-12-15T12:00:00.000Z", "data": {} }
```
Clients **must** ignore unknown `type` values for forward compatibility.

### Server Broadcast Types
- `status`: Immediately sent on connect and on state changes (`MarketStatusPayload`).
- `price`: Immediately sent on connect, on live OANDA stream ticks (throttled to max 4/sec), and on polling ticks (`MarketPricePayload` including ephemeral `forming_candle`).
- `candle_closed`: `{ timeframe: "15min" | "1d", candle: Candle }` emitted when newly validated completed bars are persisted.
- `analysis_updated`: `{ as_of_candle: string }` emitted immediately after newly closed candles are persisted (and ML proxy cache cleared) so clients refresh indicators, swings, patterns, and 4-TF alignment automatically.
- `heartbeat`: `{ server_time, clients }` emitted every 25 seconds alongside WebSocket protocol ping/pong.

### Client-to-Server Commands
- `{"type": "resync", "since": "<UTC ISO-8601>"}`: Returns up to 20 missed completed `15min` candles strictly after `since` (as `candle_closed` frames) followed by current `status` and `price`.

---

## Public Read Endpoints (Market Data)

### `GET /api/market/health`
Returns gateway service metadata, uptime, server UTC time, PostgreSQL connection & migration status, boolean `config`, `provider: { active, configured, circuit_state, last_success_at }`, and `ml_service: { configured, status, latency_ms }`.

### `GET /api/system/config-status`
Returns read-only boolean configuration flags (`activeProvider`, `fallbackProvider`, `oandaEnv`, `oanda`, `twelveData`, `database`, `gemini`, `adminToken`, `mlService`, `finnhub`, `fred`). Never exposes secret values.

### `GET /api/market/price`
Returns latest XAU/USD snapshot: `{ price, bid, ask, spread, bid_ask_available, spread_is_assumed, forming_candle, previous_close, daily_change_abs, daily_change_pct, sessions, provider, provider_timestamp, fetched_at, age_seconds, volume, volume_type }`.

### `GET /api/market/candles`
Query params: `timeframe` (`15min | 1h | 4h | 1d`, default `15min`), `limit` (`1..2000`, default `200`), `before`, `after`, `include_forming` (`true | false`).

### `GET /api/market/history`
Query params: `timeframe` (`15min | 1d`), `start`, `end`, `cursor`, `page_size` (`1..5000`, default `500`).

### `GET /api/market/status`
Returns provider, calendar, session, credit budget, stored candle counts, gap counts, and backfill progress.

### `GET /api/market/data-quality`
Query params: `limit` (`1..500`, default `100`), optional `type`.

---

## ML Service Proxy Endpoints (Steps 6 & 8)

All routes authenticate server-to-server against `ML_SERVICE_URL` with header `X-Service-Token`, enforce an 8s timeout, 5-failure/60s circuit breaker, Zod response validation, and in-memory caching keyed by `(endpoint, timeframe, latest_candle_ts)`. Return `503 NOT_CONFIGURED` / `UNAVAILABLE` cleanly when unconfigured or offline.

- `GET /api/ml/health` -> `ml-service /v1/health`
- `GET /api/analysis/indicators/latest?timeframe=15min|1h|4h|1d` -> `/v1/indicators/latest`
- `GET /api/analysis/indicators/series?timeframe=&names=&start=&end=&limit=` -> `/v1/indicators/series`
- `GET /api/analysis/catalog` -> `/v1/indicators/catalog`
- `GET /api/analysis/snapshot?timeframe=15min|1h` -> `/v1/analysis/snapshot`
- `GET /api/analysis/patterns?timeframe=&start=&end=` -> `/v1/analysis/patterns`
- `GET /api/analysis/levels?timeframe=` -> `/v1/analysis/levels`
- `GET /api/analysis/structure?timeframe=&start=&end=` -> `/v1/analysis/structure`
- `GET /api/analysis/regime?timeframe=&start=&end=` -> `/v1/analysis/regime/series`
- `GET /api/analysis/mtf` -> `/v1/analysis/mtf` (all 4 timeframes: `15min`, `1h`, `4h`, `1d`)

---

## Macro & Economic Context Endpoints (Step 9)

- `GET /api/context/event-risk`: Evaluates the configured `-EVENT_RISK_BEFORE_MIN / +EVENT_RISK_AFTER_MIN` (default `±30m`) lockout window around high-impact US macro events (`in_risk_window`, `active_event`, `next_event`, `minutes_to_next_event`).
- `GET /api/context/calendar?from=&to=&impact=high|medium|low`: Returns normalized US + G7 Gold macro driver events stored in `economic_events` (Finnhub).
- `GET /api/context/macro`: Returns latest values, 1D/5D deltas, conservative `available_at`, and 60-day history for FRED series `DFII10`, `DGS10`, `DTWEXBGS` (explicitly labelled Trade-Weighted Broad US Dollar Index, not intraday ICE DXY), and `T10YIE`.
- `GET /api/context/status`: Returns per-provider readiness and last fetch error (`finnhub`, `fred`), including graceful `UNAVAILABLE` plan status on Finnhub 401/403.

---

## Protected Admin & Scheduler Endpoints

- `POST /api/admin/backfill` (`X-Admin-Token`)
- `POST /api/admin/gap-repair` (`X-Admin-Token`)
- `POST /api/admin/poll-now` (`X-Admin-Token`)
- `GET /api/admin/soak-report?hours=48` (`X-Admin-Token`)
- `POST /api/diagnostics/selftest` (`X-Admin-Token`): Runs all **15** checks (`config_loaded`, `db_connect`, `migrations_applied`, `candle_insert_roundtrip`, `candle_constraint_rejects_invalid`, `calendar_dst_sanity`, `htf_aggregation_sanity`, `active_provider_connectivity`, `ingest_idempotency`, `ws_loopback_handshake`, `snapshot_freshness`, `ml_service_reachable`, `finnhub_status`, `fred_status`, `event_risk_computes`) with `zero_rows_persisted: true`.
- `POST /internal/cron/tick` (`X-Cron-Secret`)
