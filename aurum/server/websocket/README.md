# Gateway WebSocket & Live Pricing Stream

Implemented in Steps 3–4:

- **`gatewayWs.ts`** (`GatewayWebSocketServer`): Mounted at `/ws` on the single shared HTTP server. Immediately pushes current `status` and `price` on connect, broadcasts `{ type, ts, data }` events (`price`, `candle_closed`, `status`, `heartbeat`), supports client `{"type":"resync","since":"<UTC>"}` (up to 20 missed 15m bars), enforces a 500-client cap, runs 25s ping/pong liveness cleanup, and shuts down cleanly on `SIGTERM`.
- **`oandaStream.ts`** (`OandaPricingStream` + `NdjsonLineParser`): Connects to OANDA's HTTP NDJSON pricing stream for `XAU_USD` when `OANDA_STREAM_ENABLED=true`, updating live `bid`/`ask`/`mid`/`spread` and ephemeral forming 15m candle OHLC, broadcasting `/ws` `price` updates (max 4/sec), flushing `market_snapshot` to Postgres every 2s, and automatically falling back to REST polling (`DELAYED`) with exponential backoff reconnect (2s -> 30s) on disconnect.
