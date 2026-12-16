import http from "node:http";
import type { AddressInfo } from "node:net";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { WebSocket } from "ws";
import { loadConfig } from "../server/config/env.ts";
import { createLogger } from "../server/config/logger.ts";
import { createGatewayApp } from "../server/index.ts";
import type { GatewayWebSocketServer } from "../server/websocket/gatewayWs.ts";

describe("Gateway HTTP & WebSocket API integration (Steps 1–4)", () => {
  let server: http.Server;
  let wsServer: GatewayWebSocketServer;
  let baseUrl: string;
  let wsUrl: string;
  const adminToken = "test-admin-token-step2";
  const cronSecret = "test-cron-secret-step2";

  beforeAll(async () => {
    const { config } = loadConfig({
      NODE_ENV: "test",
      APP_VERSION: "0.3.0-test",
      ADMIN_TOKEN: adminToken,
      INTERNAL_CRON_SECRET: cronSecret,
      OANDA_API_TOKEN: "secret-oanda-should-not-leak",
    });

    const silentLogger = createLogger(config, {
      info: () => undefined,
      warn: () => undefined,
      error: () => undefined,
    });

    const created = createGatewayApp({
      config,
      pool: null,
      logger: silentLogger,
    });
    wsServer = created.wsServer;

    server = http.createServer(created.app);
    wsServer.attach(server);

    await new Promise<void>((resolve) => {
      server.listen(0, "127.0.0.1", () => resolve());
    });
    const addr = server.address() as AddressInfo;
    baseUrl = `http://127.0.0.1:${addr.port}`;
    wsUrl = `ws://127.0.0.1:${addr.port}/ws`;
  });

  afterAll(async () => {
    await wsServer.close();
    await new Promise<void>((resolve) => server.close(() => resolve()));
  });

  it("GET /api/market/health returns gateway, DB, provider, and ml_service summary", async () => {
    const res = await fetch(`${baseUrl}/api/market/health`);
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(body.ok).toBe(true);
    expect(body.data.service).toBe("gateway");
    expect(body.data.version).toBe("0.3.0-test");
    expect(body.data.database.status).toBe("NOT_CONFIGURED");
    expect(body.data.provider).toEqual({
      active: "oanda",
      configured: false,
      circuit_state: "CLOSED",
      last_success_at: null,
    });
    expect(body.data.ml_service).toEqual({
      configured: false,
      status: "NOT_CONFIGURED",
      latency_ms: null,
    });
    expect(body.meta.symbol).toBe("XAU/USD");
    expect(JSON.stringify(body)).not.toContain("secret-oanda-should-not-leak");
  });

  it("GET /api/system/config-status returns booleans only", async () => {
    const res = await fetch(`${baseUrl}/api/system/config-status`);
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(body.ok).toBe(true);
    expect(body.data).toEqual({
      activeProvider: "oanda",
      fallbackProvider: "twelvedata",
      oandaEnv: "practice",
      oanda: false,
      twelveData: false,
      database: false,
      gemini: false,
      adminToken: true,
      mlService: false,
      finnhub: false,
      fred: false,
    });
  });

  it("Step 2 market endpoints return honest NOT_CONFIGURED payloads and reject non-XAU/USD with 400", async () => {
    const priceRes = await fetch(`${baseUrl}/api/market/price`);
    expect(priceRes.status).toBe(200);
    const priceBody = await priceRes.json();
    expect(priceBody.ok).toBe(true);
    expect(priceBody.meta.data_status).toBe("NOT_CONFIGURED");
    expect(priceBody.data.price).toBeNull();
    expect(priceBody.data.spread_is_assumed).toBe(true);

    const candlesRes = await fetch(
      `${baseUrl}/api/market/candles?timeframe=1h&limit=50`
    );
    expect(candlesRes.status).toBe(200);
    const candlesBody = await candlesRes.json();
    expect(candlesBody.ok).toBe(true);
    expect(candlesBody.data.timeframe).toBe("1h");
    expect(candlesBody.data.candles).toEqual([]);

    const historyRes = await fetch(
      `${baseUrl}/api/market/history?timeframe=15min&page_size=100`
    );
    expect(historyRes.status).toBe(200);
    const historyBody = await historyRes.json();
    expect(historyBody.ok).toBe(true);
    expect(historyBody.data.gaps).toEqual([]);

    const statusRes = await fetch(`${baseUrl}/api/market/status`);
    expect(statusRes.status).toBe(200);
    const statusBody = await statusRes.json();
    expect(statusBody.ok).toBe(true);
    expect(statusBody.data.active_provider).toBe("oanda");
    expect(statusBody.data.data_status).toBe("NOT_CONFIGURED");
    expect(statusBody.data.circuit_state).toBe("CLOSED");

    const dqRes = await fetch(`${baseUrl}/api/market/data-quality?limit=25`);
    expect(dqRes.status).toBe(200);
    const dqBody = await dqRes.json();
    expect(dqBody.ok).toBe(true);
    expect(dqBody.data.events).toEqual([]);

    for (const ep of [
      "/api/market/price",
      "/api/market/candles",
      "/api/market/status",
      "/api/market/history",
      "/api/market/data-quality",
    ]) {
      const badSymbolRes = await fetch(`${baseUrl}${ep}?symbol=BTC/USD`);
      expect(badSymbolRes.status).toBe(400);
      const badSymbolBody = await badSymbolRes.json();
      expect(badSymbolBody.ok).toBe(false);
      expect(badSymbolBody.error.code).toBe("VALIDATION_ERROR");
    }
  });

  it("enforces X-Admin-Token on admin endpoints and X-Cron-Secret on /internal/cron/tick", async () => {
    for (const adminEp of [
      "/api/admin/backfill",
      "/api/admin/gap-repair",
      "/api/admin/poll-now",
      "/api/diagnostics/selftest",
    ]) {
      const unauth = await fetch(`${baseUrl}${adminEp}`, { method: "POST" });
      expect(unauth.status).toBe(401);
    }

    const unauthCron = await fetch(`${baseUrl}/internal/cron/tick`, {
      method: "POST",
    });
    expect(unauthCron.status).toBe(401);

    const authCron = await fetch(`${baseUrl}/internal/cron/tick`, {
      method: "POST",
      headers: { "X-Cron-Secret": cronSecret },
    });
    expect(authCron.status).toBe(200);
    const cronBody = await authCron.json();
    expect(cronBody.ok).toBe(true);
    expect(cronBody.data.skipped_reason).toBe("NOT_CONFIGURED");
  });

  it("GET /api/admin/soak-report enforces X-Admin-Token and validates hours parameter", async () => {
    const unauth = await fetch(`${baseUrl}/api/admin/soak-report`);
    expect(unauth.status).toBe(401);

    const invalidHours = await fetch(
      `${baseUrl}/api/admin/soak-report?hours=9999`,
      {
        headers: { "X-Admin-Token": adminToken },
      }
    );
    expect(invalidHours.status).toBe(400);

    const valid = await fetch(`${baseUrl}/api/admin/soak-report?hours=48`, {
      headers: { "X-Admin-Token": adminToken },
    });
    expect(valid.status).toBe(200);
    const body = await valid.json();
    expect(body.ok).toBe(true);
    expect(body.data.window_hours).toBe(48);
    expect(body.data.duplicate_count).toBe(0);
    expect(body.data.invalid_ohlc_count).toBe(0);
    expect(body.data.active_provider).toBe("oanda");
    expect(Array.isArray(body.data.missing_events_by_date)).toBe(true);
  });

  it("WebSocket /ws delivers initial status + price, ignores unknown types, and supports resync", async () => {
    const messages = await new Promise<Array<{ type: string; ts: string }>>(
      (resolve, reject) => {
        const received: Array<{ type: string; ts: string }> = [];
        let resyncSent = false;
        const ws = new WebSocket(wsUrl);
        const timer = setTimeout(() => {
          ws.terminate();
          reject(new Error("WebSocket /ws integration test timed out"));
        }, 4_000);

        ws.on("error", (err) => {
          clearTimeout(timer);
          reject(err);
        });

        ws.on("message", (raw) => {
          const parsed = JSON.parse(raw.toString("utf8")) as {
            type: string;
            ts: string;
          };
          received.push(parsed);

          if (
            !resyncSent &&
            received.some((m) => m.type === "status") &&
            received.some((m) => m.type === "price")
          ) {
            resyncSent = true;
            ws.send(JSON.stringify({ type: "future_unknown_type", foo: 1 }));
            ws.send(
              JSON.stringify({
                type: "resync",
                since: new Date(Date.now() - 3600_000).toISOString(),
              })
            );
            return;
          }

          if (resyncSent && received.length >= 4) {
            clearTimeout(timer);
            ws.close(1000, "test done");
            resolve(received);
          }
        });
      }
    );

    expect(messages.filter((m) => m.type === "status").length).toBeGreaterThanOrEqual(2);
    expect(messages.filter((m) => m.type === "price").length).toBeGreaterThanOrEqual(2);
  });

  it("Steps 6 & 8 ML proxy routes return honest 503 NOT_CONFIGURED and reject non-XAU/USD with 400", async () => {
    for (const ep of [
      "/api/ml/health",
      "/api/analysis/indicators/latest?timeframe=15min",
      "/api/analysis/indicators/series?timeframe=15min&names=ema_9",
      "/api/analysis/catalog",
      "/api/analysis/snapshot?timeframe=15min",
      "/api/analysis/patterns?timeframe=15min",
      "/api/analysis/levels?timeframe=15min",
      "/api/analysis/structure?timeframe=15min",
      "/api/analysis/regime?timeframe=15min",
      "/api/analysis/mtf",
    ]) {
      const res = await fetch(`${baseUrl}${ep}`);
      expect(res.status).toBe(503);
      const body = await res.json();
      expect(body.ok).toBe(false);
      expect(body.error.code).toBe("NOT_CONFIGURED");

      const sep = ep.includes("?") ? "&" : "?";
      const badSym = await fetch(`${baseUrl}${ep}${sep}symbol=ETH/USD`);
      expect(badSym.status).toBe(400);
    }
  });

  it("Step 9 context routes return honest NOT_CONFIGURED envelopes and reject non-XAU/USD with 400", async () => {
    const riskRes = await fetch(`${baseUrl}/api/context/event-risk`);
    expect(riskRes.status).toBe(200);
    const riskBody = await riskRes.json();
    expect(riskBody.ok).toBe(true);
    expect(riskBody.meta.data_status).toBe("NOT_CONFIGURED");
    expect(riskBody.data.in_risk_window).toBe(false);

    const calRes = await fetch(`${baseUrl}/api/context/calendar`);
    expect(calRes.status).toBe(200);
    const calBody = await calRes.json();
    expect(calBody.ok).toBe(true);
    expect(calBody.data.events).toEqual([]);

    const macroRes = await fetch(`${baseUrl}/api/context/macro`);
    expect(macroRes.status).toBe(200);
    const macroBody = await macroRes.json();
    expect(macroBody.ok).toBe(true);
    expect(macroBody.data.series).toHaveLength(4);
    expect(
      macroBody.data.series.find(
        (s: { series_id: string }) => s.series_id === "DTWEXBGS"
      )?.label
    ).toContain("Broad USD");

    const statusRes = await fetch(`${baseUrl}/api/context/status`);
    expect(statusRes.status).toBe(200);
    const statusBody = await statusRes.json();
    expect(statusBody.ok).toBe(true);
    expect(statusBody.data.finnhub.status).toBe("NOT_CONFIGURED");
    expect(statusBody.data.fred.status).toBe("NOT_CONFIGURED");

    const badSym = await fetch(
      `${baseUrl}/api/context/macro?symbol=EUR/USD`
    );
    expect(badSym.status).toBe(400);
  });

  it("POST /api/diagnostics/selftest runs all 15 Steps 1–9 checks with 0 persisted rows", async () => {
    const authRes = await fetch(`${baseUrl}/api/diagnostics/selftest`, {
      method: "POST",
      headers: { "X-Admin-Token": adminToken },
    });
    expect(authRes.status).toBe(200);
    const body = await authRes.json();
    expect(body.ok).toBe(true);
    expect(body.data.overall).toBe("PARTIAL");
    expect(body.data.zero_rows_persisted).toBe(true);

    const names = body.data.checks.map((c: { name: string }) => c.name);
    expect(names).toEqual([
      "config_loaded",
      "db_connect",
      "migrations_applied",
      "candle_insert_roundtrip",
      "candle_constraint_rejects_invalid",
      "calendar_dst_sanity",
      "htf_aggregation_sanity",
      "active_provider_connectivity",
      "ingest_idempotency",
      "ws_loopback_handshake",
      "snapshot_freshness",
      "ml_service_reachable",
      "finnhub_status",
      "fred_status",
      "event_risk_computes",
    ]);

    const byName = Object.fromEntries(
      body.data.checks.map((c: { name: string; status: string }) => [
        c.name,
        c.status,
      ])
    );
    expect(byName.config_loaded).toBe("PASS");
    expect(byName.calendar_dst_sanity).toBe("PASS");
    expect(byName.htf_aggregation_sanity).toBe("PASS");
    expect(byName.ws_loopback_handshake).toBe("PASS");
    expect(byName.event_risk_computes).toBe("PASS");
    expect(byName.db_connect).toBe("SKIPPED");
    expect(byName.active_provider_connectivity).toBe("SKIPPED");
    expect(byName.ingest_idempotency).toBe("SKIPPED");
    expect(byName.snapshot_freshness).toBe("SKIPPED");
    expect(byName.ml_service_reachable).toBe("SKIPPED");
    expect(byName.finnhub_status).toBe("SKIPPED");
    expect(byName.fred_status).toBe("SKIPPED");
  });
});
