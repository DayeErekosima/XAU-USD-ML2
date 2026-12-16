import { describe, expect, it, vi } from "vitest";
import { loadConfig } from "../server/config/env.ts";
import { createLogger } from "../server/config/logger.ts";
import { MlClientError, MlServiceClient } from "../server/ml_client/index.ts";

function makeClient(opts: {
  token?: string;
  fetchFn?: typeof fetch;
  timeoutMs?: number;
  nowFn?: () => number;
}) {
  const { config } = loadConfig({
    NODE_ENV: "test",
    ML_SERVICE_URL: "http://ml.internal:8001",
    ML_SERVICE_TOKEN: opts.token,
  });
  const logger = createLogger(config, {
    info: () => undefined,
    warn: () => undefined,
    error: () => undefined,
  });
  return new MlServiceClient(config, logger, {
    fetchFn: opts.fetchFn,
    timeoutMs: opts.timeoutMs ?? 200,
    circuitFailureThreshold: 5,
    circuitOpenMs: 60_000,
    nowFn: opts.nowFn,
  });
}

describe("server/ml_client — X-Service-Token, timeout, circuit breaker, validation & candle cache", () => {
  it("returns NOT_CONFIGURED when ML_SERVICE_TOKEN is missing", async () => {
    const client = makeClient({ token: undefined });
    await expect(client.getHealth()).rejects.toMatchObject({
      code: "NOT_CONFIGURED",
      retryable: false,
    });
    const summary = await client.getHealthSummary();
    expect(summary).toEqual({
      configured: false,
      status: "NOT_CONFIGURED",
      latency_ms: null,
    });
  });

  it("sends X-Service-Token header, validates response with Zod, and caches by (endpoint, timeframe, latest_candle_ts)", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(async (url, init) => {
      const headers = new Headers(init?.headers);
      expect(headers.get("X-Service-Token")).toBe("ml-secret-token");
      expect(String(url)).toContain("/v1/indicators/latest?timeframe=15min");
      return new Response(
        JSON.stringify({
          ok: true,
          data: {
            timeframe: "15min",
            as_of_candle: "2026-12-15T12:00:00.000Z",
            volume_type: "tick",
            values: { rsi_14: 58.4, ema_9: 2651.2 },
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    });

    const client = makeClient({ token: "ml-secret-token", fetchFn: fetchMock });

    const first = await client.getIndicatorsLatest(
      "15min",
      "2026-12-15T12:00:00.000Z"
    );
    const second = await client.getIndicatorsLatest(
      "15min",
      "2026-12-15T12:00:00.000Z"
    );
    expect(first.values.rsi_14).toBe(58.4);
    expect(second.values.ema_9).toBe(2651.2);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // New candle timestamp bypasses previous cache key
    await client.getIndicatorsLatest("15min", "2026-12-15T12:15:00.000Z");
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("rejects malformed ml-service payloads via Zod validation", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(
        JSON.stringify({
          timeframe: "invalid-tf",
          values: "not-an-object",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      )
    );

    const client = makeClient({ token: "ml-secret-token", fetchFn: fetchMock });
    await expect(
      client.getIndicatorsLatest("15min", null)
    ).rejects.toThrow(MlClientError);
    await expect(
      client.getIndicatorsLatest("15min", null)
    ).rejects.toMatchObject({
      code: "UNAVAILABLE",
    });
  });

  it("aborts slow ml-service calls after configured timeout", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockImplementation(
      (_url, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => {
            const err = new Error("Request aborted");
            err.name = "AbortError";
            reject(err);
          });
        })
    );

    const client = makeClient({
      token: "ml-secret-token",
      fetchFn: fetchMock,
      timeoutMs: 30,
    });
    await expect(client.getHealth()).rejects.toMatchObject({
      code: "UNAVAILABLE",
      retryable: true,
    });
  });

  it("opens circuit breaker after 5 consecutive failures for 60s and closes after cooldown", async () => {
    let now = 1_000_000;
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValue(new Response("Service down", { status: 503 }));

    const client = makeClient({
      token: "ml-secret-token",
      fetchFn: fetchMock,
      nowFn: () => now,
    });

    for (let i = 0; i < 5; i++) {
      await expect(client.getHealth()).rejects.toMatchObject({
        code: "UNAVAILABLE",
      });
    }

    expect(client.isCircuitOpen()).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(5);

    // 6th call short-circuits without hitting fetch
    await expect(client.getHealth()).rejects.toMatchObject({
      code: "UNAVAILABLE",
    });
    expect(fetchMock).toHaveBeenCalledTimes(5);

    // Advance past 60s cooldown and return healthy response
    now += 61_000;
    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ service: "ml-service", status: "ok" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );
    const health = await client.getHealth();
    expect(health.status).toBe("ok");
    expect(client.isCircuitOpen()).toBe(false);
  });
});
