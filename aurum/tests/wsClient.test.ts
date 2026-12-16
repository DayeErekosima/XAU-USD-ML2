import { describe, expect, it } from "vitest";
import {
  buildWsUrl,
  computeReconnectDelayMs,
  KNOWN_WS_TYPES,
  parseWsEnvelope,
  shouldEnterPollingFallback,
  WS_MAX_RECONNECT_MS,
  WS_MIN_RECONNECT_MS,
} from "../src/lib/wsReconnect.ts";

describe("Frontend WebSocket reconnect & fallback logic", () => {
  it("derives ws:// and wss:// URLs cleanly from baseUrl or same-origin", () => {
    expect(buildWsUrl("", "http://localhost:3000")).toBe(
      "ws://localhost:3000/ws"
    );
    expect(buildWsUrl("", "https://aurum.example.com")).toBe(
      "wss://aurum.example.com/ws"
    );
    expect(buildWsUrl("https://gw.aurum.app/v1/", "http://localhost:3000")).toBe(
      "wss://gw.aurum.app/v1/ws"
    );
    expect(buildWsUrl("http://127.0.0.1:8080", "https://ignored.local")).toBe(
      "ws://127.0.0.1:8080/ws"
    );
  });

  it("grows exponential reconnect backoff deterministically from 1s to 30s cap", () => {
    const d0 = computeReconnectDelayMs(0);
    const d1 = computeReconnectDelayMs(1);
    const d2 = computeReconnectDelayMs(2);
    const d5 = computeReconnectDelayMs(5);
    const d10 = computeReconnectDelayMs(10);

    expect(d0).toBeGreaterThanOrEqual(WS_MIN_RECONNECT_MS);
    expect(d0).toBeLessThan(2000);
    expect(d1).toBeGreaterThan(d0);
    expect(d2).toBeGreaterThan(d1);
    expect(d5).toBeLessThanOrEqual(WS_MAX_RECONNECT_MS);
    expect(d10).toBe(WS_MAX_RECONNECT_MS);
  });

  it("enters REST polling fallback only after 3 consecutive WS failures", () => {
    expect(shouldEnterPollingFallback(0)).toBe(false);
    expect(shouldEnterPollingFallback(1)).toBe(false);
    expect(shouldEnterPollingFallback(2)).toBe(false);
    expect(shouldEnterPollingFallback(3)).toBe(true);
    expect(shouldEnterPollingFallback(7)).toBe(true);
  });

  it("parses valid { type, ts, data } envelopes and allows unknown types to be ignored safely", () => {
    const valid = parseWsEnvelope(
      '{"type":"price","ts":"2026-12-15T12:00:00.000Z","data":{"price":2650.5}}'
    );
    expect(valid).toEqual({
      type: "price",
      ts: "2026-12-15T12:00:00.000Z",
      data: { price: 2650.5 },
    });
    expect(KNOWN_WS_TYPES.has(valid!.type)).toBe(true);

    const futureType = parseWsEnvelope(
      '{"type":"prediction_update","ts":"2026-12-15T12:00:00.000Z","data":{"horizon":"15min"}}'
    );
    expect(futureType?.type).toBe("prediction_update");
    expect(KNOWN_WS_TYPES.has(futureType!.type)).toBe(false);

    expect(parseWsEnvelope("not-json")).toBeNull();
    expect(parseWsEnvelope('{"missing":"type"}')).toBeNull();
  });
});
