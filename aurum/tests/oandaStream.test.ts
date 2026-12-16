import { describe, expect, it } from "vitest";
import {
  buildOandaStreamUrl,
  computeOandaStreamBackoffMs,
  NdjsonLineParser,
  parseOandaStreamPrice,
} from "../server/websocket/oandaStream.ts";

describe("OANDA NDJSON chunked stream parser", () => {
  it("reconstructs PRICE and HEARTBEAT frames split across arbitrary TCP chunks", () => {
    const parser = new NdjsonLineParser();

    const frame1 =
      '{"type":"PRICE","instrument":"XAU_USD","time":"2026-12-15T14:01:02.123456Z","closeoutBid":"2650.20","closeoutAsk":"2650.50"}';
    const frame2 =
      '{"type":"HEARTBEAT","time":"2026-12-15T14:01:05.000000Z"}';
    const frame3 =
      '{"type":"PRICE","instrument":"XAU_USD","time":"2026-12-15T14:01:07.500Z","bids":[{"price":"2651.00","liquidity":1000}],"asks":[{"price":"2651.35","liquidity":1000}]}';

    const wire = `${frame1}\r\n\n${frame2}\n${frame3}\n`;
    const encoded = new TextEncoder().encode(wire);

    // Feed in uneven 17-byte TCP chunks
    const parsed = [];
    for (let i = 0; i < encoded.length; i += 17) {
      parsed.push(...parser.push(encoded.subarray(i, i + 17)));
    }
    parsed.push(...parser.flush());

    expect(parser.parseErrors).toBe(0);
    expect(parsed).toHaveLength(3);
    expect(parsed[0]?.type).toBe("PRICE");
    expect(parsed[1]?.type).toBe("HEARTBEAT");
    expect(parsed[2]?.type).toBe("PRICE");

    const tick1 = parseOandaStreamPrice(parsed[0]!);
    expect(tick1).toEqual({
      symbol: "XAU/USD",
      bid: 2650.2,
      ask: 2650.5,
      mid: 2650.35,
      spread: 0.3,
      providerTimestamp: "2026-12-15T14:01:02.123Z",
    });

    expect(parseOandaStreamPrice(parsed[1]!)).toBeNull();

    const tick3 = parseOandaStreamPrice(parsed[2]!);
    expect(tick3).toEqual({
      symbol: "XAU/USD",
      bid: 2651,
      ask: 2651.35,
      mid: 2651.175,
      spread: 0.35,
      providerTimestamp: "2026-12-15T14:01:07.500Z",
    });
  });

  it("ignores malformed JSON lines and non-XAU_USD instruments safely", () => {
    const parser = new NdjsonLineParser();
    const out = parser.push(
      'not-json-line\n{"type":"PRICE","instrument":"EUR_USD","closeoutBid":"1.05","closeoutAsk":"1.06","time":"2026-12-15T14:01:02Z"}\n{"type":"PRICE","instrument":"XAU_USD","closeoutBid":"2655.00","closeoutAsk":"2654.00","time":"2026-12-15T14:01:03Z"}\n'
    );

    expect(parser.parseErrors).toBe(1);
    expect(out).toHaveLength(2);
    // EUR_USD rejected
    expect(parseOandaStreamPrice(out[0]!)).toBeNull();
    // Inverted ask < bid rejected
    expect(parseOandaStreamPrice(out[1]!)).toBeNull();
  });

  it("computes correct stream URLs and capped exponential backoff (2s -> 30s)", () => {
    expect(buildOandaStreamUrl("practice", "101-001-123")).toBe(
      "https://stream-fxpractice.oanda.com/v3/accounts/101-001-123/pricing/stream?instruments=XAU_USD"
    );
    expect(buildOandaStreamUrl("live", "001-004-999")).toBe(
      "https://stream-fxtrade.oanda.com/v3/accounts/001-004-999/pricing/stream?instruments=XAU_USD"
    );

    expect(computeOandaStreamBackoffMs(0)).toBe(2000);
    expect(computeOandaStreamBackoffMs(1)).toBe(4000);
    expect(computeOandaStreamBackoffMs(2)).toBe(8000);
    expect(computeOandaStreamBackoffMs(3)).toBe(16000);
    expect(computeOandaStreamBackoffMs(4)).toBe(30000);
    expect(computeOandaStreamBackoffMs(9)).toBe(30000);
  });
});
