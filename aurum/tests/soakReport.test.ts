import { describe, expect, it } from "vitest";
import { expectedSlots15m } from "../server/market_data/calendar.ts";
import { buildSoakReport } from "../server/market_data/soakReport.ts";

describe("Data integrity soak report calculation", () => {
  it("computes coverage %, duplicates, spread coverage %, and p95 latency accurately", () => {
    // Tuesday 00:00 UTC -> Wednesday 00:00 UTC (24h window with 1h NY maintenance break = 92 expected 15m slots)
    const from = new Date("2026-12-15T00:00:00.000Z");
    const to = new Date("2026-12-16T00:00:00.000Z");
    const expected = expectedSlots15m(from, to);
    expect(expected.length).toBe(92);

    const report = buildSoakReport({
      windowHours: 24,
      from,
      to,
      stored15mCandles: 90,
      duplicateCount: 0,
      invalidOhlcCount: 0,
      missingEventsByDate: [{ date: "2026-12-15", count: 2 }],
      revisionCount: 1,
      rejectedCount: 0,
      candlesWithSpreadCount: 81,
      p95IngestionLatencyS: 14.37,
      activeProvider: "oanda",
      dataStatus: "LIVE",
    });

    expect(report.expected_15m_slots).toBe(92);
    expect(report.stored_15m_candles).toBe(90);
    expect(report.coverage_pct).toBeCloseTo((90 / 92) * 100, 2);
    expect(report.duplicate_count).toBe(0);
    expect(report.invalid_ohlc_count).toBe(0);
    expect(report.spread_coverage_pct).toBe(90);
    expect(report.p95_ingestion_latency_s).toBe(14.37);
    expect(report.missing_events_by_date).toEqual([
      { date: "2026-12-15", count: 2 },
    ]);
    expect(report.revision_count).toBe(1);
    expect(report.rejected_count).toBe(0);
    expect(report.active_provider).toBe("oanda");
    expect(report.data_status).toBe("LIVE");
  });

  it("handles full weekend closure window honestly with expected_15m_slots = 0", () => {
    // Saturday 00:00 UTC -> Sunday 12:00 UTC (entirely closed)
    const from = new Date("2026-12-12T00:00:00.000Z");
    const to = new Date("2026-12-13T12:00:00.000Z");

    const report = buildSoakReport({
      windowHours: 36,
      from,
      to,
      stored15mCandles: 0,
      duplicateCount: 0,
      invalidOhlcCount: 0,
      missingEventsByDate: [],
      revisionCount: 0,
      rejectedCount: 0,
      candlesWithSpreadCount: 0,
      p95IngestionLatencyS: null,
      activeProvider: "oanda",
      dataStatus: "MARKET_CLOSED",
    });

    expect(report.expected_15m_slots).toBe(0);
    expect(report.coverage_pct).toBe(100);
    expect(report.spread_coverage_pct).toBe(0);
    expect(report.p95_ingestion_latency_s).toBeNull();
  });
});
