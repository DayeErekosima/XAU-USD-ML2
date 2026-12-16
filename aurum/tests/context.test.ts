import { describe, expect, it, vi } from "vitest";
import { loadConfig } from "../server/config/env.ts";
import { createLogger } from "../server/config/logger.ts";
import {
  computeEventRisk,
  fetchFinnhubEconomicCalendar,
  parseFinnhubCalendarResponse,
} from "../server/context/finnhub.ts";
import {
  buildMacroSeriesSummary,
  computeFredAvailableAt,
  FRED_SERIES_METADATA,
  parseFredObservationsResponse,
} from "../server/context/fred.ts";
import type { EconomicEventItem } from "../shared/contracts.ts";

describe("server/context/finnhub — calendar parser, 403 degradation, and ±30m event-risk boundaries", () => {
  it("filters US + G7 high-impact gold drivers and excludes irrelevant releases", () => {
    const fixture = {
      economicCalendar: [
        {
          country: "US",
          event: "FOMC Interest Rate Decision",
          impact: "high",
          time: "2026-12-16 19:00:00",
          actual: null,
          estimate: 4.25,
          prev: 4.5,
          unit: "%",
        },
        {
          country: "US",
          event: "Core CPI YoY",
          impact: "3",
          time: "2026-12-12 13:30:00",
          actual: 2.9,
          estimate: 3.0,
          prev: 3.1,
          unit: "%",
        },
        {
          country: "DE",
          event: "Germany CPI YoY",
          impact: "high",
          time: "2026-12-13 07:00:00",
          estimate: 2.2,
          prev: 2.1,
          unit: "%",
        },
        {
          country: "BR",
          event: "Brazil Business Confidence",
          impact: "low",
          time: "2026-12-14 12:00:00",
        },
        {
          country: "US",
          event: "Redbook Retail Index Minor",
          impact: "low",
          time: "2026-12-14 13:55:00",
        },
      ],
    };

    const events = parseFinnhubCalendarResponse(fixture);
    expect(events).toHaveLength(3);
    expect(events[0]?.category).toBe("INFLATION");
    expect(events[0]?.country).toBe("US");
    expect(events[1]?.country).toBe("DE");
    expect(events[2]?.category).toBe("CENTRAL_BANK");
    expect(events[2]?.scheduled_at).toBe("2026-12-16T19:00:00.000Z");
  });

  it("handles Finnhub HTTP 403 gracefully as UNAVAILABLE with explicit plan note", async () => {
    const { config } = loadConfig({
      NODE_ENV: "test",
      FINNHUB_API_KEY: "finnhub-free-key",
    });
    const logger = createLogger(config, {
      info: () => undefined,
      warn: () => undefined,
      error: () => undefined,
    });
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValue(new Response("Forbidden", { status: 403 }));

    const result = await fetchFinnhubEconomicCalendar({
      config,
      logger,
      fromDate: "2026-12-15",
      toDate: "2026-12-22",
      fetchFn: fetchMock,
    });

    expect(result.ok).toBe(false);
    expect(result.status).toBe("UNAVAILABLE");
    expect(result.error).toBe(
      "Finnhub economic calendar not enabled on current plan"
    );
  });

  it("computes ±30m event-risk lockout window accurately at exact boundaries", () => {
    const eventTime = "2026-12-16T19:00:00.000Z";
    const events: EconomicEventItem[] = [
      {
        id: 1,
        provider: "finnhub",
        provider_event_id: null,
        country: "US",
        event: "FOMC Interest Rate Decision",
        category: "FOMC",
        impact: "high",
        scheduled_at: eventTime,
        actual: null,
        forecast: 4.25,
        previous: 4.5,
        unit: "%",
        fetched_at: eventTime,
        updated_at: eventTime,
      },
    ];

    // 31 min before -> outside risk window
    const before31 = computeEventRisk(
      events,
      new Date("2026-12-16T18:29:00.000Z"),
      30,
      30
    );
    expect(before31.in_risk_window).toBe(false);
    expect(before31.next_high_impact?.minutes_until).toBe(31);

    // Exactly 30 min before -> inside risk window
    const before30 = computeEventRisk(
      events,
      new Date("2026-12-16T18:30:00.000Z"),
      30,
      30
    );
    expect(before30.in_risk_window).toBe(true);
    expect(before30.active_events[0]?.event).toBe("FOMC Interest Rate Decision");

    // Exactly 30 min after -> still inside risk window
    const after30 = computeEventRisk(
      events,
      new Date("2026-12-16T19:30:00.000Z"),
      30,
      30
    );
    expect(after30.in_risk_window).toBe(true);

    // 31 min after -> outside risk window
    const after31 = computeEventRisk(
      events,
      new Date("2026-12-16T19:31:00.000Z"),
      30,
      30
    );
    expect(after31.in_risk_window).toBe(false);
    expect(after31.active_events).toHaveLength(0);
  });
});

describe("server/context/fred — FRED parser, conservative available_at & Broad USD labeling", () => {
  it("parses FRED observations, skips '.' missing placeholders, and computes conservative available_at", () => {
    expect(computeFredAvailableAt("2026-12-10", "2026-12-11")).toBe(
      "2026-12-11T00:00:00.000Z"
    );
    // Same-day realtime_start is bumped conservatively to observation_date + 1 day 00:00Z
    expect(computeFredAvailableAt("2026-12-10", "2026-12-10")).toBe(
      "2026-12-11T00:00:00.000Z"
    );

    const parsed = parseFredObservationsResponse("DFII10", {
      observations: [
        { date: "2026-12-08", value: "2.10", realtime_start: "2026-12-09" },
        { date: "2026-12-09", value: ".", realtime_start: "2026-12-10" },
        { date: "2026-12-10", value: "1.98", realtime_start: "2026-12-10" },
      ],
    });

    expect(parsed).toHaveLength(3);
    expect(parsed[0]?.value).toBe(2.1);
    expect(parsed[1]?.value).toBeNull();
    expect(parsed[2]?.value).toBe(1.98);
    expect(parsed[2]?.available_at).toBe("2026-12-11T00:00:00.000Z");

    const dfiiMeta = FRED_SERIES_METADATA.find((m) => m.series_id === "DFII10")!;
    const summary = buildMacroSeriesSummary(dfiiMeta, parsed);
    expect(summary.latest_value).toBe(1.98);
    expect(summary.daily_change).toBe(-0.12);
    expect(summary.history).toHaveLength(2);

    const usdMeta = FRED_SERIES_METADATA.find(
      (m) => m.series_id === "DTWEXBGS"
    )!;
    expect(usdMeta.label).toContain("Broad USD");
    expect(usdMeta.subtitle).toContain("not intraday DXY");
  });
});
