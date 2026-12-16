import { describe, expect, it } from "vitest";
import {
  currentSessions,
  currentTradingDayOpen,
  expectedSlots15m,
  isMarketOpen,
  nextClose,
  nextOpen,
  nyLocalToUtc,
} from "../server/market_data/calendar.ts";

describe("server/market_data/calendar — DST-safe America/New_York gold calendar", () => {
  it("converts 17:00 NY to 22:00Z in winter (EST) and 21:00Z in summer (EDT)", () => {
    const winter = nyLocalToUtc(2025, 1, 6, 17, 0);
    expect(winter.toISOString()).toBe("2025-01-06T22:00:00.000Z");

    const summer = nyLocalToUtc(2025, 7, 7, 17, 0);
    expect(summer.toISOString()).toBe("2025-07-07T21:00:00.000Z");

    // Spring-forward Sunday 2025-03-09 (DST starts 02:00 NY -> 17:00 NY is 21:00Z)
    const springSun = nyLocalToUtc(2025, 3, 9, 17, 0);
    expect(springSun.toISOString()).toBe("2025-03-09T21:00:00.000Z");

    // Fall-back Sunday 2025-11-02 (DST ends 02:00 NY -> 17:00 NY is 22:00Z)
    const fallSun = nyLocalToUtc(2025, 11, 2, 17, 0);
    expect(fallSun.toISOString()).toBe("2025-11-02T22:00:00.000Z");
  });

  it("enforces Sun 17:00 -> Fri 17:00 NY schedule, Mon-Thu 17:00-18:00 break, and holidays", () => {
    // Sunday before & at 17:00 NY
    expect(isMarketOpen(nyLocalToUtc(2025, 1, 5, 16, 45))).toBe(false);
    expect(isMarketOpen(nyLocalToUtc(2025, 1, 5, 17, 0))).toBe(true);

    // Monday daily break 17:00-17:59 NY closed, 18:00 NY open
    expect(isMarketOpen(nyLocalToUtc(2025, 1, 6, 16, 45))).toBe(true);
    expect(isMarketOpen(nyLocalToUtc(2025, 1, 6, 17, 0))).toBe(false);
    expect(isMarketOpen(nyLocalToUtc(2025, 1, 6, 17, 45))).toBe(false);
    expect(isMarketOpen(nyLocalToUtc(2025, 1, 6, 18, 0))).toBe(true);

    // Friday close at 17:00 NY & Saturday closed
    expect(isMarketOpen(nyLocalToUtc(2025, 1, 10, 16, 45))).toBe(true);
    expect(isMarketOpen(nyLocalToUtc(2025, 1, 10, 17, 0))).toBe(false);
    expect(isMarketOpen(nyLocalToUtc(2025, 1, 11, 12, 0))).toBe(false);

    // Christmas holiday 2025-12-25 excluded
    expect(isMarketOpen(nyLocalToUtc(2025, 12, 25, 10, 0))).toBe(false);
  });

  it("computes expectedSlots15m excluding Mon-Thu daily break and weekends", () => {
    // Mon 16:00 NY -> Mon 19:00 NY (3 hours = 12 slots minus 4 break slots = 8 slots)
    const from = nyLocalToUtc(2025, 1, 6, 16, 0);
    const to = nyLocalToUtc(2025, 1, 6, 19, 0);
    const slots = expectedSlots15m(from, to);
    expect(slots).toHaveLength(8);
    expect(slots[0]?.toISOString()).toBe("2025-01-06T21:00:00.000Z");
    expect(slots[slots.length - 1]?.toISOString()).toBe(
      "2025-01-06T23:45:00.000Z"
    );

    // Entire Saturday has 0 expected slots
    const satSlots = expectedSlots15m(
      nyLocalToUtc(2025, 1, 11, 0, 0),
      nyLocalToUtc(2025, 1, 11, 23, 45)
    );
    expect(satSlots).toHaveLength(0);
  });

  it("resolves currentTradingDayOpen, sessions overlap, nextOpen, and nextClose", () => {
    // Tuesday 10:00 NY (15:00Z in winter) -> trading day opened Monday 17:00 NY (22:00Z)
    const tueMorning = nyLocalToUtc(2025, 1, 7, 10, 0);
    expect(currentTradingDayOpen(tueMorning).toISOString()).toBe(
      "2025-01-06T22:00:00.000Z"
    );

    const sessions = currentSessions(tueMorning);
    expect(sessions.active_sessions).toContain("LONDON");
    expect(sessions.active_sessions).toContain("NEW_YORK");
    expect(sessions.overlap).toBe("LONDON_NEW_YORK");

    // Next close from Tuesday 10:00 NY is Tuesday 17:00 NY (22:00Z)
    expect(nextClose(tueMorning).toISOString()).toBe(
      "2025-01-07T22:00:00.000Z"
    );

    // Next open from Saturday noon NY is Sunday 17:00 NY (22:00Z)
    const satNoon = nyLocalToUtc(2025, 1, 11, 12, 0);
    expect(nextOpen(satNoon).toISOString()).toBe("2025-01-12T22:00:00.000Z");
  });
});
