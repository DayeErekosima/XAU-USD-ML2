import { describe, expect, it } from "vitest";
import {
  computeCountdownState,
  formatDurationHms,
  formatMmSs,
} from "../src/lib/countdown.ts";

describe("Dual 15-minute and 1-hour candle countdown math", () => {
  it("computes exact remaining times and progress across :00/:15/:30/:45 boundaries", () => {
    // 14:22:30 UTC -> 7m 30s until 14:30 (15m close), 37m 30s until 15:00 (1h close)
    const t = Date.parse("2026-12-15T14:22:30.000Z");
    const state = computeCountdownState(t, true, null);

    expect(state.marketOpen).toBe(true);
    expect(state.remaining15mSec).toBe(450);
    expect(state.formatted15m).toBe("07:30");
    expect(state.progress15m).toBeCloseTo(0.5, 5);
    expect(state.next15mCloseIso).toBe("2026-12-15T14:30:00.000Z");

    expect(state.remaining1hSec).toBe(2250);
    expect(state.formatted1h).toBe("37:30");
    expect(state.progress1h).toBeCloseTo(1350 / 3600, 5);
    expect(state.next1hCloseIso).toBe("2026-12-15T15:00:00.000Z");
    expect(state.remainingNextOpenSec).toBeNull();
    expect(state.formattedNextOpen).toBeNull();
  });

  it("handles exact boundary rollover (:00:00 -> full 15:00 and 60:00)", () => {
    const exactBoundary = Date.parse("2026-12-15T15:00:00.000Z");
    const state = computeCountdownState(exactBoundary, true, null);

    expect(state.remaining15mSec).toBe(900);
    expect(state.formatted15m).toBe("15:00");
    expect(state.progress15m).toBe(0);
    expect(state.next15mCloseIso).toBe("2026-12-15T15:15:00.000Z");

    expect(state.remaining1hSec).toBe(3600);
    expect(state.formatted1h).toBe("60:00");
    expect(state.progress1h).toBe(0);
    expect(state.next1hCloseIso).toBe("2026-12-15T16:00:00.000Z");
  });

  it("computes next market open countdown when gold market is closed", () => {
    // Saturday 12:00:00 UTC, reopening Sunday 22:00:00 UTC (34 hours later = 1d 10:00:00)
    const sat = Date.parse("2026-12-12T12:00:00.000Z");
    const sunOpen = "2026-12-13T22:00:00.000Z";
    const state = computeCountdownState(sat, false, sunOpen);

    expect(state.marketOpen).toBe(false);
    expect(state.remainingNextOpenSec).toBe(34 * 3600);
    expect(state.formattedNextOpen).toBe("1d 10:00:00");
    expect(formatMmSs(65)).toBe("01:05");
    expect(formatDurationHms(3661)).toBe("01:01:01");
  });
});
