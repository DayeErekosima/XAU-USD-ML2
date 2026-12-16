import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type {
  SessionInfo,
  TradingSessionName,
} from "../../shared/contracts.ts";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const HOLIDAYS_PATH = path.resolve(__dirname, "holidays.json");

const NY_TZ = "America/New_York";
const FIFTEEN_MIN_MS = 15 * 60 * 1000;

export interface ZonedDateParts {
  year: number;
  month: number; // 1..12
  day: number; // 1..31
  weekday: number; // 0=Sun .. 6=Sat
  hour: number; // 0..23
  minute: number; // 0..59
  second: number; // 0..59
  dateKey: string; // YYYY-MM-DD
}

const WEEKDAY_MAP: Record<string, number> = {
  Sun: 0,
  Mon: 1,
  Tue: 2,
  Wed: 3,
  Thu: 4,
  Fri: 5,
  Sat: 6,
};

const formattersCache = new Map<string, Intl.DateTimeFormat>();

function getFormatter(timeZone: string): Intl.DateTimeFormat {
  let fmt = formattersCache.get(timeZone);
  if (!fmt) {
    fmt = new Intl.DateTimeFormat("en-US", {
      timeZone,
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      weekday: "short",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hourCycle: "h23",
    });
    formattersCache.set(timeZone, fmt);
  }
  return fmt;
}

export function getZonedParts(date: Date, timeZone: string): ZonedDateParts {
  const parts = getFormatter(timeZone).formatToParts(date);
  let year = 0;
  let month = 1;
  let day = 1;
  let weekday = 0;
  let hour = 0;
  let minute = 0;
  let second = 0;

  for (const part of parts) {
    switch (part.type) {
      case "year":
        year = Number(part.value);
        break;
      case "month":
        month = Number(part.value);
        break;
      case "day":
        day = Number(part.value);
        break;
      case "weekday":
        weekday = WEEKDAY_MAP[part.value] ?? 0;
        break;
      case "hour":
        hour = Number(part.value) % 24;
        break;
      case "minute":
        minute = Number(part.value);
        break;
      case "second":
        second = Number(part.value);
        break;
    }
  }

  const dateKey = `${String(year).padStart(4, "0")}-${String(month).padStart(
    2,
    "0"
  )}-${String(day).padStart(2, "0")}`;

  return { year, month, day, weekday, hour, minute, second, dateKey };
}

export function getNyParts(date: Date): ZonedDateParts {
  return getZonedParts(date, NY_TZ);
}

/**
 * Converts a wall-clock time in America/New_York to an exact UTC Date using
 * DST-safe IANA Intl.DateTimeFormat convergence (zero hardcoded UTC offsets).
 */
export function nyLocalToUtc(
  year: number,
  month: number,
  day: number,
  hour: number,
  minute = 0,
  second = 0
): Date {
  const targetAsUtcMs = Date.UTC(year, month - 1, day, hour, minute, second, 0);
  // Start with a guess and converge (2 iterations handles all DST transitions accurately)
  let guessMs = targetAsUtcMs + 5 * 3600 * 1000;
  for (let i = 0; i < 3; i++) {
    const p = getNyParts(new Date(guessMs));
    const observedAsUtcMs = Date.UTC(
      p.year,
      p.month - 1,
      p.day,
      p.hour,
      p.minute,
      p.second,
      0
    );
    const diffMs = targetAsUtcMs - observedAsUtcMs;
    if (diffMs === 0) {
      break;
    }
    guessMs += diffMs;
  }
  return new Date(guessMs);
}

function addCalendarDays(
  year: number,
  month: number,
  day: number,
  deltaDays: number
): { year: number; month: number; day: number } {
  const d = new Date(Date.UTC(year, month - 1, day + deltaDays));
  return {
    year: d.getUTCFullYear(),
    month: d.getUTCMonth() + 1,
    day: d.getUTCDate(),
  };
}

function loadDefaultHolidays(): Set<string> {
  try {
    const raw = fs.readFileSync(HOLIDAYS_PATH, "utf8");
    const parsed = JSON.parse(raw) as { full_day_holidays?: string[] };
    return new Set(parsed.full_day_holidays ?? []);
  } catch {
    return new Set();
  }
}

const DEFAULT_HOLIDAYS = loadDefaultHolidays();

/**
 * Returns whether the XAU/USD spot gold market is open at UTC timestamp `t`.
 * Schedule (America/New_York, DST-safe):
 * - Open: Sunday 17:00 NY -> Friday 17:00 NY
 * - Daily maintenance break: Monday–Thursday 17:00–18:00 NY (closed during hour 17)
 * - Full-day holidays configured in holidays.json (closed from 17:00 NY previous evening until 18:00 NY holiday evening)
 */
export function isMarketOpen(
  t: Date,
  holidays: ReadonlySet<string> = DEFAULT_HOLIDAYS
): boolean {
  const ny = getNyParts(t);

  // Full Saturday is always closed
  if (ny.weekday === 6) {
    return false;
  }

  // Sunday: closed before 17:00 NY
  if (ny.weekday === 0 && ny.hour < 17) {
    return false;
  }

  // Friday: closed at or after 17:00 NY
  if (ny.weekday === 5 && ny.hour >= 17) {
    return false;
  }

  // Mon–Thu daily break: 17:00 <= hour < 18:00 NY
  if (ny.weekday >= 1 && ny.weekday <= 4 && ny.hour === 17) {
    return false;
  }

  // Determine the gold trading date (rolls forward at 17:00 NY)
  let tradingDateKey = ny.dateKey;
  if (ny.hour >= 17) {
    const next = addCalendarDays(ny.year, ny.month, ny.day, 1);
    tradingDateKey = `${String(next.year).padStart(4, "0")}-${String(
      next.month
    ).padStart(2, "0")}-${String(next.day).padStart(2, "0")}`;
  }

  if (holidays.has(tradingDateKey)) {
    return false;
  }

  return true;
}

/**
 * Returns every UTC-aligned 15-minute candle OPEN timestamp in `[from, to)`
 * during which the XAU/USD market is scheduled to be open.
 */
export function expectedSlots15m(
  from: Date,
  to: Date,
  holidays: ReadonlySet<string> = DEFAULT_HOLIDAYS
): Date[] {
  if (to.getTime() <= from.getTime()) {
    return [];
  }

  const startMs =
    Math.ceil(from.getTime() / FIFTEEN_MIN_MS) * FIFTEEN_MIN_MS;
  const endMs = to.getTime();
  const slots: Date[] = [];

  for (let ms = startMs; ms < endMs; ms += FIFTEEN_MIN_MS) {
    const candidate = new Date(ms);
    if (isMarketOpen(candidate, holidays)) {
      slots.push(candidate);
    }
  }

  return slots;
}

/**
 * Returns the most recent 17:00 America/New_York daily session open at or before `t` (in UTC).
 */
export function currentTradingDayOpen(t: Date): Date {
  const ny = getNyParts(t);
  let target = { year: ny.year, month: ny.month, day: ny.day };
  if (ny.hour < 17) {
    target = addCalendarDays(ny.year, ny.month, ny.day, -1);
  }

  let candidate = nyLocalToUtc(target.year, target.month, target.day, 17, 0, 0);
  // If candidate lands on Friday 17:00 or Saturday 17:00, walk back to the preceding active open (Thu 17:00)
  for (let i = 0; i < 4; i++) {
    const cNy = getNyParts(candidate);
    if (cNy.weekday === 5 || cNy.weekday === 6) {
      target = addCalendarDays(cNy.year, cNy.month, cNy.day, -1);
      candidate = nyLocalToUtc(target.year, target.month, target.day, 17, 0, 0);
    } else {
      break;
    }
  }
  return candidate;
}

/**
 * Computes active global institutional FX/Bullion sessions at timestamp `t` using
 * DST-safe local business hours (08:00–17:00 local time for each financial center).
 */
export function currentSessions(t: Date): SessionInfo {
  const active: TradingSessionName[] = [];

  const sydney = getZonedParts(t, "Australia/Sydney");
  const tokyo = getZonedParts(t, "Asia/Tokyo");
  const london = getZonedParts(t, "Europe/London");
  const ny = getZonedParts(t, NY_TZ);

  const isWeekdaySession = (p: ZonedDateParts, startH: number, endH: number) =>
    p.weekday >= 1 && p.weekday <= 5 && p.hour >= startH && p.hour < endH;

  if (isWeekdaySession(sydney, 8, 17)) active.push("SYDNEY");
  if (isWeekdaySession(tokyo, 9, 18)) active.push("TOKYO");
  if (isWeekdaySession(london, 8, 17)) active.push("LONDON");
  if (isWeekdaySession(ny, 8, 17)) active.push("NEW_YORK");

  let overlap: string | null = null;
  if (active.includes("LONDON") && active.includes("NEW_YORK")) {
    overlap = "LONDON_NEW_YORK";
  } else if (active.includes("TOKYO") && active.includes("LONDON")) {
    overlap = "TOKYO_LONDON";
  } else if (active.includes("SYDNEY") && active.includes("TOKYO")) {
    overlap = "SYDNEY_TOKYO";
  }

  return {
    active_sessions: active,
    overlap,
    trading_day_open: currentTradingDayOpen(t).toISOString(),
  };
}

/**
 * Returns the next scheduled market open timestamp strictly after `t` (or the next
 * transition from closed -> open if currently closed).
 */
export function nextOpen(
  t: Date,
  holidays: ReadonlySet<string> = DEFAULT_HOLIDAYS
): Date {
  // Walk in 15-minute steps up to 10 days (960 steps) to find the next closed->open transition
  const startMs =
    Math.floor(t.getTime() / FIFTEEN_MIN_MS) * FIFTEEN_MIN_MS + FIFTEEN_MIN_MS;
  let wasOpen = isMarketOpen(t, holidays);

  for (let i = 0; i < 960; i++) {
    const candidate = new Date(startMs + i * FIFTEEN_MIN_MS);
    const openNow = isMarketOpen(candidate, holidays);
    if (!wasOpen && openNow) {
      return candidate;
    }
    wasOpen = openNow;
  }

  return new Date(startMs);
}

/**
 * Returns the next scheduled market close timestamp strictly after `t`.
 */
export function nextClose(
  t: Date,
  holidays: ReadonlySet<string> = DEFAULT_HOLIDAYS
): Date {
  const startMs =
    Math.floor(t.getTime() / FIFTEEN_MIN_MS) * FIFTEEN_MIN_MS + FIFTEEN_MIN_MS;
  let wasOpen = isMarketOpen(t, holidays);

  for (let i = 0; i < 960; i++) {
    const candidate = new Date(startMs + i * FIFTEEN_MIN_MS);
    const openNow = isMarketOpen(candidate, holidays);
    if (wasOpen && !openNow) {
      return candidate;
    }
    wasOpen = openNow;
  }

  return new Date(startMs);
}
