import type {
  EconomicEventImpact,
  EconomicEventItem,
  EventRiskPayload,
} from "../../shared/contracts.ts";
import type { AppConfig } from "../config/env.ts";
import type { Logger } from "../config/logger.ts";

export interface NormalizedEconomicEvent {
  provider: "finnhub";
  provider_event_id: string | null;
  country: string;
  event: string;
  category: string;
  impact: EconomicEventImpact;
  scheduled_at: string;
  actual: number | null;
  forecast: number | null;
  previous: number | null;
  unit: string | null;
}

export interface FinnhubFetchResult {
  ok: boolean;
  status: "OK" | "NOT_CONFIGURED" | "UNAVAILABLE";
  events: NormalizedEconomicEvent[];
  error: string | null;
}

const G7_COUNTRIES = new Set(["US", "EU", "DE", "FR", "IT", "UK", "GB", "JP", "CA", "EZ"]);

const GOLD_DRIVER_PATTERNS: Array<{ category: string; regex: RegExp }> = [
  { category: "CENTRAL_BANK", regex: /\b(fomc|fed\b|federal reserve|powell|interest rate|ecb|boe|boj|rate decision|monetary policy)\b/i },
  { category: "INFLATION", regex: /\b(cpi|consumer price|pce|core pce|ppi|inflation)\b/i },
  { category: "EMPLOYMENT", regex: /\b(nonfarm|non-farm|nfp|payroll|unemployment|jobless claims|initial claims|continuing claims|jolts|adp employment)\b/i },
  { category: "GROWTH", regex: /\b(gdp|gross domestic product)\b/i },
  { category: "ACTIVITY", regex: /\b(ism|pmi|retail sales|durable goods)\b/i },
];

function toNullableNumber(val: unknown): number | null {
  if (val === null || val === undefined || val === "") return null;
  const n = Number(val);
  return Number.isFinite(n) ? n : null;
}

function normalizeImpact(raw: unknown): EconomicEventImpact {
  if (typeof raw !== "string") return "unknown";
  const lower = raw.trim().toLowerCase();
  if (lower === "high" || lower === "3") return "high";
  if (lower === "medium" || lower === "2") return "medium";
  if (lower === "low" || lower === "1") return "low";
  return "unknown";
}

function classifyGoldDriver(eventName: string): string | null {
  for (const entry of GOLD_DRIVER_PATTERNS) {
    if (entry.regex.test(eventName)) {
      return entry.category;
    }
  }
  return null;
}

function parseFinnhubTime(rawTime: unknown): string | null {
  if (typeof rawTime !== "string" || rawTime.trim() === "") return null;
  const trimmed = rawTime.trim();
  // Finnhub returns "YYYY-MM-DD HH:MM:SS" in UTC or ISO string
  const isoCandidate = trimmed.includes("T")
    ? trimmed
    : `${trimmed.replace(" ", "T")}Z`;
  const parsed = new Date(isoCandidate);
  if (Number.isNaN(parsed.getTime())) return null;
  return parsed.toISOString();
}

/**
 * Pure parser for Finnhub `/api/v1/calendar/economic` responses.
 * Retains US + G7 high-impact Gold drivers (FOMC/Fed, CPI, PCE, NFP,
 * Unemployment, Claims, GDP, ISM, Retail Sales).
 */
export function parseFinnhubCalendarResponse(
  payload: unknown
): NormalizedEconomicEvent[] {
  if (!payload || typeof payload !== "object") return [];
  const rawList = (payload as { economicCalendar?: unknown }).economicCalendar;
  if (!Array.isArray(rawList)) return [];

  const results: NormalizedEconomicEvent[] = [];
  for (const item of rawList) {
    if (!item || typeof item !== "object") continue;
    const rec = item as Record<string, unknown>;
    const country =
      typeof rec.country === "string" ? rec.country.trim().toUpperCase() : "";
    const event = typeof rec.event === "string" ? rec.event.trim() : "";
    if (!country || !event) continue;

    if (!G7_COUNTRIES.has(country)) continue;

    const category = classifyGoldDriver(event);
    const impact = normalizeImpact(rec.impact);

    // Keep all US Gold drivers (any impact) and G7 high-impact Gold drivers
    const isUs = country === "US";
    if (!category) continue;
    if (!isUs && impact !== "high") continue;

    const scheduledAt = parseFinnhubTime(rec.time);
    if (!scheduledAt) continue;

    results.push({
      provider: "finnhub",
      provider_event_id:
        rec.id !== undefined && rec.id !== null ? String(rec.id) : null,
      country,
      event,
      category,
      impact,
      scheduled_at: scheduledAt,
      actual: toNullableNumber(rec.actual),
      forecast: toNullableNumber(rec.estimate ?? rec.forecast),
      previous: toNullableNumber(rec.prev ?? rec.previous),
      unit: typeof rec.unit === "string" && rec.unit.trim() ? rec.unit.trim() : null,
    });
  }

  return results.sort((a, b) => a.scheduled_at.localeCompare(b.scheduled_at));
}

/**
 * Pure deterministic event-risk window computation for high-impact Gold drivers.
 * Returns `in_risk_window = true` whenever `now` falls within
 * `[scheduled_at - beforeMin, scheduled_at + afterMin]` of any high-impact event.
 */
export function computeEventRisk(
  events: readonly EconomicEventItem[],
  now: Date,
  beforeMin: number,
  afterMin: number
): EventRiskPayload {
  const nowMs = now.getTime();
  const beforeMs = beforeMin * 60_000;
  const afterMs = afterMin * 60_000;

  const highImpact = events
    .filter((ev) => ev.impact === "high")
    .sort((a, b) => a.scheduled_at.localeCompare(b.scheduled_at));

  const activeEvents: EconomicEventItem[] = [];
  let nextHigh: EventRiskPayload["next_high_impact"] = null;

  for (const ev of highImpact) {
    const schedMs = new Date(ev.scheduled_at).getTime();
    if (Number.isNaN(schedMs)) continue;

    if (nowMs >= schedMs - beforeMs && nowMs <= schedMs + afterMs) {
      activeEvents.push(ev);
    }

    if (schedMs >= nowMs && !nextHigh) {
      nextHigh = {
        event: ev.event,
        country: ev.country,
        scheduled_at: ev.scheduled_at,
        minutes_until: Math.max(0, Math.round((schedMs - nowMs) / 60_000)),
        impact: ev.impact,
      };
    }
  }

  return {
    in_risk_window: activeEvents.length > 0,
    window_minutes_before: beforeMin,
    window_minutes_after: afterMin,
    next_high_impact: nextHigh,
    active_events: activeEvents,
  };
}

export async function fetchFinnhubEconomicCalendar(opts: {
  config: AppConfig;
  logger: Logger;
  fromDate: string; // YYYY-MM-DD
  toDate: string; // YYYY-MM-DD
  fetchFn?: typeof fetch;
}): Promise<FinnhubFetchResult> {
  const apiKey = opts.config.FINNHUB_API_KEY;
  if (!apiKey) {
    return {
      ok: false,
      status: "NOT_CONFIGURED",
      events: [],
      error: "FINNHUB_API_KEY is not configured.",
    };
  }

  const fetchImpl = opts.fetchFn ?? fetch;
  const url = new URL("https://finnhub.io/api/v1/calendar/economic");
  url.searchParams.set("from", opts.fromDate);
  url.searchParams.set("to", opts.toDate);
  url.searchParams.set("token", apiKey);

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 10_000);

  try {
    const response = await fetchImpl(url.toString(), {
      method: "GET",
      headers: { Accept: "application/json" },
      signal: controller.signal,
    });

    if (response.status === 401 || response.status === 403) {
      return {
        ok: false,
        status: "UNAVAILABLE",
        events: [],
        error: "Finnhub economic calendar not enabled on current plan",
      };
    }

    if (!response.ok) {
      return {
        ok: false,
        status: "UNAVAILABLE",
        events: [],
        error: `Finnhub HTTP ${response.status}`,
      };
    }

    const json = (await response.json()) as unknown;
    const events = parseFinnhubCalendarResponse(json);
    return {
      ok: true,
      status: "OK",
      events,
      error: null,
    };
  } catch (err) {
    return {
      ok: false,
      status: "UNAVAILABLE",
      events: [],
      error: opts.logger.redact(
        err instanceof Error ? err.message : String(err)
      ),
    };
  } finally {
    clearTimeout(timer);
  }
}
