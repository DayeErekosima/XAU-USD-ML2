import type {
  FredSeriesId,
  MacroSeriesPoint,
  MacroSeriesSummary,
} from "../../shared/contracts.ts";
import type { AppConfig } from "../config/env.ts";
import type { Logger } from "../config/logger.ts";

export interface FredSeriesMetadata {
  series_id: FredSeriesId;
  label: string;
  subtitle: string;
  unit: string;
  gold_relationship: "INVERSE" | "MIXED" | "DIRECT";
}

export const FRED_SERIES_METADATA: readonly FredSeriesMetadata[] = [
  {
    series_id: "DFII10",
    label: "10Y TIPS Real Yield",
    subtitle: "US 10-Year Treasury Inflation-Indexed Constant Maturity",
    unit: "%",
    gold_relationship: "INVERSE",
  },
  {
    series_id: "DGS10",
    label: "10Y Nominal Treasury Yield",
    subtitle: "US 10-Year Market Yield on Treasury Securities",
    unit: "%",
    gold_relationship: "INVERSE",
  },
  {
    series_id: "DTWEXBGS",
    label: "Nominal Broad USD Index",
    subtitle: "Trade-Weighted Broad USD Index (FRED Daily — not intraday DXY)",
    unit: "idx",
    gold_relationship: "INVERSE",
  },
  {
    series_id: "T10YIE",
    label: "10Y Breakeven Inflation",
    subtitle: "10-Year Market-Implied Inflation Expectation",
    unit: "%",
    gold_relationship: "DIRECT",
  },
] as const;

export interface NormalizedMacroObservation {
  series_id: FredSeriesId;
  observation_date: string; // YYYY-MM-DD
  value: number | null;
  available_at: string; // UTC ISO-8601
  source: "fred";
}

export interface FredFetchResult {
  ok: boolean;
  status: "OK" | "NOT_CONFIGURED" | "UNAVAILABLE";
  observations: NormalizedMacroObservation[];
  error: string | null;
}

/**
 * Computes conservative point-in-time `available_at` timestamp in UTC.
 * Uses FRED `realtime_start` when present and valid, otherwise falls back
 * conservatively to `observation_date + 1 day 00:00:00Z` to avoid lookahead bias.
 */
export function computeFredAvailableAt(
  observationDate: string,
  realtimeStart?: string | null
): string {
  const obsDateObj = new Date(`${observationDate}T00:00:00.000Z`);
  const conservativeNextDay = new Date(obsDateObj.getTime() + 86_400_000);

  if (realtimeStart && /^\d{4}-\d{2}-\d{2}$/.test(realtimeStart.trim())) {
    const rtDate = new Date(`${realtimeStart.trim()}T00:00:00.000Z`);
    if (
      !Number.isNaN(rtDate.getTime()) &&
      rtDate.getTime() >= conservativeNextDay.getTime()
    ) {
      return rtDate.toISOString();
    }
  }

  return conservativeNextDay.toISOString();
}

/**
 * Pure parser for FRED `/fred/series/observations` JSON responses.
 * Ignores missing `"."` sentinel strings without forward-filling or fabricating values.
 */
export function parseFredObservationsResponse(
  seriesId: FredSeriesId,
  payload: unknown
): NormalizedMacroObservation[] {
  if (!payload || typeof payload !== "object") return [];
  const rawList = (payload as { observations?: unknown }).observations;
  if (!Array.isArray(rawList)) return [];

  const out: NormalizedMacroObservation[] = [];
  for (const item of rawList) {
    if (!item || typeof item !== "object") continue;
    const rec = item as Record<string, unknown>;
    const date = typeof rec.date === "string" ? rec.date.trim() : "";
    if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) continue;

    const rawVal = typeof rec.value === "string" ? rec.value.trim() : "";
    let value: number | null = null;
    if (rawVal !== "" && rawVal !== ".") {
      const parsed = Number(rawVal);
      if (Number.isFinite(parsed)) {
        value = parsed;
      }
    }

    const realtimeStart =
      typeof rec.realtime_start === "string" ? rec.realtime_start : null;

    out.push({
      series_id: seriesId,
      observation_date: date,
      value,
      available_at: computeFredAvailableAt(date, realtimeStart),
      source: "fred",
    });
  }

  return out.sort((a, b) => a.observation_date.localeCompare(b.observation_date));
}

export function buildMacroSeriesSummary(
  meta: FredSeriesMetadata,
  rows: readonly NormalizedMacroObservation[]
): MacroSeriesSummary {
  const validRows = rows
    .filter((r) => r.value !== null && Number.isFinite(r.value))
    .sort((a, b) => a.observation_date.localeCompare(b.observation_date));

  const last60: MacroSeriesPoint[] = validRows.slice(-60).map((r) => ({
    date: r.observation_date,
    value: r.value as number,
    available_at: r.available_at,
  }));

  const latest = validRows[validRows.length - 1] ?? null;
  const prev = validRows.length >= 2 ? validRows[validRows.length - 2] : null;
  const dailyChange =
    latest?.value !== null &&
    latest?.value !== undefined &&
    prev?.value !== null &&
    prev?.value !== undefined
      ? Math.round((latest.value - prev.value) * 10_000) / 10_000
      : null;

  return {
    series_id: meta.series_id,
    label: meta.label,
    subtitle: meta.subtitle,
    unit: meta.unit,
    gold_relationship: meta.gold_relationship,
    latest_value: latest?.value ?? null,
    latest_date: latest?.observation_date ?? null,
    previous_value: prev?.value ?? null,
    daily_change: dailyChange,
    available_at: latest?.available_at ?? null,
    source: "fred",
    history: last60,
  };
}

export async function fetchFredAllSeries(opts: {
  config: AppConfig;
  logger: Logger;
  lookbackDays?: number;
  fetchFn?: typeof fetch;
}): Promise<FredFetchResult> {
  const apiKey = opts.config.FRED_API_KEY;
  if (!apiKey) {
    return {
      ok: false,
      status: "NOT_CONFIGURED",
      observations: [],
      error: "FRED_API_KEY is not configured.",
    };
  }

  const fetchImpl = opts.fetchFn ?? fetch;
  const lookbackDays = opts.lookbackDays ?? 120;
  const startDate = new Date(Date.now() - lookbackDays * 86_400_000)
    .toISOString()
    .slice(0, 10);

  const allObservations: NormalizedMacroObservation[] = [];
  const errors: string[] = [];

  for (const meta of FRED_SERIES_METADATA) {
    const url = new URL("https://api.stlouisfed.org/fred/series/observations");
    url.searchParams.set("series_id", meta.series_id);
    url.searchParams.set("api_key", apiKey);
    url.searchParams.set("file_type", "json");
    url.searchParams.set("observation_start", startDate);

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 10_000);
    try {
      const response = await fetchImpl(url.toString(), {
        method: "GET",
        headers: { Accept: "application/json" },
        signal: controller.signal,
      });
      if (!response.ok) {
        errors.push(`${meta.series_id}: HTTP ${response.status}`);
        continue;
      }
      const json = (await response.json()) as unknown;
      const parsed = parseFredObservationsResponse(meta.series_id, json);
      allObservations.push(...parsed);
    } catch (err) {
      errors.push(
        `${meta.series_id}: ${opts.logger.redact(
          err instanceof Error ? err.message : String(err)
        )}`
      );
    } finally {
      clearTimeout(timer);
    }
  }

  if (allObservations.length === 0 && errors.length > 0) {
    return {
      ok: false,
      status: "UNAVAILABLE",
      observations: [],
      error: errors.join("; "),
    };
  }

  return {
    ok: true,
    status: "OK",
    observations: allObservations,
    error: errors.length > 0 ? errors.join("; ") : null,
  };
}
