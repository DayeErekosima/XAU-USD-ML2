import type { Pool } from "pg";
import type {
  ContextProviderStatus,
  ContextStatusPayload,
  EconomicCalendarPayload,
  EconomicEventImpact,
  EconomicEventItem,
  EventRiskPayload,
  FredSeriesId,
  MacroContextPayload,
} from "../../shared/contracts.ts";
import type { AppConfig } from "../config/env.ts";
import type { Logger } from "../config/logger.ts";
import {
  computeEventRisk,
  fetchFinnhubEconomicCalendar,
  type NormalizedEconomicEvent,
} from "./finnhub.ts";
import {
  buildMacroSeriesSummary,
  fetchFredAllSeries,
  FRED_SERIES_METADATA,
  type NormalizedMacroObservation,
} from "./fred.ts";

const NORMAL_FINNHUB_INTERVAL_MS = 60 * 60 * 1000; // 60 minutes
const RISK_WINDOW_FINNHUB_INTERVAL_MS = 5 * 60 * 1000; // 5 minutes during ±30m high-impact US events
const FRED_INTERVAL_MS = 24 * 60 * 60 * 1000; // daily

export class ContextService {
  private finnhubStatus: ContextProviderStatus;
  private fredStatus: ContextProviderStatus;
  private lastFinnhubFetchMs = 0;
  private lastFredFetchMs = 0;
  private refreshInProgress = false;

  // Ephemeral caches when DATABASE_URL is not configured
  private memoryEvents: EconomicEventItem[] = [];
  private memoryMacro = new Map<FredSeriesId, NormalizedMacroObservation[]>();

  constructor(
    private readonly config: AppConfig,
    private readonly pool: Pool | null,
    private readonly logger: Logger
  ) {
    this.finnhubStatus = {
      configured: Boolean(config.FINNHUB_API_KEY),
      status: config.FINNHUB_API_KEY ? "OK" : "NOT_CONFIGURED",
      last_fetch_at: null,
      error: config.FINNHUB_API_KEY ? null : "FINNHUB_API_KEY is not configured.",
    };
    this.fredStatus = {
      configured: Boolean(config.FRED_API_KEY),
      status: config.FRED_API_KEY ? "OK" : "NOT_CONFIGURED",
      last_fetch_at: null,
      error: config.FRED_API_KEY ? null : "FRED_API_KEY is not configured.",
    };
  }

  getStatus(): ContextStatusPayload {
    return {
      finnhub: { ...this.finnhubStatus },
      fred: { ...this.fredStatus },
    };
  }

  private async persistEconomicEvents(
    events: readonly NormalizedEconomicEvent[]
  ): Promise<void> {
    const nowIso = new Date().toISOString();
    // Always keep ephemeral memory copy in sync
    this.memoryEvents = events.map((ev, idx) => ({
      id: idx + 1,
      ...ev,
      fetched_at: nowIso,
      updated_at: nowIso,
    }));

    if (!this.pool || events.length === 0) return;

    try {
      for (const ev of events) {
        await this.pool.query(
          `INSERT INTO economic_events (
             provider, provider_event_id, country, event, category, impact,
             scheduled_at, actual, forecast, previous, unit, fetched_at, updated_at
           )
           VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, NOW(), NOW())
           ON CONFLICT (provider, country, event, scheduled_at)
           DO UPDATE SET
             provider_event_id = COALESCE(EXCLUDED.provider_event_id, economic_events.provider_event_id),
             category = EXCLUDED.category,
             impact = EXCLUDED.impact,
             actual = COALESCE(EXCLUDED.actual, economic_events.actual),
             forecast = COALESCE(EXCLUDED.forecast, economic_events.forecast),
             previous = COALESCE(EXCLUDED.previous, economic_events.previous),
             unit = COALESCE(EXCLUDED.unit, economic_events.unit),
             updated_at = NOW()`,
          [
            ev.provider,
            ev.provider_event_id,
            ev.country,
            ev.event,
            ev.category,
            ev.impact,
            ev.scheduled_at,
            ev.actual,
            ev.forecast,
            ev.previous,
            ev.unit,
          ]
        );
      }
    } catch (err) {
      this.logger.warn("Failed to persist economic_events (migration 002 may not be applied yet)", {
        error: this.logger.redact(err instanceof Error ? err.message : String(err)),
      });
    }
  }

  private async persistMacroObservations(
    observations: readonly NormalizedMacroObservation[]
  ): Promise<void> {
    for (const meta of FRED_SERIES_METADATA) {
      const seriesObs = observations.filter(
        (o) => o.series_id === meta.series_id
      );
      if (seriesObs.length > 0) {
        this.memoryMacro.set(meta.series_id, seriesObs);
      }
    }

    if (!this.pool || observations.length === 0) return;

    try {
      const CHUNK = 500;
      for (let i = 0; i < observations.length; i += CHUNK) {
        const batch = observations.slice(i, i + CHUNK);
        await this.pool.query(
          `INSERT INTO macro_observations (
             series_id, observation_date, value, available_at, source, fetched_at
           )
           SELECT * FROM UNNEST(
             $1::text[],
             $2::date[],
             $3::numeric[],
             $4::timestamptz[],
             $5::text[]
           ) AS t(series_id, observation_date, value, available_at, source),
           LATERAL (SELECT NOW() AS fetched_at) AS ts
           ON CONFLICT (series_id, observation_date)
           DO UPDATE SET
             value = EXCLUDED.value,
             available_at = LEAST(macro_observations.available_at, EXCLUDED.available_at),
             fetched_at = NOW()`,
          [
            batch.map((o) => o.series_id),
            batch.map((o) => o.observation_date),
            batch.map((o) => o.value),
            batch.map((o) => o.available_at),
            batch.map((o) => o.source),
          ]
        );
      }
    } catch (err) {
      this.logger.warn("Failed to persist macro_observations (migration 002 may not be applied yet)", {
        error: this.logger.redact(err instanceof Error ? err.message : String(err)),
      });
    }
  }

  async refreshFinnhub(now: Date = new Date()): Promise<ContextProviderStatus> {
    if (!this.config.FINNHUB_API_KEY) {
      this.finnhubStatus = {
        configured: false,
        status: "NOT_CONFIGURED",
        last_fetch_at: null,
        error: "FINNHUB_API_KEY is not configured.",
      };
      return this.finnhubStatus;
    }

    const fromDate = new Date(now.getTime() - 2 * 86_400_000)
      .toISOString()
      .slice(0, 10);
    const toDate = new Date(now.getTime() + 14 * 86_400_000)
      .toISOString()
      .slice(0, 10);

    const res = await fetchFinnhubEconomicCalendar({
      config: this.config,
      logger: this.logger,
      fromDate,
      toDate,
    });

    this.lastFinnhubFetchMs = now.getTime();

    if (res.ok) {
      await this.persistEconomicEvents(res.events);
      this.finnhubStatus = {
        configured: true,
        status: "OK",
        last_fetch_at: now.toISOString(),
        error: null,
      };
    } else {
      this.finnhubStatus = {
        configured: true,
        status: res.status,
        last_fetch_at: now.toISOString(),
        error: res.error,
      };
    }

    return this.finnhubStatus;
  }

  async refreshFred(now: Date = new Date()): Promise<ContextProviderStatus> {
    if (!this.config.FRED_API_KEY) {
      this.fredStatus = {
        configured: false,
        status: "NOT_CONFIGURED",
        last_fetch_at: null,
        error: "FRED_API_KEY is not configured.",
      };
      return this.fredStatus;
    }

    const res = await fetchFredAllSeries({
      config: this.config,
      logger: this.logger,
    });

    this.lastFredFetchMs = now.getTime();

    if (res.ok) {
      await this.persistMacroObservations(res.observations);
      this.fredStatus = {
        configured: true,
        status: "OK",
        last_fetch_at: now.toISOString(),
        error: res.error,
      };
    } else {
      this.fredStatus = {
        configured: true,
        status: res.status,
        last_fetch_at: now.toISOString(),
        error: res.error,
      };
    }

    return this.fredStatus;
  }

  /**
   * Low-priority background refresh invoked after OANDA market ticks.
   * Never throws or blocks primary market data ingestion.
   */
  async runBackgroundTick(now: Date = new Date()): Promise<void> {
    if (this.config.NODE_ENV === "test" || this.refreshInProgress) return;
    this.refreshInProgress = true;
    try {
      const nowMs = now.getTime();

      if (this.config.FINNHUB_API_KEY) {
        const risk = await this.getEventRisk(now);
        const interval = risk.in_risk_window
          ? RISK_WINDOW_FINNHUB_INTERVAL_MS
          : NORMAL_FINNHUB_INTERVAL_MS;
        if (nowMs - this.lastFinnhubFetchMs >= interval) {
          await this.refreshFinnhub(now);
        }
      }

      if (this.config.FRED_API_KEY) {
        if (nowMs - this.lastFredFetchMs >= FRED_INTERVAL_MS) {
          await this.refreshFred(now);
        }
      }
    } catch (err) {
      this.logger.warn("Low-priority context refresh failed", {
        error: this.logger.redact(err instanceof Error ? err.message : String(err)),
      });
    } finally {
      this.refreshInProgress = false;
    }
  }

  private async loadEventsInRange(
    from: Date,
    to: Date,
    impact?: EconomicEventImpact
  ): Promise<EconomicEventItem[]> {
    if (this.pool) {
      try {
        const params: unknown[] = [from.toISOString(), to.toISOString()];
        let sql = `SELECT
             id, provider, provider_event_id, country, event, category, impact,
             scheduled_at, actual, forecast, previous, unit, fetched_at, updated_at
           FROM economic_events
           WHERE scheduled_at >= $1 AND scheduled_at <= $2`;
        if (impact) {
          params.push(impact);
          sql += ` AND impact = $3`;
        }
        sql += ` ORDER BY scheduled_at ASC LIMIT 200`;

        const res = await this.pool.query<{
          id: string;
          provider: string;
          provider_event_id: string | null;
          country: string;
          event: string;
          category: string;
          impact: EconomicEventImpact;
          scheduled_at: Date;
          actual: string | null;
          forecast: string | null;
          previous: string | null;
          unit: string | null;
          fetched_at: Date;
          updated_at: Date;
        }>(sql, params);

        return res.rows.map((r) => ({
          id: Number(r.id),
          provider: r.provider,
          provider_event_id: r.provider_event_id,
          country: r.country,
          event: r.event,
          category: r.category,
          impact: r.impact,
          scheduled_at: new Date(r.scheduled_at).toISOString(),
          actual: r.actual !== null ? Number(r.actual) : null,
          forecast: r.forecast !== null ? Number(r.forecast) : null,
          previous: r.previous !== null ? Number(r.previous) : null,
          unit: r.unit,
          fetched_at: new Date(r.fetched_at).toISOString(),
          updated_at: new Date(r.updated_at).toISOString(),
        }));
      } catch {
        // Fallback to memory cache if migration 002 not yet applied
      }
    }

    const fromMs = from.getTime();
    const toMs = to.getTime();
    return this.memoryEvents.filter((ev) => {
      const ms = new Date(ev.scheduled_at).getTime();
      if (ms < fromMs || ms > toMs) return false;
      if (impact && ev.impact !== impact) return false;
      return true;
    });
  }

  async getEventRisk(now: Date = new Date()): Promise<EventRiskPayload> {
    const from = new Date(
      now.getTime() - (this.config.EVENT_RISK_AFTER_MIN + 60) * 60_000
    );
    const to = new Date(now.getTime() + 14 * 86_400_000);
    const events = await this.loadEventsInRange(from, to, "high");
    return computeEventRisk(
      events,
      now,
      this.config.EVENT_RISK_BEFORE_MIN,
      this.config.EVENT_RISK_AFTER_MIN
    );
  }

  async getCalendar(opts: {
    from?: Date;
    to?: Date;
    impact?: EconomicEventImpact;
    now?: Date;
  }): Promise<EconomicCalendarPayload> {
    const now = opts.now ?? new Date();
    const from = opts.from ?? new Date(now.getTime() - 24 * 3600_000);
    const to = opts.to ?? new Date(now.getTime() + 7 * 86_400_000);
    const events = await this.loadEventsInRange(from, to, opts.impact);

    return {
      from: from.toISOString(),
      to: to.toISOString(),
      impact_filter: opts.impact ?? "all",
      events,
      count: events.length,
    };
  }

  async getMacro(): Promise<MacroContextPayload> {
    const bySeries = new Map<FredSeriesId, NormalizedMacroObservation[]>();
    for (const meta of FRED_SERIES_METADATA) {
      bySeries.set(meta.series_id, [...(this.memoryMacro.get(meta.series_id) ?? [])]);
    }

    if (this.pool) {
      try {
        const res = await this.pool.query<{
          series_id: FredSeriesId;
          observation_date: Date | string;
          value: string | null;
          available_at: Date;
          source: string;
        }>(
          `SELECT series_id, observation_date, value, available_at, source
           FROM macro_observations
           WHERE series_id = ANY($1::text[])
             AND observation_date >= CURRENT_DATE - INTERVAL '120 days'
           ORDER BY observation_date ASC`,
          [FRED_SERIES_METADATA.map((m) => m.series_id)]
        );

        for (const meta of FRED_SERIES_METADATA) {
          bySeries.set(meta.series_id, []);
        }

        for (const row of res.rows) {
          const list = bySeries.get(row.series_id);
          if (!list) continue;
          const dateStr =
            row.observation_date instanceof Date
              ? row.observation_date.toISOString().slice(0, 10)
              : String(row.observation_date).slice(0, 10);
          list.push({
            series_id: row.series_id,
            observation_date: dateStr,
            value: row.value !== null ? Number(row.value) : null,
            available_at: new Date(row.available_at).toISOString(),
            source: "fred",
          });
        }
      } catch {
        // Fallback to memory cache if migration 002 not yet applied
      }
    }

    const series = FRED_SERIES_METADATA.map((meta) =>
      buildMacroSeriesSummary(meta, bySeries.get(meta.series_id) ?? [])
    );

    let latestAvailable: string | null = null;
    for (const s of series) {
      if (
        s.available_at &&
        (!latestAvailable || s.available_at > latestAvailable)
      ) {
        latestAvailable = s.available_at;
      }
    }

    return {
      series,
      as_of: latestAvailable,
    };
  }
}
