import type { Freshness, InstrumentQuote, RuleOverview } from "../../hooks/useOverviewFeed.ts";
import { displayTicker, formatInstrumentPrice, type InstrumentCode } from "../../lib/format.ts";

interface MarketsCardProps {
  data: RuleOverview | null;
  freshness: Freshness;
}

const MARKET_ORDER: InstrumentCode[] = [
  "XAU_USD",
  "EUR_USD",
  "GBP_JPY",
  "USD_JPY",
  "NAS100_USD",
];

export function MarketsCard({ data, freshness }: MarketsCardProps) {
  const isOutdated = freshness === "STALE" || freshness === "DISCONNECTED";
  const pricingUnavailable = Boolean(data?.configured && data?.health && !data.health.pricing_ok);

  return (
    <section
      aria-label="Markets"
      className={`rounded-2xl bg-surface p-6 space-y-4 transition-opacity ${
        isOutdated ? "opacity-55" : ""
      }`}
    >
      <div className="flex items-center justify-between">
        <h2 className="text-heading font-semibold text-ink">Markets</h2>
        {pricingUnavailable ? (
          <span className="text-caption text-warning">Prices unavailable</span>
        ) : null}
      </div>

      <div className="space-y-3">
        {MARKET_ORDER.map((code) => {
          const q: InstrumentQuote | null = data?.prices?.[code] ?? null;
          return (
            <div
              key={code}
              className="flex items-center justify-between gap-4 text-body"
            >
              <div className="flex items-center gap-2.5">
                <span className="font-medium text-ink">{displayTicker(code)}</span>
                {q && !q.tradeable ? (
                  <span className="text-caption text-muted">Closed</span>
                ) : null}
              </div>
              <span className="font-medium text-ink tabular-nums">
                {q ? formatInstrumentPrice(code, q.bid) : "—"}
              </span>
            </div>
          );
        })}
      </div>
    </section>
  );
}
