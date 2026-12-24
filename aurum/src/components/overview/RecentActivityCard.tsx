import type { ExecutionHistoryItem } from "../../hooks/useOverviewFeed.ts";
import { formatInstrumentPrice, friendlyMarketName } from "../../lib/format.ts";

interface RecentActivityCardProps {
  items: ExecutionHistoryItem[];
  loading: boolean;
}

export function RecentActivityCard({ items, loading }: RecentActivityCardProps) {
  return (
    <section
      aria-label="Recent activity"
      className="rounded-2xl bg-surface p-6 space-y-4"
    >
      <h2 className="text-heading font-semibold text-ink">Recent activity</h2>

      {loading ? (
        <p className="text-body text-muted">Loading recent trades…</p>
      ) : items.length === 0 ? (
        <p className="text-body text-muted">
          No demo trades placed yet. Checking Gold, EUR/USD, GBP/JPY, USD/JPY, and Nasdaq 100 every 15 minutes.
        </p>
      ) : (
        <div className="space-y-3">
          {items.slice(0, 10).map((row) => {
            const inst = row.symbol || "XAU/USD";
            const isBuy = row.direction === "BUY";
            const statusTone =
              row.status === "FILLED"
                ? "text-bullish"
                : row.status === "SKIPPED"
                ? "text-muted"
                : "text-bearish";

            return (
              <div
                key={row.id}
                className="flex flex-wrap items-center justify-between gap-3 rounded-xl bg-elevated px-4 py-3 text-body"
              >
                <div className="space-y-0.5">
                  <div className="flex items-center gap-2 font-medium">
                    <span className={isBuy ? "text-bullish" : "text-bearish"}>
                      {isBuy ? "Buy" : "Sell"}
                    </span>
                    <span className="text-ink">{friendlyMarketName(inst)}</span>
                    <span className={`text-caption font-semibold ${statusTone}`}>
                      · {row.status}
                    </span>
                  </div>
                  <div className="text-caption text-muted tabular-nums">
                    {new Date(row.created_at).toLocaleString("en-GB")} · Entry{" "}
                    {formatInstrumentPrice(inst, Number(row.entry_price))}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
