import type { Freshness, RuleOverview } from "../../hooks/useOverviewFeed.ts";
import {
  formatInstrumentPrice,
  formatMoney,
  friendlyMarketName,
  friendlyStrategyName,
} from "../../lib/format.ts";

interface OpenPositionsCardProps {
  data: RuleOverview | null;
  freshness: Freshness;
  busy: boolean;
  onRequestCloseAll: () => void;
}

export function OpenPositionsCard({
  data,
  freshness,
  busy,
  onRequestCloseAll,
}: OpenPositionsCardProps) {
  const isOutdated = freshness === "STALE" || freshness === "DISCONNECTED";
  const ccy = data?.account?.currency ?? "GBP";
  const positionsUnavailable = Boolean(
    data?.configured && (data?.health?.positions_ok === false || data?.open_trades === null)
  );
  const openTrades = data?.open_trades ?? [];
  const pendingLimits = data?.pending_limits ?? [];
  const totalCount = openTrades.length + pendingLimits.length;

  const closeLabel =
    openTrades.length > 0 && pendingLimits.length > 0
      ? `Close ${openTrades.length} & cancel ${pendingLimits.length}`
      : openTrades.length > 1
      ? `Close ${openTrades.length} positions`
      : openTrades.length === 1
      ? "Close position"
      : pendingLimits.length > 1
      ? `Cancel ${pendingLimits.length} orders`
      : "Cancel order";

  return (
    <section
      aria-label="Open positions"
      className={`rounded-2xl bg-surface p-6 space-y-4 transition-opacity ${
        isOutdated ? "opacity-65" : ""
      }`}
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <h2 className="text-heading font-semibold text-ink">Open positions</h2>
          {!positionsUnavailable && totalCount > 0 ? (
            <span className="text-caption text-muted tabular-nums">
              {totalCount} active · 1 max per market
            </span>
          ) : null}
        </div>

        {/* Risk-removing control: ALWAYS enabled when positions/orders exist, even when STALE */}
        {!positionsUnavailable && totalCount > 0 ? (
          <button
            type="button"
            disabled={busy}
            onClick={onRequestCloseAll}
            className="rounded-xl bg-bearish/15 px-3.5 py-2 text-caption font-semibold text-bearish hover:bg-bearish/25 transition cursor-pointer disabled:opacity-50"
          >
            {closeLabel}
          </button>
        ) : null}
      </div>

      {data === null ? (
        <p className="text-body text-muted">Checking open positions…</p>
      ) : positionsUnavailable ? (
        <div className="rounded-xl bg-warning/15 px-4 py-3 text-body text-warning">
          Open positions could not be loaded from your broker. Check your broker account directly before placing manual trades.
        </div>
      ) : totalCount === 0 ? (
        <p className="text-body text-muted">
          No open positions or pending orders across your 5 markets.
        </p>
      ) : (
        <div className="space-y-3">
          {openTrades.map((tr) => {
            const isBuy = tr.side === "BUY";
            const plTone =
              tr.unrealized_pl > 0
                ? "text-bullish"
                : tr.unrealized_pl < 0
                ? "text-bearish"
                : "text-ink";
            return (
              <div
                key={tr.id}
                className="flex flex-wrap items-center justify-between gap-4 rounded-xl bg-elevated px-4 py-3.5"
              >
                <div className="space-y-1">
                  <div className="flex items-center gap-2 text-body font-semibold">
                    <span className={isBuy ? "text-bullish" : "text-bearish"}>
                      {isBuy ? "Buy" : "Sell"}
                    </span>
                    <span className="text-ink">{friendlyMarketName(tr.instrument)}</span>
                    <span className="text-caption font-normal text-muted">
                      · {friendlyStrategyName(tr.system)}
                    </span>
                  </div>
                  <div className="text-caption text-muted tabular-nums">
                    Entry {formatInstrumentPrice(tr.instrument, tr.entry_price)}
                    {tr.stop_loss !== null
                      ? ` · Stop ${formatInstrumentPrice(tr.instrument, tr.stop_loss)}`
                      : ""}
                    {tr.take_profit !== null
                      ? ` · Target ${formatInstrumentPrice(tr.instrument, tr.take_profit)}`
                      : ""}
                  </div>
                </div>

                <div className="text-right tabular-nums">
                  <div className={`text-body font-semibold ${plTone}`}>
                    {formatMoney(tr.unrealized_pl, ccy, true)}
                  </div>
                  <div className="text-caption text-muted">
                    {tr.units.toLocaleString("en-GB")} units
                  </div>
                </div>
              </div>
            );
          })}

          {pendingLimits.map((ord) => {
            const isBuy = ord.side === "BUY";
            return (
              <div
                key={ord.id}
                className="flex flex-wrap items-center justify-between gap-4 rounded-xl bg-elevated px-4 py-3.5"
              >
                <div className="space-y-1">
                  <div className="flex items-center gap-2 text-body font-semibold">
                    <span className="text-gold">Pending limit</span>
                    <span className={isBuy ? "text-bullish" : "text-bearish"}>
                      {isBuy ? "Buy" : "Sell"}
                    </span>
                    <span className="text-ink">{friendlyMarketName(ord.instrument)}</span>
                  </div>
                  <div className="text-caption text-muted tabular-nums">
                    Limit price {formatInstrumentPrice(ord.instrument, ord.price)} ·{" "}
                    {ord.units.toLocaleString("en-GB")} units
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
