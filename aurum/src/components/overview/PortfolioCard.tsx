import type { Freshness, RuleOverview } from "../../hooks/useOverviewFeed.ts";
import { formatAge, formatMoney } from "../../lib/format.ts";

interface PortfolioCardProps {
  data: RuleOverview | null;
  freshness: Freshness;
  elapsedMs: number;
}

export function PortfolioCard({ data, freshness, elapsedMs }: PortfolioCardProps) {
  const acct = data?.account ?? null;
  const ccy = acct?.currency ?? "GBP";
  const isOutdated = freshness === "STALE" || freshness === "DISCONNECTED";
  const accountUnavailable = Boolean(data?.configured && data?.health && !data.health.account_ok);

  const openPl = acct?.unrealizedPl ?? null;
  const plTone =
    openPl === null
      ? "text-muted"
      : openPl > 0
      ? "text-bullish"
      : openPl < 0
      ? "text-bearish"
      : "text-ink";

  const riskMoney = data?.money_at_risk_account_ccy;
  const riskPctNow = data?.money_at_risk_pct;

  return (
    <section
      aria-label="Account summary"
      className={`rounded-2xl bg-surface p-6 transition-opacity ${
        isOutdated ? "opacity-55" : ""
      }`}
    >
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-6">
        <div>
          <div className="text-caption font-medium text-muted">Equity</div>
          <div className="mt-1.5 text-hero font-semibold tracking-tight text-ink tabular-nums">
            {accountUnavailable
              ? "Unavailable"
              : acct
              ? formatMoney(acct.nav, ccy)
              : "—"}
          </div>
          {isOutdated && acct ? (
            <div className="mt-1 text-caption text-warning">
              Last known · {formatAge(elapsedMs)}
            </div>
          ) : null}
        </div>

        <div>
          <div className="text-caption font-medium text-muted">Open P&amp;L</div>
          <div className={`mt-1.5 text-heading font-semibold tabular-nums ${plTone}`}>
            {accountUnavailable
              ? "Unavailable"
              : openPl !== null
              ? formatMoney(openPl, ccy, true)
              : "—"}
          </div>
        </div>

        <div>
          <div className="text-caption font-medium text-muted">Money at risk now</div>
          <div className="mt-1.5 text-heading font-semibold text-ink tabular-nums">
            {riskMoney !== null && riskMoney !== undefined && riskPctNow !== null && riskPctNow !== undefined
              ? `${formatMoney(riskMoney, ccy)} (${riskPctNow.toFixed(1)}%)`
              : "—"}
          </div>
          {data ? (
            <div className="mt-1 text-caption text-muted tabular-nums">
              Setting: {data.risk_pct}% per trade · max 1 per market
            </div>
          ) : null}
        </div>
      </div>
    </section>
  );
}
