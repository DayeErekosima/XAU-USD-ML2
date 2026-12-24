import { useState } from "react";
import type { OverviewFeedState } from "../hooks/useOverviewFeed.ts";
import { ACTIVE_STRATEGIES, formatAge } from "../lib/format.ts";
import { ConfirmModal } from "../components/overview/ConfirmModal.tsx";
import { GoldOutlookCard } from "../components/overview/GoldOutlookCard.tsx";
import { MarketsCard } from "../components/overview/MarketsCard.tsx";
import { OpenPositionsCard } from "../components/overview/OpenPositionsCard.tsx";
import { PortfolioCard } from "../components/overview/PortfolioCard.tsx";
import { RecentActivityCard } from "../components/overview/RecentActivityCard.tsx";
import { StrategiesDrawer } from "../components/overview/StrategiesDrawer.tsx";

interface RuleEnginePageProps {
  gatewayBaseUrl: string;
  feed: OverviewFeedState;
}

export function RuleEnginePage({ gatewayBaseUrl, feed }: RuleEnginePageProps) {
  const apiBase = gatewayBaseUrl.replace(/\/+$/, "");
  const { data, freshness, elapsedMs, refreshNow } = feed;

  const [drawerOpen, setDrawerOpen] = useState(false);
  const [confirmCloseOpen, setConfirmCloseOpen] = useState(false);
  const [closing, setClosing] = useState(false);
  const [actionBanner, setActionBanner] = useState<{ ok: boolean; text: string } | null>(null);

  const openTrades = data?.open_trades ?? [];
  const pendingLimits = data?.pending_limits ?? [];
  const isOutdated = freshness === "STALE" || freshness === "DISCONNECTED";

  const handleConfirmClose = async () => {
    setClosing(true);
    setActionBanner(null);
    try {
      const res = await fetch(`${apiBase}/api/execution/close`, {
        method: "POST",
        signal: AbortSignal.timeout(12_000),
      });
      const json = await res.json().catch(() => null);
      if (!res.ok || !json?.ok) {
        setActionBanner({
          ok: false,
          text:
            json?.error?.message ||
            `Close request failed (HTTP ${res.status}). Check your broker account directly.`,
        });
      } else {
        setActionBanner({
          ok: true,
          text: json?.data?.message || "Close request sent to broker.",
        });
        await refreshNow();
      }
    } catch {
      setActionBanner({
        ok: false,
        text: "Could not reach trading server to close positions. Close directly in your broker account.",
      });
    } finally {
      setClosing(false);
      setConfirmCloseOpen(false);
    }
  };

  const closeDescription = (() => {
    const parts: string[] = [];
    if (openTrades.length > 0) {
      parts.push(
        `close ${openTrades.length} open ${openTrades.length === 1 ? "position" : "positions"} at market price`
      );
    }
    if (pendingLimits.length > 0) {
      parts.push(
        `cancel ${pendingLimits.length} pending limit ${pendingLimits.length === 1 ? "order" : "orders"}`
      );
    }
    return `This will immediately ${parts.join(" and ")}.`;
  })();

  return (
    <div className="space-y-5">
      {actionBanner ? (
        <div
          className={`rounded-xl px-4 py-3 text-body ${
            actionBanner.ok
              ? "bg-bullish/15 text-bullish"
              : "bg-bearish/15 text-bearish"
          }`}
        >
          {actionBanner.text}
        </div>
      ) : null}

      {/* 1. Equity, Open P&L, Money at Risk Now */}
      <PortfolioCard data={data} freshness={freshness} elapsedMs={elapsedMs} />

      {/* 2. Open Positions (ABOVE Markets) */}
      <OpenPositionsCard
        data={data}
        freshness={freshness}
        busy={closing}
        onRequestCloseAll={() => setConfirmCloseOpen(true)}
      />

      {/* 3. Markets & Gold 4-TF Outlook */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        <MarketsCard data={data} freshness={freshness} />
        <GoldOutlookCard gatewayBaseUrl={gatewayBaseUrl} />
      </div>

      {/* 4. Recent Activity */}
      <RecentActivityCard
        items={data?.recent_executions ?? []}
        loading={freshness === "LOADING"}
      />

      {/* 5. Strategies Drawer Link */}
      <div className="pt-1">
        <button
          type="button"
          onClick={() => setDrawerOpen(true)}
          className="text-body font-medium text-gold hover:text-gold/85 transition cursor-pointer"
        >
          {ACTIVE_STRATEGIES.length} strategies active →
        </button>
      </div>

      <StrategiesDrawer open={drawerOpen} onClose={() => setDrawerOpen(false)} />

      <ConfirmModal
        open={confirmCloseOpen}
        title="Close open exposure?"
        description={closeDescription}
        warning={
          isOutdated
            ? `Displayed prices are stale (${formatAge(elapsedMs)}). Confirm you still want to send a market close request.`
            : null
        }
        confirmLabel="Confirm close"
        danger
        busy={closing}
        onConfirm={() => void handleConfirmClose()}
        onCancel={() => setConfirmCloseOpen(false)}
      />
    </div>
  );
}
