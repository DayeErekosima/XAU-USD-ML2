import type { ReactNode } from "react";
import type { OverviewFeedState } from "../hooks/useOverviewFeed.ts";
import { formatAge } from "../lib/format.ts";

export type NavRoute = "overview" | "chart" | "alerts" | "settings" | "dev";

interface LayoutProps {
  activeRoute: NavRoute;
  onNavigate: (route: NavRoute) => void;
  feed: OverviewFeedState;
  autoBusy: boolean;
  onRequestArm: () => void;
  onPauseNow: () => void;
  children: ReactNode;
}

const PRIMARY_NAV: Array<{ id: Exclude<NavRoute, "dev">; label: string }> = [
  { id: "overview", label: "Overview" },
  { id: "chart", label: "Chart" },
  { id: "alerts", label: "Alerts" },
  { id: "settings", label: "Settings" },
];

export function Layout({
  activeRoute,
  onNavigate,
  feed,
  autoBusy,
  onRequestArm,
  onPauseNow,
  children,
}: LayoutProps) {
  const { data, freshness, elapsedMs, consecutiveFailures, lastError, refreshNow } = feed;

  const freshnessText =
    freshness === "LOADING"
      ? "Connecting…"
      : freshness === "LIVE"
      ? consecutiveFailures > 0
        ? `Retrying… last update ${formatAge(elapsedMs)}`
        : `Prices live, ${formatAge(elapsedMs)}`
      : freshness === "STALE"
      ? `Prices stale, ${formatAge(elapsedMs)}`
      : data
      ? `Disconnected, ${formatAge(elapsedMs)}`
      : "Disconnected";

  const freshnessTone =
    freshness === "LIVE"
      ? "text-muted"
      : freshness === "LOADING"
      ? "text-muted"
      : freshness === "STALE"
      ? "text-warning"
      : "text-bearish";

  return (
    <div className="min-h-screen bg-canvas text-ink flex flex-col">
      <header className="sticky top-0 z-30 bg-canvas/95 backdrop-blur-md border-b border-hairline">
        <div className="w-full max-w-4xl mx-auto px-5 py-4 space-y-3">
          {/* Row 1: Brand + Primary Navigation */}
          <div className="flex items-center justify-between gap-6">
            <div className="flex items-center gap-7">
              <button
                type="button"
                onClick={() => onNavigate("overview")}
                className="text-heading font-semibold tracking-tight text-gold cursor-pointer"
              >
                Aurum
              </button>

              <nav aria-label="Primary navigation" className="flex items-center gap-5">
                {PRIMARY_NAV.map((item) => {
                  const active = activeRoute === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => onNavigate(item.id)}
                      className={`text-body font-medium transition cursor-pointer ${
                        active ? "text-ink" : "text-muted hover:text-ink"
                      }`}
                    >
                      {item.label}
                    </button>
                  );
                })}
                {activeRoute === "dev" ? (
                  <span className="text-caption font-medium text-gold">Diagnostics</span>
                ) : null}
              </nav>
            </div>
          </div>

          {/* Row 2: Persistent Demo badge + Freshness text + Safe Auto-Trade control */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-3.5">
              <span className="rounded-lg border border-gold/60 px-2.5 py-1 text-caption font-medium text-gold">
                Demo account
              </span>
              <span className={`text-caption tabular-nums ${freshnessTone}`}>
                {freshnessText}
              </span>
            </div>

            <div className="flex items-center gap-2.5">
              {freshness === "LOADING" || data === null ? (
                <span className="rounded-lg bg-elevated px-3 py-1.5 text-caption font-medium text-muted">
                  {freshness === "LOADING" ? "Checking status…" : "Status unknown"}
                </span>
              ) : freshness === "LIVE" ? (
                data.enabled ? (
                  <button
                    type="button"
                    disabled={autoBusy}
                    onClick={onPauseNow}
                    className="rounded-lg bg-elevated px-3.5 py-1.5 text-caption font-medium text-ink hover:bg-white/10 transition cursor-pointer disabled:opacity-50"
                  >
                    {autoBusy ? "Pausing…" : "Auto-trade on"}
                  </button>
                ) : (
                  <button
                    type="button"
                    disabled={autoBusy}
                    onClick={onRequestArm}
                    className="rounded-lg bg-elevated px-3.5 py-1.5 text-caption font-medium text-muted hover:text-ink hover:bg-white/10 transition cursor-pointer disabled:opacity-50"
                  >
                    Auto-trade paused
                  </button>
                )
              ) : (
                /* STALE or DISCONNECTED: never allow arming; ALWAYS allow attempting pause */
                <>
                  <span className="rounded-lg bg-warning/15 px-3 py-1.5 text-caption font-medium text-warning">
                    {freshness === "STALE"
                      ? `Unverified (was ${data.enabled ? "on" : "paused"})`
                      : "Unknown — offline"}
                  </span>
                  <button
                    type="button"
                    disabled={autoBusy}
                    onClick={onPauseNow}
                    className="rounded-lg bg-bearish/15 px-3 py-1.5 text-caption font-semibold text-bearish hover:bg-bearish/25 transition cursor-pointer disabled:opacity-50"
                  >
                    {autoBusy ? "Pausing…" : "Pause auto-trade"}
                  </button>
                </>
              )}
            </div>
          </div>

          {/* Explicit Warning Banner whenever STALE or DISCONNECTED */}
          {freshness === "STALE" || freshness === "DISCONNECTED" ? (
            <div
              role="alert"
              className={`rounded-xl px-4 py-3 text-caption flex flex-wrap items-center justify-between gap-3 ${
                freshness === "DISCONNECTED"
                  ? "bg-bearish/15 text-bearish"
                  : "bg-warning/15 text-warning"
              }`}
            >
              <span>
                {freshness === "DISCONNECTED"
                  ? `Disconnected from trading server${lastError ? ` (${lastError})` : ""}. Displayed figures are outdated; server-side auto-trade may still be running unless paused.`
                  : `Prices or broker data are stale (${formatAge(elapsedMs)})${lastError ? ` — ${lastError}` : ""}. Auto-trade status cannot be confirmed.`}
              </span>
              <button
                type="button"
                onClick={() => void refreshNow()}
                className="rounded-lg bg-white/10 px-3 py-1 text-caption font-semibold text-ink hover:bg-white/15 transition cursor-pointer"
              >
                Retry
              </button>
            </div>
          ) : null}
        </div>
      </header>

      <main
        className={
          activeRoute === "chart"
            ? "flex-1 w-full min-h-0 flex flex-col"
            : "flex-1 w-full max-w-4xl mx-auto px-5 py-6"
        }
      >
        {children}
      </main>
    </div>
  );
}
