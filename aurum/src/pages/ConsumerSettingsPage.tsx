import { useState } from "react";
import type { OverviewFeedState } from "../hooks/useOverviewFeed.ts";
import { ConfirmModal } from "../components/overview/ConfirmModal.tsx";

interface ConsumerSettingsPageProps {
  gatewayBaseUrl: string;
  feed: OverviewFeedState;
  onOpenDev: () => void;
}

const RISK_OPTIONS = [1, 2, 3, 5];

export function ConsumerSettingsPage({
  gatewayBaseUrl,
  feed,
  onOpenDev,
}: ConsumerSettingsPageProps) {
  const apiBase = gatewayBaseUrl.replace(/\/+$/, "");
  const { data, freshness, refreshNow } = feed;
  const [pendingRisk, setPendingRisk] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null);

  const canChangeRisk = freshness === "LIVE" && data !== null && !busy;

  const confirmRiskChange = async () => {
    if (pendingRisk === null || !data) return;
    setBusy(true);
    setMessage(null);
    try {
      const res = await fetch(`${apiBase}/api/execution/risk`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          risk_pct: pendingRisk,
          expected_version: data.config_version,
        }),
        signal: AbortSignal.timeout(8_000),
      });
      const json = await res.json().catch(() => null);
      if (!res.ok || !json?.ok) {
        setMessage({
          ok: false,
          text: json?.error?.message || `Could not update risk (HTTP ${res.status}).`,
        });
      } else {
        setMessage({
          ok: true,
          text: `Risk per trade updated to ${pendingRisk}%. Auto-trade status was not changed.`,
        });
        await refreshNow();
      }
    } catch {
      setMessage({ ok: false, text: "Cannot reach trading server to update risk." });
    } finally {
      setBusy(false);
      setPendingRisk(null);
    }
  };

  return (
    <div className="space-y-6">
      <h1 className="text-heading font-semibold text-ink">Settings</h1>

      {message ? (
        <div
          className={`rounded-xl px-4 py-3 text-body ${
            message.ok
              ? "bg-bullish/15 text-bullish"
              : "bg-bearish/15 text-bearish"
          }`}
        >
          {message.text}
        </div>
      ) : null}

      {/* Risk per trade (moved off Home with confirmation) */}
      <section className="rounded-2xl bg-surface p-6 space-y-4">
        <div>
          <h2 className="text-heading font-semibold text-ink">Risk per trade</h2>
          <p className="mt-1 text-body text-muted">
            Maximum 1 open position per market across 5 markets. Changing risk never turns auto-trade on or off.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {RISK_OPTIONS.map((rp) => {
            const active = data?.risk_pct === rp;
            return (
              <button
                key={rp}
                type="button"
                disabled={!canChangeRisk || active}
                onClick={() => setPendingRisk(rp)}
                className={`rounded-xl px-5 py-2.5 text-body font-semibold tabular-nums transition cursor-pointer disabled:cursor-not-allowed ${
                  active
                    ? "bg-gold text-canvas"
                    : "bg-elevated text-ink hover:bg-white/10 disabled:opacity-45"
                }`}
              >
                {rp}%
              </button>
            );
          })}
        </div>

        {freshness !== "LIVE" ? (
          <p className="text-caption text-warning">
            Risk changes are disabled while live prices or server status cannot be verified.
          </p>
        ) : data ? (
          <p className="text-caption text-muted tabular-nums">
            Worst-case combined exposure if all 5 markets open at once: {data.risk_pct * 5}% (up to{" "}
            {data.risk_pct * 6}% if Gold triggers a 2× signal).
          </p>
        ) : null}
      </section>

      {/* Active Safety Protections */}
      <section className="rounded-2xl bg-surface p-6 space-y-3">
        <h2 className="text-heading font-semibold text-ink">Trading safeguards</h2>
        <div className="space-y-2.5 text-body text-muted">
          <div className="flex items-center justify-between gap-4">
            <span>Account mode</span>
            <span className="font-medium text-gold">Demo account (practice locked)</span>
          </div>
          <div className="flex items-center justify-between gap-4">
            <span>Concurrent position limit</span>
            <span className="font-medium text-ink">1 per market (5 markets max)</span>
          </div>
          <div className="flex items-center justify-between gap-4">
            <span>Late New York short protection</span>
            <span className="font-medium text-ink">Active (17:00–23:59 UTC)</span>
          </div>
          <div className="flex items-center justify-between gap-4">
            <span>Scan schedule</span>
            <span className="font-medium text-ink">Every 15 minutes</span>
          </div>
        </div>
      </section>

      {/* Hidden /dev route link */}
      <div className="pt-2">
        <button
          type="button"
          onClick={onOpenDev}
          className="text-caption text-muted hover:text-ink transition cursor-pointer"
        >
          Developer diagnostics →
        </button>
      </div>

      <ConfirmModal
        open={pendingRisk !== null}
        title={`Change risk per trade to ${pendingRisk}%?`}
        description={
          pendingRisk !== null
            ? `New trades will risk ${pendingRisk}% of your equity per position. If all 5 markets open at once, combined exposure can reach ${
                pendingRisk * 5
              }% (up to ${pendingRisk * 6}% on a 2× Gold agreement signal). Existing open trades are not resized.`
            : ""
        }
        confirmLabel={`Set risk to ${pendingRisk}%`}
        busy={busy}
        onConfirm={() => void confirmRiskChange()}
        onCancel={() => setPendingRisk(null)}
      />
    </div>
  );
}
