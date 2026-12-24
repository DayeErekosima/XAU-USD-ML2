import { useEffect, useState } from "react";
import { Layout, type NavRoute } from "./components/Layout.tsx";
import { ConfirmModal } from "./components/overview/ConfirmModal.tsx";
import { useGatewayHealth } from "./hooks/useGatewayHealth.ts";
import { useOverviewFeed } from "./hooks/useOverviewFeed.ts";
import { getStoredBaseUrl } from "./lib/api.ts";
import { ConsumerSettingsPage } from "./pages/ConsumerSettingsPage.tsx";
import { RuleEnginePage } from "./pages/RuleEnginePage.tsx";
import { SettingsPage } from "./pages/SettingsPage.tsx";
import { TradeAlertsPage } from "./pages/TradeAlertsPage.tsx";

function routeFromPath(): NavRoute {
  const p = window.location.pathname.toLowerCase();
  if (p === "/dev") return "dev";
  if (p === "/chart") return "chart";
  if (p === "/alerts") return "alerts";
  if (p === "/settings") return "settings";
  return "overview";
}

export default function App() {
  const [activeRoute, setActiveRoute] = useState<NavRoute>(() => routeFromPath());
  const [gatewayBaseUrl, setGatewayBaseUrl] = useState<string>(() =>
    getStoredBaseUrl()
  );
  const [confirmArmOpen, setConfirmArmOpen] = useState(false);
  const [autoBusy, setAutoBusy] = useState(false);
  const [autoNotice, setAutoNotice] = useState<{ ok: boolean; text: string } | null>(null);

  const feed = useOverviewFeed(gatewayBaseUrl);
  const gateway = useGatewayHealth(gatewayBaseUrl);
  const apiBase = gatewayBaseUrl.replace(/\/+$/, "");

  const navigate = (route: NavRoute) => {
    setActiveRoute(route);
    const nextPath = route === "overview" ? "/" : `/${route}`;
    if (window.location.pathname !== nextPath) {
      window.history.pushState({}, "", nextPath);
    }
  };

  useEffect(() => {
    const onPop = () => setActiveRoute(routeFromPath());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const handleConfirmArm = async () => {
    if (!feed.data) return;
    setAutoBusy(true);
    setAutoNotice(null);
    try {
      const res = await fetch(`${apiBase}/api/execution/arm`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ expected_version: feed.data.config_version }),
        signal: AbortSignal.timeout(8_000),
      });
      const json = await res.json().catch(() => null);
      if (!res.ok || !json?.ok) {
        setAutoNotice({
          ok: false,
          text: json?.error?.message || `Could not turn on auto-trade (HTTP ${res.status}).`,
        });
      } else {
        setAutoNotice({ ok: true, text: "Auto-trade is now on." });
        await feed.refreshNow();
      }
    } catch {
      setAutoNotice({ ok: false, text: "Cannot reach trading server to turn on auto-trade." });
    } finally {
      setAutoBusy(false);
      setConfirmArmOpen(false);
    }
  };

  const handlePauseNow = async () => {
    setAutoBusy(true);
    setAutoNotice(null);
    try {
      const res = await fetch(`${apiBase}/api/execution/pause`, {
        method: "POST",
        signal: AbortSignal.timeout(8_000),
      });
      const json = await res.json().catch(() => null);
      if (!res.ok || !json?.ok) {
        setAutoNotice({
          ok: false,
          text:
            json?.error?.message ||
            "Could not pause auto-trade. Pause or manage positions directly in your broker account.",
        });
      } else {
        setAutoNotice({ ok: true, text: "Auto-trade paused." });
        await feed.refreshNow();
      }
    } catch {
      setAutoNotice({
        ok: false,
        text: "Cannot reach trading server to pause. Check your broker account directly.",
      });
    } finally {
      setAutoBusy(false);
    }
  };

  const riskPct = feed.data?.risk_pct ?? 5;

  return (
    <Layout
      activeRoute={activeRoute}
      onNavigate={navigate}
      feed={feed}
      autoBusy={autoBusy}
      onRequestArm={() => setConfirmArmOpen(true)}
      onPauseNow={() => void handlePauseNow()}
    >
      {autoNotice ? (
        <div
          className={`mb-5 rounded-xl px-4 py-3 text-body flex items-center justify-between gap-3 ${
            autoNotice.ok
              ? "bg-bullish/15 text-bullish"
              : "bg-bearish/15 text-bearish"
          }`}
        >
          <span>{autoNotice.text}</span>
          <button
            type="button"
            onClick={() => setAutoNotice(null)}
            className="text-caption text-ink/70 hover:text-ink cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      ) : null}

      {activeRoute === "overview" ? (
        <RuleEnginePage gatewayBaseUrl={gatewayBaseUrl} feed={feed} />
      ) : null}

      {activeRoute === "chart" ? (
        <iframe
          src="/aurum-chart-tab/index.html"
          title="Aurum Chart"
          className="w-full flex-1 min-h-[calc(100vh-116px)] border-0 bg-[#0f0f0f]"
        />
      ) : null}

      {activeRoute === "alerts" ? (
        <TradeAlertsPage gatewayBaseUrl={gatewayBaseUrl} />
      ) : null}

      {activeRoute === "settings" ? (
        <ConsumerSettingsPage
          gatewayBaseUrl={gatewayBaseUrl}
          feed={feed}
          onOpenDev={() => navigate("dev")}
        />
      ) : null}

      {activeRoute === "dev" ? (
        <SettingsPage
          gateway={gateway}
          gatewayBaseUrl={gatewayBaseUrl}
          onChangeGatewayBaseUrl={setGatewayBaseUrl}
        />
      ) : null}

      <ConfirmModal
        open={confirmArmOpen}
        title="Turn on auto-trade?"
        description={`Aurum will automatically place demo orders across Gold, EUR/USD, GBP/JPY, USD/JPY, and Nasdaq 100 at ${riskPct}% risk per trade (max 1 open position per market, up to ${
          riskPct * 5
        }% combined exposure, or ${riskPct * 6}% on a 2× Gold signal).`}
        confirmLabel="Turn on auto-trade"
        busy={autoBusy}
        onConfirm={() => void handleConfirmArm()}
        onCancel={() => setConfirmArmOpen(false)}
      />
    </Layout>
  );
}
