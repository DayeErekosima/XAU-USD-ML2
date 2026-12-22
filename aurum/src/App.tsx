import { useState } from "react";
import { Layout, type NavRoute } from "./components/Layout.tsx";
import { useGatewayHealth } from "./hooks/useGatewayHealth.ts";
import { useMarketStream } from "./hooks/useMarketStream.ts";
import { getStoredBaseUrl } from "./lib/api.ts";
import { BacktestingPage } from "./pages/BacktestingPage.tsx";
import { DashboardPage } from "./pages/DashboardPage.tsx";
import { ModelPerformancePage } from "./pages/ModelPerformancePage.tsx";
import { PredictionsPage } from "./pages/PredictionsPage.tsx";
import { ReviewAlertsPage } from "./pages/ReviewAlertsPage.tsx";
import { SettingsPage } from "./pages/SettingsPage.tsx";
import { TechnicalAnalysisPage } from "./pages/TechnicalAnalysisPage.tsx";

export default function App() {
  const [activeRoute, setActiveRoute] = useState<NavRoute>("dashboard");
  const [gatewayBaseUrl, setGatewayBaseUrl] = useState<string>(() =>
    getStoredBaseUrl()
  );
  const [focusTimestamp, setFocusTimestamp] = useState<string | null>(null);

  const gateway = useGatewayHealth(gatewayBaseUrl);
  const stream = useMarketStream(gatewayBaseUrl);

  const effectiveMarketStatus = stream.status ?? gateway.marketStatus;
  const effectiveDataStatus = stream.status
    ? stream.dataStatus
    : gateway.dataStatus;

  const activeProvider =
    effectiveMarketStatus?.active_provider ??
    gateway.configStatus?.activeProvider ??
    "oanda";
  const gatewayVersion = gateway.health?.version ?? "0.4.0";

  const handleJumpToTimestamp = (isoTimestamp: string) => {
    setFocusTimestamp(isoTimestamp);
    setActiveRoute("dashboard");
  };

  return (
    <Layout
      activeRoute={activeRoute}
      onNavigate={setActiveRoute}
      activeProvider={activeProvider}
      dataStatus={effectiveDataStatus}
      gatewayVersion={gatewayVersion}
    >
      {activeRoute === "dashboard" ? (
        <DashboardPage
          gateway={gateway}
          stream={stream}
          gatewayBaseUrl={gatewayBaseUrl}
          focusTimestamp={focusTimestamp}
          onOpenSettings={() => setActiveRoute("settings")}
        />
      ) : null}

      {activeRoute === "technical" ? (
        <TechnicalAnalysisPage
          dataStatus={effectiveDataStatus}
          gatewayBaseUrl={gatewayBaseUrl}
          analysisUpdatedSeq={stream.analysisUpdatedSeq}
          onJumpToTimestamp={handleJumpToTimestamp}
          onOpenSettings={() => setActiveRoute("settings")}
        />
      ) : null}

      {activeRoute === "predictions" ? <PredictionsPage /> : null}

      {activeRoute === "review" ? (
        <ReviewAlertsPage gatewayBaseUrl={gatewayBaseUrl} />
      ) : null}

      {activeRoute === "backtesting" ? <BacktestingPage /> : null}

      {activeRoute === "performance" ? <ModelPerformancePage /> : null}

      {activeRoute === "settings" ? (
        <SettingsPage
          gateway={gateway}
          gatewayBaseUrl={gatewayBaseUrl}
          onChangeGatewayBaseUrl={setGatewayBaseUrl}
        />
      ) : null}
    </Layout>
  );
}
