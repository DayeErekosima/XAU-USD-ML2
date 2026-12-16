import type { ReactNode } from "react";
import {
  Activity,
  BarChart3,
  BrainCircuit,
  History,
  LayoutDashboard,
  Settings,
} from "lucide-react";
import { DISCLAIMER_TEXT } from "../../shared/constants.ts";
import type { DataStatus, MarketProvider } from "../../shared/contracts.ts";
import { useClocks } from "../hooks/useClocks.ts";
import { DataStatusPill } from "./StatusIndicator.tsx";

export type NavRoute =
  | "dashboard"
  | "technical"
  | "predictions"
  | "backtesting"
  | "performance"
  | "settings";

export const NAV_ITEMS: Array<{
  id: NavRoute;
  label: string;
  shortLabel: string;
  icon: typeof LayoutDashboard;
}> = [
  {
    id: "dashboard",
    label: "Dashboard",
    shortLabel: "Home",
    icon: LayoutDashboard,
  },
  {
    id: "technical",
    label: "Technical Analysis",
    shortLabel: "Technical",
    icon: BarChart3,
  },
  {
    id: "predictions",
    label: "AI Predictions",
    shortLabel: "Forecast",
    icon: BrainCircuit,
  },
  {
    id: "backtesting",
    label: "Backtesting",
    shortLabel: "Backtest",
    icon: History,
  },
  {
    id: "performance",
    label: "Model Performance",
    shortLabel: "Metrics",
    icon: Activity,
  },
  {
    id: "settings",
    label: "Settings",
    shortLabel: "Settings",
    icon: Settings,
  },
];

interface LayoutProps {
  activeRoute: NavRoute;
  onNavigate: (route: NavRoute) => void;
  activeProvider: MarketProvider;
  dataStatus: DataStatus;
  gatewayVersion: string;
  children: ReactNode;
}

function formatProviderLabel(provider: MarketProvider): string {
  return provider === "oanda" ? "OANDA" : "TWELVE DATA";
}

export function Layout({
  activeRoute,
  onNavigate,
  activeProvider,
  dataStatus,
  gatewayVersion,
  children,
}: LayoutProps) {
  const clocks = useClocks();

  return (
    <div className="min-h-screen bg-[#0B0E14] text-white flex flex-col lg:flex-row">
      {/* Desktop Left Sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-60 lg:shrink-0 bg-[#151A23] border-r border-[#252E3F] sticky top-0 h-screen">
        <div className="h-14 px-5 flex items-center gap-3 border-b border-[#252E3F]">
          <div className="w-7 h-7 rounded bg-[#D4AF37]/15 border border-[#D4AF37]/50 flex items-center justify-center shrink-0">
            <span className="font-mono text-xs font-semibold text-[#D4AF37]">
              Au
            </span>
          </div>
          <span className="text-[15px] font-semibold tracking-tight text-white whitespace-nowrap">
            AURUM
          </span>
        </div>

        <nav
          aria-label="Primary navigation"
          className="flex-1 px-3 py-4 flex flex-col gap-1 overflow-y-auto"
        >
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeRoute === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onNavigate(item.id)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-md text-sm font-medium transition-colors whitespace-nowrap text-left cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4AF37] ${
                  isActive
                    ? "bg-[#1B2230] text-[#D4AF37] border border-[#252E3F]"
                    : "text-[#A0A7B4] hover:text-white hover:bg-[#1B2230]/50 border border-transparent"
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="px-5 py-3.5 border-t border-[#252E3F] text-xs text-[#A0A7B4] flex items-center justify-between">
          <span>Gateway</span>
          <span className="font-mono tabular-nums text-white/80">
            v{gatewayVersion}
          </span>
        </div>
      </aside>

      {/* Main Column */}
      <div className="flex-1 flex flex-col min-w-0 min-h-screen pb-16 lg:pb-0">
        {/* Top Bar */}
        <header className="sticky top-0 z-20 h-14 bg-[#151A23] border-b border-[#252E3F] px-4 lg:px-6 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <div className="lg:hidden flex items-center gap-2 shrink-0">
              <div className="w-6 h-6 rounded bg-[#D4AF37]/15 border border-[#D4AF37]/50 flex items-center justify-center">
                <span className="font-mono text-[11px] font-semibold text-[#D4AF37]">
                  Au
                </span>
              </div>
              <span className="text-sm font-semibold tracking-tight text-white">
                AURUM
              </span>
            </div>

            <div className="inline-flex items-center px-2.5 py-1 rounded bg-[#1B2230] border border-[#D4AF37]/35 font-mono text-xs font-medium text-[#D4AF37] whitespace-nowrap shrink-0">
              XAU/USD · 15m + 1H
            </div>
          </div>

          <div className="flex items-center gap-4 lg:gap-6 shrink-0">
            {/* Synchronized UTC & Local Clocks */}
            <div
              className="hidden md:flex items-center gap-3 text-xs font-mono tabular-nums text-[#A0A7B4]"
              aria-label="UTC and local clocks"
            >
              <span className="text-white">{clocks.utcTime}</span>
              <span aria-hidden="true" className="text-[#252E3F]">
                |
              </span>
              <span>
                {clocks.localTime} {clocks.localZone}
              </span>
            </div>

            {/* Active Provider & Data Status */}
            <div className="flex items-center gap-2.5">
              <span className="hidden sm:inline-flex items-center px-2.5 py-1 rounded bg-[#1B2230] border border-[#252E3F] font-mono text-[11px] text-[#A0A7B4] whitespace-nowrap shrink-0">
                Provider: <strong className="ml-1.5 text-white font-medium">{formatProviderLabel(activeProvider)}</strong>
              </span>
              <DataStatusPill status={dataStatus} />
            </div>
          </div>
        </header>

        {/* Main Viewport */}
        <main className="flex-1 w-full max-w-[1360px] mx-auto px-4 py-6 lg:px-8 lg:py-7">
          {children}
        </main>

        {/* Persistent Institutional Disclaimer Footer */}
        <footer className="border-t border-[#252E3F] bg-[#151A23]/60 px-4 lg:px-8 py-3.5 text-xs text-[#A0A7B4] flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2">
          <span>{DISCLAIMER_TEXT}</span>
          <div className="flex items-center gap-3 font-mono tabular-nums text-[11px]">
            <span>XAU/USD Only</span>
            <span aria-hidden="true">·</span>
            <span>{clocks.utcDate} UTC</span>
            <span aria-hidden="true">·</span>
            <span>Steps 6, 8 &amp; 9 Terminal</span>
          </div>
        </footer>
      </div>

      {/* Mobile Bottom Navigation Bar (height 58px <= 15% mobile viewport cap) */}
      <nav
        aria-label="Mobile navigation"
        className="lg:hidden fixed bottom-0 inset-x-0 z-30 h-[58px] bg-[#151A23] border-t border-[#252E3F] grid grid-cols-6"
      >
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activeRoute === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onNavigate(item.id)}
              className={`flex flex-col items-center justify-center gap-0.5 px-1 text-[10px] font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#D4AF37] ${
                isActive ? "text-[#D4AF37]" : "text-[#A0A7B4]"
              }`}
            >
              <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span className="truncate max-w-full">{item.shortLabel}</span>
            </button>
          );
        })}
      </nav>
    </div>
  );
}
