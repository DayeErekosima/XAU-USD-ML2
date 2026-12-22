import type { ReactNode } from "react";
import {
  Activity,
  BarChart3,
  BellRing,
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
  | "review"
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
    id: "review",
    label: "AI Review & Alerts",
    shortLabel: "Alerts",
    icon: BellRing,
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
    <div className="min-h-screen bg-[#090D16] text-white flex flex-col lg:flex-row">
      {/* Desktop Left Sidebar — Pulsefolio-inspired obsidian rail */}
      <aside className="hidden lg:flex lg:flex-col lg:w-60 lg:shrink-0 bg-[#0C101B] border-r border-white/[0.06] sticky top-0 h-screen">
        <div className="h-16 px-5 flex items-center gap-3">
          <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-[#10B981] to-[#059669] flex items-center justify-center shrink-0 shadow-sm shadow-[#10B981]/20">
            <span className="font-mono text-xs font-bold text-[#090D16]">
              Au
            </span>
          </div>
          <span className="text-[16px] font-semibold tracking-tight text-white whitespace-nowrap">
            Aurum
          </span>
        </div>

        <nav
          aria-label="Primary navigation"
          className="flex-1 px-3 py-3 flex flex-col gap-1 overflow-y-auto"
        >
          <div className="px-3 pt-1 pb-2 text-[10px] font-semibold uppercase tracking-widest text-[#64748B]">
            Overview
          </div>
          {NAV_ITEMS.slice(0, 4).map((item) => {
            const Icon = item.icon;
            const isActive = activeRoute === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onNavigate(item.id)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-[13px] font-medium transition-all whitespace-nowrap text-left cursor-pointer ${
                  isActive
                    ? "bg-[#10B981]/12 text-[#10B981]"
                    : "text-[#8B95A5] hover:text-white hover:bg-white/[0.04]"
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}

          <div className="px-3 pt-5 pb-2 text-[10px] font-semibold uppercase tracking-widest text-[#64748B]">
            Tools
          </div>
          {NAV_ITEMS.slice(4).map((item) => {
            const Icon = item.icon;
            const isActive = activeRoute === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onNavigate(item.id)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-[13px] font-medium transition-all whitespace-nowrap text-left cursor-pointer ${
                  isActive
                    ? "bg-[#10B981]/12 text-[#10B981]"
                    : "text-[#8B95A5] hover:text-white hover:bg-white/[0.04]"
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="px-5 py-4 border-t border-white/[0.06] text-xs text-[#64748B] flex items-center justify-between">
          <span>XAU/USD Only</span>
          <span className="font-mono tabular-nums text-[#8B95A5]">
            v{gatewayVersion}
          </span>
        </div>
      </aside>

      {/* Main Column */}
      <div className="flex-1 flex flex-col min-w-0 min-h-screen pb-16 lg:pb-0">
        {/* Top Bar */}
        <header className="sticky top-0 z-20 h-16 bg-[#090D16]/85 backdrop-blur-md border-b border-white/[0.06] px-4 lg:px-8 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <div className="lg:hidden flex items-center gap-2 shrink-0">
              <div className="w-7 h-7 rounded-lg bg-[#10B981] flex items-center justify-center">
                <span className="font-mono text-[11px] font-bold text-[#090D16]">
                  Au
                </span>
              </div>
              <span className="text-sm font-semibold tracking-tight text-white">
                Aurum
              </span>
            </div>

            <div className="hidden sm:flex flex-col">
              <span className="text-[10px] font-semibold uppercase tracking-widest text-[#64748B]">
                XAU/USD Terminal
              </span>
              <span className="text-sm font-semibold text-white tracking-tight">
                {NAV_ITEMS.find((n) => n.id === activeRoute)?.label ?? "Dashboard"}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-3 lg:gap-4 shrink-0">
            <div
              className="hidden md:flex items-center gap-2.5 text-xs font-mono tabular-nums text-[#8B95A5] bg-[#111622] border border-white/[0.06] rounded-full px-3.5 py-1.5"
              aria-label="UTC and local clocks"
            >
              <span className="text-white">{clocks.utcTime}</span>
              <span aria-hidden="true" className="text-white/15">
                ·
              </span>
              <span>
                {clocks.localTime} {clocks.localZone}
              </span>
            </div>

            <div className="flex items-center gap-2">
              <span className="hidden sm:inline-flex items-center px-3 py-1.5 rounded-full bg-[#111622] border border-white/[0.06] font-mono text-[11px] text-[#8B95A5] whitespace-nowrap shrink-0">
                {formatProviderLabel(activeProvider)}
              </span>
              <DataStatusPill status={dataStatus} />
            </div>
          </div>
        </header>

        {/* Main Viewport */}
        <main className="flex-1 w-full max-w-[1400px] mx-auto px-4 py-6 lg:px-8 lg:py-7">
          {children}
        </main>

        {/* Compact Footer */}
        <footer className="border-t border-white/[0.05] px-4 lg:px-8 py-3 text-[11px] text-[#64748B] flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2">
          <span>{DISCLAIMER_TEXT}</span>
          <span className="font-mono tabular-nums">{clocks.utcDate} UTC</span>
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
