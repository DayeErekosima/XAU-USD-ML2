import { RefreshCw, Settings2 } from "lucide-react";
import type { GatewayState } from "../hooks/useGatewayHealth.ts";
import { DatabaseStatusText } from "./StatusIndicator.tsx";

interface SystemHealthCardProps {
  gateway: GatewayState;
  gatewayBaseUrl: string;
  onOpenSettings: () => void;
}

function formatUptime(seconds: number): string {
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = seconds % 60;
  if (h > 0) return `${h}h ${m}m ${s}s`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}

export function SystemHealthCard({
  gateway,
  gatewayBaseUrl,
  onOpenSettings,
}: SystemHealthCardProps) {
  const { health, loading, refreshing, error, refresh } = gateway;

  return (
    <section
      aria-labelledby="system-health-heading"
      className="bg-[#1B2230] border border-[#252E3F] rounded-lg"
    >
      <div className="px-6 py-4 border-b border-[#252E3F] flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2
            id="system-health-heading"
            className="text-base font-semibold text-white tracking-tight"
          >
            Gateway System Health
          </h2>
          <p className="text-xs text-[#A0A7B4] mt-0.5">
            Live telemetry from{" "}
            <span className="font-mono text-white/80">
              {gatewayBaseUrl || "same-origin"}/api/market/health
            </span>
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={onOpenSettings}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-md text-xs font-medium text-[#A0A7B4] hover:text-white bg-[#151A23] border border-[#252E3F] hover:border-[#37445C] transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4AF37]"
          >
            <Settings2 className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Configure</span>
          </button>

          <button
            type="button"
            onClick={() => void refresh()}
            disabled={loading || refreshing}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md text-xs font-medium bg-[#D4AF37] text-[#0B0E14] hover:bg-[#DFBD4F] disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D4AF37]"
          >
            <RefreshCw
              className={`w-3.5 h-3.5 ${refreshing ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
            <span>{refreshing ? "Refreshing" : "Refresh"}</span>
          </button>
        </div>
      </div>

      {loading ? (
        <div className="p-6 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
          {[0, 1, 2, 3].map((idx) => (
            <div key={idx} className="space-y-2">
              <div className="h-3 w-24 bg-[#252E3F] rounded" />
              <div className="h-6 w-32 bg-[#252E3F]/80 rounded" />
              <div className="h-3 w-28 bg-[#252E3F]/60 rounded" />
            </div>
          ))}
        </div>
      ) : error || !health ? (
        <div className="p-6">
          <div className="text-sm font-medium text-[#F6465D]">
            Gateway Unreachable
          </div>
          <p className="text-xs text-[#A0A7B4] mt-1">
            {error ?? "Unable to load gateway health status."}
          </p>
          <p className="text-xs text-[#A0A7B4] mt-2">
            Verify the configured Gateway API Base URL in Settings or confirm
            the Express server is running.
          </p>
        </div>
      ) : (
        <>
          <div className="p-6 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
            <div className="space-y-1">
              <div className="text-xs text-[#A0A7B4]">Gateway Service</div>
              <div className="text-lg font-mono font-semibold text-[#00C087] tabular-nums">
                ONLINE
              </div>
              <div className="text-xs font-mono text-[#A0A7B4] tabular-nums">
                v{health.version} · up {formatUptime(health.uptime_s)}
              </div>
            </div>

            <div className="space-y-1">
              <div className="text-xs text-[#A0A7B4]">PostgreSQL Database</div>
              <div className="pt-0.5">
                <DatabaseStatusText status={health.database.status} />
              </div>
              <div className="text-xs font-mono text-[#A0A7B4] tabular-nums">
                {health.database.latency_ms !== null
                  ? `Latency ${health.database.latency_ms.toFixed(2)} ms`
                  : health.database.status === "NOT_CONFIGURED"
                    ? "DATABASE_URL not set"
                    : health.database.error ?? "Connection failed"}
              </div>
            </div>

            <div className="space-y-1">
              <div className="text-xs text-[#A0A7B4]">Gateway Migrations</div>
              <div className="text-lg font-mono font-semibold text-white tabular-nums">
                {health.database.migrations_applied.length}
              </div>
              <div className="text-xs font-mono text-[#A0A7B4] truncate">
                {health.database.migrations_applied.length > 0
                  ? health.database.migrations_applied.join(", ")
                  : "Pending DB connection"}
              </div>
            </div>

            <div className="space-y-1">
              <div className="text-xs text-[#A0A7B4]">Market Provider</div>
              <div className="text-lg font-mono font-semibold text-white uppercase">
                {health.config.activeProvider}
              </div>
              <div className="text-xs text-[#A0A7B4]">
                OANDA:{" "}
                <span
                  className={
                    health.config.oanda ? "text-[#00C087]" : "text-[#A0A7B4]"
                  }
                >
                  {health.config.oanda ? "Ready" : "Unset"}
                </span>{" "}
                · Twelve Data:{" "}
                <span
                  className={
                    health.config.twelveData
                      ? "text-[#00C087]"
                      : "text-[#A0A7B4]"
                  }
                >
                  {health.config.twelveData ? "Ready" : "Unset"}
                </span>
              </div>
            </div>
          </div>

          <div className="px-6 py-3 border-t border-[#252E3F] bg-[#151A23]/40 flex flex-wrap items-center justify-between gap-2 text-xs text-[#A0A7B4]">
            <span>
              Server UTC:{" "}
              <span className="font-mono tabular-nums text-white/90">
                {health.server_time}
              </span>
            </span>
            <span>
              Admin Diagnostics:{" "}
              <span
                className={
                  health.config.adminToken
                    ? "font-mono text-[#00C087]"
                    : "font-mono text-[#D4AF37]"
                }
              >
                {health.config.adminToken ? "CONFIGURED" : "NOT_CONFIGURED"}
              </span>
            </span>
          </div>
        </>
      )}
    </section>
  );
}
