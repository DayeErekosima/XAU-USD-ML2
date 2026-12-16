import { Radio } from "lucide-react";
import type {
  DataStatus,
  MarketStatusPayload,
  WsConnectionState,
} from "../../shared/contracts.ts";
import { DataStatusPill } from "./StatusIndicator.tsx";

export interface MarketStatusCardProps {
  marketStatus: MarketStatusPayload | null;
  dataStatus: DataStatus;
  connectionState: WsConnectionState;
}

const WS_STATE_CONFIG: Record<
  WsConnectionState,
  { label: string; colorClass: string }
> = {
  CONNECTED: { label: "WS CONNECTED", colorClass: "text-[#00C087]" },
  RECONNECTING: { label: "RECONNECTING", colorClass: "text-[#D4AF37]" },
  POLLING_FALLBACK: { label: "REST POLLING (10s)", colorClass: "text-[#D4AF37]" },
  OFFLINE: { label: "OFFLINE", colorClass: "text-[#F6465D]" },
};

export function MarketStatusCard({
  marketStatus,
  dataStatus,
  connectionState,
}: MarketStatusCardProps) {
  const wsMeta = WS_STATE_CONFIG[connectionState];

  return (
    <section
      aria-label="Market Feed & Stream Status"
      className="bg-[#1B2230] border border-[#252E3F] rounded-lg p-5 flex flex-col justify-between gap-4"
    >
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="text-xs font-medium text-[#A0A7B4] flex items-center gap-1.5">
            <Radio className="w-3.5 h-3.5 text-[#D4AF37]" aria-hidden="true" />
            <span>Feed &amp; Stream Status</span>
          </div>
          <div className={`mt-1 font-mono text-xs font-semibold ${wsMeta.colorClass}`}>
            {wsMeta.label}
          </div>
        </div>
        <DataStatusPill status={dataStatus} />
      </div>

      <dl className="grid grid-cols-2 gap-x-4 gap-y-2.5 text-xs pt-2 border-t border-[#252E3F]">
        <div>
          <dt className="text-[11px] text-[#A0A7B4]">Active Provider</dt>
          <dd className="font-mono font-medium text-white uppercase mt-0.5">
            {marketStatus ? marketStatus.active_provider : "—"}
            {marketStatus?.fallback_active ? (
              <span className="ml-1.5 text-[10px] text-[#D4AF37]">FALLBACK</span>
            ) : null}
          </dd>
        </div>

        <div>
          <dt className="text-[11px] text-[#A0A7B4]">Circuit Breaker</dt>
          <dd
            className={`font-mono font-medium mt-0.5 ${
              marketStatus?.circuit_state === "OPEN"
                ? "text-[#F6465D]"
                : "text-[#00C087]"
            }`}
          >
            {marketStatus ? marketStatus.circuit_state : "—"}
          </dd>
        </div>

        <div>
          <dt className="text-[11px] text-[#A0A7B4]">Stored 15m Bars</dt>
          <dd className="font-mono font-medium text-white tabular-nums mt-0.5">
            {marketStatus ? marketStatus.candles_15m.count.toLocaleString() : "—"}
          </dd>
        </div>

        <div>
          <dt className="text-[11px] text-[#A0A7B4]">Stored 1D Bars</dt>
          <dd className="font-mono font-medium text-white tabular-nums mt-0.5">
            {marketStatus ? marketStatus.candles_1d.count.toLocaleString() : "—"}
          </dd>
        </div>
      </dl>

      <div className="pt-2 border-t border-[#252E3F] flex items-center justify-between gap-2 text-[11px] font-mono tabular-nums text-[#A0A7B4]">
        <span>
          {marketStatus
            ? marketStatus.market_open
              ? "Market Open"
              : "Market Closed"
            : "Status Pending"}
        </span>
        <span>
          {marketStatus
            ? `Gaps 24h/7d: ${marketStatus.gaps.last_24h}/${marketStatus.gaps.last_7d}`
            : "—"}
        </span>
      </div>
    </section>
  );
}
