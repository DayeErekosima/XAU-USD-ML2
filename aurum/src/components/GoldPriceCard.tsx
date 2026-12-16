import { useEffect, useRef, useState } from "react";
import type {
  DataStatus,
  MarketPricePayload,
} from "../../shared/contracts.ts";
import { DataStatusPill } from "./StatusIndicator.tsx";

export interface GoldPriceCardProps {
  price: MarketPricePayload | null;
  dataStatus: DataStatus;
  clockOffsetMs?: number;
  onOpenSettings?: () => void;
}

function formatUtcAndLocal(iso: string | null): { utc: string; local: string } {
  if (!iso) return { utc: "—", local: "—" };
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return { utc: "—", local: "—" };
  const utc = `${d.toISOString().replace("T", " ").slice(0, 19)} UTC`;
  const local = d.toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  });
  return { utc, local };
}

export function GoldPriceCard({
  price,
  dataStatus,
  clockOffsetMs = 0,
  onOpenSettings,
}: GoldPriceCardProps) {
  const prevPriceRef = useRef<number | null>(null);
  const [tickFlash, setTickFlash] = useState<"up" | "down" | null>(null);
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, []);

  useEffect(() => {
    if (price?.price === null || price?.price === undefined) return;
    const prev = prevPriceRef.current;
    prevPriceRef.current = price.price;
    if (prev !== null && prev !== price.price) {
      setTickFlash(price.price > prev ? "up" : "down");
      const timer = window.setTimeout(() => setTickFlash(null), 550);
      return () => window.clearTimeout(timer);
    }
    return undefined;
  }, [price?.price]);

  if (!price || price.price === null) {
    return (
      <section
        aria-label="XAU/USD Live Price"
        className="bg-[#1B2230] border border-[#252E3F] rounded-lg p-5 flex flex-col justify-between gap-4"
      >
        <div className="flex items-start justify-between gap-3">
          <div>
            <div className="text-xs font-mono text-[#D4AF37]">XAU/USD</div>
            <h2 className="text-sm font-semibold text-white mt-0.5">
              Gold Spot Price
            </h2>
          </div>
          <DataStatusPill status={dataStatus} />
        </div>

        <div className="space-y-1.5 py-2">
          <div className="text-2xl font-mono font-semibold text-[#A0A7B4] tabular-nums">
            —
          </div>
          <p className="text-xs text-[#A0A7B4] leading-relaxed">
            {dataStatus === "NOT_CONFIGURED"
              ? "Configure OANDA or Twelve Data credentials in server Secrets to stream live XAU/USD pricing. No simulated quotes are displayed."
              : dataStatus === "MARKET_CLOSED"
                ? "Gold market is currently closed (Friday 17:00 – Sunday 17:00 NY)."
                : "Awaiting first live XAU/USD quote from gateway."}
          </p>
        </div>

        <div className="flex items-center justify-between gap-3 pt-2 border-t border-[#252E3F] text-xs">
          <span className="text-[#A0A7B4]">
            Sessions:{" "}
            <span className="text-white">
              {price && price.sessions.active_sessions.length > 0
                ? price.sessions.active_sessions.join(", ")
                : "None"}
            </span>
          </span>
          {onOpenSettings ? (
            <button
              type="button"
              onClick={onOpenSettings}
              className="text-xs font-medium text-[#D4AF37] hover:underline whitespace-nowrap cursor-pointer"
            >
              Configure →
            </button>
          ) : null}
        </div>
      </section>
    );
  }

  const ts = formatUtcAndLocal(price.provider_timestamp ?? price.fetched_at);
  const liveAgeSeconds =
    price.fetched_at !== null
      ? Math.max(
          0,
          Math.floor(
            (nowMs + clockOffsetMs - new Date(price.fetched_at).getTime()) /
              1000
          )
        )
      : price.age_seconds;

  const priceFlashColor =
    tickFlash === "up"
      ? "text-[#00C087]"
      : tickFlash === "down"
        ? "text-[#F6465D]"
        : "text-white";

  const forming = price.forming_candle;

  return (
    <section
      aria-label="XAU/USD Live Price"
      className="bg-[#1B2230] border border-[#252E3F] rounded-lg p-5 flex flex-col justify-between gap-4"
    >
      {/* Header: Symbol, Provider, Data Status */}
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <span className="text-xs font-mono font-semibold text-[#D4AF37]">
              XAU/USD
            </span>
            {price.provider ? (
              <span className="text-[11px] font-mono uppercase text-[#A0A7B4]">
                · {price.provider}
              </span>
            ) : null}
          </div>
          <div
            className={`mt-1 text-3xl font-mono font-semibold tabular-nums tracking-tight transition-colors duration-300 ${priceFlashColor}`}
          >
            {price.price.toFixed(2)}
          </div>
        </div>
        <DataStatusPill status={dataStatus} />
      </div>

      {/* Daily Change & Bid/Ask/Spread */}
      <div className="grid grid-cols-2 gap-3 pt-2 border-t border-[#252E3F]">
        <div className="space-y-1">
          <div className="text-[11px] text-[#A0A7B4]">NY Daily Change</div>
          <div className="text-xs font-mono font-medium tabular-nums">
            {price.daily_change_abs !== null && price.daily_change_pct !== null ? (
              <span
                className={
                  price.daily_change_abs >= 0
                    ? "text-[#00C087]"
                    : "text-[#F6465D]"
                }
              >
                {price.daily_change_abs >= 0 ? "+" : ""}
                {price.daily_change_abs.toFixed(2)} (
                {price.daily_change_pct >= 0 ? "+" : ""}
                {price.daily_change_pct.toFixed(2)}%)
              </span>
            ) : (
              <span className="text-[#A0A7B4]">Prev close N/A</span>
            )}
          </div>
          <div className="text-[11px] font-mono tabular-nums text-[#A0A7B4]">
            Prev: {price.previous_close !== null ? price.previous_close.toFixed(2) : "—"}
          </div>
        </div>

        <div className="space-y-1">
          <div className="text-[11px] text-[#A0A7B4]">Bid / Ask &amp; Spread</div>
          <div className="text-xs font-mono font-medium text-white tabular-nums">
            {price.bid_ask_available && price.bid !== null && price.ask !== null
              ? `${price.bid.toFixed(2)} / ${price.ask.toFixed(2)}`
              : "Bid/Ask N/A"}
          </div>
          <div className="text-[11px] font-mono tabular-nums text-[#A0A7B4] flex items-center gap-1.5 flex-wrap">
            <span>
              Spread: {price.spread !== null ? `$${price.spread.toFixed(2)}` : "—"}
            </span>
            {price.spread_is_assumed ? (
              <span className="px-1.5 py-0.5 rounded bg-[#D4AF37]/15 text-[#D4AF37] border border-[#D4AF37]/40 text-[10px] font-semibold">
                ASSUMED
              </span>
            ) : null}
          </div>
        </div>
      </div>

      {/* Forming 15m OHLC + Tick Volume */}
      <div className="pt-2 border-t border-[#252E3F] space-y-1.5">
        <div className="flex items-center justify-between gap-2 text-[11px]">
          <span className="text-[#A0A7B4]">Forming 15m Bar</span>
          {price.volume_type === "tick" ? (
            <span className="px-1.5 py-0.5 rounded bg-[#151A23] border border-[#252E3F] font-mono text-[10px] text-[#D4AF37]">
              Tick Volume{price.volume !== null ? `: ${price.volume.toLocaleString()}` : ""}
            </span>
          ) : (
            <span className="font-mono text-[10px] text-[#A0A7B4]">
              Volume N/A
            </span>
          )}
        </div>
        {forming ? (
          <div className="grid grid-cols-4 gap-2 text-[11px] font-mono tabular-nums">
            <div>
              <span className="text-[#A0A7B4]">O </span>
              <span className="text-white">{forming.open.toFixed(2)}</span>
            </div>
            <div>
              <span className="text-[#A0A7B4]">H </span>
              <span className="text-[#00C087]">{forming.high.toFixed(2)}</span>
            </div>
            <div>
              <span className="text-[#A0A7B4]">L </span>
              <span className="text-[#F6465D]">{forming.low.toFixed(2)}</span>
            </div>
            <div>
              <span className="text-[#A0A7B4]">C </span>
              <span className="text-white">{forming.close.toFixed(2)}</span>
            </div>
          </div>
        ) : (
          <div className="text-[11px] font-mono text-[#A0A7B4]">
            Forming 15m OHLC unavailable
          </div>
        )}
      </div>

      {/* Sessions & Timestamp */}
      <div className="pt-2 border-t border-[#252E3F] flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono tabular-nums text-[#A0A7B4]">
        <span>
          {price.sessions.active_sessions.length > 0
            ? price.sessions.active_sessions.join(" · ")
            : "Off-Session"}
          {price.sessions.overlap ? ` (${price.sessions.overlap})` : ""}
        </span>
        <span title={ts.utc}>
          {ts.utc.slice(11, 19)} UTC · {ts.local}
          {liveAgeSeconds !== null ? ` · ${liveAgeSeconds}s` : ""}
        </span>
      </div>
    </section>
  );
}
