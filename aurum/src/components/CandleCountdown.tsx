import { useEffect, useState } from "react";
import { Clock } from "lucide-react";
import { computeCountdownState } from "../lib/countdown.ts";

export interface CandleCountdownProps {
  marketOpen: boolean;
  nextOpenIso: string | null;
  clockOffsetMs: number;
}

interface RingProps {
  label: string;
  sublabel: string;
  timeText: string;
  progress: number;
  accentColor: string;
}

function CountdownRing({
  label,
  sublabel,
  timeText,
  progress,
  accentColor,
}: RingProps) {
  const radius = 26;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference * (1 - Math.min(1, Math.max(0, progress)));

  return (
    <div className="flex items-center gap-3">
      <div className="relative w-16 h-16 shrink-0 flex items-center justify-center">
        <svg
          className="w-16 h-16 -rotate-90"
          viewBox="0 0 64 64"
          aria-hidden="true"
        >
          <circle
            cx="32"
            cy="32"
            r={radius}
            fill="none"
            stroke="#252E3F"
            strokeWidth="4"
          />
          <circle
            cx="32"
            cy="32"
            r={radius}
            fill="none"
            stroke={accentColor}
            strokeWidth="4"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={dashOffset}
          />
        </svg>
        <span className="absolute font-mono text-xs font-semibold text-white tabular-nums">
          {timeText}
        </span>
      </div>
      <div className="min-w-0">
        <div className="text-xs font-semibold text-white whitespace-nowrap">
          {label}
        </div>
        <div className="text-[11px] font-mono text-[#A0A7B4] tabular-nums mt-0.5">
          {sublabel}
        </div>
      </div>
    </div>
  );
}

export function CandleCountdown({
  marketOpen,
  nextOpenIso,
  clockOffsetMs,
}: CandleCountdownProps) {
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, []);

  const state = computeCountdownState(
    nowMs + clockOffsetMs,
    marketOpen,
    nextOpenIso
  );

  return (
    <section
      aria-label="Candle Close Countdowns"
      className="bg-[#1B2230] border border-[#252E3F] rounded-lg p-5 flex flex-col justify-between gap-4"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="text-xs font-medium text-[#A0A7B4] flex items-center gap-1.5">
          <Clock className="w-3.5 h-3.5 text-[#D4AF37]" aria-hidden="true" />
          <span>
            {state.marketOpen ? "Next Candle Closes" : "Market Reopen"}
          </span>
        </div>
        <span className="font-mono text-[10px] text-[#A0A7B4] tabular-nums">
          Server-synced
        </span>
      </div>

      {state.marketOpen ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-1 xl:grid-cols-2 gap-3">
          <CountdownRing
            label="15-Minute"
            sublabel={`Close ${state.next15mCloseIso.slice(11, 16)} UTC`}
            timeText={state.formatted15m}
            progress={state.progress15m}
            accentColor="#D4AF37"
          />
          <CountdownRing
            label="1-Hour"
            sublabel={`Close ${state.next1hCloseIso.slice(11, 16)} UTC`}
            timeText={state.formatted1h}
            progress={state.progress1h}
            accentColor="#00C087"
          />
        </div>
      ) : (
        <div className="py-2 space-y-1.5">
          <div className="text-2xl font-mono font-semibold text-[#D4AF37] tabular-nums">
            {state.formattedNextOpen ?? "—"}
          </div>
          <div className="text-xs text-[#A0A7B4]">
            Next open:{" "}
            <span className="font-mono text-white">
              {nextOpenIso
                ? `${nextOpenIso.replace("T", " ").slice(0, 16)} UTC`
                : "Sunday 17:00 NY"}
            </span>
          </div>
        </div>
      )}

      <div className="pt-2 border-t border-[#252E3F] text-[11px] font-mono text-[#A0A7B4] flex items-center justify-between">
        <span>Horizons: 15m + 1H</span>
        <span>NY 17:00 Rollover</span>
      </div>
    </section>
  );
}
