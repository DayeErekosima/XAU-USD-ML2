import { X } from "lucide-react";
import { ACTIVE_STRATEGIES } from "../../lib/format.ts";

interface StrategiesDrawerProps {
  open: boolean;
  onClose: () => void;
}

export function StrategiesDrawer({ open, onClose }: StrategiesDrawerProps) {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/70"
      role="dialog"
      aria-modal="true"
      aria-labelledby="strategies-drawer-title"
    >
      <div className="w-full max-w-lg bg-canvas h-full flex flex-col shadow-2xl">
        <div className="flex items-center justify-between px-6 py-5 border-b border-hairline">
          <div>
            <h2
              id="strategies-drawer-title"
              className="text-heading font-semibold text-ink"
            >
              Active strategies ({ACTIVE_STRATEGIES.length})
            </h2>
            <p className="mt-0.5 text-caption text-muted">
              Checked every 15 minutes · Maximum 1 open position per market
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close strategies drawer"
            className="rounded-lg bg-elevated p-2 text-muted hover:text-ink transition cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-6 py-5 space-y-3">
          {ACTIVE_STRATEGIES.map((s) => (
            <div key={s.id} className="rounded-xl bg-surface p-4 space-y-2">
              <div className="flex items-center justify-between gap-3">
                <span className="text-body font-semibold text-ink">{s.title}</span>
                <span
                  className={`text-caption font-semibold ${
                    s.side === "Buy" ? "text-bullish" : "text-bearish"
                  }`}
                >
                  {s.side} · {s.market}
                </span>
              </div>
              <p className="text-caption text-muted leading-relaxed">{s.summary}</p>
              <p className="text-caption text-ink/80 tabular-nums">{s.exitPlan}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
