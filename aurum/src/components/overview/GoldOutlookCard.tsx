import { useCallback, useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";

interface GoldMlTimeframe {
  timeframe: string;
  p_bull: number;
  p_bear: number;
  bias: "BULLISH" | "BEARISH" | "NEUTRAL";
  conviction: "HIGH" | "MODERATE" | "LOW";
}

interface GoldMlOutlook {
  ok: boolean;
  generated_at: string;
  timeframes: GoldMlTimeframe[];
}

const TF_LABELS: Record<string, string> = {
  "15M": "15 min",
  "30M": "30 min",
  "1H": "1 hour",
  "4H": "4 hour",
};

export function GoldOutlookCard({ gatewayBaseUrl }: { gatewayBaseUrl: string }) {
  const apiBase = gatewayBaseUrl.replace(/\/+$/, "");
  const [outlook, setOutlook] = useState<GoldMlOutlook | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadOutlook = useCallback(
    async (force = false) => {
      setLoading(true);
      setError(null);
      try {
        const res = await fetch(
          `${apiBase}/api/execution/gold-ml-outlook${force ? "?refresh=1" : ""}`,
          { signal: AbortSignal.timeout(25_000) }
        );
        if (!res.ok) {
          setError(`Unavailable (HTTP ${res.status})`);
          return;
        }
        const json = await res.json();
        if (json?.ok && json?.data?.timeframes) {
          setOutlook(json.data);
        } else {
          setError("Outlook unavailable");
        }
      } catch {
        setError("Outlook unavailable");
      } finally {
        setLoading(false);
      }
    },
    [apiBase]
  );

  useEffect(() => {
    void loadOutlook(false);
    const id = setInterval(() => void loadOutlook(false), 120_000);
    return () => clearInterval(id);
  }, [loadOutlook]);

  return (
    <section
      aria-label="Gold outlook"
      className="rounded-2xl bg-surface p-6 space-y-4"
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <h2 className="text-heading font-semibold text-ink">Gold outlook</h2>
          <p className="mt-0.5 text-caption text-muted">
            Information only, does not place trades
          </p>
        </div>

        <button
          type="button"
          disabled={loading}
          onClick={() => void loadOutlook(true)}
          aria-label="Refresh Gold outlook"
          className="rounded-lg bg-elevated p-2 text-muted hover:text-ink transition cursor-pointer disabled:opacity-50"
        >
          <RefreshCw className={`w-4 h-4 ${loading ? "animate-spin" : ""}`} />
        </button>
      </div>

      {error && !outlook ? (
        <p className="text-body text-muted">{error}</p>
      ) : !outlook ? (
        <p className="text-body text-muted">Loading Gold outlook…</p>
      ) : (
        <div className="space-y-3">
          {outlook.timeframes.map((tf) => {
            const isBull = tf.bias === "BULLISH";
            const isBear = tf.bias === "BEARISH";
            const label = TF_LABELS[tf.timeframe] ?? tf.timeframe;
            const reading = isBull
              ? `Buy ${Math.round(tf.p_bull)}%`
              : isBear
              ? `Sell ${Math.round(tf.p_bear)}%`
              : "Neutral";
            const tone = isBull
              ? "text-bullish"
              : isBear
              ? "text-bearish"
              : "text-muted";

            return (
              <div
                key={tf.timeframe}
                className="flex items-center justify-between gap-4 text-body"
              >
                <span className="text-ink">{label}</span>
                <span className={`font-medium tabular-nums ${tone}`}>
                  {reading}
                </span>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
