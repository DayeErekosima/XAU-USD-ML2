import { useCallback, useEffect, useState } from "react";
import { Download, RefreshCw } from "lucide-react";
import type {
  Candle,
  StoredTimeframe,
} from "../../shared/contracts.ts";
import { apiClient } from "../lib/api.ts";

export interface HistoricalDataTableProps {
  baseUrl: string;
}

function escapeCsvCell(value: string | number | null | undefined): string {
  if (value === null || value === undefined) return "";
  let str = String(value);
  // Neutralize CSV formula injection (=, +, -, @, tab, CR)
  if (/^[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\n\r]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function buildHistoryCsv(candles: readonly Candle[]): string {
  const header = [
    "timestamp_utc",
    "symbol",
    "timeframe",
    "open",
    "high",
    "low",
    "close",
    "spread_close",
    "volume",
    "volume_type",
    "data_source",
  ].join(",");

  const rows = candles.map((c) =>
    [
      escapeCsvCell(c.timestamp),
      escapeCsvCell(c.symbol),
      escapeCsvCell(c.timeframe),
      escapeCsvCell(c.open),
      escapeCsvCell(c.high),
      escapeCsvCell(c.low),
      escapeCsvCell(c.close),
      escapeCsvCell(c.spread_close),
      escapeCsvCell(c.volume),
      escapeCsvCell(c.volume_type),
      escapeCsvCell(c.data_source),
    ].join(",")
  );

  return [header, ...rows].join("\n");
}

export function HistoricalDataTable({ baseUrl }: HistoricalDataTableProps) {
  const [timeframe, setTimeframe] = useState<StoredTimeframe>("15min");
  const [startDate, setStartDate] = useState<string>("");
  const [endDate, setEndDate] = useState<string>("");
  const [cursorStack, setCursorStack] = useState<Array<string | undefined>>([
    undefined,
  ]);
  const [nextCursor, setNextCursor] = useState<string | null>(null);
  const [candles, setCandles] = useState<Candle[]>([]);
  const [gapSet, setGapSet] = useState<Set<string>>(new Set());
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const currentCursor = cursorStack[cursorStack.length - 1];

  const loadPage = useCallback(async () => {
    setLoading(true);
    setError(null);
    apiClient.setBaseUrl(baseUrl);

    const startIso = startDate ? `${startDate}T00:00:00.000Z` : undefined;
    const endIso = endDate ? `${endDate}T23:59:59.999Z` : undefined;

    const res = await apiClient.getMarketHistory({
      timeframe,
      start: startIso,
      end: endIso,
      cursor: currentCursor,
      pageSize: 50,
    });

    if (res.networkError || !res.envelope) {
      setError(res.networkError ?? "Failed to load historical candles.");
      setCandles([]);
      setNextCursor(null);
    } else if (!res.envelope.ok) {
      setError(res.envelope.error.message);
      setCandles([]);
      setNextCursor(null);
    } else {
      setCandles(res.envelope.data.candles);
      setNextCursor(res.envelope.data.next_cursor);
      setGapSet(new Set(res.envelope.data.gaps.map((g) => g.timestamp)));
    }
    setLoading(false);
  }, [baseUrl, timeframe, startDate, endDate, currentCursor]);

  useEffect(() => {
    void loadPage();
  }, [loadPage]);

  const handleTimeframeChange = (tf: StoredTimeframe) => {
    setTimeframe(tf);
    setCursorStack([undefined]);
  };

  const handleFilterChange = (nextStart: string, nextEnd: string) => {
    setStartDate(nextStart);
    setEndDate(nextEnd);
    setCursorStack([undefined]);
  };

  const handleExportCsv = () => {
    if (candles.length === 0) return;
    const csv = buildHistoryCsv(candles);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `aurum-xauusd-${timeframe}-page${cursorStack.length}.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <section
      aria-labelledby="history-table-heading"
      className="bg-[#1B2230] border border-[#252E3F] rounded-lg overflow-hidden"
    >
      <div className="px-5 py-4 border-b border-[#252E3F] flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2
            id="history-table-heading"
            className="text-sm font-semibold text-white tracking-tight"
          >
            Historical OHLCV Ledger
          </h2>
          <p className="text-xs text-[#A0A7B4] mt-0.5">
            Stored completed XAU/USD candles from{" "}
            <span className="font-mono text-white/80">/api/market/history</span>{" "}
            with open gap markers.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            role="group"
            aria-label="Stored timeframe"
            className="inline-flex items-center rounded-md bg-[#0B0E14] border border-[#252E3F] p-0.5"
          >
            {(["15min", "1d"] as StoredTimeframe[]).map((tf) => (
              <button
                key={tf}
                type="button"
                onClick={() => handleTimeframeChange(tf)}
                className={`px-2.5 py-1 rounded text-xs font-mono font-medium transition-colors whitespace-nowrap cursor-pointer ${
                  timeframe === tf
                    ? "bg-[#D4AF37] text-[#0B0E14]"
                    : "text-[#A0A7B4] hover:text-white"
                }`}
              >
                {tf === "15min" ? "15m" : "1D"}
              </button>
            ))}
          </div>

          <input
            type="date"
            aria-label="Start date (UTC)"
            value={startDate}
            onChange={(e) => handleFilterChange(e.target.value, endDate)}
            className="h-8 px-2 rounded-md bg-[#0B0E14] border border-[#252E3F] text-xs font-mono text-white focus:outline-none focus:border-[#D4AF37]"
          />
          <input
            type="date"
            aria-label="End date (UTC)"
            value={endDate}
            onChange={(e) => handleFilterChange(startDate, e.target.value)}
            className="h-8 px-2 rounded-md bg-[#0B0E14] border border-[#252E3F] text-xs font-mono text-white focus:outline-none focus:border-[#D4AF37]"
          />

          <button
            type="button"
            onClick={handleExportCsv}
            disabled={candles.length === 0}
            className="inline-flex items-center gap-1.5 h-8 px-3 rounded-md text-xs font-medium bg-[#151A23] border border-[#252E3F] text-white hover:border-[#D4AF37]/60 disabled:opacity-40 whitespace-nowrap cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>CSV</span>
          </button>

          <button
            type="button"
            onClick={() => void loadPage()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 h-8 px-2.5 rounded-md text-xs font-medium bg-[#151A23] border border-[#252E3F] text-[#A0A7B4] hover:text-white cursor-pointer"
            aria-label="Reload historical candles"
          >
            <RefreshCw
              className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`}
              aria-hidden="true"
            />
          </button>
        </div>
      </div>

      {gapSet.size > 0 ? (
        <div className="px-5 py-2.5 bg-[#D4AF37]/10 border-b border-[#D4AF37]/25 text-xs font-mono text-[#D4AF37] flex flex-wrap items-center justify-between gap-2">
          <span>
            {gapSet.size} open MISSING_CANDLE gap event
            {gapSet.size === 1 ? "" : "s"} in selected range.
          </span>
          <span className="text-[11px] text-[#A0A7B4]">
            Run Settings → Repair Gaps to backfill missing slots.
          </span>
        </div>
      ) : null}

      {error ? (
        <div className="p-5 text-xs font-mono text-[#F6465D]">{error}</div>
      ) : loading && candles.length === 0 ? (
        <div className="p-6 text-xs font-mono text-[#A0A7B4]">
          Loading stored {timeframe} candles...
        </div>
      ) : candles.length === 0 ? (
        <div className="p-6 text-xs text-[#A0A7B4]">
          No stored {timeframe} candles found for this filter.
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-[#252E3F] bg-[#151A23]/60 text-[11px] font-medium text-[#A0A7B4]">
                <th className="py-2.5 px-5">Timestamp (UTC)</th>
                <th className="py-2.5 px-3 text-right">Open</th>
                <th className="py-2.5 px-3 text-right">High</th>
                <th className="py-2.5 px-3 text-right">Low</th>
                <th className="py-2.5 px-3 text-right">Close</th>
                <th className="py-2.5 px-3 text-right">Spread</th>
                <th className="py-2.5 px-3 text-right">Vol</th>
                <th className="py-2.5 px-5">Source</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#252E3F] text-xs font-mono tabular-nums">
              {candles.map((c) => {
                const isGap = gapSet.has(c.timestamp);
                const up = c.close >= c.open;
                return (
                  <tr
                    key={`${c.timeframe}-${c.timestamp}`}
                    className={
                      isGap
                        ? "bg-[#D4AF37]/10"
                        : "hover:bg-[#151A23]/40 transition-colors"
                    }
                  >
                    <td className="py-2 px-5 text-[#A0A7B4] whitespace-nowrap">
                      {c.timestamp.replace("T", " ").slice(0, 16)}
                    </td>
                    <td className="py-2 px-3 text-right text-white">
                      {c.open.toFixed(2)}
                    </td>
                    <td className="py-2 px-3 text-right text-[#00C087]">
                      {c.high.toFixed(2)}
                    </td>
                    <td className="py-2 px-3 text-right text-[#F6465D]">
                      {c.low.toFixed(2)}
                    </td>
                    <td
                      className={`py-2 px-3 text-right font-medium ${
                        up ? "text-[#00C087]" : "text-[#F6465D]"
                      }`}
                    >
                      {c.close.toFixed(2)}
                    </td>
                    <td className="py-2 px-3 text-right text-[#A0A7B4]">
                      {c.spread_close !== null
                        ? `$${c.spread_close.toFixed(2)}`
                        : "—"}
                    </td>
                    <td className="py-2 px-3 text-right text-[#A0A7B4]">
                      {c.volume !== null ? c.volume.toLocaleString() : "—"}
                    </td>
                    <td className="py-2 px-5 uppercase text-[11px] text-[#A0A7B4]">
                      {c.data_source}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {/* Pagination Footer */}
      <div className="px-5 py-3 border-t border-[#252E3F] flex items-center justify-between text-xs">
        <span className="font-mono text-[11px] text-[#A0A7B4] tabular-nums">
          Page {cursorStack.length} · Showing {candles.length} rows
        </span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={cursorStack.length <= 1 || loading}
            onClick={() =>
              setCursorStack((prev) =>
                prev.length > 1 ? prev.slice(0, -1) : prev
              )
            }
            className="h-7 px-3 rounded bg-[#151A23] border border-[#252E3F] text-xs font-medium text-[#A0A7B4] hover:text-white disabled:opacity-40 cursor-pointer"
          >
            Newer
          </button>
          <button
            type="button"
            disabled={!nextCursor || loading}
            onClick={() => {
              if (nextCursor) {
                setCursorStack((prev) => [...prev, nextCursor]);
              }
            }}
            className="h-7 px-3 rounded bg-[#151A23] border border-[#252E3F] text-xs font-medium text-white hover:border-[#D4AF37]/60 disabled:opacity-40 cursor-pointer"
          >
            Older
          </button>
        </div>
      </div>
    </section>
  );
}
