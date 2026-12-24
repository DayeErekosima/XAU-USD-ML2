/* LIVE OANDA DEMO FEED ADAPTER for Aurum Chart Tab.
   Fetches real OHLC candles from /api/execution/chart-candles and live quotes from /api/execution/rule-overview. */
window.AurumData = (() => {
  const symbols = {
    XAUUSD: { inst: 'XAU_USD',    name: 'Gold Spot / U.S. Dollar',        last: 3605.00, dp: 2, spread: 0.40 },
    EURUSD: { inst: 'EUR_USD',    name: 'Euro / U.S. Dollar',             last: 1.06700, dp: 5, spread: 0.00008 },
    GBPJPY: { inst: 'GBP_JPY',    name: 'British Pound / Japanese Yen',   last: 206.200, dp: 3, spread: 0.030 },
    USDJPY: { inst: 'USD_JPY',    name: 'U.S. Dollar / Japanese Yen',     last: 161.800, dp: 3, spread: 0.015 },
    NAS100: { inst: 'NAS100_USD', name: 'Nasdaq 100 Index',               last: 27500.0, dp: 1, spread: 1.5 },
  };

  const candleCache = {};
  const liveQuotes = {};

  async function fetchLiveQuotes() {
    try {
      const res = await fetch('/api/execution/live-prices', { signal: AbortSignal.timeout(4000) });
      if (!res.ok) return false;
      const json = await res.json();
      const px = json?.data;
      if (!px) return false;
      for (const [sym, meta] of Object.entries(symbols)) {
        const q = px[meta.inst];
        if (!q) continue;
        const mid = (q.bid + q.ask) / 2;
        const spread = Math.max(0, q.ask - q.bid);
        liveQuotes[sym] = {
          ...meta,
          bid: q.bid,
          ask: q.ask,
          last: mid,
          spread,
          tradeable: q.tradeable !== false,
        };
      }
      return true;
    } catch {
      return false;
    }
  }

  async function fetchCandles(sym, tf) {
    const meta = symbols[sym] || symbols.XAUUSD;
    const key = `${sym}_${tf}`;
    const res = await fetch(
      `/api/execution/chart-candles?symbol=${encodeURIComponent(meta.inst)}&tf=${encodeURIComponent(tf)}`,
      { signal: AbortSignal.timeout(12000) }
    );
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const json = await res.json();
    if (!json?.ok || !Array.isArray(json?.data?.candles) || json.data.candles.length === 0) {
      throw new Error(json?.error?.message || 'No candles returned');
    }
    candleCache[key] = json.data.candles;
    return json.data.candles;
  }

  function getCandles(sym, tf) {
    return candleCache[`${sym}_${tf}`] || [];
  }

  function getQuote(sym) {
    const meta = symbols[sym] || symbols.XAUUSD;
    const live = liveQuotes[sym];
    const d1 = candleCache[`${sym}_D`] || candleCache[`${sym}_1h`] || [];
    const last = live ? live.last : (d1.length ? d1[d1.length - 1].c : meta.last);
    const prev = d1.length >= 2 ? d1[d1.length - 2].c : last;
    const chg = last - prev;
    const pct = prev > 0 ? (chg / prev) * 100 : 0;
    return {
      ...meta,
      ...(live || {}),
      last,
      chg,
      pct,
    };
  }

  const instToSym = Object.fromEntries(
    Object.entries(symbols).map(([sym, meta]) => [meta.inst, sym])
  );

  function subscribeStream(onTick) {
    let ws = null;
    let closed = false;
    let retryTimer = null;

    const connect = () => {
      if (closed) return;
      const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
      try {
        ws = new WebSocket(`${proto}//${location.host}/ws`);
      } catch {
        retryTimer = setTimeout(connect, 3000);
        return;
      }
      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg?.type !== 'multi_price' || !msg.data) return;
          const t = msg.data;
          const sym = instToSym[t.instrument];
          if (!sym) return;
          const meta = symbols[sym];
          const bid = Number(t.bid);
          const ask = Number(t.ask);
          if (!(bid > 0 && ask > 0)) return;
          liveQuotes[sym] = {
            ...meta,
            bid,
            ask,
            last: (bid + ask) / 2,
            spread: Math.max(0, ask - bid),
            tradeable: t.tradeable !== false,
          };
          onTick(sym);
        } catch {
          // ignore malformed ws frame
        }
      };
      ws.onclose = () => {
        if (!closed) retryTimer = setTimeout(connect, 2000);
      };
      ws.onerror = () => {
        try { ws.close(); } catch {}
      };
    };

    connect();
    return () => {
      closed = true;
      if (retryTimer) clearTimeout(retryTimer);
      try { ws?.close(); } catch {}
    };
  }

  async function fetchRuleHighlights(sym) {
    const meta = symbols[sym] || symbols.XAUUSD;
    try {
      const res = await fetch(
        `/api/execution/chart-rules?symbol=${encodeURIComponent(meta.inst)}`,
        { signal: AbortSignal.timeout(25000) }
      );
      if (!res.ok) return { markers: [], zones: [], radar: null };
      const json = await res.json();
      if (!json?.ok || !json?.data) return { markers: [], zones: [], radar: null };
      return {
        markers: Array.isArray(json.data.markers) ? json.data.markers : [],
        zones: Array.isArray(json.data.zones) ? json.data.zones : [],
        radar: json.data.radar || null,
      };
    } catch {
      return { markers: [], zones: [], radar: null };
    }
  }

  return { symbols, fetchLiveQuotes, fetchCandles, fetchRuleHighlights, getCandles, getQuote, subscribeStream };
})();
