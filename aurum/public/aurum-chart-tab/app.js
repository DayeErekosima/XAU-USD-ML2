(() => {
  const $ = id => document.getElementById(id), D = window.AurumData;
  const icon = p => `<svg viewBox="0 0 24 24"><path d="${p}"/></svg>`;
  const state = { symbol: 'XAUUSD', tf: '1h' };
  const TF = { '1m': null, '5m': 5, '15m': 15, '30m': 30, '1h': 60, '4h': 240, D: 1440, W: 10080 };
  const chart = new AurumChart($('chart'), {
    onHover: legend,
    onChange: () => { save(); syncTools(); },
    onSelect: (rm) => { selectedSignal = rm || null; renderRulePanel(); },
  });

  const key = () => 'aurum-drawings-' + state.symbol;
  const load = () => { try { return JSON.parse(localStorage.getItem(key())) || []; } catch { return []; } };
  const save = () => { try { localStorage.setItem(key(), JSON.stringify(chart.drawings)); } catch {} };

  const tools = [
    ['cursor', 'Cursor', 'M12 3v7M12 14v7M3 12h7M14 12h7'],
    ['trend', 'Trend line', 'M5 19 19 5M3 19a2 2 0 1 0 4 0 2 2 0 1 0-4 0M17 5a2 2 0 1 0 4 0 2 2 0 1 0-4 0'],
    ['level', 'Horizontal line', 'M3 12h18M10 12a2 2 0 1 0 4 0 2 2 0 1 0-4 0'],
    ['rect', 'Rectangle', 'M4 6h16v12H4z'],
    ['measure', 'Measure', 'M3 16 16 3l5 5L8 21zM7 12l2 2M10 9l2 2M13 6l2 2'],
    ['clear', 'Remove all drawings', 'M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13']
  ];
  $('tools').innerHTML = tools.map(([id, label, p]) => `<button data-tool="${id}" title="${label}">${icon(p)}</button>`).join('');
  const syncTools = () => $('tools').querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.tool === chart.tool));
  $('tools').onclick = e => {
    const b = e.target.closest('button'); if (!b) return;
    if (b.dataset.tool === 'clear') { chart.drawings = []; save(); } else chart.tool = b.dataset.tool;
    syncTools(); chart.draw();
  };

  $('rail').innerHTML = [
    'M6 3h12v18H6zM9 8h6M9 12h6',
    'M12 5a8 8 0 1 0 0 16 8 8 0 1 0 0-16M12 9v4h3',
    'M12 3 3 8l9 5 9-5zM3 13l9 5 9-5',
    'M5 7h14v13H5zM5 11h14M9 4v5M15 4v5',
    'M6 17h12l-2-3V9a4 4 0 0 0-8 0v5zM10 20h4'
  ].map(p => `<button disabled>${icon(p)}</button>`).join('');
  $('shotBtn').innerHTML = icon('M3 8h4l2-3h6l2 3h4v11H3zM12 10a3.5 3.5 0 1 0 0 7 3.5 3.5 0 1 0 0-7');
  $('panelBtn').innerHTML = icon('M3 4h18v16H3zM15 4v16');
  $('styleBtn').innerHTML = icon('M8 3v18M16 3v18M6 7h4v9H6zM14 9h4v7h-4z');

  $('timeframes').innerHTML = Object.keys(TF).map(k => `<button data-tf="${k}" ${TF[k] ? '' : 'disabled'}>${k}</button>`).join('');
  const RANGES = { '1D': 1, '5D': 5, '1M': 31, '3M': 92, 'All': 9999 };
  $('ranges').innerHTML = Object.keys(RANGES).map(k => `<button data-r="${k}">${k}</button>`).join('');

  const fmt = (v, dp) => Number(v || 0).toLocaleString('en-US', { minimumFractionDigits: dp, maximumFractionDigits: dp });
  let currentRadar = null;
  let selectedSignal = null;

  function renderRulePanel() {
    const panel = $('rulePanel');
    if (!panel) return;
    if (!chart.showRules) { panel.hidden = true; return; }
    panel.hidden = false;

    if (selectedSignal) {
      const rm = selectedSignal;
      const s = D.symbols[state.symbol];
      const cls = rm.side === 'BUY' ? 'up' : 'down';
      const stateLabel = rm.status === 'FIRED' ? 'Complete' : 'Nearly complete';
      const when = new Date(rm.t).toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', timeZone: 'Europe/London' });
      let outcomeHtml = '';
      if (rm.outcome) {
        const oc = rm.outcome;
        const winCls = oc.pnl_r > 0 ? 'up' : (oc.pnl_r < 0 ? 'down' : '');
        const sign = oc.pnl_r > 0 ? '+' : '';
        const word = oc.status === 'OPEN' ? 'Open' : (oc.status === 'WIN' ? 'Profit' : 'Loss');
        outcomeHtml = `<div class="rp-metrics">`
          + `<span>Entry</span><span>${fmt(oc.entry, s.dp)}</span>`
          + `<span>${oc.status === 'OPEN' ? 'Current' : 'Exit'}</span><span>${fmt(oc.exit, s.dp)}</span>`
          + `<span>${word}</span><span class="${winCls}">${sign}${oc.pnl_r.toFixed(2)}R (${sign}${oc.pnl_pct.toFixed(2)}%)</span>`
          + `</div>`;
      }
      panel.innerHTML = `<div class="rp-head"><span>Past signal logic</span><button id="rpBackBtn" style="font-size:11px;padding:1px 6px;color:var(--text)">← Back to live</button></div>`
        + `<div class="rp-card">`
        + `<div class="rp-title"><span>${rm.title}</span><span class="rp-tag ${cls}">${rm.side} · ${stateLabel}</span></div>`
        + `<div class="rp-note">${rm.summary}</div>`
        + (rm.missing ? `<div class="rp-miss">Missing: ${rm.missing}</div>` : '')
        + outcomeHtml
        + `<div class="rp-note" style="margin-top:6px">${when} London</div>`
        + `</div>`;
      const back = $('rpBackBtn');
      if (back) back.onclick = () => { selectedSignal = null; renderRulePanel(); };
      return;
    }

    let html = `<div class="rp-head"><span>Rule radar · Live</span><span>▲ fired · △ near</span></div>`;

    if (!currentRadar) {
      html += `<div class="rp-note">Scanning current market…</div>`;
      panel.innerHTML = html;
      return;
    }

    if (currentRadar.trend) {
      html += `<div class="rp-trend ${currentRadar.trend_bull ? 'up' : 'down'}">${currentRadar.trend}</div>`;
    }

    // Only highlight a signal card in Live mode if it happened within the last 2 hours
    const latest = currentRadar.latest;
    const isFresh = latest && (Date.now() - latest.t) <= 2 * 3600 * 1000;
    if (isFresh) {
      const cls = latest.side === 'BUY' ? 'up' : 'down';
      const stateLabel = latest.status === 'FIRED' ? 'Triggered now' : 'Nearly complete';
      html += `<div class="rp-card">`
        + `<div class="rp-title"><span>${latest.title}</span><span class="rp-tag ${cls}">${latest.side} · ${stateLabel}</span></div>`
        + `<div class="rp-note">${latest.summary}</div>`
        + (latest.missing ? `<div class="rp-miss">Missing: ${latest.missing}</div>` : '')
        + `</div>`;
    }

    if (Array.isArray(currentRadar.watching) && currentRadar.watching.length) {
      html += currentRadar.watching.map(w => `<div class="rp-note">• ${w}</div>`).join('');
    }
    panel.innerHTML = html;
  }

  function legend(k) {
    const s = D.symbols[state.symbol];
    k = k || (chart.data && chart.data[chart.data.length - 1]);
    if (!k) return;
    const diff = k.c - k.o, cls = diff >= 0 ? 'up' : 'down';
    $('ohlc').innerHTML = [['O', k.o], ['H', k.h], ['L', k.l], ['C', k.c]].map(([n, v]) => `${n}<span class="${cls}">${fmt(v, s.dp)}</span>`).join(' ')
      + ` <span class="${cls}">${diff >= 0 ? '+' : ''}${fmt(diff, s.dp)} (${(diff / k.o * 100).toFixed(2)}%)</span>`;
  }

  function watchlist() {
    $('watchlist').innerHTML = Object.keys(D.symbols).map(sym => {
      const q = D.getQuote(sym), cls = q.chg >= 0 ? 'up' : 'down';
      return `<button class="row ${sym === state.symbol ? 'on' : ''}" data-s="${sym}"><span><i class="flag"></i> ${sym}</span>`
        + `<span>${fmt(q.last, q.dp)}</span><span class="${cls}">${fmt(q.chg, q.dp)}</span><span class="${cls}">${q.pct.toFixed(2)}%</span></button>`;
    }).join('');
  }

  let reqSeq = 0;
  async function refresh() {
    const mySeq = ++reqSeq;
    const badge = $('feedBadge');
    if (badge) badge.textContent = 'Loading…';

    $('symbolBtn').textContent = state.symbol;
    $('timeframes').querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.tf === state.tf));
    $('ranges').querySelectorAll('button').forEach(b => b.classList.remove('on'));

    try {
      const [candles] = await Promise.all([
        D.fetchCandles(state.symbol, state.tf),
        D.fetchLiveQuotes(),
      ]);
      if (mySeq !== reqSeq) return;

      const q = D.getQuote(state.symbol);
      chart.drawings = load();
      chart.bar = state.tf === '1h' ? 5 : 6;
      chart.setData(candles, q.dp);
      $('title').textContent = `${q.name} · ${state.tf}`;
      const bid = q.bid ?? (q.last - q.spread / 2);
      const ask = q.ask ?? (q.last + q.spread / 2);
      $('bid').textContent = fmt(bid, q.dp);
      $('ask').textContent = fmt(ask, q.dp);
      $('spread').textContent = fmt(ask - bid, q.dp);
      $('detail').innerHTML = `${state.symbol}<br><small>${q.name}</small><strong>${fmt(q.last, q.dp)}</strong>`
        + `<span class="${q.chg >= 0 ? 'up' : 'down'}">${fmt(q.chg, q.dp)} (${q.pct.toFixed(2)}%)</span>`;
      if (badge) badge.textContent = q.tradeable === false ? 'Market closed' : 'Live Demo';
      watchlist(); syncTools(); legend();
      // Load signal arrows & right-pane rule radar asynchronously
      currentRadar = null;
      selectedSignal = null;
      renderRulePanel();
      D.fetchRuleHighlights(state.symbol).then(res => {
        if (mySeq !== reqSeq) return;
        currentRadar = res.radar || null;
        chart.setRules(res.markers, res.zones);
        renderRulePanel();
      });
    } catch {
      if (mySeq !== reqSeq) return;
      if (badge) badge.textContent = 'Feed unavailable';
    }
  }

  const pick = sym => { state.symbol = sym; void refresh(); };
  $('watchlist').onclick = e => { const b = e.target.closest('[data-s]'); if (b) pick(b.dataset.s); };
  $('symbolBtn').onclick = () => { const l = Object.keys(D.symbols); pick(l[(l.indexOf(state.symbol) + 1) % l.length]); };
  $('timeframes').onclick = e => { const k = e.target.dataset.tf; if (k) { state.tf = k; void refresh(); } };
  $('ranges').onclick = e => {
    const k = e.target.dataset.r; if (!k || !chart.data?.length) return;
    const d = chart.data, since = d[d.length - 1].t - RANGES[k] * 86400000;
    chart.show(Math.max(10, d.filter(c => c.t >= since).length));
    $('ranges').querySelectorAll('button').forEach(b => b.classList.toggle('on', b === e.target));
  };
  $('styleBtn').onclick = () => { chart.line = !chart.line; chart.draw(); };
  $('smaBtn').onclick = () => { chart.sma = !chart.sma; $('smaBtn').classList.toggle('on', chart.sma); chart.draw(); };
  if ($('rulesBtn')) $('rulesBtn').onclick = () => {
    chart.showRules = !chart.showRules;
    $('rulesBtn').classList.toggle('on', chart.showRules);
    renderRulePanel();
    chart.draw();
  };
  if ($('clearTopBtn')) $('clearTopBtn').onclick = () => { chart.drawings = []; save(); chart.draw(); };
  $('panelBtn').onclick = () => $('app').classList.toggle('closed');
  $('shotBtn').onclick = () => { const a = document.createElement('a'); a.download = state.symbol + '.png'; a.href = $('chart').toDataURL(); a.click(); };
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') { chart.tool = 'cursor'; chart.draft = null; syncTools(); chart.draw(); }
    if ((e.key === 'Delete' || e.key === 'Backspace') && chart.drawings.length) {
      e.preventDefault();
      chart.drawings.pop();
      save();
      chart.draw();
    }
  });

  const tick = () => $('clock').textContent = new Date().toLocaleTimeString('en-GB', { timeZone: 'Europe/London' }) + ' London';
  setInterval(tick, 1000); tick();

  const applyLiveTick = (updatedSym) => {
    if (!updatedSym || updatedSym === state.symbol) {
      const q = D.getQuote(state.symbol);
      const bid = q.bid ?? (q.last - q.spread / 2);
      const ask = q.ask ?? (q.last + q.spread / 2);
      $('bid').textContent = fmt(bid, q.dp);
      $('ask').textContent = fmt(ask, q.dp);
      $('spread').textContent = fmt(ask - bid, q.dp);
      $('detail').innerHTML = `${state.symbol}<br><small>${q.name}</small><strong>${fmt(q.last, q.dp)}</strong>`
        + `<span class="${q.chg >= 0 ? 'up' : 'down'}">${fmt(q.chg, q.dp)} (${q.pct.toFixed(2)}%)</span>`;
      if (chart.data && chart.data.length > 0 && Number.isFinite(q.last)) {
        const lastBar = chart.data[chart.data.length - 1];
        lastBar.c = q.last;
        if (q.last > lastBar.h) lastBar.h = q.last;
        if (q.last < lastBar.l) lastBar.l = q.last;
        chart.draw();
        legend();
      }
    }
    watchlist();
  };

  // Real-time sub-second OANDA stream over WebSocket (/ws) for all 5 markets
  D.subscribeStream((sym) => applyLiveTick(sym));

  // Fallback REST sync every 8s in case WebSocket briefly reconnects
  setInterval(async () => {
    const ok = await D.fetchLiveQuotes();
    if (ok) applyLiveTick(null);
  }, 8000);

  // Keep Rule Radar · Live fresh every 60s as new candles form/close
  setInterval(() => {
    if (!chart.showRules) return;
    const sym = state.symbol;
    D.fetchRuleHighlights(sym).then(res => {
      if (sym !== state.symbol) return;
      currentRadar = res.radar || null;
      chart.setRules(res.markers, res.zones);
      if (!selectedSignal) renderRulePanel();
    });
  }, 60000);

  void refresh();
})();
