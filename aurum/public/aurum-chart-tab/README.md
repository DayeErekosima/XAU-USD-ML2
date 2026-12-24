# Aurum chart tab

Open `index.html` in a browser. No build step, no dependencies.

## Add it to Aurum
Copy this folder into your static/public directory, then render this as the tab's content:

    <iframe src="/aurum-chart-tab/index.html" title="Chart" style="width:100%;height:100%;border:0"></iframe>

The tab container needs a real height, or the chart collapses.

## Real data
`data.js` is generated SAMPLE data, not market data. Replace `getCandles(symbol, minutes)`
and `getQuote(symbol)` with your feed, keeping the same return shapes.
`app.js` calls them synchronously, so fetch first and cache, or make `refresh` async.

## Works
Pan, wheel zoom, price-axis drag (double-click resets), crosshair, 5m to W timeframes,
watchlist switching, trend/horizontal/rectangle/measure tools, SMA 20, line view, PNG export,
collapsible watchlist, drawings saved per symbol.

## Not included
1m data, alerts, replay, order placement (Buy/Sell are visual), right-rail panels,
selecting or editing a single drawing.
