import cors from "cors";
import express from "express";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadOandaEnv, OandaEurUsdDemoTrader } from "./oandaEurUsdTrader.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(__dirname, "..", "..");
const PUBLIC_DIR = path.resolve(__dirname, "..", "public");
const PORT = Number(process.env.EURUSD_GATEWAY_PORT || 3001);
const ML_URL = process.env.EURUSD_ML_URL || "http://127.0.0.1:8002";

const { token, accountId } = loadOandaEnv(PROJECT_ROOT);
const trader = new OandaEurUsdDemoTrader(token, accountId);

const app = express();
app.use(cors());
app.use(express.json());
app.use(express.static(PUBLIC_DIR));

async function proxyMl(endpoint: string, method = "GET") {
  const res = await fetch(`${ML_URL}${endpoint}`, { method });
  return res.json();
}

app.get("/api/health", async (_req, res) => {
  try {
    const ml = await proxyMl("/v1/health");
    res.json({ ok: true, gateway: "eurusd-gateway", port: PORT, ml });
  } catch (err) {
    res.status(503).json({ ok: false, error: err instanceof Error ? err.message : "ML offline" });
  }
});

app.get("/api/candles", async (req, res) => {
  try {
    const tf = String(req.query.timeframe || "15min");
    const limit = String(req.query.limit || "250");
    res.json(await proxyMl(`/v1/candles?timeframe=${encodeURIComponent(tf)}&limit=${encodeURIComponent(limit)}`));
  } catch (err) {
    res.status(502).json({ ok: false, error: String(err) });
  }
});

app.get("/api/predictions/latest", async (req, res) => {
  try {
    const refresh = req.query.refresh === "true" ? "?refresh=true" : "";
    res.json(await proxyMl(`/v1/predictions/latest${refresh}`));
  } catch (err) {
    res.status(502).json({ ok: false, error: String(err) });
  }
});

app.get("/api/predictions/history", async (_req, res) => {
  try {
    res.json(await proxyMl("/v1/predictions/history?limit=60"));
  } catch (err) {
    res.status(502).json({ ok: false, error: String(err) });
  }
});

app.get("/api/macro/live", async (_req, res) => {
  try {
    res.json(await proxyMl("/v1/macro/live"));
  } catch (err) {
    res.status(502).json({ ok: false, error: String(err) });
  }
});

app.get("/api/backtest/summary", async (_req, res) => {
  try {
    res.json(await proxyMl("/v1/backtest/summary"));
  } catch (err) {
    res.status(502).json({ ok: false, error: String(err) });
  }
});

app.get("/api/workbench/status", async (_req, res) => {
  try {
    res.json(await proxyMl("/v1/workbench/status"));
  } catch (err) {
    res.status(502).json({ ok: false, error: String(err) });
  }
});

app.get("/api/diagnostics/predictions", async (req, res) => {
  try {
    const qs = new URLSearchParams({
      model: String(req.query.model || "tcn_gru"),
      conf: String(req.query.conf || "0.55"),
      start_date: String(req.query.start_date || "2021-01-01"),
      end_date: String(req.query.end_date || "2026-12-31"),
    }).toString();
    res.json(await proxyMl(`/v1/diagnostics/predictions?${qs}`));
  } catch (err) {
    res.status(502).json({ ok: false, error: String(err) });
  }
});

app.get("/api/analytics/technicals", async (_req, res) => {
  try {
    res.json(await proxyMl("/v1/analytics/technicals"));
  } catch (err) {
    res.status(502).json({ ok: false, error: String(err) });
  }
});

app.post("/api/backtest/run", async (req, res) => {
  try {
    const upstream = await fetch(`${ML_URL}/v1/backtest/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req.body ?? {}),
    });
    res.json(await upstream.json());
  } catch (err) {
    res.status(502).json({ ok: false, error: String(err) });
  }
});

app.get("/api/acclaimed/replay", async (req, res) => {
  try {
    const qs = new URLSearchParams(req.query as Record<string, string>).toString();
    res.json(await proxyMl(`/v1/acclaimed/replay${qs ? "?" + qs : ""}`));
  } catch (err) {
    res.status(502).json({ ok: false, error: String(err) });
  }
});

app.get("/api/execution/status", async (_req, res) => {
  res.json({ ok: true, data: await trader.getStatus() });
});

app.post("/api/execution/config", (req, res) => {
  const { enabled, risk_pct } = req.body ?? {};
  res.json({ ok: true, data: trader.setConfig({ enabled, risk_pct }) });
});

app.post("/api/execution/check-now", async (_req, res) => {
  try {
    const predRes = await proxyMl("/v1/predictions/run", "POST");
    const execRes = await trader.executeSignal(predRes?.data);
    res.json({ ok: true, data: { prediction: predRes?.data, execution: execRes } });
  } catch (err) {
    res.status(502).json({ ok: false, error: String(err) });
  }
});

// Check every 15m boundary (:00, :15, :30, :45 + 15s) for live EUR/USD prediction + optional auto-trade
let lastCheckedQuarter = -1;
setInterval(async () => {
  const now = new Date();
  const q = now.getUTCHours() * 4 + Math.floor(now.getUTCMinutes() / 15);
  if (q !== lastCheckedQuarter && now.getUTCSeconds() >= 15) {
    lastCheckedQuarter = q;
    try {
      await trader.enforceTimeStopIfExpired();
      const predRes = await proxyMl("/v1/predictions/run", "POST");
      if (predRes?.data) {
        await trader.executeSignal(predRes.data);
      }
    } catch {
      // non-fatal
    }
  }
}, 10_000);

app.listen(PORT, () => {
  console.log(`AURUM EUR/USD Independent Gateway running on http://localhost:${PORT} (ML: ${ML_URL})`);
});
