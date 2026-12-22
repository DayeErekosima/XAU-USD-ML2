import fs from "node:fs";
import path from "node:path";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { fileURLToPath } from "node:url";
import { Router } from "express";
import type { Logger } from "../config/index.ts";

const execFileAsync = promisify(execFile);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const WORKSPACE_ROOT = path.resolve(__dirname, "..", "..", "..");
const NEXT_CANDLE_DIR = path.resolve(WORKSPACE_ROOT, "NEXT_CANDLE_AI");
const SNAPSHOT_PATH = path.resolve(
  NEXT_CANDLE_DIR,
  "data",
  "datasets",
  "aurum_review_snapshot.json"
);
const PYTHON_BIN = path.resolve(
  WORKSPACE_ROOT,
  "ml-service",
  ".venv",
  "bin",
  "python"
);
const ALERTS_CONFIG_PATH = path.resolve(
  __dirname,
  "..",
  "config",
  "phone_alerts.json"
);

export interface PhoneAlertsConfig {
  enabled: boolean;
  ntfyEnabled: boolean;
  ntfyServer: string;
  ntfyTopic: string;
  telegramEnabled: boolean;
  telegramBotToken: string;
  telegramChatId: string;
  webhookEnabled: boolean;
  webhookUrl: string;
  enabledEngines: string[];
  lastSentKeys: Record<string, string>;
}

const DEFAULT_CONFIG: PhoneAlertsConfig = {
  enabled: false,
  ntfyEnabled: true,
  ntfyServer: "https://ntfy.sh",
  ntfyTopic: "",
  telegramEnabled: false,
  telegramBotToken: "",
  telegramChatId: "",
  webhookEnabled: false,
  webhookUrl: "",
  enabledEngines: [
    "live_1h_prob_alert",
    "m15_trend_pullback",
    "m15_mtf_h1_h4",
    "m15_sniper_bounce",
    "h4_macro_sniper",
  ],
  lastSentKeys: {},
};

export function loadAlertsConfig(): PhoneAlertsConfig {
  try {
    if (!fs.existsSync(ALERTS_CONFIG_PATH)) {
      return { ...DEFAULT_CONFIG };
    }
    const parsed = JSON.parse(fs.readFileSync(ALERTS_CONFIG_PATH, "utf-8"));
    return {
      ...DEFAULT_CONFIG,
      ...parsed,
      enabledEngines: Array.isArray(parsed.enabledEngines)
        ? parsed.enabledEngines
        : DEFAULT_CONFIG.enabledEngines,
      lastSentKeys:
        parsed.lastSentKeys && typeof parsed.lastSentKeys === "object"
          ? parsed.lastSentKeys
          : {},
    };
  } catch {
    return { ...DEFAULT_CONFIG };
  }
}

export function saveAlertsConfig(cfg: PhoneAlertsConfig): void {
  fs.mkdirSync(path.dirname(ALERTS_CONFIG_PATH), { recursive: true });
  fs.writeFileSync(ALERTS_CONFIG_PATH, JSON.stringify(cfg, null, 2), "utf-8");
}

function sanitizeConfigForClient(cfg: PhoneAlertsConfig) {
  return {
    enabled: cfg.enabled,
    ntfyEnabled: cfg.ntfyEnabled,
    ntfyServer: cfg.ntfyServer,
    ntfyTopic: cfg.ntfyTopic,
    telegramEnabled: cfg.telegramEnabled,
    telegramBotTokenSet: Boolean(cfg.telegramBotToken),
    telegramChatId: cfg.telegramChatId,
    webhookEnabled: cfg.webhookEnabled,
    webhookUrlSet: Boolean(cfg.webhookUrl),
    enabledEngines: cfg.enabledEngines,
  };
}

export interface AlertDeliveryResult {
  channel: string;
  ok: boolean;
  status?: number;
  error?: string;
}

export async function deliverPhoneNotification(
  cfg: PhoneAlertsConfig,
  title: string,
  body: string,
  priority: "default" | "high" = "high"
): Promise<AlertDeliveryResult[]> {
  const results: AlertDeliveryResult[] = [];

  if (cfg.ntfyEnabled && cfg.ntfyTopic.trim()) {
    const base = (cfg.ntfyServer || "https://ntfy.sh").replace(/\/+$/, "");
    const url = `${base}/${encodeURIComponent(cfg.ntfyTopic.trim())}`;
    const safeTitle = title.replace(/[^\x20-\x7E]/g, "-");
    try {
      const resp = await fetch(url, {
        method: "POST",
        headers: {
          Title: safeTitle,
          Priority: priority,
          Tags: "chart_with_upwards_trend,bell",
        },
        body,
      });
      results.push({
        channel: "ntfy",
        ok: resp.ok,
        status: resp.status,
        error: resp.ok ? undefined : await resp.text(),
      });
    } catch (err) {
      results.push({
        channel: "ntfy",
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  if (
    cfg.telegramEnabled &&
    cfg.telegramBotToken.trim() &&
    cfg.telegramChatId.trim()
  ) {
    const url = `https://api.telegram.org/bot${cfg.telegramBotToken.trim()}/sendMessage`;
    try {
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          chat_id: cfg.telegramChatId.trim(),
          text: `${title}\n\n${body}`,
        }),
      });
      results.push({
        channel: "telegram",
        ok: resp.ok,
        status: resp.status,
        error: resp.ok ? undefined : await resp.text(),
      });
    } catch (err) {
      results.push({
        channel: "telegram",
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  if (cfg.webhookEnabled && cfg.webhookUrl.trim()) {
    try {
      const resp = await fetch(cfg.webhookUrl.trim(), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: `**${title}**\n${body}`,
          title,
          message: body,
        }),
      });
      results.push({
        channel: "webhook",
        ok: resp.ok,
        status: resp.status,
        error: resp.ok ? undefined : await resp.text(),
      });
    } catch (err) {
      results.push({
        channel: "webhook",
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  return results;
}

export async function dispatchAlertsForSnapshot(
  snapshot: any,
  log?: Logger
): Promise<AlertDeliveryResult[]> {
  const cfg = loadAlertsConfig();
  if (!cfg.enabled || !snapshot?.engines) return [];

  const allResults: AlertDeliveryResult[] = [];
  let dirty = false;

  for (const eng of snapshot.engines) {
    if (!cfg.enabledEngines.includes(eng.id)) continue;
    const cur = eng.current;
    if (!cur || (cur.decision !== "BUY" && cur.decision !== "SELL")) continue;

    const dedupeKey = `${cur.timestamp}:${cur.decision}`;
    if (cfg.lastSentKeys[eng.id] === dedupeKey) continue;

    const lv = cur.levels;
    const title = `AURUM XAU/USD ${cur.decision} - ${eng.name}`;
    const lines = [
      `Decision: ${cur.decision} (${eng.timeframe})`,
      `Price Now: $${cur.price_now} | Up ${cur.p_up}% / Flat ${cur.p_flat}% / Down ${cur.p_down}%`,
      lv
        ? `Entry (${lv.entry_type}): $${lv.entry} | SL: $${lv.sl} | 50% TP1 (+1R): $${lv.partial_tp_50} | Full TP: $${lv.full_tp}`
        : `Regime ADX: ${cur.adx14} | ATR Ratio: ${cur.atr_ratio}`,
      `Candle: ${cur.timestamp}`,
    ];
    const res = await deliverPhoneNotification(cfg, title, lines.join("\n"), "high");
    allResults.push(...res);
    if (res.some((r) => r.ok)) {
      cfg.lastSentKeys[eng.id] = dedupeKey;
      dirty = true;
      log?.info("phone_alert_sent", { engine: eng.id, decision: cur.decision, timestamp: cur.timestamp });
    }
  }

  if (dirty) {
    saveAlertsConfig(cfg);
  }
  return allResults;
}

export async function checkAndAlertLive1hProb(
  mlServiceUrl: string,
  log?: Logger
): Promise<{
  checked: boolean;
  decision: "BUY" | "SELL" | "NO TRADE";
  pUp?: number;
  pFlat?: number;
  pDown?: number;
  sent?: boolean;
}> {
  const cfg = loadAlertsConfig();
  if (!cfg.enabled || !cfg.enabledEngines.includes("live_1h_prob_alert")) {
    return { checked: false, decision: "NO TRADE" };
  }

  const base = mlServiceUrl.replace(/\/+$/, "");
  let rec: any = null;
  for (const horizon of ["1h", "15min"]) {
    try {
      const resp = await fetch(
        `${base}/v1/predictions/latest?horizon=${horizon}`,
        { signal: AbortSignal.timeout(6_000) }
      );
      if (!resp.ok) continue;
      const body = await resp.json();
      const candidate = body?.data ?? body;
      if (
        candidate &&
        (candidate.p_up != null || candidate.probabilities?.up != null)
      ) {
        rec = candidate;
        break;
      }
    } catch {
      // try next horizon
    }
  }

  if (!rec) return { checked: false, decision: "NO TRADE" };

  const pUp = Number(rec.p_up ?? rec.probabilities?.up ?? 0);
  const pFlat = Number(
    rec.p_neutral ?? rec.p_flat ?? rec.probabilities?.neutral ?? 0
  );
  const pDown = Number(rec.p_down ?? rec.probabilities?.down ?? 0);

  let decision: "BUY" | "SELL" | "NO TRADE" = "NO TRADE";
  if (pUp > pFlat && pUp > pDown) {
    decision = "BUY";
  } else if (pDown > pFlat && pDown > pUp) {
    decision = "SELL";
  }

  if (decision === "NO TRADE") {
    return { checked: true, decision, pUp, pFlat, pDown, sent: false };
  }

  const candleTs = String(
    rec.as_of_candle ?? rec.generated_at ?? new Date().toISOString().slice(0, 13)
  );
  const dedupeKey = `${candleTs}:${decision}`;
  if (cfg.lastSentKeys["live_1h_prob_alert"] === dedupeKey) {
    return { checked: true, decision, pUp, pFlat, pDown, sent: false };
  }

  const px = rec.current_price ?? rec.price_now ?? rec.entry_price;
  const title = `AURUM XAU/USD 1H ${decision} - Prob ${decision === "BUY" ? "Up" : "Down"} Highest`;
  const lines = [
    `1H Decision: ${decision}`,
    `P(Up): ${(pUp * 100).toFixed(1)}% | P(Flat): ${(pFlat * 100).toFixed(1)}% | P(Down): ${(pDown * 100).toFixed(1)}%`,
    px != null ? `Price: $${Number(px).toFixed(2)}` : null,
    `Candle: ${candleTs}`,
  ].filter(Boolean);

  const results = await deliverPhoneNotification(
    cfg,
    title,
    lines.join("\n"),
    "high"
  );
  const sent = results.some((r) => r.ok);
  if (sent) {
    cfg.lastSentKeys["live_1h_prob_alert"] = dedupeKey;
    saveAlertsConfig(cfg);
    log?.info("phone_alert_1h_sent", {
      decision,
      candleTs,
      pUp,
      pFlat,
      pDown,
    });
  }
  return { checked: true, decision, pUp, pFlat, pDown, sent };
}

export function createReviewRouter(log: Logger, mlServiceUrl = ""): Router {
  const router = Router();

  router.get("/snapshot", (_req, res) => {
    try {
      if (!fs.existsSync(SNAPSHOT_PATH)) {
        res.status(404).json({
          ok: false,
          error: "Snapshot not found. Run export_aurum_review.py first.",
        });
        return;
      }
      const snapshot = JSON.parse(fs.readFileSync(SNAPSHOT_PATH, "utf-8"));
      res.json({
        ok: true,
        data: snapshot,
        alertsConfig: sanitizeConfigForClient(loadAlertsConfig()),
      });
    } catch (err) {
      res.status(500).json({
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  });

  router.post("/refresh", async (_req, res) => {
    try {
      const py = fs.existsSync(PYTHON_BIN) ? PYTHON_BIN : "python3";
      await execFileAsync(py, ["-m", "src.models.export_aurum_review"], {
        cwd: NEXT_CANDLE_DIR,
        timeout: 30_000,
      });
      const snapshot = JSON.parse(fs.readFileSync(SNAPSHOT_PATH, "utf-8"));
      const deliveries = await dispatchAlertsForSnapshot(snapshot, log);
      const live1h = mlServiceUrl
        ? await checkAndAlertLive1hProb(mlServiceUrl, log)
        : null;
      res.json({
        ok: true,
        data: snapshot,
        deliveries,
        live1h,
      });
    } catch (err) {
      res.status(500).json({
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  });

  router.get("/alerts/config", (_req, res) => {
    res.json({
      ok: true,
      data: sanitizeConfigForClient(loadAlertsConfig()),
    });
  });

  router.post("/alerts/config", (req, res) => {
    try {
      const current = loadAlertsConfig();
      const body = req.body ?? {};
      const next: PhoneAlertsConfig = {
        ...current,
        enabled:
          typeof body.enabled === "boolean" ? body.enabled : current.enabled,
        ntfyEnabled:
          typeof body.ntfyEnabled === "boolean"
            ? body.ntfyEnabled
            : current.ntfyEnabled,
        ntfyServer:
          typeof body.ntfyServer === "string" && body.ntfyServer.trim()
            ? body.ntfyServer.trim()
            : current.ntfyServer,
        ntfyTopic:
          typeof body.ntfyTopic === "string"
            ? body.ntfyTopic.trim()
            : current.ntfyTopic,
        telegramEnabled:
          typeof body.telegramEnabled === "boolean"
            ? body.telegramEnabled
            : current.telegramEnabled,
        telegramBotToken:
          typeof body.telegramBotToken === "string" && body.telegramBotToken.trim()
            ? body.telegramBotToken.trim()
            : current.telegramBotToken,
        telegramChatId:
          typeof body.telegramChatId === "string"
            ? body.telegramChatId.trim()
            : current.telegramChatId,
        webhookEnabled:
          typeof body.webhookEnabled === "boolean"
            ? body.webhookEnabled
            : current.webhookEnabled,
        webhookUrl:
          typeof body.webhookUrl === "string" && body.webhookUrl.trim()
            ? body.webhookUrl.trim()
            : current.webhookUrl,
        enabledEngines: Array.isArray(body.enabledEngines)
          ? body.enabledEngines.map(String)
          : current.enabledEngines,
      };
      saveAlertsConfig(next);
      res.json({ ok: true, data: sanitizeConfigForClient(next) });
    } catch (err) {
      res.status(500).json({
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  });

  router.post("/alerts/test", async (_req, res) => {
    try {
      const cfg = loadAlertsConfig();
      const results = await deliverPhoneNotification(
        cfg,
        "AURUM XAU/USD - Test Phone Alert",
        "Phone alerts are connected!\nYou will receive instant push notifications whenever a 15m Pullback, MTF H1+H4, Sniper Q98, or 4H Macro Sniper fires BUY or SELL (never NO TRADE).",
        "high"
      );
      if (results.length === 0) {
        res.status(400).json({
          ok: false,
          error:
            "No notification channel configured. Enter an ntfy topic, Telegram Bot Token + Chat ID, or Webhook URL and save first.",
        });
        return;
      }
      res.json({
        ok: results.some((r) => r.ok),
        results,
      });
    } catch (err) {
      res.status(500).json({
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  });

  return router;
}
