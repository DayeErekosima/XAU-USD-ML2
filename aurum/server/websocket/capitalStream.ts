import type { Logger } from "../config/logger.ts";
import type { CapitalDemoTrader } from "../execution/capitalDemoTrader.ts";
import type { GatewayWebSocketServer } from "./gatewayWs.ts";

/**
 * Lightweight 1.5s Capital.com 5-market live quote poller.
 * Broadcasts `multi_price` WebSocket ticks for all 5 Aurum markets (XAU_USD, EUR_USD,
 * GBP_JPY, USD_JPY, NAS100_USD) so Overview and the Chart tab update smoothly in real time,
 * while staying comfortably within Capital.com's 10 req/s rate limit.
 */
export class CapitalPricingPoller {
  private timer: ReturnType<typeof setInterval> | null = null;
  private running = false;

  constructor(
    private readonly demoTrader: CapitalDemoTrader,
    private readonly wsServer: GatewayWebSocketServer,
    private readonly logger: Logger,
    private readonly intervalMs = 1_500
  ) {}

  start(): void {
    if (this.timer) return;
    if (!this.demoTrader.isPracticeConfigured()) {
      this.logger.info("CapitalPricingPoller idle: Capital.com demo credentials not configured yet.");
      return;
    }
    this.logger.info("Starting Capital.com 5-market live pricing poller", {
      interval_ms: this.intervalMs,
    });
    this.timer = setInterval(() => {
      void this.tick();
    }, this.intervalMs);
    this.timer.unref?.();
    void this.tick();
  }

  stop(): void {
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
  }

  private async tick(): Promise<void> {
    if (this.running) return;
    this.running = true;
    try {
      const res = await this.demoTrader.getLivePrices();
      if (!res.ok) return;
      const nowIso = new Date().toISOString();
      const entries = Object.entries(res.prices) as Array<
        [
          "XAU_USD" | "EUR_USD" | "GBP_JPY" | "USD_JPY" | "NAS100_USD",
          { bid: number; ask: number; tradeable: boolean } | null
        ]
      >;
      for (const [instrument, q] of entries) {
        if (!q || !(q.bid > 0 && q.ask > 0)) continue;
        const mid = (q.bid + q.ask) / 2;
        const spread = Math.max(0, q.ask - q.bid);
        this.wsServer.broadcastMultiPrice({
          instrument,
          bid: q.bid,
          ask: q.ask,
          mid,
          spread,
          tradeable: q.tradeable,
          providerTimestamp: nowIso,
        });
        if (instrument === "XAU_USD") {
          void this.demoTrader.manageOpenTradesPartialTpAndBreakeven(q.bid, q.ask);
        }
      }
    } catch {
      // Transient network errors are handled gracefully by getLivePrices cache
    } finally {
      this.running = false;
    }
  }
}
