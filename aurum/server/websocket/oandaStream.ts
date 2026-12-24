import { SYMBOL } from "../../shared/constants.ts";
import type { MarketPricePayload } from "../../shared/contracts.ts";
import type { AppConfig } from "../config/env.ts";
import type { Logger } from "../config/logger.ts";
import type { MarketIngestionService } from "../market_data/ingestion.ts";

export interface OandaStreamRawMessage {
  type?: string;
  instrument?: string;
  time?: string;
  closeoutBid?: string;
  closeoutAsk?: string;
  bids?: Array<{ price?: string; liquidity?: number }>;
  asks?: Array<{ price?: string; liquidity?: number }>;
  tradeable?: boolean;
  status?: string;
}

export const STREAM_INSTRUMENTS = [
  "XAU_USD",
  "EUR_USD",
  "GBP_JPY",
  "USD_JPY",
  "NAS100_USD",
] as const;

export type StreamInstrument = (typeof STREAM_INSTRUMENTS)[number];

export interface MultiMarketStreamTick {
  instrument: StreamInstrument;
  bid: number;
  ask: number;
  mid: number;
  spread: number;
  tradeable: boolean;
  providerTimestamp: string;
}

export interface ParsedOandaStreamTick {
  symbol: typeof SYMBOL;
  bid: number;
  ask: number;
  mid: number;
  spread: number;
  providerTimestamp: string;
}

function round5(value: number): number {
  return Math.round(value * 100_000) / 100_000;
}

/**
 * Pure NDJSON line parser designed to handle arbitrary TCP chunk splitting,
 * both LF and CRLF terminators, empty keepalive lines, and stray malformed lines
 * without throwing.
 */
export class NdjsonLineParser {
  private buffer = "";
  private readonly decoder = new TextDecoder("utf-8");
  public parseErrors = 0;

  push(chunk: string | Uint8Array): OandaStreamRawMessage[] {
    const text =
      typeof chunk === "string"
        ? chunk
        : this.decoder.decode(chunk, { stream: true });
    this.buffer += text;
    return this.extractCompleteLines();
  }

  flush(): OandaStreamRawMessage[] {
    this.buffer += this.decoder.decode();
    const results = this.extractCompleteLines();
    const remainder = this.buffer.trim();
    this.buffer = "";
    if (remainder.length > 0) {
      const parsed = this.tryParseLine(remainder);
      if (parsed) results.push(parsed);
    }
    return results;
  }

  private extractCompleteLines(): OandaStreamRawMessage[] {
    const out: OandaStreamRawMessage[] = [];
    let newlineIdx = this.buffer.indexOf("\n");
    while (newlineIdx !== -1) {
      const line = this.buffer.slice(0, newlineIdx).trim();
      this.buffer = this.buffer.slice(newlineIdx + 1);
      if (line.length > 0) {
        const parsed = this.tryParseLine(line);
        if (parsed) out.push(parsed);
      }
      newlineIdx = this.buffer.indexOf("\n");
    }
    return out;
  }

  private tryParseLine(line: string): OandaStreamRawMessage | null {
    try {
      const obj = JSON.parse(line) as unknown;
      if (obj && typeof obj === "object" && !Array.isArray(obj)) {
        return obj as OandaStreamRawMessage;
      }
      this.parseErrors += 1;
      return null;
    } catch {
      this.parseErrors += 1;
      return null;
    }
  }
}

/**
 * Validates and normalizes an OANDA streaming PRICE message for XAU_USD.
 * Returns null for HEARTBEAT, non-XAU_USD, or invalid price payloads.
 */
export function parseOandaStreamPrice(
  msg: OandaStreamRawMessage
): ParsedOandaStreamTick | null {
  if (msg.type !== "PRICE") return null;
  if (msg.instrument && msg.instrument !== "XAU_USD") return null;

  const rawBid = msg.closeoutBid ?? msg.bids?.[0]?.price;
  const rawAsk = msg.closeoutAsk ?? msg.asks?.[0]?.price;
  if (!rawBid || !rawAsk) return null;

  const bid = Number(rawBid);
  const ask = Number(rawAsk);
  if (!Number.isFinite(bid) || !Number.isFinite(ask) || bid <= 0 || ask <= 0) {
    return null;
  }
  if (ask < bid) return null;

  const parsedTime = msg.time ? new Date(msg.time) : new Date();
  if (Number.isNaN(parsedTime.getTime())) return null;

  return {
    symbol: SYMBOL,
    bid: round5(bid),
    ask: round5(ask),
    mid: round5((bid + ask) / 2),
    spread: round5(ask - bid),
    providerTimestamp: parsedTime.toISOString(),
  };
}

/**
 * Validates and normalizes an OANDA streaming PRICE message for any of the 5 Aurum instruments.
 */
export function parseOandaMultiStreamPrice(
  msg: OandaStreamRawMessage
): MultiMarketStreamTick | null {
  if (msg.type !== "PRICE") return null;
  const inst = msg.instrument as StreamInstrument | undefined;
  if (!inst || !(STREAM_INSTRUMENTS as readonly string[]).includes(inst)) {
    return null;
  }

  const rawBid = msg.bids?.[0]?.price ?? msg.closeoutBid;
  const rawAsk = msg.asks?.[0]?.price ?? msg.closeoutAsk;
  if (!rawBid || !rawAsk) return null;

  const bid = Number(rawBid);
  const ask = Number(rawAsk);
  if (!Number.isFinite(bid) || !Number.isFinite(ask) || bid <= 0 || ask <= 0) {
    return null;
  }
  if (ask < bid) return null;

  const parsedTime = msg.time ? new Date(msg.time) : new Date();
  if (Number.isNaN(parsedTime.getTime())) return null;

  const tradeable = Boolean(msg.tradeable ?? (msg.status === "tradeable"));

  return {
    instrument: inst,
    bid: round5(bid),
    ask: round5(ask),
    mid: round5((bid + ask) / 2),
    spread: round5(ask - bid),
    tradeable,
    providerTimestamp: parsedTime.toISOString(),
  };
}

/**
 * Deterministic exponential backoff for OANDA stream reconnects: 2s -> 4s -> 8s -> 16s -> 30s.
 */
export function computeOandaStreamBackoffMs(attempt: number): number {
  const safeAttempt = Math.max(0, Math.floor(attempt));
  const raw = 2_000 * Math.pow(2, Math.min(safeAttempt, 6));
  return Math.min(30_000, raw);
}

export function buildOandaStreamUrl(
  env: "practice" | "live",
  accountId: string
): string {
  const host =
    env === "live"
      ? "https://stream-fxtrade.oanda.com"
      : "https://stream-fxpractice.oanda.com";
  return `${host}/v3/accounts/${encodeURIComponent(accountId)}/pricing/stream?instruments=${STREAM_INSTRUMENTS.join(",")}`;
}

export class OandaPricingStream {
  private running = false;
  private abortController: AbortController | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private attempt = 0;
  private lastBroadcastAtMs = 0;
  private readonly lastMultiBroadcastByInst = new Map<StreamInstrument, number>();
  private readonly minBroadcastIntervalMs = 150; // ~6.5 fluid ticks/sec per pair

  constructor(
    private readonly config: AppConfig,
    private readonly ingestionService: MarketIngestionService,
    private readonly logger: Logger,
    private readonly onLivePrice: (payload: MarketPricePayload) => void,
    private readonly onMultiPrice?: (tick: MultiMarketStreamTick) => void
  ) {}

  isEnabled(): boolean {
    return (
      this.config.OANDA_STREAM_ENABLED &&
      this.config.NODE_ENV !== "test" &&
      Boolean(this.config.OANDA_API_TOKEN) &&
      Boolean(this.config.OANDA_ACCOUNT_ID)
    );
  }

  start(): void {
    if (!this.isEnabled() || this.running) return;
    this.running = true;
    this.attempt = 0;
    this.logger.info("Starting OANDA HTTP pricing stream for 5 Aurum markets", {
      env: this.config.OANDA_ENV,
      instruments: STREAM_INSTRUMENTS,
    });
    void this.connectLoop();
  }

  stop(): void {
    this.running = false;
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.abortController) {
      this.abortController.abort();
      this.abortController = null;
    }
    this.ingestionService.setStreamLive(false);
  }

  private scheduleReconnect(): void {
    if (!this.running) return;
    const delayMs = computeOandaStreamBackoffMs(this.attempt);
    this.attempt += 1;
    this.logger.warn("Scheduling OANDA pricing stream reconnect", {
      delay_ms: delayMs,
      attempt: this.attempt,
    });
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      void this.connectLoop();
    }, delayMs);
    this.reconnectTimer.unref?.();
  }

  private async connectLoop(): Promise<void> {
    if (!this.running) return;
    const token = this.config.OANDA_API_TOKEN;
    const accountId = this.config.OANDA_ACCOUNT_ID;
    if (!token || !accountId) {
      this.ingestionService.setStreamLive(false);
      return;
    }

    const url = buildOandaStreamUrl(this.config.OANDA_ENV, accountId);
    const controller = new AbortController();
    this.abortController = controller;

    try {
      const response = await fetch(url, {
        method: "GET",
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: "application/x-ndjson, application/json",
        },
        signal: controller.signal,
      });

      if (!response.ok || !response.body) {
        const bodyText = await response.text().catch(() => "");
        throw new Error(
          `OANDA stream HTTP ${response.status}: ${this.logger.redact(bodyText.slice(0, 200))}`
        );
      }

      const parser = new NdjsonLineParser();
      const reader = response.body.getReader();

      while (this.running) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!value) continue;

        const messages = parser.push(value);
        for (const msg of messages) {
          this.handleMessage(msg);
        }
      }

      for (const msg of parser.flush()) {
        this.handleMessage(msg);
      }
    } catch (err) {
      if (this.running) {
        this.logger.warn("OANDA pricing stream disconnected; falling back to REST", {
          error: this.logger.redact(
            err instanceof Error ? err.message : String(err)
          ),
        });
      }
    } finally {
      this.abortController = null;
      this.ingestionService.setStreamLive(false);
      if (this.running) {
        this.scheduleReconnect();
      }
    }
  }

  private handleMessage(msg: OandaStreamRawMessage): void {
    if (msg.type === "HEARTBEAT") {
      this.attempt = 0;
      return;
    }

    const multiTick = parseOandaMultiStreamPrice(msg);
    if (!multiTick) return;

    this.attempt = 0;
    const nowMs = Date.now();

    if (this.onMultiPrice) {
      const prevInstMs = this.lastMultiBroadcastByInst.get(multiTick.instrument) ?? 0;
      if (nowMs - prevInstMs >= this.minBroadcastIntervalMs) {
        this.lastMultiBroadcastByInst.set(multiTick.instrument, nowMs);
        this.onMultiPrice(multiTick);
      }
    }

    if (multiTick.instrument === "XAU_USD") {
      const payload = this.ingestionService.applyLiveStreamPrice({
        bid: multiTick.bid,
        ask: multiTick.ask,
        mid: multiTick.mid,
        spread: multiTick.spread,
        providerTimestamp: multiTick.providerTimestamp,
      });

      if (nowMs - this.lastBroadcastAtMs >= this.minBroadcastIntervalMs) {
        this.lastBroadcastAtMs = nowMs;
        this.onLivePrice(payload);
      }
    }
  }
}
