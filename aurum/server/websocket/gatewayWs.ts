import type http from "node:http";
import type { Duplex } from "node:stream";
import { WebSocket, WebSocketServer } from "ws";
import type {
  Candle,
  MarketPricePayload,
  MarketStatusPayload,
  StoredTimeframe,
  WsAnalysisUpdatedPayload,
  WsCandleClosedPayload,
  WsHeartbeatPayload,
  WsMessage,
} from "../../shared/contracts.ts";
import type { AppConfig } from "../config/env.ts";
import type { Logger } from "../config/logger.ts";
import type { MarketIngestionService } from "../market_data/ingestion.ts";

export const MAX_WS_CLIENTS = 500;
export const WS_HEARTBEAT_INTERVAL_MS = 25_000;
const MAX_CLIENT_MESSAGE_BYTES = 16_384;

interface TrackedSocket extends WebSocket {
  isAlive?: boolean;
}

interface ClientResyncRequest {
  type?: unknown;
  since?: unknown;
}

function serializeWsMessage<T>(type: string, data: T): string {
  const msg: WsMessage<T> = {
    type,
    ts: new Date().toISOString(),
    data,
  };
  return JSON.stringify(msg);
}

export class GatewayWebSocketServer {
  private readonly wss: WebSocketServer;
  private heartbeatTimer: ReturnType<typeof setInterval> | null = null;
  private pushTimer: ReturnType<typeof setInterval> | null = null;
  private attachedServer: http.Server | null = null;
  private upgradeHandler:
    | ((req: http.IncomingMessage, socket: Duplex, head: Buffer) => void)
    | null = null;

  constructor(
    private readonly config: AppConfig,
    private readonly ingestionService: MarketIngestionService,
    private readonly logger: Logger
  ) {
    this.wss = new WebSocketServer({
      noServer: true,
      maxPayload: MAX_CLIENT_MESSAGE_BYTES,
    });

    this.wss.on("connection", (ws: TrackedSocket) => {
      this.handleConnection(ws);
    });
  }

  attach(httpServer: http.Server): void {
    if (this.attachedServer) return;
    this.attachedServer = httpServer;

    this.upgradeHandler = (req, socket, head) => {
      let pathname = "";
      try {
        const parsed = new URL(req.url ?? "/", "http://localhost");
        pathname = parsed.pathname;
      } catch {
        socket.destroy();
        return;
      }

      if (pathname !== "/ws") {
        return;
      }

      if (this.wss.clients.size >= MAX_WS_CLIENTS) {
        socket.write(
          "HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\n\r\n"
        );
        socket.destroy();
        return;
      }

      this.wss.handleUpgrade(req, socket, head, (ws) => {
        this.wss.emit("connection", ws, req);
      });
    };

    httpServer.on("upgrade", this.upgradeHandler);
    this.startTimers();
  }

  private startTimers(): void {
    if (!this.heartbeatTimer) {
      this.heartbeatTimer = setInterval(() => {
        this.runHeartbeatCycle();
      }, WS_HEARTBEAT_INTERVAL_MS);
      this.heartbeatTimer.unref?.();
    }

    if (!this.pushTimer && this.config.NODE_ENV !== "test") {
      const intervalMs = Math.max(500, this.config.WS_PUSH_INTERVAL_MS);
      this.pushTimer = setInterval(() => {
        if (this.getClientCount() === 0) return;
        if (this.ingestionService.isStreamLive()) return;
        void this.pushCurrentSnapshotToClients();
      }, intervalMs);
      this.pushTimer.unref?.();
    }
  }

  private async pushCurrentSnapshotToClients(): Promise<void> {
    try {
      const priceRes = await this.ingestionService.getMarketPrice();
      this.broadcastPrice(priceRes.data);
    } catch {
      // Non-fatal periodic push error
    }
  }

  private runHeartbeatCycle(): void {
    let openCount = 0;
    for (const client of this.wss.clients) {
      const tracked = client as TrackedSocket;
      if (tracked.readyState !== WebSocket.OPEN) continue;

      if (tracked.isAlive === false) {
        tracked.terminate();
        continue;
      }

      tracked.isAlive = false;
      tracked.ping();
      openCount += 1;
    }

    if (openCount > 0) {
      const payload: WsHeartbeatPayload = {
        server_time: new Date().toISOString(),
        clients: openCount,
      };
      this.broadcastRaw(serializeWsMessage("heartbeat", payload));
    }
  }

  private handleConnection(ws: TrackedSocket): void {
    if (this.wss.clients.size > MAX_WS_CLIENTS) {
      ws.close(1013, "Maximum WebSocket client capacity reached");
      return;
    }

    ws.isAlive = true;
    ws.on("pong", () => {
      ws.isAlive = true;
    });

    ws.on("message", (rawData) => {
      void this.handleClientMessage(ws, rawData);
    });

    ws.on("error", (err) => {
      this.logger.warn("WebSocket client error", {
        error: this.logger.redact(err.message),
      });
    });

    // Immediately push current status and price on connect
    void this.sendInitialState(ws);
  }

  private async sendInitialState(ws: TrackedSocket): Promise<void> {
    try {
      const [status, priceRes] = await Promise.all([
        this.ingestionService.getMarketStatus(),
        this.ingestionService.getMarketPrice(),
      ]);
      this.sendSafe(ws, serializeWsMessage("status", status));
      this.sendSafe(ws, serializeWsMessage("price", priceRes.data));
    } catch (err) {
      this.logger.warn("Failed to send initial WebSocket state", {
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  private async handleClientMessage(
    ws: TrackedSocket,
    rawData: unknown
  ): Promise<void> {
    let text = "";
    if (typeof rawData === "string") {
      text = rawData;
    } else if (Buffer.isBuffer(rawData)) {
      text = rawData.toString("utf8");
    } else if (Array.isArray(rawData)) {
      text = Buffer.concat(rawData as Buffer[]).toString("utf8");
    } else {
      return;
    }

    let parsed: ClientResyncRequest;
    try {
      const json = JSON.parse(text) as unknown;
      if (!json || typeof json !== "object" || Array.isArray(json)) return;
      parsed = json as ClientResyncRequest;
    } catch {
      return;
    }

    if (parsed.type === "resync") {
      await this.handleResync(ws, parsed.since);
      return;
    }

    // Unknown client message types are safely ignored per WS contract
  }

  private async handleResync(
    ws: TrackedSocket,
    rawSince: unknown
  ): Promise<void> {
    if (typeof rawSince === "string" && rawSince.trim().length > 0) {
      const sinceDate = new Date(rawSince);
      if (!Number.isNaN(sinceDate.getTime())) {
        try {
          const missed = await this.ingestionService.getCompletedCandlesSince(
            sinceDate,
            20
          );
          for (const candle of missed) {
            const payload: WsCandleClosedPayload = {
              timeframe: "15min",
              candle,
            };
            this.sendSafe(ws, serializeWsMessage("candle_closed", payload));
          }
        } catch (err) {
          this.logger.warn("Failed to query missed candles during WS resync", {
            error: err instanceof Error ? err.message : String(err),
          });
        }
      }
    }

    await this.sendInitialState(ws);
  }

  private sendSafe(ws: WebSocket, serialized: string): void {
    if (ws.readyState !== WebSocket.OPEN) return;
    try {
      ws.send(serialized);
    } catch {
      // Ignore broken pipe; heartbeat cleans up dead sockets
    }
  }

  private broadcastRaw(serialized: string): void {
    for (const client of this.wss.clients) {
      if (client.readyState === WebSocket.OPEN) {
        this.sendSafe(client, serialized);
      }
    }
  }

  broadcastPrice(payload: MarketPricePayload): void {
    if (this.wss.clients.size === 0) return;
    this.broadcastRaw(serializeWsMessage("price", payload));
  }

  broadcastMultiPrice(payload: {
    instrument: string;
    bid: number;
    ask: number;
    mid: number;
    spread: number;
    tradeable: boolean;
    providerTimestamp: string;
  }): void {
    if (this.wss.clients.size === 0) return;
    this.broadcastRaw(serializeWsMessage("multi_price", payload));
  }

  broadcastCandleClosed(timeframe: StoredTimeframe, candle: Candle): void {
    if (this.wss.clients.size === 0) return;
    const payload: WsCandleClosedPayload = { timeframe, candle };
    this.broadcastRaw(serializeWsMessage("candle_closed", payload));
  }

  broadcastStatus(payload: MarketStatusPayload): void {
    if (this.wss.clients.size === 0) return;
    this.broadcastRaw(serializeWsMessage("status", payload));
  }

  broadcastAnalysisUpdated(asOfCandle: string): void {
    if (this.wss.clients.size === 0) return;
    const payload: WsAnalysisUpdatedPayload = { as_of_candle: asOfCandle };
    this.broadcastRaw(serializeWsMessage("analysis_updated", payload));
  }

  getClientCount(): number {
    let count = 0;
    for (const client of this.wss.clients) {
      if (client.readyState === WebSocket.OPEN) count += 1;
    }
    return count;
  }

  async close(): Promise<void> {
    if (this.heartbeatTimer) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
    if (this.pushTimer) {
      clearInterval(this.pushTimer);
      this.pushTimer = null;
    }
    if (this.attachedServer && this.upgradeHandler) {
      this.attachedServer.off("upgrade", this.upgradeHandler);
      this.attachedServer = null;
      this.upgradeHandler = null;
    }

    for (const client of this.wss.clients) {
      try {
        client.close(1001, "Server shutting down");
      } catch {
        client.terminate();
      }
    }

    await new Promise<void>((resolve) => {
      this.wss.close(() => resolve());
    });
  }
}
