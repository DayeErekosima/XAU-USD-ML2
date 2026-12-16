import type {
  AnalysisSnapshotPayload,
  BackfillStatus,
  ConfigStatus,
  ContextStatusPayload,
  DataQualityEventType,
  DataQualityEventsPayload,
  EconomicCalendarPayload,
  EconomicEventImpact,
  Envelope,
  EventRiskPayload,
  HealthPayload,
  Horizon,
  IndicatorCatalogPayload,
  IndicatorsLatestPayload,
  IndicatorsSeriesPayload,
  LevelsPayload,
  MacroContextPayload,
  MarketCandlesPayload,
  MarketHistoryPayload,
  MarketPricePayload,
  MarketStatusPayload,
  MlHealthPayload,
  MtfAnalysisPayload,
  PatternsPayload,
  RegimeSeriesPayload,
  SelfTestPayload,
  SoakReportPayload,
  StoredTimeframe,
  StructurePayload,
  Timeframe,
} from "../../shared/contracts.ts";

const GATEWAY_BASE_URL_KEY = "aurum.gatewayBaseUrl";
const ADMIN_TOKEN_SESSION_KEY = "aurum.adminToken";

/**
 * Validates a user-configured Gateway API Base URL for web or future Tauri
 * desktop wrapper usage. Empty string selects same-origin relative requests.
 */
export function validateBaseUrl(raw: string): {
  valid: boolean;
  normalized: string;
  error?: string;
} {
  const trimmed = raw.trim();
  if (trimmed === "") {
    return { valid: true, normalized: "" };
  }

  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return {
        valid: false,
        normalized: "",
        error: "Gateway URL must start with http:// or https://.",
      };
    }
    const normalized = `${parsed.origin}${parsed.pathname}`.replace(/\/+$/, "");
    return { valid: true, normalized };
  } catch {
    return {
      valid: false,
      normalized: "",
      error:
        "Enter a valid URL (for example https://gateway.example.com) or leave blank for same-origin.",
    };
  }
}

export function getStoredBaseUrl(): string {
  try {
    const raw = window.localStorage.getItem(GATEWAY_BASE_URL_KEY) ?? "";
    const validated = validateBaseUrl(raw);
    return validated.valid ? validated.normalized : "";
  } catch {
    return "";
  }
}

export function setStoredBaseUrl(raw: string): {
  valid: boolean;
  normalized: string;
  error?: string;
} {
  const result = validateBaseUrl(raw);
  if (!result.valid) {
    return result;
  }
  try {
    if (result.normalized === "") {
      window.localStorage.removeItem(GATEWAY_BASE_URL_KEY);
    } else {
      window.localStorage.setItem(GATEWAY_BASE_URL_KEY, result.normalized);
    }
  } catch {
    // Ignore storage quota errors in restricted environments
  }
  return result;
}

/**
 * Admin token is kept strictly in sessionStorage (cleared when browser tab closes),
 * never in localStorage, cookies, or bundled env vars.
 */
export function getSessionAdminToken(): string {
  try {
    return window.sessionStorage.getItem(ADMIN_TOKEN_SESSION_KEY) ?? "";
  } catch {
    return "";
  }
}

export function setSessionAdminToken(token: string): void {
  try {
    const trimmed = token.trim();
    if (trimmed === "") {
      window.sessionStorage.removeItem(ADMIN_TOKEN_SESSION_KEY);
    } else {
      window.sessionStorage.setItem(ADMIN_TOKEN_SESSION_KEY, trimmed);
    }
  } catch {
    // Ignore sessionStorage unavailability
  }
}

export function clearSessionAdminToken(): void {
  try {
    window.sessionStorage.removeItem(ADMIN_TOKEN_SESSION_KEY);
  } catch {
    // Ignore
  }
}

export interface ApiCallResult<T> {
  httpStatus: number;
  envelope: Envelope<T> | null;
  networkError: string | null;
}

export class AurumApiClient {
  private baseUrl: string;

  constructor(initialBaseUrl?: string) {
    this.baseUrl =
      initialBaseUrl !== undefined
        ? validateBaseUrl(initialBaseUrl).normalized
        : getStoredBaseUrl();
  }

  getBaseUrl(): string {
    return this.baseUrl;
  }

  setBaseUrl(nextBaseUrl: string): void {
    const validated = validateBaseUrl(nextBaseUrl);
    if (validated.valid) {
      this.baseUrl = validated.normalized;
    }
  }

  private buildUrl(apiPath: string): string {
    const cleanPath = apiPath.startsWith("/") ? apiPath : `/${apiPath}`;
    return `${this.baseUrl}${cleanPath}`;
  }

  private async request<T>(
    apiPath: string,
    init: RequestInit = {}
  ): Promise<ApiCallResult<T>> {
    try {
      const response = await fetch(this.buildUrl(apiPath), {
        ...init,
        headers: {
          Accept: "application/json",
          ...(init.body ? { "Content-Type": "application/json" } : {}),
          ...(init.headers ?? {}),
        },
      });

      const contentType = response.headers.get("content-type") ?? "";
      if (!contentType.includes("application/json")) {
        return {
          httpStatus: response.status,
          envelope: null,
          networkError: `Gateway returned non-JSON response (HTTP ${response.status}).`,
        };
      }

      const envelope = (await response.json()) as Envelope<T>;
      return {
        httpStatus: response.status,
        envelope,
        networkError: null,
      };
    } catch (err) {
      return {
        httpStatus: 0,
        envelope: null,
        networkError:
          err instanceof Error
            ? `Unable to reach gateway: ${err.message}`
            : "Unable to reach gateway.",
      };
    }
  }

  private adminHeaders(adminToken: string): Record<string, string> {
    return adminToken.trim() ? { "X-Admin-Token": adminToken.trim() } : {};
  }

  getHealth(): Promise<ApiCallResult<HealthPayload>> {
    return this.request<HealthPayload>("/api/market/health", { method: "GET" });
  }

  getConfigStatus(): Promise<ApiCallResult<ConfigStatus>> {
    return this.request<ConfigStatus>("/api/system/config-status", {
      method: "GET",
    });
  }

  getMarketStatus(): Promise<ApiCallResult<MarketStatusPayload>> {
    return this.request<MarketStatusPayload>("/api/market/status", {
      method: "GET",
    });
  }

  getMarketPrice(): Promise<ApiCallResult<MarketPricePayload>> {
    return this.request<MarketPricePayload>("/api/market/price", {
      method: "GET",
    });
  }

  getMarketCandles(opts: {
    timeframe: Timeframe;
    limit?: number;
    before?: string;
    after?: string;
    includeForming?: boolean;
  }): Promise<ApiCallResult<MarketCandlesPayload>> {
    const params = new URLSearchParams({
      timeframe: opts.timeframe,
      limit: String(opts.limit ?? 100),
      include_forming: opts.includeForming ? "true" : "false",
    });
    if (opts.before) params.set("before", opts.before);
    if (opts.after) params.set("after", opts.after);
    return this.request<MarketCandlesPayload>(
      `/api/market/candles?${params.toString()}`,
      { method: "GET" }
    );
  }

  getMarketHistory(opts: {
    timeframe: StoredTimeframe;
    start?: string;
    end?: string;
    cursor?: string;
    pageSize?: number;
  }): Promise<ApiCallResult<MarketHistoryPayload>> {
    const params = new URLSearchParams({
      timeframe: opts.timeframe,
      page_size: String(opts.pageSize ?? 50),
    });
    if (opts.start) params.set("start", opts.start);
    if (opts.end) params.set("end", opts.end);
    if (opts.cursor) params.set("cursor", opts.cursor);
    return this.request<MarketHistoryPayload>(
      `/api/market/history?${params.toString()}`,
      { method: "GET" }
    );
  }

  getDataQualityEvents(
    limit = 50,
    type?: DataQualityEventType
  ): Promise<ApiCallResult<DataQualityEventsPayload>> {
    const params = new URLSearchParams({ limit: String(limit) });
    if (type) params.set("type", type);
    return this.request<DataQualityEventsPayload>(
      `/api/market/data-quality?${params.toString()}`,
      { method: "GET" }
    );
  }

  runSelfTest(adminToken: string): Promise<ApiCallResult<SelfTestPayload>> {
    return this.request<SelfTestPayload>("/api/diagnostics/selftest", {
      method: "POST",
      headers: this.adminHeaders(adminToken),
    });
  }

  triggerBackfill(
    adminToken: string
  ): Promise<ApiCallResult<{ started: boolean; status: BackfillStatus }>> {
    return this.request<{ started: boolean; status: BackfillStatus }>(
      "/api/admin/backfill",
      {
        method: "POST",
        headers: this.adminHeaders(adminToken),
        body: JSON.stringify({}),
      }
    );
  }

  triggerPollNow(
    adminToken: string
  ): Promise<
    ApiCallResult<{
      executed: boolean;
      skipped_reason?: string;
      data_status: string;
      candles_inserted: number;
      candles_rejected: number;
      quote_price: number | null;
    }>
  > {
    return this.request("/api/admin/poll-now", {
      method: "POST",
      headers: this.adminHeaders(adminToken),
      body: JSON.stringify({}),
    });
  }

  triggerGapRepair(
    adminToken: string
  ): Promise<
    ApiCallResult<{
      checked_slots: number;
      missing_found: number;
      gaps_attempted: number;
      candles_inserted: number;
      gaps_resolved: number;
      window_from: string;
      window_to: string;
    }>
  > {
    return this.request("/api/admin/gap-repair", {
      method: "POST",
      headers: this.adminHeaders(adminToken),
      body: JSON.stringify({}),
    });
  }

  getSoakReport(
    adminToken: string,
    hours = 48
  ): Promise<ApiCallResult<SoakReportPayload>> {
    const params = new URLSearchParams({ hours: String(hours) });
    return this.request<SoakReportPayload>(
      `/api/admin/soak-report?${params.toString()}`,
      {
        method: "GET",
        headers: this.adminHeaders(adminToken),
      }
    );
  }

  // =========================================================================
  // ML Analysis Proxy Endpoints (Steps 6 & 8)
  // =========================================================================

  getMlHealth(): Promise<ApiCallResult<MlHealthPayload>> {
    return this.request<MlHealthPayload>("/api/ml/health", { method: "GET" });
  }

  getIndicatorsLatest(
    timeframe: Timeframe
  ): Promise<ApiCallResult<IndicatorsLatestPayload>> {
    const params = new URLSearchParams({ timeframe });
    return this.request<IndicatorsLatestPayload>(
      `/api/analysis/indicators/latest?${params.toString()}`,
      { method: "GET" }
    );
  }

  getIndicatorsSeries(opts: {
    timeframe: Timeframe;
    names?: string;
    start?: string;
    end?: string;
    limit?: number;
  }): Promise<ApiCallResult<IndicatorsSeriesPayload>> {
    const params = new URLSearchParams({
      timeframe: opts.timeframe,
      limit: String(opts.limit ?? 300),
    });
    if (opts.names) params.set("names", opts.names);
    if (opts.start) params.set("start", opts.start);
    if (opts.end) params.set("end", opts.end);
    return this.request<IndicatorsSeriesPayload>(
      `/api/analysis/indicators/series?${params.toString()}`,
      { method: "GET" }
    );
  }

  getIndicatorCatalog(): Promise<ApiCallResult<IndicatorCatalogPayload>> {
    return this.request<IndicatorCatalogPayload>("/api/analysis/catalog", {
      method: "GET",
    });
  }

  getAnalysisSnapshot(
    timeframe: Horizon
  ): Promise<ApiCallResult<AnalysisSnapshotPayload>> {
    const params = new URLSearchParams({ timeframe });
    return this.request<AnalysisSnapshotPayload>(
      `/api/analysis/snapshot?${params.toString()}`,
      { method: "GET" }
    );
  }

  getPatterns(opts: {
    timeframe: Timeframe;
    start?: string;
    end?: string;
  }): Promise<ApiCallResult<PatternsPayload>> {
    const params = new URLSearchParams({ timeframe: opts.timeframe });
    if (opts.start) params.set("start", opts.start);
    if (opts.end) params.set("end", opts.end);
    return this.request<PatternsPayload>(
      `/api/analysis/patterns?${params.toString()}`,
      { method: "GET" }
    );
  }

  getLevels(timeframe: Timeframe): Promise<ApiCallResult<LevelsPayload>> {
    const params = new URLSearchParams({ timeframe });
    return this.request<LevelsPayload>(
      `/api/analysis/levels?${params.toString()}`,
      { method: "GET" }
    );
  }

  getStructure(opts: {
    timeframe: Timeframe;
    start?: string;
    end?: string;
  }): Promise<ApiCallResult<StructurePayload>> {
    const params = new URLSearchParams({ timeframe: opts.timeframe });
    if (opts.start) params.set("start", opts.start);
    if (opts.end) params.set("end", opts.end);
    return this.request<StructurePayload>(
      `/api/analysis/structure?${params.toString()}`,
      { method: "GET" }
    );
  }

  getRegimeSeries(opts: {
    timeframe: Timeframe;
    start?: string;
    end?: string;
  }): Promise<ApiCallResult<RegimeSeriesPayload>> {
    const params = new URLSearchParams({ timeframe: opts.timeframe });
    if (opts.start) params.set("start", opts.start);
    if (opts.end) params.set("end", opts.end);
    return this.request<RegimeSeriesPayload>(
      `/api/analysis/regime?${params.toString()}`,
      { method: "GET" }
    );
  }

  getMtfAnalysis(): Promise<ApiCallResult<MtfAnalysisPayload>> {
    return this.request<MtfAnalysisPayload>("/api/analysis/mtf", {
      method: "GET",
    });
  }

  // =========================================================================
  // Macro & Economic Context Endpoints (Step 9)
  // =========================================================================

  getEventRisk(): Promise<ApiCallResult<EventRiskPayload>> {
    return this.request<EventRiskPayload>("/api/context/event-risk", {
      method: "GET",
    });
  }

  getEconomicCalendar(opts?: {
    from?: string;
    to?: string;
    impact?: EconomicEventImpact;
  }): Promise<ApiCallResult<EconomicCalendarPayload>> {
    const params = new URLSearchParams();
    if (opts?.from) params.set("from", opts.from);
    if (opts?.to) params.set("to", opts.to);
    if (opts?.impact) params.set("impact", opts.impact);
    const qs = params.toString();
    return this.request<EconomicCalendarPayload>(
      qs ? `/api/context/calendar?${qs}` : "/api/context/calendar",
      { method: "GET" }
    );
  }

  getMacroContext(): Promise<ApiCallResult<MacroContextPayload>> {
    return this.request<MacroContextPayload>("/api/context/macro", {
      method: "GET",
    });
  }

  getContextStatus(): Promise<ApiCallResult<ContextStatusPayload>> {
    return this.request<ContextStatusPayload>("/api/context/status", {
      method: "GET",
    });
  }
}

export const apiClient = new AurumApiClient();
