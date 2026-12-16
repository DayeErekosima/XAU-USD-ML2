import { describe, expect, it } from "vitest";
import {
  buildConfigStatus,
  loadConfig,
} from "../server/config/env.ts";
import {
  createLogger,
  redactString,
  redactValue,
} from "../server/config/logger.ts";

describe("server/config — Zod env loading & secret redaction", () => {
  it("loads safe defaults when all optional secrets are missing", () => {
    const { config, warnings } = loadConfig({});
    expect(warnings).toEqual([]);
    expect(config.PORT).toBe(8080);
    expect(config.NODE_ENV).toBe("development");
    expect(config.MARKET_DATA_PROVIDER).toBe("oanda");
    expect(config.MARKET_DATA_FALLBACK_PROVIDER).toBe("twelvedata");
    expect(config.OANDA_ENV).toBe("practice");
    expect(config.DATABASE_URL).toBeUndefined();

    const status = buildConfigStatus(config);
    expect(status).toEqual({
      activeProvider: "oanda",
      fallbackProvider: "twelvedata",
      oandaEnv: "practice",
      oanda: false,
      twelveData: false,
      database: false,
      gemini: false,
      adminToken: false,
      mlService: false,
      finnhub: false,
      fred: false,
    });
    expect(config.ML_SERVICE_URL).toBe("http://localhost:8001");
    expect(config.EVENT_RISK_BEFORE_MIN).toBe(30);
    expect(config.EVENT_RISK_AFTER_MIN).toBe(30);
  });

  it("requires both OANDA_API_TOKEN and OANDA_ACCOUNT_ID for oanda=true", () => {
    const partial = loadConfig({ OANDA_API_TOKEN: "tok-only" }).config;
    expect(buildConfigStatus(partial).oanda).toBe(false);

    const complete = loadConfig({
      OANDA_API_TOKEN: "tok-1234",
      OANDA_ACCOUNT_ID: "101-001-12345",
      OANDA_ENV: "live",
    }).config;
    const status = buildConfigStatus(complete);
    expect(status.oanda).toBe(true);
    expect(status.oandaEnv).toBe("live");
    expect(status.activeProvider).toBe("oanda");
  });

  it("selects twelvedata as activeProvider when OANDA is unconfigured and fallback is configured", () => {
    const { config } = loadConfig({
      TWELVE_DATA_API_KEY: "td-test-key",
    });
    const status = buildConfigStatus(config);
    expect(status.oanda).toBe(false);
    expect(status.twelveData).toBe(true);
    expect(status.activeProvider).toBe("twelvedata");
  });

  it("falls back safely with warnings on invalid enum or port values", () => {
    const { config, warnings } = loadConfig({
      MARKET_DATA_PROVIDER: "invalid_provider",
      OANDA_ENV: "staging",
      PORT: "99999",
    });
    expect(config.MARKET_DATA_PROVIDER).toBe("oanda");
    expect(config.OANDA_ENV).toBe("practice");
    expect(config.PORT).toBe(8080);
    expect(warnings.length).toBe(3);
  });

  it("redacts configured secrets, postgres passwords, ML/Finnhub/FRED tokens, and Bearer tokens from logs", () => {
    const { config } = loadConfig({
      OANDA_API_TOKEN: "oanda-secret-998877",
      ADMIN_TOKEN: "admin-super-secret",
      ML_SERVICE_TOKEN: "ml-service-secret-555",
      FINNHUB_API_KEY: "finnhub-secret-666",
      FRED_API_KEY: "fred-secret-777",
      DATABASE_URL: "postgresql://aurum:s3cr3tP4ss@db.example.com:5432/aurum",
    });

    const status = buildConfigStatus(config);
    expect(status.mlService).toBe(true);
    expect(status.finnhub).toBe(true);
    expect(status.fred).toBe(true);

    const lines: string[] = [];
    const logger = createLogger(config, {
      info: (l) => lines.push(l),
      warn: (l) => lines.push(l),
      error: (l) => lines.push(l),
    });

    logger.error(
      "Failed with token oanda-secret-998877, ml-service-secret-555, finnhub-secret-666, fred-secret-777 and Bearer abc123.def456 on postgresql://aurum:s3cr3tP4ss@db.example.com:5432/aurum",
      {
        admin_token: "admin-super-secret",
        nested: { note: "saw s3cr3tP4ss" },
      }
    );

    expect(lines).toHaveLength(1);
    const output = lines[0] ?? "";
    expect(output).not.toContain("oanda-secret-998877");
    expect(output).not.toContain("admin-super-secret");
    expect(output).not.toContain("ml-service-secret-555");
    expect(output).not.toContain("finnhub-secret-666");
    expect(output).not.toContain("fred-secret-777");
    expect(output).not.toContain("s3cr3tP4ss");
    expect(output).not.toContain("abc123.def456");
    expect(output).toContain("[REDACTED]");

    expect(redactString("Bearer xyz987", [])).toBe("Bearer [REDACTED]");
    expect(
      redactValue({ api_key: "visible-not-allowed", ok: true }, [])
    ).toEqual({
      api_key: "[REDACTED]",
      ok: true,
    });
  });
});
