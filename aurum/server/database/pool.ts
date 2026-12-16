import { Pool, type PoolConfig } from "pg";
import type { AppConfig } from "../config/env.ts";
import type { Logger } from "../config/logger.ts";

function shouldEnableSsl(
  databaseUrl: string,
  sslMode: AppConfig["DATABASE_SSL"]
): boolean {
  if (sslMode === "false" || sslMode === "disable") return false;
  if (sslMode === "true" || sslMode === "require") return true;

  try {
    const parsed = new URL(databaseUrl);
    const urlSslMode = parsed.searchParams.get("sslmode")?.toLowerCase();
    if (urlSslMode === "disable") return false;
    if (
      urlSslMode === "require" ||
      urlSslMode === "verify-ca" ||
      urlSslMode === "verify-full"
    ) {
      return true;
    }
    const host = parsed.hostname.toLowerCase();
    const isLocal =
      host === "localhost" || host === "127.0.0.1" || host === "::1";
    return !isLocal;
  } catch {
    return false;
  }
}

export function buildPoolConfig(config: AppConfig): PoolConfig | null {
  if (!config.DATABASE_URL) {
    return null;
  }

  const useSsl = shouldEnableSsl(config.DATABASE_URL, config.DATABASE_SSL);

  return {
    connectionString: config.DATABASE_URL,
    max: 5,
    statement_timeout: 10_000,
    query_timeout: 10_000,
    connectionTimeoutMillis: 5_000,
    idleTimeoutMillis: 30_000,
    allowExitOnIdle: true,
    // Compatible with Supabase Supavisor transaction pooler & Neon pooled endpoints
    ssl: useSsl ? { rejectUnauthorized: false } : false,
  };
}

export function createDatabasePool(
  config: AppConfig,
  logger: Logger
): Pool | null {
  const poolConfig = buildPoolConfig(config);
  if (!poolConfig) {
    return null;
  }

  const pool = new Pool(poolConfig);

  pool.on("error", (err) => {
    logger.error("Unexpected idle PostgreSQL client error", {
      error: err.message,
    });
  });

  return pool;
}
