import fs from "node:fs";
import path from "node:path";
import type { Pool, PoolClient } from "pg";
import type { Logger } from "../config/logger.ts";

/** Fixed 64-bit PostgreSQL advisory lock key dedicated to AURUM gateway migrations. */
export const GATEWAY_MIGRATION_LOCK_KEY = 710_420_001;

export interface MigrationFile {
  version: string;
  filename: string;
  fullPath: string;
}

export interface MigrationRunResult {
  applied: string[];
  alreadyApplied: string[];
  total: number;
}

/**
 * Discovers `.sql` migration files in strict lexical order.
 * Validates filenames so no path traversal or non-SQL artifacts can be loaded.
 */
export function discoverMigrationFiles(migrationsDir: string): MigrationFile[] {
  const resolvedDir = path.resolve(migrationsDir);
  if (!fs.existsSync(resolvedDir)) {
    return [];
  }

  const entries = fs
    .readdirSync(resolvedDir, { withFileTypes: true })
    .filter((entry) => entry.isFile() && entry.name.endsWith(".sql"))
    .map((entry) => entry.name)
    .sort((a, b) => a.localeCompare(b, "en"));

  return entries.map((filename) => {
    const fullPath = path.resolve(resolvedDir, filename);
    if (!fullPath.startsWith(resolvedDir + path.sep)) {
      throw new Error(`Unsafe migration path detected: ${filename}`);
    }
    const version = filename.replace(/\.sql$/i, "");
    return { version, filename, fullPath };
  });
}

async function ensureMigrationsTable(client: PoolClient): Promise<void> {
  await client.query(`
    CREATE TABLE IF NOT EXISTS schema_migrations_gateway (
      version text PRIMARY KEY,
      applied_at timestamptz NOT NULL DEFAULT now()
    );
  `);
  await client.query(`
    ALTER TABLE schema_migrations_gateway ENABLE ROW LEVEL SECURITY;
  `);
}

export async function getAppliedMigrations(pool: Pool): Promise<string[]> {
  const existsRes = await pool.query<{ exists: boolean }>(`
    SELECT EXISTS (
      SELECT 1
      FROM information_schema.tables
      WHERE table_schema = 'public'
        AND table_name = 'schema_migrations_gateway'
    ) AS exists;
  `);

  if (!existsRes.rows[0]?.exists) {
    return [];
  }

  const res = await pool.query<{ version: string }>(`
    SELECT version
    FROM schema_migrations_gateway
    ORDER BY version ASC;
  `);
  return res.rows.map((row) => row.version);
}

/**
 * Applies gateway SQL migrations in strict lexical order under a PostgreSQL
 * advisory lock so concurrent replicas cannot race during startup.
 */
export async function runGatewayMigrations(
  pool: Pool,
  migrationsDir: string,
  logger?: Logger
): Promise<MigrationRunResult> {
  const files = discoverMigrationFiles(migrationsDir);
  const client = await pool.connect();

  const applied: string[] = [];
  const alreadyApplied: string[] = [];

  try {
    await client.query("SELECT pg_advisory_lock($1)", [
      GATEWAY_MIGRATION_LOCK_KEY,
    ]);

    await ensureMigrationsTable(client);

    const existingRes = await client.query<{ version: string }>(
      "SELECT version FROM schema_migrations_gateway ORDER BY version ASC"
    );
    const existingSet = new Set(existingRes.rows.map((r) => r.version));

    for (const file of files) {
      if (existingSet.has(file.version)) {
        alreadyApplied.push(file.version);
        continue;
      }

      const sql = fs.readFileSync(file.fullPath, "utf8");
      await client.query("BEGIN");
      try {
        await client.query(sql);
        await client.query(
          "INSERT INTO schema_migrations_gateway (version) VALUES ($1)",
          [file.version]
        );
        await client.query("COMMIT");
        applied.push(file.version);
        logger?.info("Applied gateway migration", { version: file.version });
      } catch (err) {
        await client.query("ROLLBACK");
        throw err;
      }
    }

    return {
      applied,
      alreadyApplied,
      total: files.length,
    };
  } finally {
    try {
      await client.query("SELECT pg_advisory_unlock($1)", [
        GATEWAY_MIGRATION_LOCK_KEY,
      ]);
    } catch {
      // Connection may already be closed; PostgreSQL releases session locks automatically.
    }
    client.release();
  }
}
