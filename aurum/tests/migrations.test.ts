import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { discoverMigrationFiles } from "../server/database/migrations.ts";

describe("server/database/migrations — lexical ordering & 001_market_core.sql", () => {
  it("discovers .sql migrations in strict lexical order and ignores non-SQL files", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "aurum-mig-test-"));
    try {
      fs.writeFileSync(path.join(tmpDir, "010_later.sql"), "-- 10");
      fs.writeFileSync(path.join(tmpDir, "002_second.sql"), "-- 2");
      fs.writeFileSync(path.join(tmpDir, "001_first.sql"), "-- 1");
      fs.writeFileSync(path.join(tmpDir, "README.md"), "# ignore");

      const files = discoverMigrationFiles(tmpDir);
      expect(files.map((f) => f.version)).toEqual([
        "001_first",
        "002_second",
        "010_later",
      ]);
      expect(files.map((f) => f.filename)).toEqual([
        "001_first.sql",
        "002_second.sql",
        "010_later.sql",
      ]);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("ships 001_market_core.sql with all 5 core tables, integrity constraints, and RLS", () => {
    const migrationsDir = path.resolve(process.cwd(), "migrations", "gateway");
    const files = discoverMigrationFiles(migrationsDir);
    expect(files.length).toBeGreaterThanOrEqual(1);
    expect(files[0]?.version).toBe("001_market_core");

    const sql = fs.readFileSync(files[0]!.fullPath, "utf8");
    for (const table of [
      "market_candles",
      "market_snapshot",
      "ingestion_runs",
      "data_quality_events",
      "provider_usage",
    ]) {
      expect(sql).toContain(`CREATE TABLE IF NOT EXISTS ${table}`);
      expect(sql).toContain(`ALTER TABLE ${table} ENABLE ROW LEVEL SECURITY`);
    }

    expect(sql).toContain("CONSTRAINT uq_candle");
    expect(sql).toContain("CONSTRAINT ck_positive");
    expect(sql).toContain("CONSTRAINT ck_high");
    expect(sql).toContain("CONSTRAINT ck_low");
    expect(sql).toContain("CONSTRAINT ck_aligned");
    expect(sql).toContain("WHERE event_type = 'MISSING_CANDLE' AND resolved_at IS NULL");
  });
});
