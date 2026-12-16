import "dotenv/config";
import { buildConfigStatus, loadConfig, type AppConfig } from "./env.ts";
import { createLogger, type Logger } from "./logger.ts";
import type { ConfigStatus } from "../../shared/contracts.ts";

export {
  buildConfigStatus,
  extractSecretValues,
  getEffectivePollSeconds,
  getEffectiveStaleAfterSeconds,
  loadConfig,
  type AppConfig,
} from "./env.ts";
export {
  createLogger,
  redactString,
  redactValue,
  type Logger,
} from "./logger.ts";

const loaded = loadConfig(process.env);

export const config: AppConfig = loaded.config;
export const configWarnings: readonly string[] = loaded.warnings;
export const configStatus: ConfigStatus = buildConfigStatus(config);
export const logger: Logger = createLogger(config);
