import type { AppConfig } from "./env.ts";
import { extractSecretValues } from "./env.ts";

const REDACTED = "[REDACTED]";

const SENSITIVE_KEY_PATTERN =
  /(token|secret|password|passwd|api[_-]?key|authorization|cookie|database_url|connectionstring)/i;

const GENERIC_PATTERNS: Array<{ regex: RegExp; replace: string }> = [
  // postgres://user:password@host -> postgres://user:[REDACTED]@host
  {
    regex: /(postgres(?:ql)?:\/\/[^:\s/]+:)([^@\s]+)(@)/gi,
    replace: `$1${REDACTED}$3`,
  },
  // Bearer tokens
  {
    regex: /(Bearer\s+)[A-Za-z0-9._\-~+/]+=*/gi,
    replace: `$1${REDACTED}`,
  },
  // Common key=value secret strings
  {
    regex:
      /((?:api[_-]?key|token|secret|password|admin_token|cron_secret)\s*[:=]\s*["']?)([^\s"',;}{]+)/gi,
    replace: `$1${REDACTED}`,
  },
];

function escapeRegExp(literal: string): string {
  return literal.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function redactString(input: string, secrets: readonly string[]): string {
  let output = input;

  for (const secret of secrets) {
    if (secret && secret.length >= 2) {
      output = output.replace(new RegExp(escapeRegExp(secret), "g"), REDACTED);
    }
  }

  for (const { regex, replace } of GENERIC_PATTERNS) {
    output = output.replace(regex, replace);
  }

  return output;
}

export function redactValue(
  value: unknown,
  secrets: readonly string[],
  seen = new WeakSet<object>()
): unknown {
  if (typeof value === "string") {
    return redactString(value, secrets);
  }
  if (value === null || value === undefined || typeof value !== "object") {
    return value;
  }
  if (value instanceof Error) {
    return {
      name: value.name,
      message: redactString(value.message, secrets),
    };
  }
  if (seen.has(value)) {
    return "[Circular]";
  }
  seen.add(value);

  if (Array.isArray(value)) {
    return value.map((item) => redactValue(item, secrets, seen));
  }

  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
    if (SENSITIVE_KEY_PATTERN.test(k)) {
      out[k] = REDACTED;
    } else {
      out[k] = redactValue(v, secrets, seen);
    }
  }
  return out;
}

export interface Logger {
  info(message: string, meta?: Record<string, unknown>): void;
  warn(message: string, meta?: Record<string, unknown>): void;
  error(message: string, meta?: Record<string, unknown>): void;
  redact(input: string): string;
}

export function createLogger(
  config: AppConfig,
  sink: {
    info: (line: string) => void;
    warn: (line: string) => void;
    error: (line: string) => void;
  } = {
    info: (line) => console.log(line),
    warn: (line) => console.warn(line),
    error: (line) => console.error(line),
  }
): Logger {
  const secrets = extractSecretValues(config);

  const emit = (
    level: "info" | "warn" | "error",
    message: string,
    meta?: Record<string, unknown>
  ) => {
    const entry: Record<string, unknown> = {
      ts: new Date().toISOString(),
      level,
      service: "aurum-gateway",
      msg: redactString(message, secrets),
    };
    if (meta && Object.keys(meta).length > 0) {
      entry.meta = redactValue(meta, secrets);
    }
    sink[level](JSON.stringify(entry));
  };

  return {
    info: (msg, meta) => emit("info", msg, meta),
    warn: (msg, meta) => emit("warn", msg, meta),
    error: (msg, meta) => emit("error", msg, meta),
    redact: (input) => redactString(input, secrets),
  };
}
