import crypto from "node:crypto";
import type { NextFunction, Request, RequestHandler, Response } from "express";
import { SYMBOL } from "../../shared/constants.ts";
import type { AppConfig } from "../config/env.ts";
import type { Logger } from "../config/logger.ts";
import { fail, httpStatusForError } from "./envelope.ts";

/**
 * Constant-time token comparison using SHA-256 digests so token lengths
 * and byte differences are never leaked via timing side channels.
 */
export function timingSafeTokenEqual(
  provided: string,
  expected: string
): boolean {
  const providedDigest = crypto.createHash("sha256").update(provided).digest();
  const expectedDigest = crypto.createHash("sha256").update(expected).digest();
  return crypto.timingSafeEqual(providedDigest, expectedDigest);
}

export function createAdminAuthMiddleware(config: AppConfig): RequestHandler {
  return (req: Request, res: Response, next: NextFunction) => {
    if (!config.ADMIN_TOKEN) {
      res
        .status(httpStatusForError("NOT_CONFIGURED"))
        .json(
          fail(
            "NOT_CONFIGURED",
            "ADMIN_TOKEN is not configured on the gateway server.",
            {
              retryable: false,
              meta: {
                data_status: "NOT_CONFIGURED",
                source: "gateway",
                notes: ["Set ADMIN_TOKEN in server environment secrets."],
              },
            }
          )
        );
      return;
    }

    const headerVal = req.header("x-admin-token")?.trim();
    if (!headerVal || !timingSafeTokenEqual(headerVal, config.ADMIN_TOKEN)) {
      res
        .status(httpStatusForError("UNAUTHORIZED"))
        .json(
          fail("UNAUTHORIZED", "Valid X-Admin-Token header is required.", {
            retryable: false,
            meta: {
              data_status: "NOT_CONFIGURED",
              source: "gateway",
            },
          })
        );
      return;
    }

    next();
  };
}

export function createCronAuthMiddleware(config: AppConfig): RequestHandler {
  return (req: Request, res: Response, next: NextFunction) => {
    if (!config.INTERNAL_CRON_SECRET) {
      res
        .status(httpStatusForError("NOT_CONFIGURED"))
        .json(
          fail(
            "NOT_CONFIGURED",
            "INTERNAL_CRON_SECRET is not configured on the gateway server.",
            {
              retryable: false,
              meta: {
                data_status: "NOT_CONFIGURED",
                source: "gateway",
                notes: [
                  "Set INTERNAL_CRON_SECRET in server environment secrets.",
                ],
              },
            }
          )
        );
      return;
    }

    const headerVal = req.header("x-cron-secret")?.trim();
    if (
      !headerVal ||
      !timingSafeTokenEqual(headerVal, config.INTERNAL_CRON_SECRET)
    ) {
      res
        .status(httpStatusForError("UNAUTHORIZED"))
        .json(
          fail("UNAUTHORIZED", "Valid X-Cron-Secret header is required.", {
            retryable: false,
            meta: {
              data_status: "NOT_CONFIGURED",
              source: "gateway",
            },
          })
        );
      return;
    }

    next();
  };
}

/**
 * Enforces the AURUM XAU/USD-only invariant. Any explicit symbol query or path
 * parameter other than "XAU/USD" is rejected with HTTP 400 VALIDATION_ERROR.
 */
export function validateSymbolMiddleware(
  req: Request,
  res: Response,
  next: NextFunction
): void {
  const querySymbol =
    typeof req.query.symbol === "string" ? req.query.symbol.trim() : undefined;
  const paramSymbol =
    typeof req.params.symbol === "string"
      ? req.params.symbol.trim()
      : undefined;

  const requestedSymbol = querySymbol ?? paramSymbol;
  if (requestedSymbol !== undefined && requestedSymbol !== SYMBOL) {
    res
      .status(httpStatusForError("VALIDATION_ERROR"))
      .json(
        fail(
          "VALIDATION_ERROR",
          `Unsupported symbol "${requestedSymbol}". AURUM supports "${SYMBOL}" exclusively.`,
          {
            retryable: false,
            meta: {
              data_status: "NOT_CONFIGURED",
              source: "gateway",
            },
          }
        )
      );
    return;
  }

  next();
}

export function apiNotFoundMiddleware(req: Request, res: Response): void {
  res
    .status(httpStatusForError("NOT_FOUND"))
    .json(
      fail("NOT_FOUND", `Route not found: ${req.method} ${req.originalUrl}`, {
        retryable: false,
        meta: {
          data_status: "NOT_CONFIGURED",
          source: "gateway",
        },
      })
    );
}

export function createErrorMiddleware(logger: Logger) {
  return (
    err: unknown,
    req: Request,
    res: Response,
    _next: NextFunction
  ): void => {
    const rawMessage =
      err instanceof Error ? err.message : "Unexpected internal server error";
    const safeMessage = logger.redact(rawMessage);

    logger.error("Unhandled gateway API error", {
      method: req.method,
      path: req.path,
      error: safeMessage,
    });

    if (res.headersSent) {
      return;
    }

    res
      .status(httpStatusForError("INTERNAL"))
      .json(
        fail("INTERNAL", "An internal gateway error occurred.", {
          retryable: false,
          meta: {
            data_status: "UNAVAILABLE",
            source: "gateway",
          },
        })
      );
  };
}
