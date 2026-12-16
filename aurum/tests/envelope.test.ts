import { describe, expect, it, vi } from "vitest";
import type { NextFunction, Request, Response } from "express";
import { SYMBOL } from "../shared/constants.ts";
import {
  fail,
  httpStatusForError,
  ok,
} from "../server/api/envelope.ts";
import { validateSymbolMiddleware } from "../server/api/middleware.ts";

describe("server/api/envelope & symbol validation", () => {
  it("builds standard ok() envelope with UTC ISO-8601 Z timestamps", () => {
    const res = ok({ ping: "pong" }, { data_status: "NOT_CONFIGURED" });
    expect(res.ok).toBe(true);
    expect(res.data).toEqual({ ping: "pong" });
    expect(res.meta.symbol).toBe(SYMBOL);
    expect(res.meta.as_of.endsWith("Z")).toBe(true);
    expect(res.meta.generated_at.endsWith("Z")).toBe(true);
    expect(Array.isArray(res.meta.notes)).toBe(true);
  });

  it("builds standard fail() envelope and maps error codes to HTTP status", () => {
    const res = fail("NOT_IMPLEMENTED", "Implemented in Step 2");
    expect(res.ok).toBe(false);
    expect(res.error).toEqual({
      code: "NOT_IMPLEMENTED",
      message: "Implemented in Step 2",
      retryable: false,
    });
    expect(res.meta.symbol).toBe(SYMBOL);

    expect(httpStatusForError("VALIDATION_ERROR")).toBe(400);
    expect(httpStatusForError("UNAUTHORIZED")).toBe(401);
    expect(httpStatusForError("NOT_FOUND")).toBe(404);
    expect(httpStatusForError("RATE_LIMITED")).toBe(429);
    expect(httpStatusForError("NOT_IMPLEMENTED")).toBe(501);
    expect(httpStatusForError("PROVIDER_ERROR")).toBe(502);
    expect(httpStatusForError("NOT_CONFIGURED")).toBe(503);
    expect(httpStatusForError("UNAVAILABLE")).toBe(503);
    expect(httpStatusForError("INTERNAL")).toBe(500);
  });

  it("allows XAU/USD or omitted symbol and rejects other symbols with HTTP 400", () => {
    const makeRes = () => {
      const json = vi.fn();
      const status = vi.fn(() => ({ json }));
      return { res: { status } as unknown as Response, status, json };
    };

    const nextValid = vi.fn() as unknown as NextFunction;
    validateSymbolMiddleware(
      { query: { symbol: "XAU/USD" }, params: {} } as unknown as Request,
      makeRes().res,
      nextValid
    );
    expect(nextValid).toHaveBeenCalledOnce();

    const nextOmitted = vi.fn() as unknown as NextFunction;
    validateSymbolMiddleware(
      { query: {}, params: {} } as unknown as Request,
      makeRes().res,
      nextOmitted
    );
    expect(nextOmitted).toHaveBeenCalledOnce();

    const { res, status, json } = makeRes();
    const nextInvalid = vi.fn() as unknown as NextFunction;
    validateSymbolMiddleware(
      { query: { symbol: "EUR/USD" }, params: {} } as unknown as Request,
      res,
      nextInvalid
    );
    expect(nextInvalid).not.toHaveBeenCalled();
    expect(status).toHaveBeenCalledWith(400);
    expect(json).toHaveBeenCalledWith(
      expect.objectContaining({
        ok: false,
        error: expect.objectContaining({
          code: "VALIDATION_ERROR",
        }),
      })
    );
  });
});
