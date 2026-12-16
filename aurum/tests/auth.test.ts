import { describe, expect, it, vi } from "vitest";
import type { NextFunction, Request, Response } from "express";
import { loadConfig } from "../server/config/env.ts";
import {
  createAdminAuthMiddleware,
  createCronAuthMiddleware,
  timingSafeTokenEqual,
} from "../server/api/middleware.ts";

function makeReq(headers: Record<string, string | undefined>): Request {
  const lowered = Object.fromEntries(
    Object.entries(headers).map(([k, v]) => [k.toLowerCase(), v])
  );
  return {
    header: (name: string) => lowered[name.toLowerCase()],
  } as unknown as Request;
}

function makeRes() {
  const json = vi.fn();
  const status = vi.fn(() => ({ json }));
  return { res: { status } as unknown as Response, status, json };
}

describe("server/api/middleware — X-Admin-Token & X-Cron-Secret auth", () => {
  it("compares tokens in constant time", () => {
    expect(timingSafeTokenEqual("secret-token", "secret-token")).toBe(true);
    expect(timingSafeTokenEqual("secret-token", "secret-tokeN")).toBe(false);
    expect(timingSafeTokenEqual("short", "much-longer-token")).toBe(false);
  });

  it("returns 503 NOT_CONFIGURED when ADMIN_TOKEN is unset", () => {
    const { config } = loadConfig({});
    const mw = createAdminAuthMiddleware(config);
    const { res, status, json } = makeRes();
    const next = vi.fn() as unknown as NextFunction;

    mw(makeReq({ "X-Admin-Token": "anything" }), res, next);
    expect(next).not.toHaveBeenCalled();
    expect(status).toHaveBeenCalledWith(503);
    expect(json).toHaveBeenCalledWith(
      expect.objectContaining({
        ok: false,
        error: expect.objectContaining({ code: "NOT_CONFIGURED" }),
      })
    );
  });

  it("rejects missing or invalid X-Admin-Token with 401 and allows valid token", () => {
    const { config } = loadConfig({ ADMIN_TOKEN: "aurum-admin-test-123" });
    const mw = createAdminAuthMiddleware(config);

    // Missing header
    const r1 = makeRes();
    const next1 = vi.fn() as unknown as NextFunction;
    mw(makeReq({}), r1.res, next1);
    expect(next1).not.toHaveBeenCalled();
    expect(r1.status).toHaveBeenCalledWith(401);

    // Wrong header
    const r2 = makeRes();
    const next2 = vi.fn() as unknown as NextFunction;
    mw(makeReq({ "X-Admin-Token": "wrong-token" }), r2.res, next2);
    expect(next2).not.toHaveBeenCalled();
    expect(r2.status).toHaveBeenCalledWith(401);

    // Matching header
    const r3 = makeRes();
    const next3 = vi.fn() as unknown as NextFunction;
    mw(makeReq({ "X-Admin-Token": "aurum-admin-test-123" }), r3.res, next3);
    expect(next3).toHaveBeenCalledOnce();
    expect(r3.status).not.toHaveBeenCalled();
  });

  it("enforces X-Cron-Secret using INTERNAL_CRON_SECRET", () => {
    const unsetCfg = loadConfig({}).config;
    const unsetMw = createCronAuthMiddleware(unsetCfg);
    const rUnset = makeRes();
    unsetMw(makeReq({}), rUnset.res, vi.fn() as unknown as NextFunction);
    expect(rUnset.status).toHaveBeenCalledWith(503);

    const setCfg = loadConfig({ INTERNAL_CRON_SECRET: "cron-secret-456" }).config;
    const setMw = createCronAuthMiddleware(setCfg);

    const rBad = makeRes();
    const nextBad = vi.fn() as unknown as NextFunction;
    setMw(makeReq({ "X-Cron-Secret": "nope" }), rBad.res, nextBad);
    expect(nextBad).not.toHaveBeenCalled();
    expect(rBad.status).toHaveBeenCalledWith(401);

    const rGood = makeRes();
    const nextGood = vi.fn() as unknown as NextFunction;
    setMw(makeReq({ "X-Cron-Secret": "cron-secret-456" }), rGood.res, nextGood);
    expect(nextGood).toHaveBeenCalledOnce();
  });
});
