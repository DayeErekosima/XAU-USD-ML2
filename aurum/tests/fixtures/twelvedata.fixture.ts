/**
 * TEST FIXTURE ONLY — NEVER IMPORT IN RUNTIME CODE.
 * Recorded Twelve Data XAU/USD responses (including HTTP 200 JSON error body) for unit testing.
 */

import type {
  TwelveDataPriceResponse,
  TwelveDataSeriesResponse,
} from "../../server/market_data/twelvedata.ts";

export const TWELVE_DATA_M15_SERIES_FIXTURE: TwelveDataSeriesResponse = {
  status: "ok",
  meta: {
    symbol: "XAU/USD",
    interval: "15min",
    exchange_timezone: "UTC",
  },
  values: [
    {
      datetime: "2025-01-06 12:00:00",
      open: "2640.50",
      high: "2644.80",
      low: "2639.20",
      close: "2643.10",
    },
    {
      datetime: "2025-01-06 12:15:00",
      open: "2643.10",
      high: "2646.00",
      low: "2642.40",
      close: "2645.50",
    },
    {
      datetime: "2025-01-06 12:30:00",
      open: "2645.50",
      high: "2646.20",
      low: "2644.90",
      close: "2645.80",
    },
  ],
};

export const TWELVE_DATA_PRICE_FIXTURE: TwelveDataPriceResponse = {
  price: "2645.77",
  timestamp: 1736166852,
};

export const TWELVE_DATA_HTTP200_ERROR_FIXTURE: TwelveDataSeriesResponse = {
  status: "error",
  code: 429,
  message:
    "You have run out of API credits for the current minute. 8 API credits were used, with the current limit being 8.",
};
