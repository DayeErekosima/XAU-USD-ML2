/**
 * TEST FIXTURE ONLY — NEVER IMPORT IN RUNTIME CODE.
 * Recorded OANDA v20 XAU_USD `price=MBA` candles and pricing responses for unit testing.
 */

import type {
  OandaCandlesResponse,
  OandaPricingResponse,
} from "../../server/market_data/oanda.ts";

export const OANDA_M15_CANDLES_FIXTURE: OandaCandlesResponse = {
  instrument: "XAU_USD",
  granularity: "M15",
  candles: [
    {
      complete: true,
      volume: 1420,
      time: "2025-01-06T12:00:00.000000000Z",
      mid: { o: "2640.500", h: "2644.800", l: "2639.200", c: "2643.100" },
      bid: { o: "2640.350", h: "2644.650", l: "2639.050", c: "2642.950" },
      ask: { o: "2640.650", h: "2644.950", l: "2639.350", c: "2643.250" },
    },
    {
      complete: true,
      volume: 1185,
      time: "2025-01-06T12:15:00.000000000Z",
      mid: { o: "2643.100", h: "2646.000", l: "2642.400", c: "2645.500" },
      bid: { o: "2642.960", h: "2645.860", l: "2642.260", c: "2645.360" },
      ask: { o: "2643.240", h: "2646.140", l: "2642.540", c: "2645.640" },
    },
    {
      complete: false,
      volume: 312,
      time: "2025-01-06T12:30:00.000000000Z",
      mid: { o: "2645.500", h: "2646.200", l: "2644.900", c: "2645.800" },
      bid: { o: "2645.350", h: "2646.050", l: "2644.750", c: "2645.650" },
      ask: { o: "2645.650", h: "2646.350", l: "2645.050", c: "2645.950" },
    },
  ],
};

export const OANDA_PRICING_FIXTURE: OandaPricingResponse = {
  time: "2025-01-06T12:34:12.500000000Z",
  prices: [
    {
      instrument: "XAU_USD",
      time: "2025-01-06T12:34:12.125000000Z",
      status: "tradeable",
      closeoutBid: "2645.620",
      closeoutAsk: "2645.920",
      bids: [{ price: "2645.620", liquidity: 500 }],
      asks: [{ price: "2645.920", liquidity: 500 }],
    },
  ],
};
