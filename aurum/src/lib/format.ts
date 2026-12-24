export type InstrumentCode =
  | "XAU_USD"
  | "EUR_USD"
  | "GBP_JPY"
  | "USD_JPY"
  | "NAS100_USD";

export function decimalsForInstrument(inst: string): number {
  const norm = inst.replace("/", "_").toUpperCase();
  if (norm === "EUR_USD") return 5;
  if (norm === "GBP_JPY" || norm === "USD_JPY") return 3;
  if (norm === "NAS100_USD" || norm === "NAS100") return 1;
  return 2;
}

export function formatInstrumentPrice(inst: string, price: number): string {
  const dec = decimalsForInstrument(inst);
  return price.toLocaleString("en-GB", {
    minimumFractionDigits: dec,
    maximumFractionDigits: dec,
  });
}

export function friendlyMarketName(inst: string): string {
  const norm = inst.replace("/", "_").toUpperCase();
  if (norm === "XAU_USD") return "Gold";
  if (norm === "EUR_USD") return "EUR/USD";
  if (norm === "GBP_JPY") return "GBP/JPY";
  if (norm === "USD_JPY") return "USD/JPY";
  if (norm === "NAS100_USD" || norm === "NAS100") return "Nasdaq 100";
  return inst.replace("_", "/");
}

export function displayTicker(inst: string): string {
  const norm = inst.replace("/", "_").toUpperCase();
  if (norm === "NAS100_USD") return "NAS100";
  return norm.replace("_", "/");
}

export function currencySymbol(ccy: string | undefined): string {
  const u = (ccy || "GBP").toUpperCase();
  if (u === "GBP") return "£";
  if (u === "USD") return "$";
  if (u === "EUR") return "€";
  return `${u} `;
}

export function formatMoney(amount: number, ccy: string | undefined, signed = false): string {
  const sym = currencySymbol(ccy);
  const abs = Math.abs(amount).toLocaleString("en-GB", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  if (signed) {
    if (amount > 0) return `+${sym}${abs}`;
    if (amount < 0) return `-${sym}${abs}`;
    return `${sym}${abs}`;
  }
  return amount < 0 ? `-${sym}${abs}` : `${sym}${abs}`;
}

export function formatAge(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return "unknown";
  const sec = Math.floor(ms / 1000);
  if (sec < 60) return `${sec}s ago`;
  const min = Math.floor(sec / 60);
  if (min < 60) return `${min}m ago`;
  const hr = Math.floor(min / 60);
  return `${hr}h ago`;
}

export interface StrategyInfo {
  id: string;
  market: string;
  side: "Buy" | "Sell";
  title: string;
  summary: string;
  exitPlan: string;
}

export const ACTIVE_STRATEGIES: StrategyInfo[] = [
  {
    id: "GOLD_SELL_4SIG",
    market: "Gold",
    side: "Sell",
    title: "Gold sell, 4 signals agreed",
    summary: "1-hour head & shoulders, body rejection, first-touch, or engulfing at an active 4-hour zone. Paused 17:00–23:59 UTC.",
    exitPlan: "0.60% stop · Half profit + breakeven at +0.7R · Target 2.5R · Max 72h",
  },
  {
    id: "GOLD_BUY_A_ENG",
    market: "Gold",
    side: "Buy",
    title: "Gold buy, 1-hour engulfing",
    summary: "Strong bullish engulfing at 1-hour support (pullback limit) or breaking above 1-hour resistance.",
    exitPlan: "0.40% stop · Half profit + breakeven at +0.25% · Target +0.60% · Max 24h",
  },
  {
    id: "GOLD_BUY_B_REJ",
    market: "Gold",
    side: "Buy",
    title: "Gold buy, 1-hour support rejection",
    summary: "Strong body rejection or fresh first-touch rejection off active 1-hour support.",
    exitPlan: "0.40% stop · Half profit + breakeven at +0.25% · Target +0.60% · Max 24h",
  },
  {
    id: "GOLD_BUY_C_WICK",
    market: "Gold",
    side: "Buy",
    title: "Gold buy, 15-minute rejection wicks",
    summary: "Repeated downward rejection wicks at 1-hour or 4-hour support during a 4-hour uptrend.",
    exitPlan: "0.40% stop · Half profit + breakeven at +0.25% · Target +0.60% · Max 24h",
  },
  {
    id: "GOLD_BUY_D_IHS",
    market: "Gold",
    side: "Buy",
    title: "Gold buy, inverse head & shoulders",
    summary: "Confirmed 1-hour inverse head & shoulders neckline breakout during a 4-hour uptrend.",
    exitPlan: "0.60% stop · Half profit + breakeven at +0.42% · Target +1.20% · Max 48h",
  },
  {
    id: "GOLD_BUY_E_WBREAK",
    market: "Gold",
    side: "Buy",
    title: "Gold buy, W-pattern breakout (0.5× size)",
    summary: "1-hour double-bottom neckline breakout on a solid green candle during a 4-hour uptrend, traded at half normal risk.",
    exitPlan: "0.40% stop · Half profit + breakeven at +0.25% · Target +0.60% · Max 24h · 0.5× lot",
  },
  {
    id: "EURUSD_SELL_D3B",
    market: "EUR/USD",
    side: "Sell",
    title: "EUR/USD sell, 4-hour support breakdown",
    summary: "Bearish engulfing breaking active 4-hour support or breaking the 12-hour low at a 4-hour zone.",
    exitPlan: "0.25% stop · Half profit + breakeven at +1.0R · Target 2.5R · Max 72h · 1.0× lot",
  },
  {
    id: "EURUSD_SELL_H4_REJ",
    market: "EUR/USD",
    side: "Sell",
    title: "EUR/USD sell, 1-hour resistance rejection",
    summary: "1-hour first-touch or body rejection off active 4-hour resistance during a 4-hour downtrend.",
    exitPlan: "0.25% stop · Half profit + breakeven at +0.7R · Target 2.5R · Max 72h · 1.25× lot",
  },
  {
    id: "EURUSD_SELL_15M_H4RES",
    market: "EUR/USD",
    side: "Sell",
    title: "EUR/USD sell, 15-minute 4H resistance sweep",
    summary: "15-minute sweep or rejection with bearish engulfing at active 4-hour resistance in a 4-hour downtrend.",
    exitPlan: "0.25% stop · Half profit + breakeven at +0.7R · Target 2.5R · Max 72h · 1.25× lot",
  },
  {
    id: "EURUSD_SELL_15M_LON_ASIA",
    market: "EUR/USD",
    side: "Sell",
    title: "EUR/USD sell, London Asian-low breakdown",
    summary: "15-minute solid bearish engulfing breaking below the Asian session low (07:00–10:00 UTC) in a 4-hour downtrend.",
    exitPlan: "0.25% stop · Half profit + breakeven at +0.7R · Target 2.5R · Max 72h · 1.0× lot",
  },
  {
    id: "EU_BUY_1_IHS",
    market: "EUR/USD",
    side: "Buy",
    title: "EUR/USD buy, end-of-trend reversal",
    summary: "At least two prior lower lows followed by a confirmed 1-hour inverse head & shoulders breakout.",
    exitPlan: "0.25% stop · Half profit + breakeven at +0.7R · Target 2.5R · Max 72h",
  },
  {
    id: "EU_BUY_2_SWEEP_GRN",
    market: "EUR/USD",
    side: "Buy",
    title: "EUR/USD buy, major low sweep",
    summary: "Downside liquidity sweep below a major swing low after lower lows, closing green back above.",
    exitPlan: "0.25% stop · Half profit + breakeven at +0.7R · Target 2.5R · Max 72h",
  },
  {
    id: "EU_BUY_3_4PILLAR",
    market: "EUR/USD",
    side: "Buy",
    title: "EUR/USD buy, 4-pillar structure shift",
    summary: "Liquidity sweep, bullish structure shift, strong displacement candle, and demand/gap location.",
    exitPlan: "0.25% stop · Half profit + breakeven at +0.7R · Target 2.5R · Max 72h",
  },
  {
    id: "EU_BUY_4_24H_BE50",
    market: "EUR/USD",
    side: "Buy",
    title: "EUR/USD buy, 24-hour sweep pullback",
    summary: "Sweep of the 24-hour low with a solid bullish engulfing, entered on a 50% pullback limit.",
    exitPlan: "0.25% stop · Half profit + breakeven at +0.7R · Target 2.5R · Max 72h",
  },
  {
    id: "GBPJPY_BUY_W",
    market: "GBP/JPY",
    side: "Buy",
    title: "GBP/JPY buy, double bottom breakout",
    summary: "1-hour double bottom neckline break on a solid green candle with 4-hour uptrend and higher-high/higher-low structure.",
    exitPlan: "0.45% stop · Half profit + breakeven at +0.7R · Target 2.0R · Max 48h · 1.25× lot",
  },
  {
    id: "GBPJPY_BUY_SWEEP",
    market: "GBP/JPY",
    side: "Buy",
    title: "GBP/JPY buy, support sweep & reclaim",
    summary: "Wick sweep below prior 1-hour support that reclaims above, followed by next-bar breakout in a 4-hour uptrend.",
    exitPlan: "0.45% stop · Half profit + breakeven at +0.7R · Target 2.0R · Max 48h · 1.0× lot",
  },
  {
    id: "USDJPY_BUY_1_IHS",
    market: "USD/JPY",
    side: "Buy",
    title: "USD/JPY buy, end-of-trend reversal",
    summary: "At least two prior lower lows followed by a confirmed 1-hour inverse head & shoulders breakout.",
    exitPlan: "0.35% stop · Half profit + breakeven at +0.7R · Target 2.5R · Max 72h",
  },
  {
    id: "USDJPY_BUY_3_4PILLAR",
    market: "USD/JPY",
    side: "Buy",
    title: "USD/JPY buy, 4-pillar structure shift",
    summary: "Liquidity sweep, bullish structure shift, strong displacement candle, and demand/gap location.",
    exitPlan: "0.35% stop · Half profit + breakeven at +0.7R · Target 2.5R · Max 72h",
  },
  {
    id: "USDJPY_BUY_4_24H_BE50",
    market: "USD/JPY",
    side: "Buy",
    title: "USD/JPY buy, 24-hour sweep pullback",
    summary: "Sweep of the 24-hour low with a solid bullish engulfing, entered on a 50% pullback limit.",
    exitPlan: "0.35% stop · Half profit + breakeven at +0.7R · Target 2.5R · Max 72h",
  },
  {
    id: "NAS100_SELL_D3B",
    market: "Nasdaq 100",
    side: "Sell",
    title: "Nasdaq 100 sell, 4-hour breakdown",
    summary: "Bearish engulfing breaking active 4-hour support or 12-hour low at a 4-hour zone. Paused 17:00–23:59 UTC.",
    exitPlan: "0.60% stop · Half profit + breakeven at +0.7R · Target 2.5R · Max 72h · 1.0× lot",
  },
  {
    id: "NAS100_SELL_MTOP",
    market: "Nasdaq 100",
    side: "Sell",
    title: "Nasdaq 100 sell, double top (M) breakdown",
    summary: "1-hour double top neckline breakdown on a solid red close during a 4-hour downtrend. Paused 17:00–23:59 UTC.",
    exitPlan: "0.60% stop · Half profit + breakeven at +0.7R · Target 2.5R · Max 72h · 1.25× lot",
  },
  {
    id: "NAS100_SELL_RWEDGE",
    market: "Nasdaq 100",
    side: "Sell",
    title: "Nasdaq 100 sell, rising wedge breakdown",
    summary: "Converging higher highs and higher lows broken downward during a 4-hour downtrend. Paused 17:00–23:59 UTC.",
    exitPlan: "0.60% stop · Half profit + breakeven at +0.7R · Target 2.5R · Max 72h · 1.0× lot",
  },
  {
    id: "NAS100_BUY_FLOOR",
    market: "Nasdaq 100",
    side: "Buy",
    title: "Nasdaq 100 buy, multi-touch floor bounce",
    summary: "2+ consecutive touches holding a 1-hour support floor followed by a strong green or engulfing bounce during a 4-hour uptrend.",
    exitPlan: "0.60% stop · Half profit + breakeven at +0.42% · Target +1.20% · Max 48h · 1.0× lot",
  },
  {
    id: "NAS100_BUY_4H_BE",
    market: "Nasdaq 100",
    side: "Buy",
    title: "Nasdaq 100 buy, 4-hour support engulfing retest",
    summary: "1-hour bullish engulfing at an active 4-hour support zone, entered on a 35% pullback limit.",
    exitPlan: "0.60% stop · Half profit + breakeven at +0.42% · Target +1.20% · Max 48h · 1.25× lot",
  },
  {
    id: "NAS100_BUY_ASC_TRI",
    market: "Nasdaq 100",
    side: "Buy",
    title: "Nasdaq 100 buy, ascending triangle breakout",
    summary: "Flat 1-hour resistance with progressively higher lows broken by a solid green close.",
    exitPlan: "0.60% stop · Half profit + breakeven at +0.42% · Target +1.20% · Max 48h · 1.25× lot",
  },
  {
    id: "NAS100_BUY_WEDGE",
    market: "Nasdaq 100",
    side: "Buy",
    title: "Nasdaq 100 buy, falling wedge breakout",
    summary: "Converging lower highs and lower lows broken upward during a 4-hour uptrend.",
    exitPlan: "0.60% stop · Half profit + breakeven at +0.42% · Target +1.20% · Max 48h · 1.25× lot",
  },
  {
    id: "NAS100_BUY_IHS",
    market: "Nasdaq 100",
    side: "Buy",
    title: "Nasdaq 100 buy, inverse head & shoulders",
    summary: "Confirmed 1-hour inverse head & shoulders neckline breakout.",
    exitPlan: "0.60% stop · Half profit + breakeven at +0.42% · Target +1.20% · Max 48h · 0.75× lot",
  },
];

const STRATEGY_MAP = new Map(ACTIVE_STRATEGIES.map((s) => [s.id, s.title]));

export function friendlyStrategyName(rawId: string): string {
  return STRATEGY_MAP.get(rawId) ?? rawId.replace(/_/g, " ");
}
