const FIFTEEN_MIN_SEC = 15 * 60;
const ONE_HOUR_SEC = 60 * 60;

export interface DualCountdownState {
  marketOpen: boolean;
  remaining15mSec: number;
  progress15m: number; // 0..1 elapsed fraction
  formatted15m: string;
  next15mCloseIso: string;
  remaining1hSec: number;
  progress1h: number; // 0..1 elapsed fraction
  formatted1h: string;
  next1hCloseIso: string;
  remainingNextOpenSec: number | null;
  formattedNextOpen: string | null;
}

export function formatMmSs(totalSeconds: number): string {
  const safe = Math.max(0, Math.floor(totalSeconds));
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

export function formatDurationHms(totalSeconds: number): string {
  const safe = Math.max(0, Math.floor(totalSeconds));
  const days = Math.floor(safe / 86_400);
  const hours = Math.floor((safe % 86_400) / 3_600);
  const mins = Math.floor((safe % 3_600) / 60);
  const secs = safe % 60;
  const hms = `${String(hours).padStart(2, "0")}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  return days > 0 ? `${days}d ${hms}` : hms;
}

/**
 * Pure, server-clock-corrected dual countdown computation for XAU/USD
 * 15-Minute (:00/:15/:30/:45) and 1-Hour (:00) UTC candle closes,
 * plus next market open countdown when the gold market is closed.
 */
export function computeCountdownState(
  serverNowMs: number,
  marketOpen: boolean,
  nextOpenIso: string | null
): DualCountdownState {
  const nowSec = Math.floor(serverNowMs / 1000);

  const elapsed15m = ((nowSec % FIFTEEN_MIN_SEC) + FIFTEEN_MIN_SEC) % FIFTEEN_MIN_SEC;
  const remaining15mSec = FIFTEEN_MIN_SEC - elapsed15m;
  const next15mCloseMs = (nowSec + remaining15mSec) * 1000;

  const elapsed1h = ((nowSec % ONE_HOUR_SEC) + ONE_HOUR_SEC) % ONE_HOUR_SEC;
  const remaining1hSec = ONE_HOUR_SEC - elapsed1h;
  const next1hCloseMs = (nowSec + remaining1hSec) * 1000;

  let remainingNextOpenSec: number | null = null;
  let formattedNextOpen: string | null = null;
  if (!marketOpen && nextOpenIso) {
    const openMs = new Date(nextOpenIso).getTime();
    if (!Number.isNaN(openMs)) {
      remainingNextOpenSec = Math.max(0, Math.ceil((openMs - serverNowMs) / 1000));
      formattedNextOpen = formatDurationHms(remainingNextOpenSec);
    }
  }

  return {
    marketOpen,
    remaining15mSec,
    progress15m: Math.min(1, Math.max(0, elapsed15m / FIFTEEN_MIN_SEC)),
    formatted15m: formatMmSs(remaining15mSec),
    next15mCloseIso: new Date(next15mCloseMs).toISOString(),
    remaining1hSec,
    progress1h: Math.min(1, Math.max(0, elapsed1h / ONE_HOUR_SEC)),
    formatted1h: formatMmSs(remaining1hSec),
    next1hCloseIso: new Date(next1hCloseMs).toISOString(),
    remainingNextOpenSec,
    formattedNextOpen,
  };
}
