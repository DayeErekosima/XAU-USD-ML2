"""
AURUM — Reserve MetaTrader 5 (MT5) Execution Module for Exness (Windows 24/7 PC).

STATUS: RESERVE MODULE (not wired into live routes yet while OANDA Practice demo testing runs).

Prerequisites on Windows 24/7 PC when ready to activate:
  1. Install MetaTrader 5 (Exness) and log into your Exness Demo account first.
  2. In MT5: Tools -> Options -> Expert Advisors -> enable "Allow Algorithmic Trading".
  3. In ml-service venv on Windows: `pip install MetaTrader5`
  4. Set MT5_SYMBOL=XAUUSDm (Exness Standard/Cent) or XAUUSD (Exness Raw/Pro) in .env.

Safety invariants (mirroring OandaDemoTrader):
  - Hard-locked to MT5 Demo accounts (ACCOUNT_TRADE_MODE_DEMO) until explicitly audited.
  - Max 1 open Gold position at a time.
  - 6% UTC daily drawdown circuit breaker.
  - Idempotent execution by `prediction_id`.
  - Broker-native tick-value lot sizing (handles GBP/USD accounts and 0.01 Exness micro-lots).
  - Attached SL & TP + 2-hour parity time-stop (120 minutes).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

try:
    import MetaTrader5 as mt5  # type: ignore[import-not-found]
except ImportError:  # macOS / Linux or Windows before `pip install MetaTrader5`
    mt5 = None

MAX_HOLD_MINUTES_PARITY = 120
AURUM_MT5_MAGIC = 20261216
EXNESS_GOLD_CANDIDATES = ("XAUUSDm", "XAUUSD", "XAUUSDc", "GOLD")


@dataclass(frozen=True)
class Mt5SizingResult:
    ok: bool
    lots: float
    risk_budget_acct_ccy: float
    estimated_loss_at_sl_acct_ccy: float
    reason: str


def calculate_mt5_lot_size(
    *,
    account_equity: float,
    risk_pct: float,
    risk_multiplier: float,
    sl_distance_price: float,
    trade_tick_size: float,
    trade_tick_value: float,
    volume_min: float = 0.01,
    volume_max: float = 100.0,
    volume_step: float = 0.01,
    estimated_spread_price: float = 0.25,
) -> Mt5SizingResult:
    """
    Broker-native MT5 lot-size calculator (works for GBP, USD, or any account currency).

    Because MT5's `symbol_info.trade_tick_value` is ALREADY denominated in the account's
    deposit currency for 1.00 standard lot per `trade_tick_size` price move:
        loss_per_1_lot = ((sl_distance_price + estimated_spread_price) / trade_tick_size) * trade_tick_value
        raw_lots       = risk_budget / loss_per_1_lot
    Rounded strictly DOWN to `volume_step` so max loss at SL never exceeds the risk budget.
    """
    if account_equity <= 0 or risk_pct <= 0 or risk_multiplier <= 0:
        return Mt5SizingResult(False, 0.0, 0.0, 0.0, "Invalid equity or risk percentage.")
    if sl_distance_price <= 0 or trade_tick_size <= 0 or trade_tick_value <= 0:
        return Mt5SizingResult(False, 0.0, 0.0, 0.0, "Invalid SL distance or MT5 tick metadata.")

    eff_risk_pct = risk_pct * min(max(risk_multiplier, 0.0), 1.0)
    risk_budget = account_equity * (eff_risk_pct / 100.0)
    effective_sl = sl_distance_price + max(estimated_spread_price, 0.0)
    ticks_at_risk = effective_sl / trade_tick_size
    loss_per_one_lot = ticks_at_risk * trade_tick_value
    if loss_per_one_lot <= 0:
        return Mt5SizingResult(False, 0.0, risk_budget, 0.0, "Computed zero loss per lot.")

    raw_lots = risk_budget / loss_per_one_lot
    steps = math.floor((raw_lots + 1e-12) / volume_step)
    lots = round(steps * volume_step, 4)

    if lots < volume_min:
        min_loss = volume_min * loss_per_one_lot
        return Mt5SizingResult(
            False,
            0.0,
            round(risk_budget, 2),
            round(min_loss, 2),
            (
                f"Minimum lot ({volume_min:.2f}) would risk {min_loss:.2f}, "
                f"exceeding {eff_risk_pct:.2f}% budget ({risk_budget:.2f})."
            ),
        )

    lots = min(lots, volume_max)
    est_loss = round(lots * loss_per_one_lot, 2)
    return Mt5SizingResult(
        True,
        lots,
        round(risk_budget, 2),
        est_loss,
        f"Sized {lots:.2f} lots (est. SL loss {est_loss:.2f} <= budget {risk_budget:.2f}).",
    )


class ExnessMt5DemoTrader:
    """
    Reserve MetaTrader 5 executor for Exness (Windows native IPC).
    Strictly locked to MT5 DEMO accounts (`demo_only=True`).
    """

    def __init__(
        self,
        *,
        preferred_symbol: str = "XAUUSDm",
        risk_pct: float = 1.0,
        max_daily_loss_pct: float = 6.0,
        demo_only: bool = True,
        magic: int = AURUM_MT5_MAGIC,
    ) -> None:
        self.preferred_symbol = preferred_symbol
        self.risk_pct = float(min(max(risk_pct, 0.25), 3.0))
        self.max_daily_loss_pct = float(max_daily_loss_pct)
        self.demo_only = bool(demo_only)
        self.magic = int(magic)
        self.enabled = False
        self._day_key: str | None = None
        self._day_start_equity: float | None = None
        self._daily_loss_triggered = False
        self._processed_prediction_ids: set[str] = set()

    def is_available(self) -> bool:
        return mt5 is not None

    def connect(self) -> tuple[bool, str]:
        if mt5 is None:
            return False, "MetaTrader5 Python package is only available on Windows."
        if not mt5.initialize():
            return False, f"MT5 initialize() failed: {mt5.last_error()}"
        acct = mt5.account_info()
        if acct is None:
            return False, "MT5 terminal is open but no trading account is logged in."
        if self.demo_only and acct.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            return False, "BLOCKED: ExnessMt5DemoTrader is locked to DEMO accounts only."
        return True, f"Connected to MT5 Demo #{acct.login} ({acct.currency}, equity {acct.equity:.2f})."

    def resolve_gold_symbol(self) -> str | None:
        if mt5 is None:
            return None
        candidates = (self.preferred_symbol,) + tuple(
            s for s in EXNESS_GOLD_CANDIDATES if s != self.preferred_symbol
        )
        for sym in candidates:
            info = mt5.symbol_info(sym)
            if info is not None:
                if not info.visible:
                    mt5.symbol_select(sym, True)
                return sym
        return None

    def get_account_snapshot(self) -> dict[str, Any] | None:
        ok, _ = self.connect()
        if not ok or mt5 is None:
            return None
        acct = mt5.account_info()
        sym = self.resolve_gold_symbol()
        positions = mt5.positions_get(symbol=sym) if sym else []
        open_pos = None
        if positions:
            p = positions[0]
            open_pos = {
                "ticket": int(p.ticket),
                "symbol": str(p.symbol),
                "side": "LONG" if p.type == mt5.POSITION_TYPE_BUY else "SHORT",
                "lots": float(p.volume),
                "entry_price": float(p.price_open),
                "stop_loss": float(p.sl),
                "take_profit": float(p.tp),
                "unrealized_pl": round(float(p.profit), 2),
                "opened_at_utc": datetime.fromtimestamp(int(p.time), tz=timezone.utc).isoformat().replace("+00:00", "Z"),
            }

        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if self._day_key != today or self._day_start_equity is None:
            self._day_key = today
            self._day_start_equity = float(acct.equity)
            self._daily_loss_triggered = False

        return {
            "login": int(acct.login),
            "server": str(acct.server),
            "currency": str(acct.currency),
            "balance": round(float(acct.balance), 2),
            "equity": round(float(acct.equity), 2),
            "margin_free": round(float(acct.margin_free), 2),
            "symbol": sym,
            "open_position": open_pos,
        }

    def execute_signal(self, pred: dict[str, Any]) -> dict[str, Any]:
        if not self.enabled:
            return {"executed": False, "status": "DISABLED", "reason": "MT5 Auto-Trade is currently OFF."}
        ok, msg = self.connect()
        if not ok or mt5 is None:
            return {"executed": False, "status": "ERROR", "reason": msg}

        decision = pred.get("decision")
        setup = pred.get("trade_setup")
        if decision not in ("BUY", "SELL") or not setup:
            return {"executed": False, "status": "NO_SIGNAL", "reason": "Latest prediction is NO_TRADE."}

        pred_id = str(pred.get("id") or f"mt5-{int(datetime.now(timezone.utc).timestamp())}")
        if pred_id in self._processed_prediction_ids:
            return {"executed": False, "status": "ALREADY_PROCESSED", "reason": f"Prediction {pred_id[:8]} already handled."}

        snap = self.get_account_snapshot()
        if not snap or not snap.get("symbol"):
            return {"executed": False, "status": "ERROR", "reason": "Could not resolve Exness Gold symbol in MT5."}

        # 6% daily drawdown circuit breaker
        if self._day_start_equity and self._day_start_equity > 0:
            dd_pct = ((self._day_start_equity - snap["equity"]) / self._day_start_equity) * 100.0
            if dd_pct >= self.max_daily_loss_pct:
                self._daily_loss_triggered = True
                self.enabled = False
                return {
                    "executed": False,
                    "status": "SKIPPED",
                    "reason": f"Daily loss circuit breaker hit (-{dd_pct:.2f}% >= {self.max_daily_loss_pct}%).",
                }

        # Max 1 open Gold position
        if snap["open_position"] is not None:
            return {
                "executed": False,
                "status": "SKIPPED",
                "reason": f"Existing {snap['open_position']['side']} {snap['open_position']['lots']} lot position is open.",
            }

        sym = str(snap["symbol"])
        info = mt5.symbol_info(sym)
        tick = mt5.symbol_info_tick(sym)
        if info is None or tick is None:
            return {"executed": False, "status": "ERROR", "reason": f"Missing symbol/tick data for {sym}."}

        entry = float(tick.ask if decision == "BUY" else tick.bid)
        sl = round(float(setup["stop_loss"]), int(info.digits))
        tp = round(float(setup["take_profit_1"]), int(info.digits))
        sl_dist = abs(entry - sl)
        live_spread = max(float(tick.ask - tick.bid), 0.0)
        risk_mult = float(setup.get("risk_multiplier", 1.0))

        sizing = calculate_mt5_lot_size(
            account_equity=float(snap["equity"]),
            risk_pct=self.risk_pct,
            risk_multiplier=risk_mult,
            sl_distance_price=sl_dist,
            trade_tick_size=float(info.trade_tick_size),
            trade_tick_value=float(info.trade_tick_value),
            volume_min=float(info.volume_min),
            volume_max=float(info.volume_max),
            volume_step=float(info.volume_step),
            estimated_spread_price=live_spread,
        )
        if not sizing.ok:
            self._processed_prediction_ids.add(pred_id)
            return {"executed": False, "status": "SKIPPED", "reason": sizing.reason}

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": sym,
            "volume": sizing.lots,
            "type": mt5.ORDER_TYPE_BUY if decision == "BUY" else mt5.ORDER_TYPE_SELL,
            "price": entry,
            "sl": sl,
            "tp": tp,
            "deviation": 30,
            "magic": self.magic,
            "comment": f"AURUM {pred_id[:8]}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        res = mt5.order_send(request)
        self._processed_prediction_ids.add(pred_id)

        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            code = getattr(res, "retcode", "NONE")
            comment = getattr(res, "comment", str(mt5.last_error()))
            return {"executed": False, "status": "REJECTED", "reason": f"MT5 order rejected ({code}): {comment}"}

        return {
            "executed": True,
            "status": "FILLED",
            "order_id": str(res.order),
            "lots": sizing.lots,
            "entry_price": float(res.price or entry),
            "stop_loss": sl,
            "take_profit": tp,
            "reason": f"Filled {decision} {sizing.lots:.2f} lots {sym} @ {res.price or entry:.2f} (SL {sl:.2f} / TP {tp:.2f}).",
        }

    def enforce_time_stop_if_expired(self, max_hold_minutes: int = MAX_HOLD_MINUTES_PARITY) -> dict[str, Any]:
        """Closes any AURUM-managed Gold position open longer than `max_hold_minutes` (2h parity)."""
        ok, msg = self.connect()
        if not ok or mt5 is None:
            return {"closed": False, "reason": msg}
        sym = self.resolve_gold_symbol()
        if not sym:
            return {"closed": False, "reason": "Gold symbol not found."}
        positions = mt5.positions_get(symbol=sym) or []
        now_ts = datetime.now(timezone.utc).timestamp()
        for p in positions:
            if int(p.magic) != self.magic:
                continue
            age_min = (now_ts - float(p.time)) / 60.0
            if age_min >= max_hold_minutes:
                tick = mt5.symbol_info_tick(sym)
                if tick is None:
                    return {"closed": False, "reason": "Tick unavailable for time-stop close."}
                is_buy = p.type == mt5.POSITION_TYPE_BUY
                close_req = {
                    "action": mt5.TRADE_ACTION_DEAL,
                    "symbol": sym,
                    "volume": float(p.volume),
                    "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
                    "position": int(p.ticket),
                    "price": float(tick.bid if is_buy else tick.ask),
                    "deviation": 30,
                    "magic": self.magic,
                    "comment": "AURUM 2h time-stop",
                    "type_time": mt5.ORDER_TIME_GTC,
                    "type_filling": mt5.ORDER_FILLING_IOC,
                }
                res = mt5.order_send(close_req)
                if res is not None and res.retcode == mt5.TRADE_RETCODE_DONE:
                    return {"closed": True, "ticket": int(p.ticket), "reason": f"Closed after {age_min:.1f}m (2h parity)."}
                return {"closed": False, "reason": f"Time-stop close failed: {getattr(res, 'comment', 'unknown')}"}
        return {"closed": False, "reason": "No expired AURUM MT5 positions."}
