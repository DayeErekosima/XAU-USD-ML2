from __future__ import annotations

from typing import Any
import numpy as np


def jensen_shannon_disagreement(prob_vectors: list[np.ndarray]) -> float:
    if len(prob_vectors) <= 1:
        return 0.0
    ps = [np.clip(np.asarray(p, dtype=float), 1e-9, 1.0) for p in prob_vectors]
    ps = [p / p.sum() for p in ps]
    m = np.mean(ps, axis=0)
    kl_sum = sum(float(np.sum(p * np.log(p / m))) for p in ps)
    return float(np.clip((kl_sum / len(ps)) / np.log(len(ps)), 0.0, 1.0))


def build_eurusd_two_stage_decision(
    *,
    reference_price: float,
    atr_15m: float,
    atr_1h: float,
    hourly_probs: np.ndarray,
    hourly_expected_move_price: float,
    hourly_conformal_q80_price: float,
    hourly_disagreement: float,
    sniper_15m: dict[str, Any],
    regime: str,
    h4_direction: str | None = None,
    daily_direction: str | None = None,
    min_hourly_directional_prob: float = 0.56,
    min_expected_move_pips: float = 5.0,
    max_disagreement: float = 0.35,
    skip_sideways: bool = True,
    skip_low_volatility: bool = True,
    skip_mtf_countertrend: bool = True,
    min_rr: float = 1.8,
) -> dict[str, Any]:
    """
    AURUM PROD P1+P2 Decision Engine adapted natively to EUR/USD (5-decimal pip/ATR units).
    """
    p_down, p_neutral, p_up = float(hourly_probs[0]), float(hourly_probs[1]), float(hourly_probs[2])
    dir_sum = max(p_up + p_down, 1e-6)
    p_up_cond = p_up / dir_sum
    p_down_cond = p_down / dir_sum

    if p_up >= p_down:
        raw_bias = "BULLISH"
        dir_prob = p_up_cond
    else:
        raw_bias = "BEARISH"
        dir_prob = p_down_cond

    bias_passed = dir_prob >= min_hourly_directional_prob
    bias_dir = raw_bias if bias_passed else "NEUTRAL"

    aligned_4h = bool(h4_direction == raw_bias)
    aligned_1d = bool(daily_direction == raw_bias)
    h4_disagrees = bool(h4_direction in ("BULLISH", "BEARISH") and h4_direction != raw_bias)
    opposes_both = (
        h4_direction in ("BULLISH", "BEARISH")
        and h4_direction != raw_bias
        and daily_direction in ("BULLISH", "BEARISH")
        and daily_direction != raw_bias
    )

    if aligned_4h and aligned_1d:
        mtf_tier, risk_mult, eff_rr = "ALIGNED", 1.0, max(min_rr, 2.0)
    elif opposes_both:
        mtf_tier, risk_mult, eff_rr = "COUNTERTREND", 0.5, min_rr
    elif h4_disagrees:
        mtf_tier, risk_mult, eff_rr = "MIXED_4H_OPPOSED", 0.5, min_rr
    else:
        mtf_tier, risk_mult, eff_rr = "MIXED", 0.75, min_rr

    atr_15_safe = max(atr_15m, 0.0003)
    atr_1h_safe = max(atr_1h, atr_15_safe * 1.8, 0.0007)
    sgn = 1.0 if raw_bias == "BULLISH" else -1.0
    target_price = round(reference_price + sgn * max(abs(hourly_expected_move_price), 1.2 * atr_1h_safe), 5)
    expected_move_pips = abs(target_price - reference_price) / 0.0001

    anchor = sniper_15m.get("sl_anchor_price")
    min_sl, max_sl = 0.6 * atr_15_safe, 1.5 * atr_15_safe
    if raw_bias == "BULLISH":
        if anchor is not None and min_sl <= (reference_price - float(anchor)) <= max_sl:
            sl = round(float(anchor) - 0.15 * atr_15_safe, 5)
        else:
            sl = round(reference_price - 1.0 * atr_15_safe, 5)
        sl_dist = max(reference_price - sl, 0.0003)
        tp1_dist = max(1.2 * atr_1h_safe, eff_rr * sl_dist)
        tp1 = round(reference_price + tp1_dist, 5)
    else:
        if anchor is not None and min_sl <= (float(anchor) - reference_price) <= max_sl:
            sl = round(float(anchor) + 0.15 * atr_15_safe, 5)
        else:
            sl = round(reference_price + 1.0 * atr_15_safe, 5)
        sl_dist = max(sl - reference_price, 0.0003)
        tp1_dist = max(1.2 * atr_1h_safe, eff_rr * sl_dist)
        tp1 = round(reference_price - tp1_dist, 5)

    gates: list[dict[str, Any]] = []
    rejections: list[str] = []

    gates.append({
        "name": "stage1_1h_ml_bias",
        "passed": bias_passed,
        "value": round(dir_prob * 100.0, 1),
        "threshold": round(min_hourly_directional_prob * 100.0, 1),
        "reason": f"1H ML Bias {raw_bias} ({dir_prob * 100:.1f}%).",
    })
    if not bias_passed:
        rejections.append("REJECTED_LOW_DIRECTIONAL_PROBABILITY")

    move_ok = expected_move_pips >= min_expected_move_pips
    gates.append({
        "name": "min_expected_move_pips",
        "passed": move_ok,
        "value": round(expected_move_pips, 1),
        "threshold": min_expected_move_pips,
        "reason": f"Expected move {expected_move_pips:.1f} pips (min {min_expected_move_pips:.1f}).",
    })
    if not move_ok:
        rejections.append("REJECTED_INSUFFICIENT_MOVE")

    sniper_ok = bool(sniper_15m.get("triggered")) and bias_passed
    gates.append({
        "name": "stage2_15m_sniper_trigger",
        "passed": sniper_ok,
        "value": sniper_15m.get("primary_trigger") or "WAITING",
        "threshold": "15m Session VWAP Pullback",
        "reason": str(sniper_15m.get("reason") or "Waiting for 15m VWAP Pullback."),
    })
    if not sniper_ok:
        rejections.append("REJECTED_NO_M15_TRIGGER")

    regime_ok = (not skip_sideways or regime != "SIDEWAYS") and (not skip_low_volatility or regime != "LOW_VOLATILITY")
    gates.append({
        "name": "regime_filter",
        "passed": regime_ok,
        "value": regime,
        "threshold": "TRENDING / HIGH_VOL",
        "reason": f"Regime {regime}.",
    })
    if not regime_ok:
        rejections.append("REJECTED_SIDEWAYS_REGIME")

    if skip_mtf_countertrend:
        mtf_ok = mtf_tier != "COUNTERTREND"
        gates.append({
            "name": "mtf_no_countertrend",
            "passed": mtf_ok,
            "value": mtf_tier,
            "threshold": "!= COUNTERTREND",
            "reason": f"MTF {mtf_tier} ({risk_mult:.2f}× size).",
        })
        if not mtf_ok:
            rejections.append("REJECTED_COUNTERTREND_MTF")

    agree_ok = hourly_disagreement <= max_disagreement
    gates.append({
        "name": "ensemble_agreement",
        "passed": agree_ok,
        "value": round(hourly_disagreement, 3),
        "threshold": max_disagreement,
        "reason": f"Disagreement {hourly_disagreement:.3f} (max {max_disagreement}).",
    })
    if not agree_ok:
        rejections.append("REJECTED_ENSEMBLE_DISAGREEMENT")

    if sniper_15m.get("confluence_boost"):
        risk_mult = round(min(1.0, risk_mult + 0.25), 2)

    all_passed = all(g["passed"] for g in gates)
    decision = ("BUY" if bias_dir == "BULLISH" else "SELL") if all_passed else "NO_TRADE"
    conf = round(float(np.clip(dir_prob * 100.0 - 30.0 * hourly_disagreement + (8.0 if sniper_ok else 0.0), 10.0, 99.0)), 1)

    trade_setup = None
    if decision in ("BUY", "SELL"):
        trade_setup = {
            "direction": decision,
            "entry_price": round(reference_price, 5),
            "stop_loss": sl,
            "sl_distance_pips": round(sl_dist / 0.0001, 1),
            "take_profit_1": tp1,
            "tp1_distance_pips": round(tp1_dist / 0.0001, 1),
            "risk_reward_tp1": round(tp1_dist / sl_dist, 2),
            "risk_multiplier": risk_mult,
            "mtf_tier": mtf_tier,
            "trigger_label": sniper_15m.get("primary_trigger"),
        }

    return {
        "symbol": "EUR/USD",
        "reference_price": round(reference_price, 5),
        "predicted_close": target_price if bias_dir != "NEUTRAL" else round(reference_price + hourly_expected_move_price, 5),
        "expected_move_pips": round(((target_price if bias_dir != "NEUTRAL" else reference_price + hourly_expected_move_price) - reference_price) / 0.0001, 1),
        "interval_80": {
            "low": round(reference_price + hourly_expected_move_price - hourly_conformal_q80_price, 5),
            "high": round(reference_price + hourly_expected_move_price + hourly_conformal_q80_price, 5),
        },
        "probabilities": {"down": round(p_down, 4), "neutral": round(p_neutral, 4), "up": round(p_up, 4)},
        "directional_prob_pct": round(dir_prob * 100.0, 1),
        "direction": bias_dir,
        "confidence_score": conf,
        "decision": decision,
        "disagreement": round(hourly_disagreement, 4),
        "rejection_codes": rejections,
        "gates": gates,
        "confluence": {
            "h4_direction": h4_direction,
            "daily_direction": daily_direction,
            "mtf_tier": mtf_tier,
            "sniper_15m": sniper_15m,
        },
        "trade_setup": trade_setup,
    }
