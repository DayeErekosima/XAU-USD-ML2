from __future__ import annotations

from typing import Any

import numpy as np


def jensen_shannon_disagreement(prob_vectors: list[np.ndarray]) -> float:
    """Normalised Jensen-Shannon divergence in [0, 1] measuring disagreement among ensemble members."""
    if len(prob_vectors) <= 1:
        return 0.0
    ps = [np.clip(np.asarray(p, dtype=float), 1e-9, 1.0) for p in prob_vectors]
    ps = [p / p.sum() for p in ps]
    m = np.mean(ps, axis=0)
    kl_sum = 0.0
    for p in ps:
        kl_sum += float(np.sum(p * np.log(p / m)))
    jsd = kl_sum / len(ps)
    return float(np.clip(jsd / np.log(len(ps)), 0.0, 1.0))


def fit_ensemble_weights(val_log_losses: dict[str, float], tau: float = 0.15) -> dict[str, float]:
    """Out-of-fold validation performance weighting: w_i ∝ exp(-LogLoss_i / tau)."""
    if not val_log_losses:
        return {}
    min_ll = min(val_log_losses.values())
    raw = {k: float(np.exp(-(ll - min_ll) / max(tau, 1e-4))) for k, ll in val_log_losses.items()}
    total = sum(raw.values()) or 1.0
    return {k: round(v / total, 4) for k, v in raw.items()}


def compute_conformal_q80(val_abs_residuals: np.ndarray) -> float:
    """Split-conformal 80% half-width from validation absolute move residuals."""
    res = np.abs(np.asarray(val_abs_residuals, dtype=float))
    res = res[~np.isnan(res)]
    if len(res) == 0:
        return 2.0
    n = len(res)
    q = min(1.0, np.ceil((n + 1) * 0.80) / n)
    return round(float(np.quantile(res, q)), 4)


def build_decision_and_setup(
    *,
    horizon: str,
    reference_price: float,
    atr_14: float,
    probs: np.ndarray,
    expected_move_usd: float,
    conformal_q80_usd: float,
    disagreement: float,
    live_spread_usd: float,
    spread_is_assumed: bool,
    slippage_usd: float,
    regime: str,
    nearest_support: float | None,
    nearest_resistance: float | None,
    hourly_forecast: dict[str, Any] | None = None,
    daily_forecast: dict[str, Any] | None = None,
    in_event_risk_window: bool = False,
    min_directional_prob: float = 0.60,
    min_expected_move_usd: float = 2.50,
    max_disagreement: float = 0.35,
) -> dict[str, Any]:
    """
    Pure, deterministic Signal Filter + Non-Blocking 1H/1D Confluence + Structural SL/TP Generator.
    - Triggers BUY/SELL whenever directional probability P(dir)/(P(up)+P(down)) >= 60% (no forced 50/50 trades,
      and 1H/4H/1D boost confidence & surface macro-trend notices instead of vetoing 15m scalps).
    - Structural SL sits strictly beyond the nearest confirmed swing/S-R invalidation level (bounded [0.6, 1.8] ATR)
      so the UI can size lot volume to cap account risk at <= 3% of balance without squeezing SL inside noise.
    """
    p_down, p_neutral, p_up = float(probs[0]), float(probs[1]), float(probs[2])
    dir_sum = max(p_up + p_down, 1e-6)
    p_up_cond = p_up / dir_sum
    p_down_cond = p_down / dir_sum

    if p_up >= p_down:
        raw_dir = "BULLISH"
        dir_prob_cond = p_up_cond
    else:
        raw_dir = "BEARISH"
        dir_prob_cond = p_down_cond

    # If directional split is weaker than 54/46 and neutral dominates, label direction NEUTRAL
    if dir_prob_cond < 0.54 and p_neutral > max(p_up, p_down):
        raw_dir = "NEUTRAL"

    # Base confidence anchored on real directional odds (50..90) minus ensemble disagreement
    base_conf = (dir_prob_cond * 100.0) - (30.0 * disagreement)

    # Non-Blocking Cross-Horizon Confluence (1H + 1D boost confidence & alert on longer trend formation)
    confluence_state = "STANDALONE"
    macro_trend_notice: str | None = None
    conf_adj = 0.0
    daily_dir = daily_forecast.get("direction") if daily_forecast else None
    hourly_dir = hourly_forecast.get("direction") if hourly_forecast else None
    hourly_conf = float(hourly_forecast.get("confidence_score", 0.0)) if hourly_forecast else 0.0

    if horizon == "15min" and raw_dir != "NEUTRAL":
        if hourly_dir == raw_dir and daily_dir == raw_dir:
            confluence_state = "FULL_15M_1H_1D_ALIGNMENT"
            conf_adj += 10.0
            macro_trend_notice = f"Strong {raw_dir.lower()} trend building across 15m, 1H & 1D"
        elif hourly_dir == raw_dir:
            confluence_state = "1H_ALIGNED"
            conf_adj += 6.0
            macro_trend_notice = f"{raw_dir.title()} 1H momentum supporting 15m setup"
        elif daily_dir == raw_dir:
            confluence_state = "1D_ALIGNED"
            conf_adj += 4.0
            macro_trend_notice = f"Aligned with {raw_dir.lower()} 1D Daily trend"
        elif hourly_dir in ("BULLISH", "BEARISH") and hourly_dir != raw_dir:
            confluence_state = "COUNTERTREND_1H"
            conf_adj -= 5.0
            macro_trend_notice = f"Counter-trend 15m scalp — {hourly_dir.lower()} 1H trend building"
        elif daily_dir in ("BULLISH", "BEARISH") and daily_dir != raw_dir:
            confluence_state = "COUNTERTREND_1D"
            conf_adj -= 3.0
            macro_trend_notice = f"Counter-trend 15m scalp vs {daily_dir.lower()} 1D trend"
    elif horizon == "1h" and raw_dir != "NEUTRAL":
        if daily_dir == raw_dir:
            confluence_state = "1H_1D_ALIGNED"
            conf_adj += 8.0
            macro_trend_notice = f"{raw_dir.title()} 1H & 1D trend aligned"
        elif daily_dir in ("BULLISH", "BEARISH") and daily_dir != raw_dir:
            confluence_state = "COUNTERTREND_1D"
            conf_adj -= 4.0
            macro_trend_notice = f"1H counter-trend bounce vs {daily_dir.lower()} 1D trend"
    elif daily_dir in ("BULLISH", "BEARISH"):
        macro_trend_notice = f"Longer-term {daily_dir.lower()} Daily (1D) bias active"

    confidence_score = round(float(np.clip(base_conf + conf_adj, 10.0, 99.0)), 1)

    if confidence_score < 58:
        tier = "NONE"
    elif confidence_score < 66:
        tier = "WEAK"
    elif confidence_score < 74:
        tier = "MODERATE"
    elif confidence_score < 84:
        tier = "STRONG"
    else:
        tier = "VERY_STRONG"

    gates = [
        {
            "name": "directional_probability_60pct",
            "passed": raw_dir != "NEUTRAL" and dir_prob_cond >= min_directional_prob,
            "value": round(dir_prob_cond * 100.0, 1),
            "threshold": round(min_directional_prob * 100.0, 1),
            "reason": (
                f"{raw_dir.title()} directional odds {dir_prob_cond * 100.0:.1f}% >= {min_directional_prob * 100.0:.0f}% threshold."
                if (raw_dir != "NEUTRAL" and dir_prob_cond >= min_directional_prob)
                else f"Directional odds {dir_prob_cond * 100.0:.1f}% < {min_directional_prob * 100.0:.0f}% (skipping 50/50 chop)."
            ),
        },
        {
            "name": "min_expected_move_usd",
            "passed": (
                (raw_dir == "BULLISH" and expected_move_usd >= min_expected_move_usd)
                or (raw_dir == "BEARISH" and expected_move_usd <= -min_expected_move_usd)
            ),
            "value": round(expected_move_usd, 2),
            "threshold": round(min_expected_move_usd, 2),
            "reason": (
                f"Expected move ${abs(expected_move_usd):.2f} >= ${min_expected_move_usd:.2f} minimum."
                if (
                    (raw_dir == "BULLISH" and expected_move_usd >= min_expected_move_usd)
                    or (raw_dir == "BEARISH" and expected_move_usd <= -min_expected_move_usd)
                )
                else f"Expected move ${expected_move_usd:+.2f} is below ${min_expected_move_usd:.2f} minimum threshold."
            ),
        },
        {
            "name": "regime_not_sideways",
            "passed": regime != "SIDEWAYS",
            "value": regime,
            "threshold": "!= SIDEWAYS",
            "reason": (
                f"Regime {regime} supports 1H expansion targets."
                if regime != "SIDEWAYS"
                else "Skipping SIDEWAYS chop (1H expansion targets stall in range)."
            ),
        },
        {
            "name": "model_agreement",
            "passed": disagreement <= max_disagreement,
            "value": round(disagreement, 3),
            "threshold": max_disagreement,
            "reason": f"TCN-GRU vs LightGBM disagreement {disagreement:.3f} (max {max_disagreement}).",
        },
        {
            "name": "event_risk_lockout",
            "passed": not in_event_risk_window,
            "value": in_event_risk_window,
            "threshold": False,
            "reason": "High-impact economic event window active." if in_event_risk_window else "No imminent high-impact news.",
        },
    ]

    all_passed = all(g["passed"] for g in gates)
    decision = ("BUY" if raw_dir == "BULLISH" else "SELL") if all_passed else "NO_TRADE"
    if decision == "NO_TRADE":
        tier = "NONE"

    # Keep predicted move sign aligned with clear directional call when regressor is near zero
    effective_move = expected_move_usd
    if decision == "BUY" and effective_move <= 0.15:
        effective_move = round(max(0.35 * atr_14, 1.0), 2)
    elif decision == "SELL" and effective_move >= -0.15:
        effective_move = -round(max(0.35 * atr_14, 1.0), 2)

    predicted_close = round(reference_price + effective_move, 2)
    interval_low = round(predicted_close - conformal_q80_usd, 2)
    interval_high = round(predicted_close + conformal_q80_usd, 2)

    trade_setup: dict[str, Any] | None = None
    if decision in ("BUY", "SELL"):
        atr_safe = max(atr_14, 1.5)
        sl_dist = float(np.clip(1.0 * atr_safe, 0.6 * atr_safe, 1.8 * atr_safe))
        structure_basis = f"1.0×ATR (${atr_safe:.2f})"
        if decision == "BUY":
            if nearest_support and 0.5 * atr_safe <= (reference_price - nearest_support) <= 1.8 * atr_safe:
                sl_price = round(nearest_support - 0.20 * atr_safe, 2)
                sl_dist = reference_price - sl_price
                structure_basis = f"Below support ${nearest_support:.2f}"
            else:
                sl_price = round(reference_price - sl_dist, 2)
            tp1 = round(reference_price + 1.2 * sl_dist, 2)
            tp2 = round(reference_price + 1.8 * sl_dist, 2)
            tp3 = round(reference_price + 2.5 * sl_dist, 2)
            if nearest_resistance and nearest_resistance > reference_price + 0.8 * sl_dist and nearest_resistance < tp1:
                tp1 = round(nearest_resistance, 2)
        else:
            if nearest_resistance and 0.5 * atr_safe <= (nearest_resistance - reference_price) <= 1.8 * atr_safe:
                sl_price = round(nearest_resistance + 0.20 * atr_safe, 2)
                sl_dist = sl_price - reference_price
                structure_basis = f"Above resistance ${nearest_resistance:.2f}"
            else:
                sl_price = round(reference_price + sl_dist, 2)
            tp1 = round(reference_price - 1.2 * sl_dist, 2)
            tp2 = round(reference_price - 1.8 * sl_dist, 2)
            tp3 = round(reference_price - 2.5 * sl_dist, 2)
            if nearest_support and nearest_support < reference_price - 0.8 * sl_dist and nearest_support > tp1:
                tp1 = round(nearest_support, 2)

        rr_tp1 = round(abs(tp1 - reference_price) / max(sl_dist, 1e-6), 2)
        rr_tp2 = round(abs(tp2 - reference_price) / max(sl_dist, 1e-6), 2)
        trade_setup = {
            "direction": decision,
            "entry_type": "MARKET",
            "entry_price": round(reference_price, 2),
            "stop_loss": sl_price,
            "sl_distance_usd": round(sl_dist, 2),
            "structure_basis": structure_basis,
            "take_profit_1": tp1,
            "take_profit_2": tp2,
            "take_profit_3": tp3,
            "risk_reward_tp1": rr_tp1,
            "risk_reward_tp2": rr_tp2,
            "time_stop_minutes": 15 if horizon == "15min" else 60,
            "invalidation": [
                f"Structure break SL at ${sl_price:.2f} ({structure_basis})",
                "Size lot so SL hit <= 3% of account balance",
                f"Time stop at end of {horizon} candle",
            ],
        }

    return {
        "horizon": horizon,
        "direction": raw_dir,
        "decision": decision,
        "tier": tier,
        "probabilities": {
            "up": round(p_up, 4),
            "neutral": round(p_neutral, 4),
            "down": round(p_down, 4),
            "directional_pct": round(dir_prob_cond * 100.0, 1),
        },
        "reference_price": round(reference_price, 2),
        "predicted_close": predicted_close,
        "expected_move_usd": round(effective_move, 2),
        "expected_move_pct": round((effective_move / max(reference_price, 1e-6)) * 100.0, 4),
        "interval_80": {"low": interval_low, "high": interval_high},
        "confidence_score": confidence_score,
        "confidence_disclaimer": "Composite confidence score (0–100) — not probability of profit.",
        "disagreement": round(disagreement, 4),
        "confluence": {
            "state": confluence_state,
            "hourly_direction": hourly_dir,
            "hourly_confidence": hourly_conf if hourly_forecast else None,
            "daily_direction": daily_dir,
            "macro_trend_notice": macro_trend_notice,
        },
        "gates": gates,
        "trade_setup": trade_setup,
    }


def build_two_stage_decision(
    *,
    reference_price: float,
    atr_15m: float,
    atr_1h: float,
    hourly_probs: np.ndarray,
    hourly_expected_move_usd: float,
    hourly_conformal_q80_usd: float,
    hourly_disagreement: float,
    sniper_15m: dict[str, Any],
    regime: str = "TRENDING",
    daily_forecast: dict[str, Any] | None = None,
    in_event_risk_window: bool = False,
    event_risk_state: dict[str, Any] | None = None,
    min_hourly_directional_prob: float = 0.54,
    max_disagreement: float = 0.35,
    min_rr: float = 1.8,
    # Phase 2 & 3 optional configurable execution filters (default None = disabled for clean ablation!)
    h1_reference_price: float | None = None,
    m15_bar_minute: int | None = None,
    max_neutral_prob: float | None = None,
    entry_expiry_max_minute: int | None = None,
    min_remaining_move_atr_1h: float | None = None,
    min_expected_move_usd: float | None = None,
    max_target_distance_usd: float | None = None,
    live_spread_usd: float | None = None,
    slippage_usd: float = 0.10,
    max_spread_to_sl_ratio: float | None = None,
    max_cost_to_reward_ratio: float | None = None,
    skip_sideways: bool = True,
    skip_low_volatility: bool = False,
    sideways_risk_multiplier: float = 0.25,
    skip_mtf_countertrend: bool = False,
    h4_direction: str | None = None,
    h4_disagreement_prob_penalty: float = 0.0,
    use_ev_score_gate: bool = False,
    ev_threshold_r: float = 0.15,
    min_net_rr: float = 1.5,
) -> dict[str, Any]:
    """
    Two-Stage Hierarchical Institutional Decision Engine (Phases 1–5 unified & ablation-ready):
      Stage 1: 1H ML Bias Engine (TCN-GRU + LightGBM) determines macro direction & anchored 1H target zone.
      Stage 2: 15m Sniper Trigger (VWAP Pullback / FVG Retracement) times entry with tight 15m structural SL,
               1H expansion TP, plus optional Phase 2/3/5 guards (neutral prob, intrahour staleness/expiry,
               remaining move, spread-to-risk, H4 disagreement modifier, LOW_VOLATILITY, and EV_R score).
    """
    p_down, p_neutral, p_up = float(hourly_probs[0]), float(hourly_probs[1]), float(hourly_probs[2])
    dir_sum = max(p_up + p_down, 1e-6)
    p_up_cond = p_up / dir_sum
    p_down_cond = p_down / dir_sum

    if p_up >= p_down:
        raw_bias = "BULLISH"
        dir_prob_cond = p_up_cond
    else:
        raw_bias = "BEARISH"
        dir_prob_cond = p_down_cond

    # Phase 3: H4 disagreement acts as a contextual probability modifier (not a hard veto)
    h4_disagrees = bool(h4_direction in ("BULLISH", "BEARISH") and h4_direction != raw_bias)
    eff_min_prob = min_hourly_directional_prob + (h4_disagreement_prob_penalty if h4_disagrees else 0.0)
    bias_passed = dir_prob_cond >= eff_min_prob
    bias_dir = raw_bias if bias_passed else "NEUTRAL"

    daily_dir = daily_forecast.get("direction") if daily_forecast else None
    aligned_4h = bool(h4_direction == raw_bias)
    aligned_1d = bool(daily_dir == raw_bias)
    opposes_both_mtf = (
        h4_direction in ("BULLISH", "BEARISH")
        and h4_direction != raw_bias
        and daily_dir in ("BULLISH", "BEARISH")
        and daily_dir != raw_bias
    )
    if aligned_4h and aligned_1d:
        mtf_tier = "ALIGNED"
        risk_multiplier = 1.0
        effective_min_rr = max(min_rr, 2.0)
    elif opposes_both_mtf:
        mtf_tier = "COUNTERTREND"
        risk_multiplier = 0.5
        effective_min_rr = min_rr
    elif h4_disagrees:
        mtf_tier = "MIXED_4H_OPPOSED"
        risk_multiplier = 0.5
        effective_min_rr = min_rr
    else:
        mtf_tier = "MIXED"
        risk_multiplier = 0.75
        effective_min_rr = min_rr

    conf_adj = 0.0
    confluence_state = "1H_BIAS_ONLY"
    if bias_dir != "NEUTRAL" and mtf_tier == "ALIGNED":
        conf_adj += 10.0
        confluence_state = "1H_4H_1D_ALIGNED"
    elif bias_dir != "NEUTRAL" and daily_dir == bias_dir:
        conf_adj += 6.0
        confluence_state = "1H_1D_ALIGNED"
    elif bias_dir != "NEUTRAL" and mtf_tier == "COUNTERTREND":
        conf_adj -= 6.0
        confluence_state = "COUNTERTREND_4H_1D"
    elif bias_dir != "NEUTRAL" and daily_dir in ("BULLISH", "BEARISH") and daily_dir != bias_dir:
        conf_adj -= 4.0
        confluence_state = "COUNTERTREND_1D"
    if h4_disagrees:
        conf_adj -= 4.0

    if sniper_15m.get("triggered"):
        conf_adj += 8.0
        if len(sniper_15m.get("triggers_fired", [])) >= 2:
            conf_adj += 4.0

    base_conf = (dir_prob_cond * 100.0) - (30.0 * hourly_disagreement)
    confidence_score = round(float(np.clip(base_conf + conf_adj, 10.0, 99.0)), 1)

    if confidence_score < 56:
        tier = "NONE"
    elif confidence_score < 64:
        tier = "WEAK"
    elif confidence_score < 72:
        tier = "MODERATE"
    elif confidence_score < 82:
        tier = "STRONG"
    else:
        tier = "VERY_STRONG"

    # Compute anchored 1H target & intrahour staleness metrics (Phase 2.3)
    atr_15_safe = max(atr_15m, 1.5)
    atr_1h_safe = max(atr_1h, atr_15_safe * 1.8, 4.0)
    h1_ref = float(h1_reference_price) if h1_reference_price is not None else float(reference_price)
    sgn = 1.0 if raw_bias == "BULLISH" else -1.0
    raw_target = h1_ref + sgn * max(abs(hourly_expected_move_usd), 1.2 * atr_1h_safe)
    if max_target_distance_usd is not None:
        raw_delta = raw_target - reference_price
        if abs(raw_delta) > max_target_distance_usd:
            raw_target = reference_price + (1.0 if raw_delta >= 0 else -1.0) * max_target_distance_usd
    original_target = round(raw_target, 2)
    distance_travelled_usd = round(sgn * (reference_price - h1_ref), 2)
    remaining_move_usd = round(sgn * (original_target - reference_price), 2)
    elapsed_bars = (m15_bar_minute // 15) if m15_bar_minute is not None else 0
    remaining_minutes = max(0, 60 - (elapsed_bars + 1) * 15) if m15_bar_minute is not None else 45

    # Pre-compute candidate SL/TP distances so spread-to-risk and EV_R can be evaluated before authorizing
    anchor = sniper_15m.get("sl_anchor_price")
    sl_label = sniper_15m.get("sl_anchor_label") or f"1.0×15m ATR (${atr_15_safe:.2f})"
    min_sl = 0.6 * atr_15_safe
    max_sl = 1.5 * atr_15_safe
    if max_target_distance_usd is not None:
        max_sl = min(max_sl, round(max_target_distance_usd / 1.5, 2))
    if raw_bias == "BULLISH":
        if anchor is not None and min_sl <= (reference_price - float(anchor)) <= max_sl:
            cand_sl = round(float(anchor) - 0.15 * atr_15_safe, 2)
        else:
            cand_sl = round(reference_price - min(1.0 * atr_15_safe, max_sl), 2)
        cand_sl_dist = max(min(reference_price - cand_sl, max_sl), 1.0)
        cand_sl = round(reference_price - cand_sl_dist, 2)
        cand_tp1_dist = max(1.2 * atr_1h_safe, effective_min_rr * cand_sl_dist)
        if max_target_distance_usd is not None:
            cand_tp1_dist = min(cand_tp1_dist, max_target_distance_usd)
        cand_tp1 = round(reference_price + cand_tp1_dist, 2)
        cand_tp2 = round(reference_price + max(1.8 * atr_1h_safe, 2.8 * cand_sl_dist), 2)
        cand_tp3 = round(reference_price + max(2.4 * atr_1h_safe, 3.6 * cand_sl_dist), 2)
    else:
        if anchor is not None and min_sl <= (float(anchor) - reference_price) <= max_sl:
            cand_sl = round(float(anchor) + 0.15 * atr_15_safe, 2)
        else:
            cand_sl = round(reference_price + min(1.0 * atr_15_safe, max_sl), 2)
        cand_sl_dist = max(min(cand_sl - reference_price, max_sl), 1.0)
        cand_sl = round(reference_price + cand_sl_dist, 2)
        cand_tp1_dist = max(1.2 * atr_1h_safe, effective_min_rr * cand_sl_dist)
        if max_target_distance_usd is not None:
            cand_tp1_dist = min(cand_tp1_dist, max_target_distance_usd)
        cand_tp1 = round(reference_price - cand_tp1_dist, 2)
        cand_tp2 = round(reference_price - max(1.8 * atr_1h_safe, 2.8 * cand_sl_dist), 2)
        cand_tp3 = round(reference_price - max(2.4 * atr_1h_safe, 3.6 * cand_sl_dist), 2)

    cost_rt = (float(live_spread_usd) + 2.0 * slippage_usd) if live_spread_usd is not None else None
    spread_to_sl = (float(live_spread_usd) / cand_sl_dist) if live_spread_usd is not None else None
    cost_to_reward = (cost_rt / cand_tp1_dist) if cost_rt is not None else None
    net_rr = (
        (max(remaining_move_usd, 0.0) - cost_rt) / (cand_sl_dist + cost_rt)
        if cost_rt is not None
        else (cand_tp1_dist / cand_sl_dist)
    )
    tau_frac = max(0.25, (60.0 - elapsed_bars * 15.0) / 60.0)
    # Phase 5: Continuous net expected value proxy (scaled by non-neutral mass & remaining time)
    ev_r = round(((dir_prob_cond * max(net_rr, 0.0)) - (1.0 - dir_prob_cond)) * float(np.sqrt(tau_frac)) * (1.0 - p_neutral), 4)

    ev_blocked = bool(event_risk_state["in_risk_window"]) if event_risk_state else in_event_risk_window
    ev_feed = str(event_risk_state.get("feed_status", "UNKNOWN")) if event_risk_state else ("OK" if not in_event_risk_window else "ACTIVE")
    ev_reason = (
        str(event_risk_state.get("reason"))
        if event_risk_state and event_risk_state.get("reason")
        else ("High-impact economic event window active." if ev_blocked else "No imminent high-impact news.")
    )

    sniper_ok = bool(sniper_15m.get("triggered")) and (bias_dir != "NEUTRAL" or use_ev_score_gate)
    gates: list[dict[str, Any]] = []
    rejection_codes: list[str] = []

    if use_ev_score_gate:
        ev_ok = (ev_r > ev_threshold_r) and (net_rr >= min_net_rr)
        gates.append({
            "name": "opportunity_ev_score",
            "code": "REJECTED_LOW_EXPECTED_VALUE",
            "passed": ev_ok,
            "value": {"ev_r": ev_r, "net_rr": round(net_rr, 2)},
            "threshold": {"ev_r": ev_threshold_r, "min_net_rr": min_net_rr},
            "reason": f"Net EV_R={ev_r:.3f} (min {ev_threshold_r}), net_RR={net_rr:.2f} (min {min_net_rr}).",
        })
        if not ev_ok:
            rejection_codes.append("REJECTED_LOW_EXPECTED_VALUE")
    else:
        gates.append({
            "name": "stage1_1h_ml_bias",
            "code": "REJECTED_LOW_DIRECTIONAL_PROBABILITY",
            "passed": bias_passed,
            "value": round(dir_prob_cond * 100.0, 1),
            "threshold": round(eff_min_prob * 100.0, 1),
            "reason": (
                f"Stage 1 (1H ML Bias): {bias_dir} ({dir_prob_cond * 100.0:.1f}% >= {eff_min_prob * 100.0:.1f}%)."
                if bias_passed
                else f"Stage 1 (1H ML Bias): {dir_prob_cond * 100.0:.1f}% < {eff_min_prob * 100.0:.1f}% threshold."
            ),
        })
        if not bias_passed:
            rejection_codes.append("REJECTED_LOW_DIRECTIONAL_PROBABILITY")

    if max_neutral_prob is not None:
        neut_ok = p_neutral < max_neutral_prob
        gates.append({
            "name": "neutral_probability_guard",
            "code": "REJECTED_HIGH_NEUTRAL_PROBABILITY",
            "passed": neut_ok,
            "value": round(p_neutral * 100.0, 1),
            "threshold": round(max_neutral_prob * 100.0, 1),
            "reason": (
                f"P_neutral {p_neutral * 100.0:.1f}% < {max_neutral_prob * 100.0:.0f}% cap."
                if neut_ok
                else f"REJECTED_HIGH_NEUTRAL_PROBABILITY: P_neutral {p_neutral * 100.0:.1f}% >= {max_neutral_prob * 100.0:.0f}%."
            ),
        })
        if not neut_ok:
            rejection_codes.append("REJECTED_HIGH_NEUTRAL_PROBABILITY")

    if entry_expiry_max_minute is not None and m15_bar_minute is not None:
        exp_ok = m15_bar_minute <= entry_expiry_max_minute
        gates.append({
            "name": "intrahour_entry_expiry",
            "code": "REJECTED_ENTRY_EXPIRED",
            "passed": exp_ok,
            "value": m15_bar_minute,
            "threshold": entry_expiry_max_minute,
            "reason": (
                f"Entry minute :{m15_bar_minute:02d} <= :{entry_expiry_max_minute:02d} cutoff."
                if exp_ok
                else f"REJECTED_ENTRY_EXPIRED: :{m15_bar_minute:02d} exceeds :{entry_expiry_max_minute:02d} entry window."
            ),
        })
        if not exp_ok:
            rejection_codes.append("REJECTED_ENTRY_EXPIRED")

    if min_remaining_move_atr_1h is not None:
        min_rem_usd = min_remaining_move_atr_1h * atr_1h_safe
        rem_ok = remaining_move_usd >= min_rem_usd
        gates.append({
            "name": "remaining_move_guard",
            "code": "REJECTED_INSUFFICIENT_REMAINING_MOVE",
            "passed": rem_ok,
            "value": remaining_move_usd,
            "threshold": round(min_rem_usd, 2),
            "reason": (
                f"Remaining move ${remaining_move_usd:.2f} >= ${min_rem_usd:.2f} ({min_remaining_move_atr_1h}×ATR_1h)."
                if rem_ok
                else f"REJECTED_INSUFFICIENT_REMAINING_MOVE: ${remaining_move_usd:.2f} < ${min_rem_usd:.2f}."
            ),
        })
        if not rem_ok:
            rejection_codes.append("REJECTED_INSUFFICIENT_REMAINING_MOVE")

    if min_expected_move_usd is not None:
        pred_delta = abs(original_target - reference_price)
        move_ok = pred_delta >= min_expected_move_usd
        gates.append({
            "name": "min_expected_move_usd",
            "code": "REJECTED_INSUFFICIENT_MOVE",
            "passed": move_ok,
            "value": round(pred_delta, 2),
            "threshold": round(min_expected_move_usd, 2),
            "reason": (
                f"Predicted move ${pred_delta:.2f} >= ${min_expected_move_usd:.2f} minimum."
                if move_ok
                else f"Predicted move ${pred_delta:.2f} < ${min_expected_move_usd:.2f} minimum (not worth trading)."
            ),
        })
        if not move_ok:
            rejection_codes.append("REJECTED_INSUFFICIENT_MOVE")

    if max_spread_to_sl_ratio is not None or max_cost_to_reward_ratio is not None:
        if live_spread_usd is None or spread_to_sl is None or cost_to_reward is None:
            spd_ok = False
            spd_reason = "REJECTED_EXCESSIVE_SPREAD: Live spread unavailable (failing safely)."
        else:
            ok_sl = (spread_to_sl <= max_spread_to_sl_ratio) if max_spread_to_sl_ratio is not None else True
            ok_rw = (cost_to_reward <= max_cost_to_reward_ratio) if max_cost_to_reward_ratio is not None else True
            spd_ok = ok_sl and ok_rw
            spd_reason = (
                f"Spread ${live_spread_usd:.2f} ({spread_to_sl * 100:.1f}% of SL, cost {cost_to_reward * 100:.1f}% of TP1)."
                if spd_ok
                else f"REJECTED_EXCESSIVE_SPREAD: spread/SL={spread_to_sl * 100:.1f}%, cost/TP1={cost_to_reward * 100:.1f}%."
            )
        gates.append({
            "name": "spread_to_risk_filter",
            "code": "REJECTED_EXCESSIVE_SPREAD",
            "passed": spd_ok,
            "value": round(spread_to_sl, 3) if spread_to_sl is not None else None,
            "threshold": max_spread_to_sl_ratio,
            "reason": spd_reason,
        })
        if not spd_ok:
            rejection_codes.append("REJECTED_EXCESSIVE_SPREAD")

    gates.append({
        "name": "stage2_15m_sniper_trigger",
        "code": "REJECTED_NO_M15_TRIGGER",
        "passed": sniper_ok,
        "value": sniper_15m.get("primary_trigger") or "WAITING",
        "threshold": "VWAP Pullback / FVG Retracement",
        "reason": str(sniper_15m.get("reason") or "Waiting for 15m sniper trigger."),
    })
    if not sniper_ok:
        rejection_codes.append("REJECTED_NO_M15_TRIGGER")

    is_chop_regime = regime in ("SIDEWAYS", "LOW_VOLATILITY")
    regime_blocked = (skip_sideways and regime == "SIDEWAYS") or (
        skip_low_volatility and regime == "LOW_VOLATILITY"
    )
    regime_ok = not regime_blocked
    if regime_ok and is_chop_regime:
        risk_multiplier = min(risk_multiplier, sideways_risk_multiplier)
    if sniper_15m.get("confluence_boost"):
        risk_multiplier = round(min(1.0, risk_multiplier + 0.25), 2)
    gates.append({
        "name": "regime_not_sideways",
        "code": "REJECTED_SIDEWAYS_REGIME",
        "passed": regime_ok,
        "value": regime,
        "threshold": (
            "!= SIDEWAYS" + (" & != LOW_VOLATILITY" if skip_low_volatility else "")
            if skip_sideways
            else f"{sideways_risk_multiplier:.2f}× size in SIDEWAYS/LOW_VOL"
        ),
        "reason": (
            f"Regime {regime} — scaling position to {risk_multiplier:.2f}× risk (quarter size)."
            if (regime_ok and is_chop_regime)
            else (
                f"Regime {regime} supports 1H expansion targets."
                if regime_ok
                else f"Skipping {regime} regime (1H expansion targets stall)."
            )
        ),
    })
    if not regime_ok:
        rejection_codes.append("REJECTED_SIDEWAYS_REGIME")

    if skip_mtf_countertrend:
        mtf_ok = mtf_tier != "COUNTERTREND"
        gates.append({
            "name": "mtf_no_countertrend",
            "code": "REJECTED_COUNTERTREND_MTF",
            "passed": mtf_ok,
            "value": mtf_tier,
            "threshold": "!= COUNTERTREND",
            "reason": (
                f"MTF alignment {mtf_tier} ({risk_multiplier:.2f}× size, {effective_min_rr:.1f}R TP)."
                if mtf_ok
                else "REJECTED_COUNTERTREND_MTF: 1H bias opposes both 4H & 1D trend."
            ),
        })
        if not mtf_ok:
            rejection_codes.append("REJECTED_COUNTERTREND_MTF")

    agree_ok = hourly_disagreement <= max_disagreement
    gates.append({
        "name": "model_agreement",
        "code": "REJECTED_ENSEMBLE_DISAGREEMENT",
        "passed": agree_ok,
        "value": round(hourly_disagreement, 3),
        "threshold": max_disagreement,
        "reason": f"1H TCN-GRU vs LightGBM disagreement {hourly_disagreement:.3f} (max {max_disagreement}).",
    })
    if not agree_ok:
        rejection_codes.append("REJECTED_ENSEMBLE_DISAGREEMENT")

    gates.append({
        "name": "event_risk_lockout",
        "code": "REJECTED_ECONOMIC_EVENT",
        "passed": not ev_blocked,
        "value": {"blocked": ev_blocked, "feed_status": ev_feed},
        "threshold": False,
        "reason": ev_reason,
    })
    if ev_blocked:
        rejection_codes.append("REJECTED_ECONOMIC_EVENT")

    all_passed = all(g["passed"] for g in gates)
    active_dir = raw_bias if (use_ev_score_gate and all_passed) else bias_dir
    decision = ("BUY" if active_dir == "BULLISH" else "SELL") if all_passed else "NO_TRADE"
    if decision == "NO_TRADE":
        tier = "NONE"

    # Anchored predicted close (does NOT drift with M15 close when h1_reference_price is provided!)
    if active_dir in ("BULLISH", "BEARISH"):
        predicted_close = original_target
        projected_move = round(original_target - reference_price, 2)
    else:
        projected_move = hourly_expected_move_usd
        predicted_close = round(reference_price + projected_move, 2)

    interval_low = round(h1_ref + hourly_expected_move_usd - hourly_conformal_q80_usd, 2)
    interval_high = round(h1_ref + hourly_expected_move_usd + hourly_conformal_q80_usd, 2)

    if decision in ("BUY", "SELL"):
        macro_notice = f"1H {active_dir} Bias → {sniper_15m.get('primary_trigger')}"
    elif bias_dir != "NEUTRAL":
        macro_notice = f"1H {bias_dir} Bias ({dir_prob_cond * 100.0:.1f}%) — {rejection_codes[0] if rejection_codes else 'waiting for 15m VWAP/FVG'}"
    elif daily_dir in ("BULLISH", "BEARISH"):
        macro_notice = f"1H neutral · Longer-term {daily_dir.lower()} Daily (1D) bias active"
    else:
        macro_notice = "1H & 1D neutral — waiting for directional edge"

    trade_setup: dict[str, Any] | None = None
    if decision in ("BUY", "SELL"):
        rr_tp1 = round(abs(cand_tp1 - reference_price) / max(cand_sl_dist, 1e-6), 2)
        rr_tp2 = round(abs(cand_tp2 - reference_price) / max(cand_sl_dist, 1e-6), 2)
        trade_setup = {
            "direction": decision,
            "entry_type": "MARKET",
            "entry_price": round(reference_price, 2),
            "stop_loss": cand_sl,
            "sl_distance_usd": round(cand_sl_dist, 2),
            "structure_basis": f"{sniper_15m.get('primary_trigger')} · {sl_label}",
            "take_profit_1": cand_tp1,
            "take_profit_2": cand_tp2,
            "take_profit_3": cand_tp3,
            "risk_reward_tp1": rr_tp1,
            "risk_reward_tp2": rr_tp2,
            "net_rr_tp1": round(net_rr, 2),
            "risk_multiplier": risk_multiplier,
            "mtf_tier": mtf_tier,
            "trigger_key": (sniper_15m.get("triggers_fired") or [None])[0],
            "trigger_label": sniper_15m.get("primary_trigger"),
            "invalidation": [
                f"15m structure breaks beyond ${cand_sl:.2f} ({sl_label})",
                "1H ML bias flips direction or 2-hour time-stop reached",
            ],
        }

    return {
        "horizon": "15min",
        "reference_price": round(reference_price, 2),
        "probabilities": {
            "down": round(p_down, 4),
            "neutral": round(p_neutral, 4),
            "up": round(p_up, 4),
        },
        "directional_prob_pct": round(dir_prob_cond * 100.0, 1),
        "direction": active_dir,
        "predicted_close": predicted_close,
        "expected_move_usd": round(projected_move, 2),
        "expected_move_pct": round((projected_move / max(reference_price, 1.0)) * 100.0, 4),
        "interval_80": {"low": interval_low, "high": interval_high},
        "confidence_score": confidence_score,
        "tier": tier,
        "decision": decision,
        "disagreement": round(hourly_disagreement, 4),
        "rejection_codes": rejection_codes,
        "execution_context": {
            "h1_reference_price": round(h1_ref, 2),
            "original_target": original_target,
            "distance_travelled_usd": distance_travelled_usd,
            "remaining_move_usd": remaining_move_usd,
            "elapsed_m15_bars": elapsed_bars,
            "remaining_minutes_in_1h": remaining_minutes,
            "live_spread_usd": round(live_spread_usd, 3) if live_spread_usd is not None else None,
            "spread_to_sl_ratio": round(spread_to_sl, 4) if spread_to_sl is not None else None,
            "cost_to_reward_ratio": round(cost_to_reward, 4) if cost_to_reward is not None else None,
            "net_rr": round(net_rr, 2),
            "ev_r": ev_r,
            "h4_direction": h4_direction,
            "h4_disagrees": h4_disagrees,
        },
        "confluence": {
            "state": confluence_state,
            "hourly_direction": active_dir,
            "hourly_confidence": round(dir_prob_cond * 100.0, 1),
            "daily_direction": daily_dir,
            "h4_direction": h4_direction,
            "macro_trend_notice": macro_notice,
            "sniper_15m": sniper_15m,
        },
        "gates": gates,
        "trade_setup": trade_setup,
    }
