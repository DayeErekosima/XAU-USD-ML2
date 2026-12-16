from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.data.candles import aggregate_candles
from app.indicators.engine import INDICATOR_CATALOG, compute_indicators
from app.main import create_app
from app.structure.market_structure import analyze_structure_and_levels, detect_confirmed_swings
from app.structure.mtf import compute_mtf_alignment
from app.structure.patterns import detect_candlestick_patterns
from app.structure.regime import classify_market_regime


def test_no_lookahead_all_indicators(synthetic_15m_df: pd.DataFrame) -> None:
    """Universal truncation guarantee: fn(df[:n]) == fn(df)[:n] for EVERY indicator."""
    full_ind, avail = compute_indicators(synthetic_15m_df, timeframe="15min")
    assert all(v == "AVAILABLE" for v in avail.values())

    for cut in (120, 180, 240, 300, 340):
        trunc_ind, _ = compute_indicators(synthetic_15m_df.iloc[:cut], timeframe="15min")
        pd.testing.assert_frame_equal(trunc_ind, full_ind.iloc[:cut], check_exact=False, rtol=1e-9, atol=1e-9)


def test_volume_unavailable_disables_volume_indicators(synthetic_15m_df: pd.DataFrame) -> None:
    df_no_vol = synthetic_15m_df.copy()
    df_no_vol["volume"] = np.nan
    df_no_vol["volume_type"] = "none"
    ind, avail = compute_indicators(df_no_vol, timeframe="15min")
    for spec in INDICATOR_CATALOG:
        if spec.requires_volume:
            assert avail[spec.name] == "UNAVAILABLE_NO_VOLUME"
            for col in spec.output_columns:
                assert ind[col].isna().all()


def test_no_lookahead_patterns_and_swings_available_at(synthetic_15m_df: pd.DataFrame) -> None:
    full_ind, _ = compute_indicators(synthetic_15m_df, timeframe="15min")
    full_patterns = detect_candlestick_patterns(synthetic_15m_df, full_ind["atr_14"], timeframe="15min")
    full_swings = detect_confirmed_swings(synthetic_15m_df, timeframe="15min", left=3, right=3)

    for cut in (150, 250):
        sub_df = synthetic_15m_df.iloc[:cut]
        sub_ind, _ = compute_indicators(sub_df, timeframe="15min")
        cut_close_iso = sub_df["available_at"].iloc[-1].isoformat().replace("+00:00", "Z")

        sub_patterns = detect_candlestick_patterns(sub_df, sub_ind["atr_14"], timeframe="15min")
        expected_patterns = [p for p in full_patterns if p["available_at"] <= cut_close_iso]
        assert sub_patterns == expected_patterns

        sub_swings = detect_confirmed_swings(sub_df, timeframe="15min", left=3, right=3)
        expected_swings = [s for s in full_swings if s["available_at"] <= cut_close_iso]
        assert sub_swings == expected_swings


def test_no_lookahead_regime_and_mtf_excludes_forming_buckets(synthetic_15m_df: pd.DataFrame) -> None:
    full_ind, _ = compute_indicators(synthetic_15m_df, timeframe="15min")
    full_reg = classify_market_regime(synthetic_15m_df, full_ind)

    for cut in (160, 260, 320):
        sub_df = synthetic_15m_df.iloc[:cut]
        sub_ind, _ = compute_indicators(sub_df, timeframe="15min")
        sub_reg = classify_market_regime(sub_df, sub_ind)
        assert list(sub_reg["primary_regime"]) == list(full_reg["primary_regime"].iloc[:cut])

    # Mid-hour cut (15m bar at :15 -> forming 1h & 4h buckets MUST be excluded from MTF!)
    mid_df = synthetic_15m_df.iloc[:418]  # 418 bars = 26 full 4h bars + partial 1h/4h bucket
    df_1h = aggregate_candles(mid_df, "1h")
    df_4h = aggregate_candles(mid_df, "4h")
    df_1d = aggregate_candles(mid_df, "1d")
    mtf = compute_mtf_alignment(mid_df, df_1h, df_4h, df_1d)
    assert mtf["timeframes"]["1h"]["available_at"] <= mtf["available_at"]
    assert mtf["timeframes"]["4h"]["available_at"] <= mtf["available_at"]

    struct = analyze_structure_and_levels(mid_df, compute_indicators(mid_df)[0], timeframe="15min", df_1d=df_1d)
    assert struct["structure_state"] in ("UPTREND", "DOWNTREND", "RANGE")


def test_api_auth_rejects_missing_token(monkeypatch) -> None:
    monkeypatch.setenv("SERVICE_TOKEN", "test-secret-token")
    from app.config import get_settings
    get_settings.cache_clear()
    client = TestClient(create_app())
    r = client.get("/v1/indicators/catalog")
    assert r.status_code == 401
    assert r.json()["ok"] is False
    assert r.json()["error"]["code"] == "UNAUTHORIZED"

    r_ok = client.get("/v1/indicators/catalog", headers={"X-Service-Token": "test-secret-token"})
    assert r_ok.status_code == 200
    assert r_ok.json()["ok"] is True
    assert len(r_ok.json()["data"]["indicators"]) == len(INDICATOR_CATALOG)
