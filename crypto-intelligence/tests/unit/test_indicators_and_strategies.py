"""Unit tests for causal technical indicators and symmetric Long/Short USDT Perpetual Futures strategies."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from core.config_loader import load_config
from core.models import MarketRegime, SignalAction
from strategies.btc_regime_altcoin import BTCRegimeAltcoinStrategy, classify_btc_regime
from strategies.ema_trend import EMATrendFollowingStrategy
from strategies.indicators import compute_all_indicators, compute_support_resistance
from strategies.momentum import MomentumTradingStrategy
from strategies.registry import load_enabled_strategies
from strategies.rsi_mean_reversion import RSIMeanReversionStrategy
from strategies.volume_breakout import VolumeConfirmedBreakoutStrategy


def _make_ohlcv(closes: list[float], volumes: list[float] | None = None, spread_pct: float = 0.01) -> pd.DataFrame:
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    vols = volumes if volumes is not None else [100.0] * len(closes)
    rows = []
    for i, c in enumerate(closes):
        prev_c = closes[i - 1] if i > 0 else c
        o = prev_c
        h = max(o, c) * (1.0 + spread_pct)
        low_v = min(o, c) * (1.0 - spread_pct)
        rows.append(
            {
                "open_time": start + timedelta(hours=4 * i),
                "open": o,
                "high": h,
                "low": low_v,
                "close": c,
                "volume": vols[i],
            }
        )
    return pd.DataFrame(rows)


def test_indicators_are_strictly_causal_zero_lookahead() -> None:
    rng = np.random.default_rng(42)
    n = 260
    closes = list(1000.0 * np.cumprod(1.0 + rng.normal(0.001, 0.015, size=n)))
    vols = list(rng.uniform(50.0, 250.0, size=n))

    df_orig = _make_ohlcv(closes, vols)
    ind_orig = compute_all_indicators(df_orig)

    k = 210
    df_mut = df_orig.copy()
    df_mut.loc[k + 1 :, "close"] = df_mut.loc[k + 1 :, "close"] * 1.9
    df_mut.loc[k + 1 :, "high"] = df_mut.loc[k + 1 :, "high"] * 2.2
    df_mut.loc[k + 1 :, "low"] = df_mut.loc[k + 1 :, "low"] * 0.4
    df_mut.loc[k + 1 :, "volume"] = df_mut.loc[k + 1 :, "volume"] * 10.0

    ind_mut = compute_all_indicators(df_mut)
    ind_prefix = compute_all_indicators(df_orig.iloc[: k + 1].copy())

    for col in (
        "ema_9",
        "ema_20",
        "ema_50",
        "ema_200",
        "rsi_14",
        "macd",
        "macd_signal",
        "macd_hist",
        "bb_upper",
        "bb_mid",
        "bb_lower",
        "atr_14",
        "vwap",
        "roc",
        "volume_ratio",
        "prior_high_n",
        "prior_low_n",
    ):
        assert np.isclose(ind_orig.loc[k, col], ind_mut.loc[k, col], equal_nan=True), f"Look-ahead leak in {col}"
        assert np.isclose(ind_orig.loc[k, col], ind_prefix.loc[k, col], equal_nan=True), f"Prefix mismatch in {col}"

    assert ind_orig.loc[k, "market_structure"] == ind_mut.loc[k, "market_structure"]


def test_support_resistance_levels_ordered_causally() -> None:
    prices = [100.0 + 10.0 * np.sin(i / 4.0) for i in range(80)]
    df = _make_ohlcv(prices)
    sr = compute_support_resistance(df)
    current = float(df["close"].iloc[-1])
    if sr.nearest_support is not None:
        assert sr.nearest_support <= current
    if sr.nearest_resistance is not None:
        assert sr.nearest_resistance >= current


def test_registry_loads_all_five_symmetric_strategies() -> None:
    cfg = load_config()
    strategies = load_enabled_strategies(cfg)
    assert len(strategies) == 5
    assert all(s.allow_short is True for s in strategies)


def test_ema_breakout_and_momentum_fire_symmetric_long_and_short_signals() -> None:
    # 1. Bullish breakout fixture -> LONG
    base_up = [1000.0 + (i * 1.2) + (18.0 * np.sin(i / 2.2)) for i in range(95)]
    last_peak = max(base_up[-20:])
    closes_up = base_up + [base_up[-1] - 10.0, base_up[-1] - 16.0, base_up[-1] - 6.0, last_peak - 2.0, last_peak + 24.0]
    vols = [100.0] * 95 + [90.0, 95.0, 110.0, 140.0, 230.0]
    df_up = _make_ohlcv(closes_up, vols, spread_pct=0.008)

    ema_strat = EMATrendFollowingStrategy(
        params={"rsi_long_min": 48.0, "rsi_long_max": 78.0, "rsi_short_min": 22.0, "rsi_short_max": 52.0}
    )
    ema_long = ema_strat.evaluate(df_up, "ETHUSDT")
    assert ema_long.action == SignalAction.LONG
    assert ema_long.stop_loss is not None and ema_long.entry_price is not None and ema_long.target_price is not None
    assert ema_long.stop_loss < ema_long.entry_price < ema_long.target_price

    brk_strat = VolumeConfirmedBreakoutStrategy(
        params={
            "rsi_long_min": 50.0,
            "rsi_long_max": 80.0,
            "rsi_short_min": 20.0,
            "rsi_short_max": 50.0,
            "min_volume_ratio": 1.5,
        }
    )
    assert brk_strat.evaluate(df_up, "ETHUSDT").action == SignalAction.LONG

    mom_strat = MomentumTradingStrategy(
        params={
            "min_roc_pct": 0.02,
            "rsi_long_min": 50.0,
            "rsi_long_max": 80.0,
            "rsi_short_min": 20.0,
            "rsi_short_max": 50.0,
        }
    )
    assert mom_strat.evaluate(df_up, "ETHUSDT").action == SignalAction.LONG

    # 2. Mirror bearish breakdown fixture -> SHORT
    base_dn = [1200.0 - (i * 1.2) - (18.0 * np.sin(i / 2.2)) for i in range(95)]
    last_trough = min(base_dn[-20:])
    closes_dn = base_dn + [
        base_dn[-1] + 10.0,
        base_dn[-1] + 16.0,
        base_dn[-1] + 6.0,
        last_trough + 2.0,
        last_trough - 28.0,
    ]
    df_dn = _make_ohlcv(closes_dn, vols, spread_pct=0.008)

    ema_short = ema_strat.evaluate(df_dn, "ETHUSDT")
    assert ema_short.action == SignalAction.SHORT
    assert ema_short.target_price is not None and ema_short.entry_price is not None and ema_short.stop_loss is not None
    assert ema_short.target_price < ema_short.entry_price < ema_short.stop_loss

    assert brk_strat.evaluate(df_dn, "ETHUSDT").action == SignalAction.SHORT
    assert mom_strat.evaluate(df_dn, "ETHUSDT").action == SignalAction.SHORT


def test_rsi_mean_reversion_fires_long_oversold_and_short_overbought() -> None:
    flat = [1000.0 + (2.0 * np.sin(i / 2.0)) for i in range(70)]
    dip = [992.0, 980.0, 968.0, 955.0, 944.0, 935.0, 926.0, 934.0]
    df_long = _make_ohlcv(flat + dip, spread_pct=0.006)

    strat = RSIMeanReversionStrategy(
        params={"rsi_oversold": 36.0, "rsi_overbought": 64.0, "max_distance_from_ema200_pct": 0.25}
    )
    out_l = strat.evaluate(df_long, "SOLUSDT")
    assert out_l.action == SignalAction.LONG

    spike = [1008.0, 1020.0, 1032.0, 1045.0, 1056.0, 1065.0, 1074.0, 1066.0]
    df_short = _make_ohlcv(flat + spike, spread_pct=0.006)
    out_s = strat.evaluate(df_short, "SOLUSDT")
    assert out_s.action == SignalAction.SHORT
    assert out_s.target_price is not None and out_s.entry_price is not None and out_s.stop_loss is not None
    assert out_s.target_price < out_s.entry_price < out_s.stop_loss


def test_btc_regime_altcoin_long_in_bull_and_short_in_bear() -> None:
    n = 100
    btc_bull = _make_ohlcv([90000.0 + (i * 180.0) + (300.0 * np.sin(i / 3.0)) for i in range(n)])
    btc_bear = _make_ohlcv([90000.0 - (i * 180.0) - (300.0 * np.sin(i / 3.0)) for i in range(n)])
    assert classify_btc_regime(btc_bull) == MarketRegime.BULLISH
    assert classify_btc_regime(btc_bear) == MarketRegime.BEARISH

    # Strong altcoin outperforming BTC in Bull -> LONG
    alt_up = [1000.0 + (i * 4.5) + (28.0 * np.sin(i / 2.0)) for i in range(96)]
    alt_up += [alt_up[-1] - 12.0, alt_up[-1] + 5.0, alt_up[-1] + 20.0, alt_up[-1] + 35.0]
    df_alt_up = _make_ohlcv(alt_up, volumes=[100.0] * 96 + [110.0, 120.0, 150.0, 190.0])

    # Weak altcoin lagging BTC in Bear -> SHORT
    alt_dn = [2000.0 - (i * 5.5) - (42.0 * np.sin(i / 2.0)) for i in range(96)]
    alt_dn += [alt_dn[-1] + 24.0, alt_dn[-1] + 6.0, alt_dn[-1] - 14.0, alt_dn[-1] - 32.0]
    df_alt_dn = _make_ohlcv(alt_dn, volumes=[100.0] * 96 + [110.0, 120.0, 150.0, 190.0])

    strat = BTCRegimeAltcoinStrategy(
        params={
            "alt_rsi_long_min": 48.0,
            "alt_rsi_long_max": 78.0,
            "alt_rsi_short_min": 22.0,
            "alt_rsi_short_max": 52.0,
        }
    )

    # Bullish alt blocked from LONG when BTC is Bearish
    assert strat.evaluate(df_alt_up, "SOLUSDT", btc_df=btc_bear).action != SignalAction.LONG
    # Bullish alt enters LONG when BTC is Bullish
    assert strat.evaluate(df_alt_up, "SOLUSDT", btc_df=btc_bull).action == SignalAction.LONG
    # Bearish alt enters SHORT when BTC is Bearish
    short_out = strat.evaluate(df_alt_dn, "SOLUSDT", btc_df=btc_bear)
    assert short_out.action == SignalAction.SHORT
    assert "BTC_REGIME_BEARISH" in short_out.indicators_used
