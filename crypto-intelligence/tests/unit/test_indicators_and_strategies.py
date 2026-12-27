"""Unit tests for causal technical indicators and all 5 Spot trading strategies."""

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
    returns = rng.normal(0.001, 0.015, size=n)
    closes = list(1000.0 * np.cumprod(1.0 + returns))
    vols = list(rng.uniform(50.0, 250.0, size=n))

    df_orig = _make_ohlcv(closes, vols)
    ind_orig = compute_all_indicators(df_orig)

    # Mutate all future bars strictly after index k=210 wildly
    k = 210
    df_mut = df_orig.copy()
    df_mut.loc[k + 1 :, "close"] = df_mut.loc[k + 1 :, "close"] * 1.9
    df_mut.loc[k + 1 :, "high"] = df_mut.loc[k + 1 :, "high"] * 2.2
    df_mut.loc[k + 1 :, "low"] = df_mut.loc[k + 1 :, "low"] * 0.4
    df_mut.loc[k + 1 :, "volume"] = df_mut.loc[k + 1 :, "volume"] * 10.0

    ind_mut = compute_all_indicators(df_mut)
    ind_prefix = compute_all_indicators(df_orig.iloc[: k + 1].copy())

    numeric_cols = [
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
    ]
    for col in numeric_cols:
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


def test_registry_loads_all_five_strategies_from_config() -> None:
    cfg = load_config()
    strategies = load_enabled_strategies(cfg)
    names = {s.name for s in strategies}
    assert names == {
        "ema_trend_following",
        "rsi_mean_reversion",
        "volume_confirmed_breakout",
        "momentum_trading",
        "btc_regime_altcoin",
    }


def test_ema_trend_volume_breakout_and_momentum_fire_valid_buy_signals() -> None:
    # Realistic uptrend with oscillating pullbacks followed by a clean high-volume breakout
    base = [1000.0 + (i * 1.2) + (18.0 * np.sin(i / 2.2)) for i in range(95)]
    # Brief pullback then controlled breakout above 20-bar high (keeps RSI ~60-72, not 100)
    last_peak = max(base[-20:])
    tail = [
        base[-1] - 10.0,
        base[-1] - 16.0,
        base[-1] - 6.0,
        last_peak - 2.0,
        last_peak + 24.0,
    ]
    closes = base + tail
    vols = [100.0] * 95 + [90.0, 95.0, 110.0, 140.0, 230.0]
    df = _make_ohlcv(closes, vols, spread_pct=0.008)

    ema_strat = EMATrendFollowingStrategy(params={"rsi_min": 48.0, "rsi_max": 78.0, "min_volume_ratio": 1.1})
    ema_out = ema_strat.evaluate(df, "ETH/INR")
    assert ema_out.action == SignalAction.BUY
    assert len(ema_out.indicators_used) >= 2
    assert ema_out.stop_loss is not None and ema_out.entry_price is not None and ema_out.target_price is not None
    assert ema_out.stop_loss < ema_out.entry_price < ema_out.target_price

    brk_strat = VolumeConfirmedBreakoutStrategy(params={"rsi_min": 50.0, "rsi_max": 80.0, "min_volume_ratio": 1.5})
    brk_out = brk_strat.evaluate(df, "ETH/INR")
    assert brk_out.action == SignalAction.BUY
    assert len(brk_out.indicators_used) >= 2

    mom_strat = MomentumTradingStrategy(params={"min_roc_pct": 0.02, "rsi_min": 50.0, "rsi_max": 80.0})
    mom_out = mom_strat.evaluate(df, "ETH/INR")
    assert mom_out.action == SignalAction.BUY
    assert len(mom_out.indicators_used) >= 2


def test_rsi_mean_reversion_fires_on_oversold_bb_rebound() -> None:
    # Steady flat range then sharp oversold dip touching lower BB, followed by bullish reversal bar
    flat = [1000.0 + (2.0 * np.sin(i / 2.0)) for i in range(70)]
    dip = [992.0, 980.0, 968.0, 955.0, 944.0, 935.0, 926.0, 934.0]
    df = _make_ohlcv(flat + dip, spread_pct=0.006)

    strat = RSIMeanReversionStrategy(params={"rsi_oversold": 36.0, "max_distance_below_ema200_pct": 0.25})
    out = strat.evaluate(df, "SOL/INR")
    assert out.action == SignalAction.BUY
    assert len(out.indicators_used) >= 2
    assert out.stop_loss is not None and out.entry_price is not None and out.target_price is not None
    assert out.stop_loss < out.entry_price < out.target_price


def test_btc_regime_altcoin_blocks_in_bear_and_buys_in_bull() -> None:
    n = 100
    # Bearish BTC trend
    btc_bear = _make_ohlcv([100000.0 - (i * 400.0) for i in range(n)])
    assert classify_btc_regime(btc_bear) == MarketRegime.BEARISH

    # Strong altcoin series with healthy zig-zag pullbacks so RSI stays ~62-72
    alt_closes = [1000.0 + (i * 4.5) + (28.0 * np.sin(i / 2.0)) for i in range(96)]
    alt_closes += [alt_closes[-1] - 12.0, alt_closes[-1] + 5.0, alt_closes[-1] + 20.0, alt_closes[-1] + 35.0]
    alt_bull = _make_ohlcv(alt_closes, volumes=[100.0] * 96 + [110.0, 120.0, 150.0, 190.0])

    strat = BTCRegimeAltcoinStrategy(params={"alt_rsi_min": 48.0, "alt_rsi_max": 78.0})
    blocked = strat.evaluate(alt_bull, "SOL/INR", btc_df=btc_bear)
    assert blocked.action == SignalAction.HOLD
    assert "BEARISH" in blocked.reasoning

    # Bullish BTC trend (rising slower than altcoin so altcoin has positive relative strength)
    btc_bull = _make_ohlcv([100000.0 + (i * 180.0) + (300.0 * np.sin(i / 3.0)) for i in range(n)])
    assert classify_btc_regime(btc_bull) == MarketRegime.BULLISH

    allowed = strat.evaluate(alt_bull, "SOL/INR", btc_df=btc_bull)
    assert allowed.action == SignalAction.BUY
    assert "BTC_REGIME_BULLISH" in allowed.indicators_used
    assert len(allowed.indicators_used) >= 2
