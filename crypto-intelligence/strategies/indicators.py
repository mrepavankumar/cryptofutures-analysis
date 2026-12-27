"""Deterministic, strictly causal technical indicator suite (pure NumPy/Pandas).

ZERO-LOOKAHEAD GUARANTEE:
  Every indicator value at bar index `i` is computed strictly from bars `0..i`.
  No centered rolling windows, negative shifts, or full-series normalizations are used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.models import Candle


@dataclass(frozen=True)
class SupportResistanceLevels:
    """Recent causal support and resistance levels derived strictly from past bars."""

    nearest_support: float | None
    nearest_resistance: float | None
    support_levels: list[float]
    resistance_levels: list[float]


def candles_to_dataframe(candles: list[Candle]) -> pd.DataFrame:
    """Convert a list of Candle models into a chronologically sorted OHLCV DataFrame."""
    if not candles:
        return pd.DataFrame(columns=["open_time", "open", "high", "low", "close", "volume"])
    rows = [
        {
            "open_time": c.open_time,
            "open": float(c.open),
            "high": float(c.high),
            "low": float(c.low),
            "close": float(c.close),
            "volume": float(c.volume),
        }
        for c in candles
    ]
    df = pd.DataFrame(rows).sort_values("open_time").drop_duplicates(subset=["open_time"]).reset_index(drop=True)
    return df


def compute_ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average using causal recursive smoothing."""
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder-smoothed Relative Strength Index (0-100)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Handle pure-upward / pure-downward series cleanly
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
    rsi.iloc[:period] = np.nan
    return rsi


def compute_macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (macd_line, signal_line, histogram)."""
    ema_fast = compute_ema(close, fast)
    ema_slow = compute_ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_bollinger_bands(
    close: pd.Series,
    period: int = 20,
    std_mult: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Return (upper, middle, lower, bandwidth_pct)."""
    mid = close.rolling(window=period, min_periods=period).mean()
    std = close.rolling(window=period, min_periods=period).std(ddof=0)
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    bandwidth = (upper - lower) / mid.replace(0.0, np.nan)
    return upper, mid, lower, bandwidth


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder-smoothed Average True Range."""
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return atr


def compute_vwap(df: pd.DataFrame, rolling_window: int = 24) -> pd.Series:
    """Causal rolling VWAP (returns NaN where volume is missing/zero)."""
    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].fillna(0.0)
    pv = typical_price * vol
    rolling_pv = pv.rolling(window=rolling_window, min_periods=1).sum()
    rolling_vol = vol.rolling(window=rolling_window, min_periods=1).sum()
    return rolling_pv / rolling_vol.replace(0.0, np.nan)


def compute_roc(close: pd.Series, period: int = 14) -> pd.Series:
    """Causal Rate of Change (fractional return over `period` bars)."""
    prev = close.shift(period)
    return (close - prev) / prev.replace(0.0, np.nan)


def compute_causal_structure(df: pd.DataFrame, swing_window: int = 10) -> pd.Series:
    """Classify causal market structure at each bar using past-only rolling swings.

    Compares current rolling window high/low vs prior non-overlapping window high/low:
      - BULLISH_HH_HL: higher high AND higher low
      - BEARISH_LH_LL: lower high AND lower low
      - CONSOLIDATION: mixed / range-bound structure
    """
    cur_high = df["high"].rolling(window=swing_window, min_periods=swing_window).max()
    cur_low = df["low"].rolling(window=swing_window, min_periods=swing_window).min()
    prev_high = cur_high.shift(swing_window)
    prev_low = cur_low.shift(swing_window)

    conditions = [
        (cur_high > prev_high) & (cur_low > prev_low),
        (cur_high < prev_high) & (cur_low < prev_low),
    ]
    choices = ["BULLISH_HH_HL", "BEARISH_LH_LL"]
    result = pd.Series(np.select(conditions, choices, default="CONSOLIDATION"), index=df.index)
    result = result.where(prev_high.notna(), "INSUFFICIENT_DATA")
    return result


def compute_support_resistance(df: pd.DataFrame, lookback: int = 50, pivot_span: int = 3) -> SupportResistanceLevels:
    """Identify strictly causal support & resistance zones up to the last closed bar.

    A local pivot at index `k` is only confirmed once `k + pivot_span <= last_index`,
    guaranteeing zero look-ahead leakage.
    """
    if len(df) < (2 * pivot_span + 1):
        return SupportResistanceLevels(None, None, [], [])

    window = df.iloc[-min(len(df), lookback) :].reset_index(drop=True)
    current_price = float(window["close"].iloc[-1])
    highs = window["high"].to_numpy(dtype=float)
    lows = window["low"].to_numpy(dtype=float)

    raw_res: list[float] = []
    raw_sup: list[float] = []
    n = len(window)
    for idx in range(pivot_span, n - pivot_span):
        left_h = highs[idx - pivot_span : idx]
        right_h = highs[idx + 1 : idx + pivot_span + 1]
        if highs[idx] >= float(np.max(left_h)) and highs[idx] >= float(np.max(right_h)):
            raw_res.append(float(highs[idx]))

        left_l = lows[idx - pivot_span : idx]
        right_l = lows[idx + 1 : idx + pivot_span + 1]
        if lows[idx] <= float(np.min(left_l)) and lows[idx] <= float(np.min(right_l)):
            raw_sup.append(float(lows[idx]))

    # Always include causal prior rolling high/low as outer bounds
    if n >= 2:
        raw_res.append(float(np.max(highs[:-1])))
        raw_sup.append(float(np.min(lows[:-1])))

    supports = sorted({round(v, 4) for v in raw_sup if v <= current_price}, reverse=True)[:5]
    resistances = sorted({round(v, 4) for v in raw_res if v >= current_price})[:5]

    return SupportResistanceLevels(
        nearest_support=supports[0] if supports else None,
        nearest_resistance=resistances[0] if resistances else None,
        support_levels=supports,
        resistance_levels=resistances,
    )


def compute_all_indicators(
    df: pd.DataFrame,
    breakout_lookback: int = 20,
    volume_ma_period: int = 20,
    roc_period: int = 14,
) -> pd.DataFrame:
    """Attach the complete causal technical indicator suite to a copy of OHLCV DataFrame."""
    out = df.copy()
    if out.empty:
        return out

    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    volume = out["volume"].astype(float)

    # EMAs: 9, 20, 50, 200
    out["ema_9"] = compute_ema(close, 9)
    out["ema_20"] = compute_ema(close, 20)
    out["ema_50"] = compute_ema(close, 50)
    out["ema_200"] = compute_ema(close, 200)

    # RSI, MACD, Bollinger Bands, ATR, VWAP, ROC
    out["rsi_14"] = compute_rsi(close, 14)
    macd_line, macd_signal, macd_hist = compute_macd(close, 12, 26, 9)
    out["macd"] = macd_line
    out["macd_signal"] = macd_signal
    out["macd_hist"] = macd_hist

    bb_u, bb_m, bb_l, bb_bw = compute_bollinger_bands(close, 20, 2.0)
    out["bb_upper"] = bb_u
    out["bb_mid"] = bb_m
    out["bb_lower"] = bb_l
    out["bb_bandwidth"] = bb_bw

    out["atr_14"] = compute_atr(out, 14)
    out["vwap"] = compute_vwap(out, 24)
    out["roc"] = compute_roc(close, roc_period)

    # Volume analysis
    out["volume_ma"] = volume.rolling(window=volume_ma_period, min_periods=volume_ma_period).mean()
    out["volume_ratio"] = volume / out["volume_ma"].replace(0.0, np.nan)

    # Strictly causal breakout / breakdown reference levels (shifted by 1 bar!)
    out["prior_high_n"] = high.shift(1).rolling(window=breakout_lookback, min_periods=breakout_lookback).max()
    out["prior_low_n"] = low.shift(1).rolling(window=breakout_lookback, min_periods=breakout_lookback).min()
    out["is_breakout"] = close > out["prior_high_n"]
    out["is_breakdown"] = close < out["prior_low_n"]

    # Price action & causal structure
    candle_range = (high - low).replace(0.0, np.nan)
    out["body_pct"] = (close - out["open"].astype(float)).abs() / candle_range
    out["market_structure"] = compute_causal_structure(out, swing_window=10)

    return out
