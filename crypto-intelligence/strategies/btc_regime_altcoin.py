"""Strategy 5: BTC Market-Regime-Based Altcoin Trading.

Only trades altcoins long when Bitcoin (BTC) is confirmed in a BULLISH trend regime
and the target altcoin demonstrates positive causal relative strength vs BTC plus
healthy trend, RSI, and volume structure.
"""

from __future__ import annotations

import pandas as pd

from core.models import MarketRegime, SignalAction
from strategies.base import BaseStrategy, StrategyOutput
from strategies.indicators import compute_all_indicators, compute_atr, compute_ema


def classify_btc_regime(
    btc_df: pd.DataFrame,
    ema_fast: int = 20,
    ema_slow: int = 50,
    ema_trend: int = 200,
) -> MarketRegime:
    """Deterministically classify BTC market regime using strictly causal EMAs."""
    if len(btc_df) < max(ema_slow + 2, 55):
        return MarketRegime.UNKNOWN

    close = btc_df["close"].astype(float)
    ef = btc_df["ema_20"] if ema_fast == 20 and "ema_20" in btc_df.columns else compute_ema(close, ema_fast)
    es = btc_df["ema_50"] if ema_slow == 50 and "ema_50" in btc_df.columns else compute_ema(close, ema_slow)
    et = btc_df["ema_200"] if ema_trend == 200 and "ema_200" in btc_df.columns else compute_ema(close, ema_trend)

    c_val = float(close.iloc[-1])
    ef_val = float(ef.iloc[-1])
    es_val = float(es.iloc[-1])
    et_val = float(et.iloc[-1]) if pd.notna(et.iloc[-1]) else None

    if pd.isna(ef_val) or pd.isna(es_val):
        return MarketRegime.UNKNOWN

    above_macro = True if et_val is None else (c_val >= et_val)
    below_macro = False if et_val is None else (c_val < et_val)

    if c_val > ef_val > es_val and above_macro:
        return MarketRegime.BULLISH
    if c_val < ef_val < es_val and (below_macro or et_val is None):
        return MarketRegime.BEARISH
    return MarketRegime.SIDEWAYS


class BTCRegimeAltcoinStrategy(BaseStrategy):
    """Regime-gated altcoin relative-strength strategy anchored on Bitcoin market condition."""

    name: str = "btc_regime_altcoin"
    min_bars_required: int = 60

    def evaluate(
        self,
        df: pd.DataFrame,
        symbol: str,
        btc_df: pd.DataFrame | None = None,
    ) -> StrategyOutput:
        if len(df) < self.min_bars_required:
            return self._hold(symbol, f"Insufficient altcoin bars ({len(df)} < {self.min_bars_required}).")

        if symbol.upper().startswith("BTC/"):
            return self._hold(symbol, "BTCRegimeAltcoinStrategy targets non-BTC altcoins only.")

        if btc_df is None or len(btc_df) < self.min_bars_required:
            return self._hold(symbol, "BTC benchmark candles unavailable for regime gating.")

        btc_fast = int(self.params.get("btc_ema_fast", 20))
        btc_slow = int(self.params.get("btc_ema_slow", 50))
        btc_trend = int(self.params.get("btc_ema_trend", 200))
        rs_lookback = int(self.params.get("rs_lookback_bars", 24))
        min_rs_pct = float(self.params.get("min_relative_strength_pct", 0.015))
        rsi_min = float(self.params.get("alt_rsi_min", 48.0))
        rsi_max = float(self.params.get("alt_rsi_max", 70.0))
        min_vol_ratio = float(self.params.get("min_volume_ratio", 1.15))
        atr_p = int(self.params.get("atr_period", 14))
        stop_mult = float(self.params.get("stop_atr_multiplier", 1.8))
        target_mult = float(self.params.get("target_atr_multiplier", 3.4))

        btc_regime = classify_btc_regime(btc_df, btc_fast, btc_slow, btc_trend)

        data = (
            df
            if {"ema_20", "ema_50", "rsi_14", "atr_14", "volume_ratio"}.issubset(df.columns)
            else compute_all_indicators(df)
        )
        atr_s = data["atr_14"] if atr_p == 14 else compute_atr(data, atr_p)

        last = data.iloc[-1]
        close = float(last["close"])
        ema_20 = float(last["ema_20"])
        ema_50 = float(last["ema_50"])
        rsi = float(last["rsi_14"])
        vol_ratio = float(last["volume_ratio"]) if pd.notna(last["volume_ratio"]) else 1.0
        atr = float(atr_s.iloc[-1])

        if any(pd.isna(v) for v in (ema_20, ema_50, rsi, atr)) or atr <= 0:
            return self._hold(symbol, "Indicator warm-up incomplete.")

        # Causal relative strength: altcoin N-bar return minus BTC N-bar return
        alt_ret = (close - float(data["close"].iloc[-rs_lookback - 1])) / float(data["close"].iloc[-rs_lookback - 1])
        btc_close = float(btc_df["close"].iloc[-1])
        btc_prev = float(btc_df["close"].iloc[-rs_lookback - 1])
        btc_ret = (btc_close - btc_prev) / btc_prev if btc_prev > 0 else 0.0
        rel_strength = alt_ret - btc_ret

        # Exit when BTC turns bearish OR alt loses trend & relative strength
        if btc_regime == MarketRegime.BEARISH and close < ema_20:
            return StrategyOutput(
                strategy_name=self.name,
                strategy_version=self.version,
                symbol=symbol,
                timeframe=self.timeframe,
                action=SignalAction.SELL,
                entry_price=close,
                confidence=0.74,
                indicators_used=["BTC_REGIME_BEARISH", "ALT_BELOW_EMA_20"],
                reasoning=f"Risk-off exit: BTC regime flipped BEARISH while {symbol} fell below EMA20.",
                metadata={"btc_regime": btc_regime.value, "relative_strength_pct": round(rel_strength * 100, 2)},
            )

        if close < ema_20 and rel_strength < -0.01:
            return StrategyOutput(
                strategy_name=self.name,
                strategy_version=self.version,
                symbol=symbol,
                timeframe=self.timeframe,
                action=SignalAction.SELL,
                entry_price=close,
                confidence=0.66,
                indicators_used=["ALT_BELOW_EMA_20", "RELATIVE_STRENGTH_NEGATIVE"],
                reasoning=f"Altcoin leadership lost: close < EMA20 and RS vs BTC dropped to {rel_strength * 100:.2f}%.",
                metadata={"btc_regime": btc_regime.value, "relative_strength_pct": round(rel_strength * 100, 2)},
            )

        # Gate strictly on BULLISH BTC regime for long entries
        if btc_regime != MarketRegime.BULLISH:
            return self._hold(
                symbol,
                f"Altcoin entry blocked: BTC regime is {btc_regime.value} (requires BULLISH).",
                metadata={"btc_regime": btc_regime.value, "relative_strength_pct": round(rel_strength * 100, 2)},
            )

        rs_ok = rel_strength >= min_rs_pct
        trend_ok = close > ema_20 > ema_50
        rsi_ok = rsi_min <= rsi <= rsi_max
        vol_ok = vol_ratio >= min_vol_ratio

        if rs_ok and trend_ok and rsi_ok and vol_ok:
            stop_loss = close - (stop_mult * atr)
            target_price = close + (target_mult * atr)
            risk_dist = close - stop_loss
            rr = (target_price - close) / risk_dist if risk_dist > 0 else 0.0
            conf = min(0.86, 0.60 + min(0.15, rel_strength * 2.0) + min(0.08, (vol_ratio - 1.0) * 0.1))

            return StrategyOutput(
                strategy_name=self.name,
                strategy_version=self.version,
                symbol=symbol,
                timeframe=self.timeframe,
                action=SignalAction.BUY,
                entry_price=round(close, 4),
                stop_loss=round(stop_loss, 4),
                target_price=round(target_price, 4),
                risk_reward=round(rr, 2),
                confidence=round(conf, 3),
                indicators_used=[
                    "BTC_REGIME_BULLISH",
                    "ALT_RELATIVE_STRENGTH_OUTPERFORMANCE",
                    "ALT_EMA_20_ABOVE_EMA_50",
                    "VOLUME_CONFIRMED",
                ],
                reasoning=(
                    f"BTC regime BULLISH; {symbol} outperforms BTC by +{rel_strength * 100:.2f}% over {rs_lookback} bars, "
                    f"EMA20 > EMA50, RSI {rsi:.1f}, vol {vol_ratio:.2f}x."
                ),
                metadata={
                    "btc_regime": btc_regime.value,
                    "relative_strength_pct": round(rel_strength * 100, 2),
                    "vol_ratio": round(vol_ratio, 2),
                },
            )

        return self._hold(
            symbol,
            f"BTC BULLISH but altcoin criteria unmet (rs={rel_strength * 100:.2f}%, trend={trend_ok}, rsi={rsi:.1f}, vol={vol_ratio:.2f}x).",
            metadata={"btc_regime": btc_regime.value, "relative_strength_pct": round(rel_strength * 100, 2)},
        )
