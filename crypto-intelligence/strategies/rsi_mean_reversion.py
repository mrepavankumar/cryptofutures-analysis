"""Strategy 2: Symmetric Long/Short RSI Mean-Reversion (RSI Rebound/Reject + Bollinger Bands + EMA200 Guard)."""

from __future__ import annotations

import pandas as pd

from core.models import SignalAction
from strategies.base import BaseStrategy, StrategyOutput
from strategies.indicators import (
    compute_all_indicators,
    compute_atr,
    compute_bollinger_bands,
    compute_ema,
    compute_rsi,
)


class RSIMeanReversionStrategy(BaseStrategy):
    """Symmetric Long oversold / Short overbought perpetual futures mean-reversion strategy."""

    name: str = "rsi_mean_reversion"
    min_bars_required: int = 50

    def evaluate(
        self,
        df: pd.DataFrame,
        symbol: str,
        btc_df: pd.DataFrame | None = None,
    ) -> StrategyOutput:
        if len(df) < self.min_bars_required:
            return self._hold(symbol, f"Insufficient bars ({len(df)} < {self.min_bars_required}).")

        required = {"rsi_14", "bb_lower", "bb_mid", "bb_upper", "atr_14"}
        data = df if required.issubset(df.columns) else compute_all_indicators(df)

        rsi_p = int(self.params.get("rsi_period", 14))
        rsi_oversold = float(self.params.get("rsi_oversold", 32.0))
        rsi_overbought = float(self.params.get("rsi_overbought", 68.0))
        rsi_long_exit = float(self.params.get("rsi_long_exit", 60.0))
        rsi_short_exit = float(self.params.get("rsi_short_exit", 40.0))
        bb_p = int(self.params.get("bb_period", 20))
        bb_std = float(self.params.get("bb_std", 2.0))
        ema_filter_p = int(self.params.get("ema_trend_filter", 200))
        max_dist_ema = float(self.params.get("max_distance_from_ema200_pct", 0.14))
        atr_p = int(self.params.get("atr_period", 14))
        stop_mult = float(self.params.get("stop_atr_multiplier", 1.5))
        target_rr = float(self.params.get("target_rr", 2.0))

        rsi_s = data["rsi_14"] if rsi_p == 14 else compute_rsi(data["close"], rsi_p)
        if bb_p == 20 and bb_std == 2.0 and "bb_lower" in data.columns:
            bb_lower_s, bb_mid_s, bb_upper_s = data["bb_lower"], data["bb_mid"], data["bb_upper"]
        else:
            bb_upper_s, bb_mid_s, bb_lower_s, _ = compute_bollinger_bands(data["close"], bb_p, bb_std)
        ema_filter_s = (
            data["ema_200"]
            if ema_filter_p == 200 and "ema_200" in data.columns
            else compute_ema(data["close"], ema_filter_p)
        )
        atr_s = data["atr_14"] if atr_p == 14 else compute_atr(data, atr_p)

        last = data.iloc[-1]
        prev = data.iloc[-2]
        close = float(last["close"])
        open_p = float(last["open"])
        high = float(last["high"])
        low = float(last["low"])
        prev_high = float(prev["high"])
        prev_low = float(prev["low"])
        rsi = float(rsi_s.iloc[-1])
        prev_rsi = float(rsi_s.iloc[-2])
        bb_lower = float(bb_lower_s.iloc[-1])
        prev_bb_lower = float(bb_lower_s.iloc[-2])
        bb_mid = float(bb_mid_s.iloc[-1])
        bb_upper = float(bb_upper_s.iloc[-1])
        prev_bb_upper = float(bb_upper_s.iloc[-2])
        atr = float(atr_s.iloc[-1])
        ema_f = float(ema_filter_s.iloc[-1]) if pd.notna(ema_filter_s.iloc[-1]) else None

        if any(pd.isna(v) for v in (rsi, prev_rsi, bb_lower, bb_mid, bb_upper, atr)) or atr <= 0:
            return self._hold(symbol, "Indicator warm-up incomplete.")

        # 1. LONG Entry: oversold rebound off lower BB within crash guard
        rsi_rebounding = prev_rsi <= rsi_oversold and rsi > prev_rsi and rsi < 45.0
        touched_lower_bb = (low <= bb_lower * 1.005) or (prev_low <= prev_bb_lower * 1.005)
        bull_reclaim = close > open_p or close >= bb_lower
        not_crashing = True if ema_f is None else (close >= ema_f * (1.0 - max_dist_ema))

        if rsi_rebounding and touched_lower_bb and bull_reclaim and not_crashing:
            stop_loss = min(low, close - stop_mult * atr)
            if stop_loss >= close:
                stop_loss = close - stop_mult * atr
            risk_dist = close - stop_loss
            target_price = max(bb_mid, close + (target_rr * risk_dist))
            rr = (target_price - close) / risk_dist if risk_dist > 0 else 0.0
            if rr >= 1.5:
                conf = min(0.84, 0.56 + max(0.0, (rsi_oversold - prev_rsi) * 0.015) + (0.06 if close > open_p else 0.0))
                return StrategyOutput(
                    strategy_name=self.name,
                    strategy_version=self.version,
                    symbol=symbol,
                    timeframe=self.timeframe,
                    action=SignalAction.LONG,
                    entry_price=round(close, 6),
                    stop_loss=round(stop_loss, 6),
                    target_price=round(target_price, 6),
                    risk_reward=round(rr, 2),
                    confidence=round(conf, 3),
                    indicators_used=["RSI_OVERSOLD_REBOUND", "BOLLINGER_LOWER_BAND_TOUCH", "NON_CRASH_EMA_FILTER"],
                    reasoning=(
                        f"LONG mean-reversion: RSI rebounded {prev_rsi:.1f} -> {rsi:.1f} off lower BB ({bb_lower:.4f})."
                    ),
                    metadata={"prev_rsi": round(prev_rsi, 2), "rsi": round(rsi, 2), "bb_lower": round(bb_lower, 6)},
                )

        # 2. SHORT Entry: overbought rejection off upper BB within parabolic-squeeze guard
        rsi_rejecting = prev_rsi >= rsi_overbought and rsi < prev_rsi and rsi > 55.0
        touched_upper_bb = (high >= bb_upper * 0.995) or (prev_high >= prev_bb_upper * 0.995)
        bear_reclaim = close < open_p or close <= bb_upper
        not_parabolic = True if ema_f is None else (close <= ema_f * (1.0 + max_dist_ema))

        if self.allow_short and rsi_rejecting and touched_upper_bb and bear_reclaim and not_parabolic:
            stop_loss = max(high, close + stop_mult * atr)
            if stop_loss <= close:
                stop_loss = close + stop_mult * atr
            risk_dist = stop_loss - close
            target_price = min(bb_mid, close - (target_rr * risk_dist))
            if target_price <= 0:
                target_price = close * 0.85
            rr = (close - target_price) / risk_dist if risk_dist > 0 else 0.0
            if rr >= 1.5:
                conf = min(
                    0.84,
                    0.56 + max(0.0, (prev_rsi - rsi_overbought) * 0.015) + (0.06 if close < open_p else 0.0),
                )
                return StrategyOutput(
                    strategy_name=self.name,
                    strategy_version=self.version,
                    symbol=symbol,
                    timeframe=self.timeframe,
                    action=SignalAction.SHORT,
                    entry_price=round(close, 6),
                    stop_loss=round(stop_loss, 6),
                    target_price=round(target_price, 6),
                    risk_reward=round(rr, 2),
                    confidence=round(conf, 3),
                    indicators_used=["RSI_OVERBOUGHT_REJECTION", "BOLLINGER_UPPER_BAND_TOUCH", "EMA_STRETCH_GUARD"],
                    reasoning=(
                        f"SHORT mean-reversion: RSI rolled over {prev_rsi:.1f} -> {rsi:.1f} at upper BB ({bb_upper:.4f})."
                    ),
                    metadata={"prev_rsi": round(prev_rsi, 2), "rsi": round(rsi, 2), "bb_upper": round(bb_upper, 6)},
                )

        # 3. Mean-reversion exit signals
        if rsi >= rsi_long_exit and close >= bb_mid:
            return StrategyOutput(
                strategy_name=self.name,
                strategy_version=self.version,
                symbol=symbol,
                timeframe=self.timeframe,
                action=SignalAction.CLOSE_LONG,
                entry_price=round(close, 6),
                confidence=0.66,
                indicators_used=["RSI_LONG_MEAN_EXIT", "BOLLINGER_MID_RECLAIMED"],
                reasoning=f"Close Long: RSI recovered to {rsi:.1f} (>= {rsi_long_exit}) above BB mid ({bb_mid:.4f}).",
            )
        if rsi <= rsi_short_exit and close <= bb_mid:
            return StrategyOutput(
                strategy_name=self.name,
                strategy_version=self.version,
                symbol=symbol,
                timeframe=self.timeframe,
                action=SignalAction.CLOSE_SHORT,
                entry_price=round(close, 6),
                confidence=0.66,
                indicators_used=["RSI_SHORT_MEAN_EXIT", "BOLLINGER_MID_REVERTED"],
                reasoning=f"Close Short: RSI reverted to {rsi:.1f} (<= {rsi_short_exit}) below BB mid ({bb_mid:.4f}).",
            )

        return self._hold(
            symbol,
            f"No mean-reversion entry (rsi={rsi:.1f}, prev_rsi={prev_rsi:.1f}, lower_bb={touched_lower_bb}, upper_bb={touched_upper_bb}).",
        )
