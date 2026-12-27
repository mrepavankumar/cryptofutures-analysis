"""Strategy 2: RSI Mean-Reversion (Oversold RSI Turn + Lower Bollinger Band + Crash Filter)."""

from __future__ import annotations

import pandas as pd

from core.models import SignalAction
from strategies.base import BaseStrategy, StrategyOutput
from strategies.indicators import compute_all_indicators, compute_atr, compute_bollinger_bands, compute_ema, compute_rsi


class RSIMeanReversionStrategy(BaseStrategy):
    """Spot mean-reversion strategy avoiding falling knives via RSI uptick, BB band & EMA200 guard."""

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

        data = (
            df
            if {"rsi_14", "bb_lower", "bb_mid", "bb_upper", "atr_14"}.issubset(df.columns)
            else compute_all_indicators(df)
        )

        rsi_p = int(self.params.get("rsi_period", 14))
        rsi_oversold = float(self.params.get("rsi_oversold", 32.0))
        rsi_exit = float(self.params.get("rsi_exit", 62.0))
        bb_p = int(self.params.get("bb_period", 20))
        bb_std = float(self.params.get("bb_std", 2.0))
        ema_filter_p = int(self.params.get("ema_trend_filter", 200))
        max_below_ema = float(self.params.get("max_distance_below_ema200_pct", 0.12))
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
        low = float(last["low"])
        prev_low = float(prev["low"])
        rsi = float(rsi_s.iloc[-1])
        prev_rsi = float(rsi_s.iloc[-2])
        bb_lower = float(bb_lower_s.iloc[-1])
        prev_bb_lower = float(bb_lower_s.iloc[-2])
        bb_mid = float(bb_mid_s.iloc[-1])
        atr = float(atr_s.iloc[-1])
        ema_f = float(ema_filter_s.iloc[-1]) if pd.notna(ema_filter_s.iloc[-1]) else None

        if any(pd.isna(v) for v in (rsi, prev_rsi, bb_lower, bb_mid, atr)) or atr <= 0:
            return self._hold(symbol, "Indicator warm-up incomplete.")

        # Exit condition: mean reversion achieved (RSI recovered AND price reclaimed BB mid/upper)
        if rsi >= rsi_exit and close >= bb_mid:
            return StrategyOutput(
                strategy_name=self.name,
                strategy_version=self.version,
                symbol=symbol,
                timeframe=self.timeframe,
                action=SignalAction.SELL,
                entry_price=close,
                confidence=0.66,
                indicators_used=["RSI_OVERBOUGHT_EXIT", "BOLLINGER_MID_RECLAIMED"],
                reasoning=f"Mean-reversion exit: RSI recovered to {rsi:.1f} (>= {rsi_exit}) and close >= BB mid ({bb_mid:.2f}).",
            )

        # Entry conditions (oversold + turn upward + BB lower touch + non-crash guard)
        rsi_rebounding = prev_rsi <= rsi_oversold and rsi > prev_rsi and rsi < 45.0
        touched_lower_bb = (low <= bb_lower * 1.005) or (prev_low <= prev_bb_lower * 1.005)
        bullish_reclaim = close > float(last["open"]) or close >= bb_lower
        not_crashing = True if ema_f is None else (close >= ema_f * (1.0 - max_below_ema))

        if rsi_rebounding and touched_lower_bb and bullish_reclaim and not_crashing:
            stop_loss = min(low, close - stop_mult * atr)
            if stop_loss >= close:
                stop_loss = close - stop_mult * atr
            risk_dist = close - stop_loss
            target_price = max(bb_mid, close + (target_rr * risk_dist))
            rr = (target_price - close) / risk_dist if risk_dist > 0 else 0.0
            if rr < 1.5:
                return self._hold(symbol, f"Mean-reversion R:R too low ({rr:.2f} < 1.50).")

            conf = min(
                0.84,
                0.56 + max(0.0, (rsi_oversold - prev_rsi) * 0.015) + (0.06 if close > float(last["open"]) else 0.0),
            )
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
                indicators_used=["RSI_OVERSOLD_REBOUND", "BOLLINGER_LOWER_BAND_TOUCH", "NON_CRASH_EMA_FILTER"],
                reasoning=(
                    f"RSI rebounded from {prev_rsi:.1f} to {rsi:.1f} after testing lower Bollinger Band "
                    f"({bb_lower:.2f}); price structure remains within crash guard."
                ),
                metadata={"prev_rsi": round(prev_rsi, 2), "rsi": round(rsi, 2), "bb_lower": round(bb_lower, 4)},
            )

        return self._hold(
            symbol,
            f"No mean-reversion entry (rsi={rsi:.1f}, prev_rsi={prev_rsi:.1f}, bb_touch={touched_lower_bb}, guard={not_crashing}).",
        )
