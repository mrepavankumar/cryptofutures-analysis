"""Strategy 3: Volume-Confirmed Breakout (Causal Resistance Breakout + Volume Surge + Trend Filter)."""

from __future__ import annotations

import pandas as pd

from core.models import SignalAction
from strategies.base import BaseStrategy, StrategyOutput
from strategies.indicators import compute_all_indicators, compute_atr, compute_ema


class VolumeConfirmedBreakoutStrategy(BaseStrategy):
    """Spot breakout strategy requiring causal resistance break, elevated volume, and EMA support."""

    name: str = "volume_confirmed_breakout"
    min_bars_required: int = 60

    def evaluate(
        self,
        df: pd.DataFrame,
        symbol: str,
        btc_df: pd.DataFrame | None = None,
    ) -> StrategyOutput:
        if len(df) < self.min_bars_required:
            return self._hold(symbol, f"Insufficient bars ({len(df)} < {self.min_bars_required}).")

        lookback = int(self.params.get("lookback_bars", 20))
        vol_ma_p = int(self.params.get("volume_ma_period", 20))
        min_vol_ratio = float(self.params.get("min_volume_ratio", 1.60))
        ema_filter_p = int(self.params.get("ema_filter", 50))
        rsi_min = float(self.params.get("rsi_min", 52.0))
        rsi_max = float(self.params.get("rsi_max", 78.0))
        atr_p = int(self.params.get("atr_period", 14))
        stop_mult = float(self.params.get("stop_atr_multiplier", 1.6))
        target_mult = float(self.params.get("target_atr_multiplier", 3.2))

        if (
            lookback == 20
            and vol_ma_p == 20
            and {"prior_high_n", "prior_low_n", "volume_ratio", "rsi_14", "ema_20", "ema_50", "atr_14"}.issubset(
                df.columns
            )
        ):
            data = df
        else:
            data = compute_all_indicators(df, breakout_lookback=lookback, volume_ma_period=vol_ma_p)

        ema_f_s = data["ema_50"] if ema_filter_p == 50 else compute_ema(data["close"], ema_filter_p)
        atr_s = data["atr_14"] if atr_p == 14 else compute_atr(data, atr_p)

        last = data.iloc[-1]
        close = float(last["close"])
        prior_high = float(last["prior_high_n"])
        prior_low = float(last["prior_low_n"])
        vol_ratio = float(last["volume_ratio"]) if pd.notna(last["volume_ratio"]) else 0.0
        ema_f = float(ema_f_s.iloc[-1])
        ema_20 = float(last["ema_20"])
        rsi = float(last["rsi_14"])
        atr = float(atr_s.iloc[-1])

        if any(pd.isna(v) for v in (prior_high, prior_low, ema_f, ema_20, rsi, atr)) or atr <= 0:
            return self._hold(symbol, "Indicator warm-up incomplete.")

        # Breakdown / failed breakout exit
        if close < ema_20 and (close < prior_low or (close < ema_f and vol_ratio >= 1.2)):
            return StrategyOutput(
                strategy_name=self.name,
                strategy_version=self.version,
                symbol=symbol,
                timeframe=self.timeframe,
                action=SignalAction.SELL,
                entry_price=close,
                confidence=0.67,
                indicators_used=["CLOSE_BELOW_EMA_20", "BREAKDOWN_OR_EMA_LOSS"],
                reasoning=f"Breakout invalidated: close ({close:.2f}) fell below EMA20 ({ema_20:.2f}) with weak structure.",
            )

        broke_resistance = close > prior_high
        strong_volume = vol_ratio >= min_vol_ratio
        above_trend = close > ema_f
        healthy_rsi = rsi_min <= rsi <= rsi_max
        bullish_close = close > float(last["open"])

        if broke_resistance and strong_volume and above_trend and healthy_rsi and bullish_close:
            stop_loss = min(prior_high - 0.5 * atr, close - stop_mult * atr)
            if stop_loss >= close:
                stop_loss = close - stop_mult * atr
            target_price = close + (target_mult * atr)
            risk_dist = close - stop_loss
            rr = (target_price - close) / risk_dist if risk_dist > 0 else 0.0
            conf = min(0.88, 0.60 + min(0.20, (vol_ratio - min_vol_ratio) * 0.15))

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
                    f"BREAKOUT_ABOVE_{lookback}BAR_HIGH",
                    "VOLUME_SURGE",
                    f"ABOVE_EMA_{ema_filter_p}",
                    "RSI_MOMENTUM_ZONE",
                ],
                reasoning=(
                    f"Bullish breakout above {lookback}-bar resistance ({prior_high:.2f}) with "
                    f"{vol_ratio:.2f}x relative volume, above EMA{ema_filter_p} ({ema_f:.2f}), RSI {rsi:.1f}."
                ),
                metadata={"resistance_broken": round(prior_high, 4), "vol_ratio": round(vol_ratio, 2)},
            )

        return self._hold(
            symbol,
            f"No volume breakout (close={close:.2f} vs res={prior_high:.2f}, vol={vol_ratio:.2f}x).",
        )
