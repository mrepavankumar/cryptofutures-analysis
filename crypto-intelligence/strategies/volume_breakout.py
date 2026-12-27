"""Strategy 3: Symmetric Volume-Confirmed Breakout (Long) & Breakdown (Short)."""

from __future__ import annotations

import pandas as pd

from core.models import SignalAction
from strategies.base import BaseStrategy, StrategyOutput
from strategies.indicators import compute_all_indicators, compute_atr, compute_ema


class VolumeConfirmedBreakoutStrategy(BaseStrategy):
    """Symmetric perpetual futures resistance breakout (LONG) and support breakdown (SHORT)."""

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
        rsi_l_min = float(self.params.get("rsi_long_min", 52.0))
        rsi_l_max = float(self.params.get("rsi_long_max", 78.0))
        rsi_s_min = float(self.params.get("rsi_short_min", 22.0))
        rsi_s_max = float(self.params.get("rsi_short_max", 48.0))
        atr_p = int(self.params.get("atr_period", 14))
        stop_mult = float(self.params.get("stop_atr_multiplier", 1.6))
        target_mult = float(self.params.get("target_atr_multiplier", 3.2))

        req = {"prior_high_n", "prior_low_n", "volume_ratio", "rsi_14", "ema_20", "ema_50", "atr_14"}
        if lookback == 20 and vol_ma_p == 20 and req.issubset(df.columns):
            data = df
        else:
            data = compute_all_indicators(df, breakout_lookback=lookback, volume_ma_period=vol_ma_p)

        ema_f_s = data["ema_50"] if ema_filter_p == 50 else compute_ema(data["close"], ema_filter_p)
        atr_s = data["atr_14"] if atr_p == 14 else compute_atr(data, atr_p)

        last = data.iloc[-1]
        close = float(last["close"])
        open_p = float(last["open"])
        prior_high = float(last["prior_high_n"])
        prior_low = float(last["prior_low_n"])
        vol_ratio = float(last["volume_ratio"]) if pd.notna(last["volume_ratio"]) else 0.0
        ema_f = float(ema_f_s.iloc[-1])
        ema_20 = float(last["ema_20"])
        rsi = float(last["rsi_14"])
        atr = float(atr_s.iloc[-1])

        if any(pd.isna(v) for v in (prior_high, prior_low, ema_f, ema_20, rsi, atr)) or atr <= 0:
            return self._hold(symbol, "Indicator warm-up incomplete.")

        strong_vol = vol_ratio >= min_vol_ratio

        # 1. LONG Resistance Breakout
        if close > prior_high and strong_vol and close > ema_f and (rsi_l_min <= rsi <= rsi_l_max) and close > open_p:
            stop_loss = min(prior_high - 0.5 * atr, close - stop_mult * atr)
            if stop_loss >= close:
                stop_loss = close - stop_mult * atr
            target_price = close + (target_mult * atr)
            rr = (target_price - close) / (close - stop_loss) if close > stop_loss else 0.0
            conf = min(0.88, 0.60 + min(0.20, (vol_ratio - min_vol_ratio) * 0.15))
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
                indicators_used=[
                    f"BREAKOUT_ABOVE_{lookback}BAR_HIGH",
                    "VOLUME_SURGE",
                    f"ABOVE_EMA_{ema_filter_p}",
                    "RSI_BULL_MOMENTUM",
                ],
                reasoning=(
                    f"LONG breakout above {lookback}-bar high ({prior_high:.4f}) on {vol_ratio:.2f}x volume, "
                    f"above EMA{ema_filter_p} ({ema_f:.4f}), RSI {rsi:.1f}."
                ),
                metadata={"resistance_broken": round(prior_high, 6), "vol_ratio": round(vol_ratio, 2)},
            )

        # 2. SHORT Support Breakdown
        if (
            self.allow_short
            and close < prior_low
            and strong_vol
            and close < ema_f
            and (rsi_s_min <= rsi <= rsi_s_max)
            and close < open_p
        ):
            stop_loss = max(prior_low + 0.5 * atr, close + stop_mult * atr)
            if stop_loss <= close:
                stop_loss = close + stop_mult * atr
            target_price = max(close - (target_mult * atr), close * 0.50)
            rr = (close - target_price) / (stop_loss - close) if stop_loss > close else 0.0
            conf = min(0.88, 0.60 + min(0.20, (vol_ratio - min_vol_ratio) * 0.15))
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
                indicators_used=[
                    f"BREAKDOWN_BELOW_{lookback}BAR_LOW",
                    "VOLUME_SURGE",
                    f"BELOW_EMA_{ema_filter_p}",
                    "RSI_BEAR_MOMENTUM",
                ],
                reasoning=(
                    f"SHORT breakdown below {lookback}-bar support ({prior_low:.4f}) on {vol_ratio:.2f}x volume, "
                    f"below EMA{ema_filter_p} ({ema_f:.4f}), RSI {rsi:.1f}."
                ),
                metadata={"support_broken": round(prior_low, 6), "vol_ratio": round(vol_ratio, 2)},
            )

        # 3. Failed breakout / breakdown exit signals
        if close < ema_20 and close < ema_f and vol_ratio >= 1.2:
            return StrategyOutput(
                strategy_name=self.name,
                strategy_version=self.version,
                symbol=symbol,
                timeframe=self.timeframe,
                action=SignalAction.CLOSE_LONG,
                entry_price=round(close, 6),
                confidence=0.67,
                indicators_used=["CLOSE_BELOW_EMA_20", "BELOW_TREND_EMA_WITH_VOLUME"],
                reasoning=f"Close Long: close ({close:.4f}) broke below EMA20 and EMA{ema_filter_p} on elevated volume.",
            )
        if close > ema_20 and close > ema_f and vol_ratio >= 1.2:
            return StrategyOutput(
                strategy_name=self.name,
                strategy_version=self.version,
                symbol=symbol,
                timeframe=self.timeframe,
                action=SignalAction.CLOSE_SHORT,
                entry_price=round(close, 6),
                confidence=0.67,
                indicators_used=["CLOSE_ABOVE_EMA_20", "ABOVE_TREND_EMA_WITH_VOLUME"],
                reasoning=f"Close Short: close ({close:.4f}) reclaimed EMA20 and EMA{ema_filter_p} on elevated volume.",
            )

        return self._hold(
            symbol,
            f"No volume breakout/breakdown (close={close:.4f}, high={prior_high:.4f}, low={prior_low:.4f}, vol={vol_ratio:.2f}x).",
        )
