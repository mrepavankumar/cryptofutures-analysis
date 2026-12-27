"""Strategy 1: EMA Trend-Following (Multi-EMA Alignment + MACD + RSI + Volume)."""

from __future__ import annotations

import pandas as pd

from core.models import SignalAction
from strategies.base import BaseStrategy, StrategyOutput
from strategies.indicators import compute_all_indicators, compute_atr, compute_ema


class EMATrendFollowingStrategy(BaseStrategy):
    """Spot trend-following strategy requiring multi-EMA alignment plus momentum & volume confirmation."""

    name: str = "ema_trend_following"
    min_bars_required: int = 60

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
            if {"ema_9", "ema_20", "ema_50", "macd_hist", "rsi_14", "atr_14", "volume_ratio"}.issubset(df.columns)
            else compute_all_indicators(df)
        )

        fast_p = int(self.params.get("ema_fast", 9))
        mid_p = int(self.params.get("ema_mid", 20))
        slow_p = int(self.params.get("ema_slow", 50))
        trend_p = int(self.params.get("ema_trend", 200))
        rsi_min = float(self.params.get("rsi_min", 48.0))
        rsi_max = float(self.params.get("rsi_max", 72.0))
        min_vol_ratio = float(self.params.get("min_volume_ratio", 1.10))
        atr_period = int(self.params.get("atr_period", 14))
        stop_mult = float(self.params.get("stop_atr_multiplier", 1.8))
        target_mult = float(self.params.get("target_atr_multiplier", 3.2))

        ema_fast_s = data["ema_9"] if fast_p == 9 else compute_ema(data["close"], fast_p)
        ema_mid_s = data["ema_20"] if mid_p == 20 else compute_ema(data["close"], mid_p)
        ema_slow_s = data["ema_50"] if slow_p == 50 else compute_ema(data["close"], slow_p)
        ema_trend_s = (
            data["ema_200"] if trend_p == 200 and "ema_200" in data.columns else compute_ema(data["close"], trend_p)
        )
        atr_s = data["atr_14"] if atr_period == 14 else compute_atr(data, atr_period)

        last = data.iloc[-1]
        prev = data.iloc[-2]
        close = float(last["close"])
        ef, em, es = float(ema_fast_s.iloc[-1]), float(ema_mid_s.iloc[-1]), float(ema_slow_s.iloc[-1])
        es_prev = float(ema_slow_s.iloc[-2])
        et = float(ema_trend_s.iloc[-1]) if pd.notna(ema_trend_s.iloc[-1]) else None
        macd_h = float(last["macd_hist"])
        prev_macd_h = float(prev["macd_hist"])
        rsi = float(last["rsi_14"])
        vol_ratio = float(last["volume_ratio"]) if pd.notna(last["volume_ratio"]) else 1.0
        atr = float(atr_s.iloc[-1])

        if any(pd.isna(v) for v in (ef, em, es, macd_h, prev_macd_h, rsi, atr)) or atr <= 0:
            return self._hold(symbol, "Indicator warm-up incomplete.")

        # Exit condition (requires 2+ bearish confirmations)
        if ef < em and macd_h < 0 and close < em:
            return StrategyOutput(
                strategy_name=self.name,
                strategy_version=self.version,
                symbol=symbol,
                timeframe=self.timeframe,
                action=SignalAction.SELL,
                entry_price=close,
                confidence=0.68,
                indicators_used=["EMA_9_BELOW_EMA_20", "MACD_HIST_NEGATIVE", "CLOSE_BELOW_EMA_20"],
                reasoning=(
                    f"Trend breakdown: EMA{fast_p} ({ef:.2f}) < EMA{mid_p} ({em:.2f}), "
                    f"MACD hist negative ({macd_h:.4f}), close below EMA{mid_p}."
                ),
            )

        # Entry condition (multi-factor confluence)
        ema_aligned = ef > em > es and close > ef
        macro_ok = (close > et) if et is not None else (es >= es_prev)
        macd_ok = macd_h > 0 and macd_h >= prev_macd_h
        rsi_ok = rsi_min <= rsi <= rsi_max
        vol_ok = vol_ratio >= min_vol_ratio

        if ema_aligned and macro_ok and macd_ok and rsi_ok and vol_ok:
            stop_loss = max(close - (stop_mult * atr), close * 0.85)
            risk_dist = close - stop_loss
            target_price = close + (target_mult * atr)
            rr = (target_price - close) / risk_dist if risk_dist > 0 else 0.0
            conf = min(
                0.88, 0.58 + (0.08 if et is not None and close > et else 0.0) + min(0.15, (vol_ratio - 1.0) * 0.2)
            )
            indicators = [
                f"EMA_{fast_p}_{mid_p}_{slow_p}_ALIGNED",
                "MACD_HIST_RISING",
                "RSI_TREND_ZONE",
                "VOLUME_CONFIRMED",
            ]
            if et is not None:
                indicators.append(f"ABOVE_EMA_{trend_p}")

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
                indicators_used=indicators,
                reasoning=(
                    f"Bullish EMA alignment ({ef:.2f} > {em:.2f} > {es:.2f}), rising positive MACD hist "
                    f"({macd_h:.4f}), RSI {rsi:.1f} in [{rsi_min:.0f}, {rsi_max:.0f}], vol ratio {vol_ratio:.2f}x."
                ),
                metadata={"rsi": round(rsi, 2), "vol_ratio": round(vol_ratio, 2), "atr": round(atr, 4)},
            )

        return self._hold(
            symbol,
            f"No EMA trend setup (aligned={ema_aligned}, macro={macro_ok}, macd={macd_ok}, rsi={rsi:.1f}, vol={vol_ratio:.2f}x).",
        )
