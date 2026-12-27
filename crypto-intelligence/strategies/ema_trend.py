"""Strategy 1: Symmetric Long/Short EMA Trend-Following (EMA 9/20/50/200 + MACD + RSI + Volume)."""

from __future__ import annotations

import pandas as pd

from core.models import SignalAction
from strategies.base import BaseStrategy, StrategyOutput
from strategies.indicators import compute_all_indicators, compute_atr, compute_ema


class EMATrendFollowingStrategy(BaseStrategy):
    """Symmetric Long/Short perpetual futures trend-following strategy."""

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

        required = {"ema_9", "ema_20", "ema_50", "macd_hist", "rsi_14", "atr_14", "volume_ratio"}
        data = df if required.issubset(df.columns) else compute_all_indicators(df)

        fast_p = int(self.params.get("ema_fast", 9))
        mid_p = int(self.params.get("ema_mid", 20))
        slow_p = int(self.params.get("ema_slow", 50))
        trend_p = int(self.params.get("ema_trend", 200))
        rsi_l_min = float(self.params.get("rsi_long_min", 48.0))
        rsi_l_max = float(self.params.get("rsi_long_max", 72.0))
        rsi_s_min = float(self.params.get("rsi_short_min", 28.0))
        rsi_s_max = float(self.params.get("rsi_short_max", 52.0))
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

        vol_ok = vol_ratio >= min_vol_ratio

        # 1. LONG Entry
        bull_aligned = ef > em > es and close > ef
        bull_macro = (close > et) if et is not None else (es >= es_prev)
        bull_macd = macd_h > 0 and macd_h >= prev_macd_h
        bull_rsi = rsi_l_min <= rsi <= rsi_l_max

        if bull_aligned and bull_macro and bull_macd and bull_rsi and vol_ok:
            stop_loss = max(close - (stop_mult * atr), close * 0.85)
            target_price = close + (target_mult * atr)
            rr = (target_price - close) / (close - stop_loss) if close > stop_loss else 0.0
            conf = min(
                0.88,
                0.58 + (0.08 if et is not None and close > et else 0.0) + min(0.15, (vol_ratio - 1.0) * 0.2),
            )
            indicators = [
                f"EMA_{fast_p}_{mid_p}_{slow_p}_BULL_ALIGNED",
                "MACD_HIST_RISING",
                "RSI_BULL_TREND",
                "VOLUME_CONFIRMED",
            ]
            if et is not None:
                indicators.append(f"ABOVE_EMA_{trend_p}")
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
                indicators_used=indicators,
                reasoning=(
                    f"LONG EMA trend: EMA{fast_p} ({ef:.4f}) > EMA{mid_p} ({em:.4f}) > EMA{slow_p} ({es:.4f}), "
                    f"rising MACD hist ({macd_h:.5f}), RSI {rsi:.1f}, vol {vol_ratio:.2f}x."
                ),
                metadata={"rsi": round(rsi, 2), "vol_ratio": round(vol_ratio, 2), "atr": round(atr, 6)},
            )

        # 2. SHORT Entry (symmetric bearish alignment)
        bear_aligned = ef < em < es and close < ef
        bear_macro = (close < et) if et is not None else (es <= es_prev)
        bear_macd = macd_h < 0 and macd_h <= prev_macd_h
        bear_rsi = rsi_s_min <= rsi <= rsi_s_max

        if self.allow_short and bear_aligned and bear_macro and bear_macd and bear_rsi and vol_ok:
            stop_loss = min(close + (stop_mult * atr), close * 1.15)
            target_price = max(close - (target_mult * atr), close * 0.50)
            rr = (close - target_price) / (stop_loss - close) if stop_loss > close else 0.0
            conf = min(
                0.88,
                0.58 + (0.08 if et is not None and close < et else 0.0) + min(0.15, (vol_ratio - 1.0) * 0.2),
            )
            indicators = [
                f"EMA_{fast_p}_{mid_p}_{slow_p}_BEAR_ALIGNED",
                "MACD_HIST_FALLING",
                "RSI_BEAR_TREND",
                "VOLUME_CONFIRMED",
            ]
            if et is not None:
                indicators.append(f"BELOW_EMA_{trend_p}")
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
                indicators_used=indicators,
                reasoning=(
                    f"SHORT EMA trend: EMA{fast_p} ({ef:.4f}) < EMA{mid_p} ({em:.4f}) < EMA{slow_p} ({es:.4f}), "
                    f"falling MACD hist ({macd_h:.5f}), RSI {rsi:.1f}, vol {vol_ratio:.2f}x."
                ),
                metadata={"rsi": round(rsi, 2), "vol_ratio": round(vol_ratio, 2), "atr": round(atr, 6)},
            )

        # 3. Trend-break exit signals for existing positions
        if ef < em and macd_h < 0 and close < em:
            return StrategyOutput(
                strategy_name=self.name,
                strategy_version=self.version,
                symbol=symbol,
                timeframe=self.timeframe,
                action=SignalAction.CLOSE_LONG,
                entry_price=round(close, 6),
                confidence=0.68,
                indicators_used=["EMA_FAST_BELOW_MID", "MACD_HIST_NEGATIVE", "CLOSE_BELOW_EMA_MID"],
                reasoning=f"Close Long: EMA{fast_p} crossed below EMA{mid_p} with negative MACD histogram.",
            )
        if ef > em and macd_h > 0 and close > em:
            return StrategyOutput(
                strategy_name=self.name,
                strategy_version=self.version,
                symbol=symbol,
                timeframe=self.timeframe,
                action=SignalAction.CLOSE_SHORT,
                entry_price=round(close, 6),
                confidence=0.68,
                indicators_used=["EMA_FAST_ABOVE_MID", "MACD_HIST_POSITIVE", "CLOSE_ABOVE_EMA_MID"],
                reasoning=f"Close Short: EMA{fast_p} crossed above EMA{mid_p} with positive MACD histogram.",
            )

        return self._hold(
            symbol,
            f"No EMA trend entry (bull={bull_aligned}, bear={bear_aligned}, rsi={rsi:.1f}, vol={vol_ratio:.2f}x).",
        )
