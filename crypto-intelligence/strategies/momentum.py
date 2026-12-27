"""Strategy 4: Symmetric Long/Short Momentum Trading (ROC + MACD Expansion + EMA/VWAP Persistence)."""

from __future__ import annotations

import pandas as pd

from core.models import SignalAction
from strategies.base import BaseStrategy, StrategyOutput
from strategies.indicators import compute_all_indicators, compute_atr, compute_ema, compute_roc


class MomentumTradingStrategy(BaseStrategy):
    """Symmetric perpetual futures time-series momentum strategy."""

    name: str = "momentum_trading"
    min_bars_required: int = 60

    def evaluate(
        self,
        df: pd.DataFrame,
        symbol: str,
        btc_df: pd.DataFrame | None = None,
    ) -> StrategyOutput:
        if len(df) < self.min_bars_required:
            return self._hold(symbol, f"Insufficient bars ({len(df)} < {self.min_bars_required}).")

        roc_p = int(self.params.get("roc_period", 14))
        min_roc = float(self.params.get("min_roc_pct", 0.05))
        ema_short_p = int(self.params.get("ema_short", 20))
        ema_long_p = int(self.params.get("ema_long", 50))
        rsi_l_min = float(self.params.get("rsi_long_min", 55.0))
        rsi_l_max = float(self.params.get("rsi_long_max", 75.0))
        rsi_s_min = float(self.params.get("rsi_short_min", 25.0))
        rsi_s_max = float(self.params.get("rsi_short_max", 45.0))
        vol_ma_p = int(self.params.get("volume_ma_period", 20))
        min_vol_ratio = float(self.params.get("min_volume_ratio", 1.15))
        atr_p = int(self.params.get("atr_period", 14))
        stop_mult = float(self.params.get("stop_atr_multiplier", 2.0))
        target_mult = float(self.params.get("target_atr_multiplier", 3.6))

        req = {
            "roc",
            "macd",
            "macd_signal",
            "macd_hist",
            "ema_20",
            "ema_50",
            "vwap",
            "rsi_14",
            "atr_14",
            "volume_ratio",
        }
        if roc_p == 14 and vol_ma_p == 20 and req.issubset(df.columns):
            data = df
        else:
            data = compute_all_indicators(df, volume_ma_period=vol_ma_p, roc_period=roc_p)

        roc_s = data["roc"] if roc_p == 14 else compute_roc(data["close"], roc_p)
        ema_s = data["ema_20"] if ema_short_p == 20 else compute_ema(data["close"], ema_short_p)
        ema_l = data["ema_50"] if ema_long_p == 50 else compute_ema(data["close"], ema_long_p)
        atr_s = data["atr_14"] if atr_p == 14 else compute_atr(data, atr_p)

        last = data.iloc[-1]
        prev = data.iloc[-2]
        close = float(last["close"])
        roc = float(roc_s.iloc[-1])
        es = float(ema_s.iloc[-1])
        el = float(ema_l.iloc[-1])
        macd_line = float(last["macd"])
        macd_sig = float(last["macd_signal"])
        macd_h = float(last["macd_hist"])
        prev_macd_h = float(prev["macd_hist"])
        rsi = float(last["rsi_14"])
        vwap = float(last["vwap"]) if pd.notna(last["vwap"]) else None
        vol_ratio = float(last["volume_ratio"]) if pd.notna(last["volume_ratio"]) else 1.0
        atr = float(atr_s.iloc[-1])

        if any(pd.isna(v) for v in (roc, es, el, macd_line, macd_sig, macd_h, prev_macd_h, rsi, atr)) or atr <= 0:
            return self._hold(symbol, "Indicator warm-up incomplete.")

        vol_ok = vol_ratio >= min_vol_ratio

        # 1. LONG Momentum Entry
        bull_roc = roc >= min_roc
        bull_macd = macd_line > macd_sig and macd_h > prev_macd_h and macd_h > 0
        bull_trend = close > es > el
        bull_vwap = True if vwap is None else (close >= vwap)
        bull_rsi = rsi_l_min <= rsi <= rsi_l_max

        if bull_roc and bull_macd and bull_trend and bull_vwap and bull_rsi and vol_ok:
            stop_loss = close - (stop_mult * atr)
            target_price = close + (target_mult * atr)
            rr = (target_price - close) / (close - stop_loss) if close > stop_loss else 0.0
            conf = min(0.87, 0.58 + min(0.15, roc) + (0.06 if vwap is not None and close > vwap else 0.0))
            indicators = [
                f"ROC_{roc_p}_BULLISH",
                "MACD_HIST_EXPANDING_UP",
                f"EMA_{ema_short_p}_ABOVE_EMA_{ema_long_p}",
                "VOLUME_CONFIRMED",
            ]
            if vwap is not None:
                indicators.append("ABOVE_VWAP")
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
                    f"LONG momentum: {roc_p}-bar ROC +{roc * 100:.2f}%, expanding MACD hist ({macd_h:.5f}), "
                    f"EMA{ema_short_p} > EMA{ema_long_p}, RSI {rsi:.1f}, vol {vol_ratio:.2f}x."
                ),
                metadata={"roc_pct": round(roc * 100, 2), "rsi": round(rsi, 2), "vol_ratio": round(vol_ratio, 2)},
            )

        # 2. SHORT Momentum Entry
        bear_roc = roc <= -min_roc
        bear_macd = macd_line < macd_sig and macd_h < prev_macd_h and macd_h < 0
        bear_trend = close < es < el
        bear_vwap = True if vwap is None else (close <= vwap)
        bear_rsi = rsi_s_min <= rsi <= rsi_s_max

        if self.allow_short and bear_roc and bear_macd and bear_trend and bear_vwap and bear_rsi and vol_ok:
            stop_loss = close + (stop_mult * atr)
            target_price = max(close - (target_mult * atr), close * 0.50)
            rr = (close - target_price) / (stop_loss - close) if stop_loss > close else 0.0
            conf = min(0.87, 0.58 + min(0.15, abs(roc)) + (0.06 if vwap is not None and close < vwap else 0.0))
            indicators = [
                f"ROC_{roc_p}_BEARISH",
                "MACD_HIST_EXPANDING_DOWN",
                f"EMA_{ema_short_p}_BELOW_EMA_{ema_long_p}",
                "VOLUME_CONFIRMED",
            ]
            if vwap is not None:
                indicators.append("BELOW_VWAP")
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
                    f"SHORT momentum: {roc_p}-bar ROC {roc * 100:.2f}%, negative expanding MACD hist ({macd_h:.5f}), "
                    f"EMA{ema_short_p} < EMA{ema_long_p}, RSI {rsi:.1f}, vol {vol_ratio:.2f}x."
                ),
                metadata={"roc_pct": round(roc * 100, 2), "rsi": round(rsi, 2), "vol_ratio": round(vol_ratio, 2)},
            )

        # 3. Momentum exhaustion exits
        if roc < 0 and close < es and macd_h < 0:
            return StrategyOutput(
                strategy_name=self.name,
                strategy_version=self.version,
                symbol=symbol,
                timeframe=self.timeframe,
                action=SignalAction.CLOSE_LONG,
                entry_price=round(close, 6),
                confidence=0.69,
                indicators_used=["ROC_NEGATIVE", "CLOSE_BELOW_EMA_SHORT", "MACD_BEARISH"],
                reasoning=f"Close Long: momentum flipped negative (ROC {roc * 100:.2f}%), close < EMA{ema_short_p}.",
            )
        if roc > 0 and close > es and macd_h > 0:
            return StrategyOutput(
                strategy_name=self.name,
                strategy_version=self.version,
                symbol=symbol,
                timeframe=self.timeframe,
                action=SignalAction.CLOSE_SHORT,
                entry_price=round(close, 6),
                confidence=0.69,
                indicators_used=["ROC_POSITIVE", "CLOSE_ABOVE_EMA_SHORT", "MACD_BULLISH"],
                reasoning=f"Close Short: momentum flipped positive (ROC +{roc * 100:.2f}%), close > EMA{ema_short_p}.",
            )

        return self._hold(
            symbol,
            f"No momentum entry (roc={roc * 100:.2f}%, rsi={rsi:.1f}, vol={vol_ratio:.2f}x).",
        )
