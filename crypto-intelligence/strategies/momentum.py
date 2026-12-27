"""Strategy 4: Momentum Trading (ROC + MACD Expansion + EMA/VWAP Persistence)."""

from __future__ import annotations

import pandas as pd

from core.models import SignalAction
from strategies.base import BaseStrategy, StrategyOutput
from strategies.indicators import compute_all_indicators, compute_atr, compute_ema, compute_roc


class MomentumTradingStrategy(BaseStrategy):
    """Spot time-series momentum strategy combining ROC, MACD expansion, EMAs, VWAP, and volume."""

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
        rsi_min = float(self.params.get("rsi_min", 55.0))
        rsi_max = float(self.params.get("rsi_max", 75.0))
        vol_ma_p = int(self.params.get("volume_ma_period", 20))
        min_vol_ratio = float(self.params.get("min_volume_ratio", 1.15))
        atr_p = int(self.params.get("atr_period", 14))
        stop_mult = float(self.params.get("stop_atr_multiplier", 2.0))
        target_mult = float(self.params.get("target_atr_multiplier", 3.6))

        if (
            roc_p == 14
            and vol_ma_p == 20
            and {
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
            }.issubset(df.columns)
        ):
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

        # Momentum exhaustion / reversal exit
        if roc < 0 and close < es and macd_h < 0:
            return StrategyOutput(
                strategy_name=self.name,
                strategy_version=self.version,
                symbol=symbol,
                timeframe=self.timeframe,
                action=SignalAction.SELL,
                entry_price=close,
                confidence=0.69,
                indicators_used=["ROC_NEGATIVE", "CLOSE_BELOW_EMA_SHORT", "MACD_BEARISH"],
                reasoning=f"Momentum lost: ROC {roc * 100:.2f}%, close below EMA{ema_short_p}, MACD hist negative.",
            )

        strong_roc = roc >= min_roc
        macd_expanding = macd_line > macd_sig and macd_h > prev_macd_h and macd_h > 0
        trend_support = close > es > el
        vwap_ok = True if vwap is None else (close >= vwap)
        rsi_ok = rsi_min <= rsi <= rsi_max
        vol_ok = vol_ratio >= min_vol_ratio

        if strong_roc and macd_expanding and trend_support and vwap_ok and rsi_ok and vol_ok:
            stop_loss = close - (stop_mult * atr)
            target_price = close + (target_mult * atr)
            risk_dist = close - stop_loss
            rr = (target_price - close) / risk_dist if risk_dist > 0 else 0.0
            conf = min(0.87, 0.58 + min(0.15, roc) + (0.06 if vwap is not None and close > vwap else 0.0))
            indicators = [
                f"ROC_{roc_p}_POSITIVE",
                "MACD_HIST_EXPANDING",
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
                action=SignalAction.BUY,
                entry_price=round(close, 4),
                stop_loss=round(stop_loss, 4),
                target_price=round(target_price, 4),
                risk_reward=round(rr, 2),
                confidence=round(conf, 3),
                indicators_used=indicators,
                reasoning=(
                    f"Sustained momentum: {roc_p}-bar ROC +{roc * 100:.2f}%, expanding MACD hist ({macd_h:.4f}), "
                    f"EMA{ema_short_p} > EMA{ema_long_p}, RSI {rsi:.1f}, vol {vol_ratio:.2f}x."
                ),
                metadata={"roc_pct": round(roc * 100, 2), "rsi": round(rsi, 2), "vol_ratio": round(vol_ratio, 2)},
            )

        return self._hold(
            symbol,
            f"No momentum setup (roc={roc * 100:.2f}%, macd_exp={macd_expanding}, trend={trend_support}, rsi={rsi:.1f}).",
        )
