"""Agent 3: Multi-Timeframe Technical Analysis Agent (15m, 1h, 4h, 1d).

Analyzes RSI, MACD, EMA 9/20/50/200, Bollinger Bands, ATR, VWAP, volume ratio,
causal support & resistance, breakouts/breakdowns, price action, and market structure
across multiple timeframes.

STRICT RULE:
  Never generates a LONG or SHORT technical bias from a single indicator — requires
  at least 2 independent confirming technical factors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from agents.base import BaseAgent
from core.config_loader import PlatformConfig
from core.models import AgentMessage, Candle, SignalAction
from database.repositories import TradingRepository
from strategies.indicators import candles_to_dataframe, compute_all_indicators, compute_support_resistance

TIMEFRAME_WEIGHTS: dict[str, float] = {
    "15m": 0.15,
    "1h": 0.25,
    "4h": 0.35,
    "1d": 0.25,
}


@dataclass
class TimeframeTechnicalSnapshot:
    """Deterministic causal technical indicators for a single timeframe."""

    timeframe: str
    close: float
    ema_9: float | None
    ema_20: float | None
    ema_50: float | None
    ema_200: float | None
    rsi_14: float | None
    macd_hist: float | None
    atr_14: float | None
    vwap: float | None
    volume_ratio: float | None
    bb_position: str
    market_structure: str
    is_breakout: bool
    is_breakdown: bool
    nearest_support: float | None
    nearest_resistance: float | None
    bias_score: float  # -1.0 (bearish) to +1.0 (bullish)
    confirming_bull_factors: list[str] = field(default_factory=list)
    confirming_bear_factors: list[str] = field(default_factory=list)


@dataclass
class TechnicalAnalysisReport:
    """Multi-timeframe technical synthesis produced by Agent 3."""

    run_id: str
    symbol: str
    directional_bias: SignalAction  # LONG | SHORT | HOLD
    alignment: str  # ALIGNED_BULLISH | ALIGNED_BEARISH | MIXED
    weighted_bias_score: float
    entry_price: float | None
    stop_loss: float | None
    target_price: float | None
    risk_reward: float | None
    confidence: float
    confirming_factors: list[str] = field(default_factory=list)
    timeframe_snapshots: dict[str, TimeframeTechnicalSnapshot] = field(default_factory=dict)
    reasoning: str = ""


class TechnicalAnalysisAgent(BaseAgent):
    """Agent 3: Multi-timeframe causal technical structure and trade-level analyst."""

    agent_name: str = "TechnicalAnalysisAgent"

    def __init__(self, config: PlatformConfig, repo: TradingRepository | None = None) -> None:
        super().__init__(config=config, repo=repo)

    def analyze_symbol(
        self,
        run_id: str,
        symbol: str,
        candles_by_tf: dict[str, list[Candle]],
    ) -> tuple[TechnicalAnalysisReport, AgentMessage]:
        """Compute causal indicators across available timeframes (15m, 1h, 4h, 1d) and synthesize levels."""
        sym = symbol.upper()
        snapshots: dict[str, TimeframeTechnicalSnapshot] = {}

        for tf in ("15m", "1h", "4h", "1d"):
            candles = candles_by_tf.get(tf, [])
            if len(candles) < 35:
                continue
            df = candles_to_dataframe(candles)
            snapshots[tf] = self._analyze_single_tf(tf, df)

        if not snapshots:
            report = TechnicalAnalysisReport(
                run_id=run_id,
                symbol=sym,
                directional_bias=SignalAction.HOLD,
                alignment="MIXED",
                weighted_bias_score=0.0,
                entry_price=None,
                stop_loss=None,
                target_price=None,
                risk_reward=None,
                confidence=0.25,
                reasoning=f"Insufficient OHLCV history across 15m/1h/4h/1d for {sym}.",
            )
            msg = self.make_message(run_id, {"symbol": sym, "directional_bias": "HOLD"}, confidence=0.25)
            return report, msg

        # Weighted consensus across available timeframes
        w_sum = sum(TIMEFRAME_WEIGHTS.get(tf, 0.25) for tf in snapshots)
        weighted_score = sum(snapshots[tf].bias_score * TIMEFRAME_WEIGHTS.get(tf, 0.25) for tf in snapshots) / w_sum

        bull_tfs = [tf for tf, s in snapshots.items() if s.bias_score >= 0.25]
        bear_tfs = [tf for tf, s in snapshots.items() if s.bias_score <= -0.25]

        # Primary execution timeframe (prefer 4h -> 1h -> 1d -> 15m)
        anchor_tf = next((tf for tf in ("4h", "1h", "1d", "15m") if tf in snapshots), next(iter(snapshots)))
        anchor = snapshots[anchor_tf]

        bull_factors = sorted({f"{tf}:{fac}" for tf, s in snapshots.items() for fac in s.confirming_bull_factors})
        bear_factors = sorted({f"{tf}:{fac}" for tf, s in snapshots.items() for fac in s.confirming_bear_factors})

        # Strictly require >= 2 independent factors before declaring LONG or SHORT bias
        bias = SignalAction.HOLD
        alignment = "MIXED"
        active_factors: list[str] = []

        if weighted_score >= 0.28 and len(bull_factors) >= 2 and len(bear_tfs) == 0:
            bias = SignalAction.LONG
            alignment = "ALIGNED_BULLISH"
            active_factors = bull_factors
        elif weighted_score <= -0.28 and len(bear_factors) >= 2 and len(bull_tfs) == 0:
            bias = SignalAction.SHORT
            alignment = "ALIGNED_BEARISH"
            active_factors = bear_factors
        elif weighted_score >= 0.35 and len(bull_factors) >= 3:
            bias = SignalAction.LONG
            alignment = "MIXED"
            active_factors = bull_factors
        elif weighted_score <= -0.35 and len(bear_factors) >= 3:
            bias = SignalAction.SHORT
            alignment = "MIXED"
            active_factors = bear_factors

        entry: float | None = anchor.close
        sl: float | None = None
        tp: float | None = None
        rr: float | None = None
        atr = anchor.atr_14 if anchor.atr_14 and anchor.atr_14 > 0 else anchor.close * 0.02

        if bias == SignalAction.LONG:
            sl_atr = anchor.close - (1.8 * atr)
            sl = max(sl_atr, anchor.nearest_support * 0.995) if anchor.nearest_support else sl_atr
            if sl >= anchor.close:
                sl = sl_atr
            tp_atr = anchor.close + (3.4 * atr)
            tp = max(tp_atr, anchor.nearest_resistance) if anchor.nearest_resistance else tp_atr
            rr = round((tp - anchor.close) / (anchor.close - sl), 2) if anchor.close > sl else 0.0
        elif bias == SignalAction.SHORT:
            sl_atr = anchor.close + (1.8 * atr)
            sl = min(sl_atr, anchor.nearest_resistance * 1.005) if anchor.nearest_resistance else sl_atr
            if sl <= anchor.close:
                sl = sl_atr
            tp_atr = max(anchor.close - (3.4 * atr), anchor.close * 0.50)
            tp = min(tp_atr, anchor.nearest_support) if anchor.nearest_support else tp_atr
            rr = round((anchor.close - tp) / (sl - anchor.close), 2) if sl > anchor.close else 0.0
        else:
            entry = anchor.close

        confidence = round(
            min(0.90, 0.40 + abs(weighted_score) * 0.35 + (0.12 if alignment != "MIXED" else 0.0)),
            3,
        )
        tf_summary_str = ", ".join(f"{tf}={s.bias_score:+.2f}({s.market_structure})" for tf, s in snapshots.items())
        reasoning = (
            f"MTF Technical ({sym}): bias={bias.value}, alignment={alignment}, "
            f"score={weighted_score:+.2f} across [{tf_summary_str}]. "
            f"Anchor {anchor_tf} close=${anchor.close:.4f}, RSI={anchor.rsi_14 or 0:.1f}, "
            f"support={anchor.nearest_support}, resistance={anchor.nearest_resistance}. "
            f"Factors ({len(active_factors)}): {', '.join(active_factors[:6]) or 'none'}."
        )

        report = TechnicalAnalysisReport(
            run_id=run_id,
            symbol=sym,
            directional_bias=bias,
            alignment=alignment,
            weighted_bias_score=round(weighted_score, 3),
            entry_price=round(entry, 6) if entry is not None else None,
            stop_loss=round(sl, 6) if sl is not None else None,
            target_price=round(tp, 6) if tp is not None else None,
            risk_reward=rr,
            confidence=confidence,
            confirming_factors=active_factors,
            timeframe_snapshots=snapshots,
            reasoning=reasoning,
        )

        self.record_decision(
            run_id=run_id,
            symbol=sym,
            decision=f"TECH_{bias.value}",
            confidence=confidence,
            reasoning=reasoning,
            evidence={
                "alignment": alignment,
                "weighted_bias_score": report.weighted_bias_score,
                "entry_price": report.entry_price,
                "stop_loss": report.stop_loss,
                "target_price": report.target_price,
                "risk_reward": report.risk_reward,
                "confirming_factors_count": len(active_factors),
            },
        )

        msg = self.make_message(
            run_id=run_id,
            payload={
                "symbol": sym,
                "directional_bias": bias.value,
                "alignment": alignment,
                "weighted_bias_score": report.weighted_bias_score,
                "entry_price": report.entry_price,
                "stop_loss": report.stop_loss,
                "target_price": report.target_price,
                "risk_reward": report.risk_reward,
                "confirming_factors": active_factors,
            },
            confidence=confidence,
            data_sources=list(snapshots.keys()),
        )
        return report, msg

    @staticmethod
    def _analyze_single_tf(timeframe: str, df: pd.DataFrame) -> TimeframeTechnicalSnapshot:
        ind = compute_all_indicators(df)
        sr = compute_support_resistance(df)
        last = ind.iloc[-1]
        prev = ind.iloc[-2]

        def _f(val: Any) -> float | None:
            return round(float(val), 6) if pd.notna(val) else None

        close = float(last["close"])
        e9, e20, e50, e200 = _f(last["ema_9"]), _f(last["ema_20"]), _f(last["ema_50"]), _f(last["ema_200"])
        rsi = _f(last["rsi_14"])
        macd_h = _f(last["macd_hist"])
        prev_macd_h = _f(prev["macd_hist"])
        atr = _f(last["atr_14"])
        vwap = _f(last["vwap"])
        vol_ratio = _f(last["volume_ratio"])
        bb_u, bb_l = _f(last["bb_upper"]), _f(last["bb_lower"])
        structure = str(last["market_structure"])
        is_brk = bool(last["is_breakout"])
        is_bdn = bool(last["is_breakdown"])

        if bb_u is not None and close >= bb_u:
            bb_pos = "ABOVE_UPPER"
        elif bb_l is not None and close <= bb_l:
            bb_pos = "BELOW_LOWER"
        else:
            bb_pos = "INSIDE_BANDS"

        bull_factors: list[str] = []
        bear_factors: list[str] = []
        score = 0.0

        # 1. EMA Alignment (9/20/50/200)
        if e20 is not None and e50 is not None:
            if close > e20 > e50:
                score += 0.30
                bull_factors.append("EMA_20_ABOVE_50")
            elif close < e20 < e50:
                score -= 0.30
                bear_factors.append("EMA_20_BELOW_50")
        if e200 is not None:
            if close > e200:
                score += 0.15
                bull_factors.append("ABOVE_EMA_200")
            elif close < e200:
                score -= 0.15
                bear_factors.append("BELOW_EMA_200")

        # 2. MACD momentum
        if macd_h is not None and prev_macd_h is not None:
            if macd_h > 0 and macd_h >= prev_macd_h:
                score += 0.20
                bull_factors.append("MACD_BULLISH")
            elif macd_h < 0 and macd_h <= prev_macd_h:
                score -= 0.20
                bear_factors.append("MACD_BEARISH")

        # 3. RSI health / momentum zone
        if rsi is not None:
            if 52.0 <= rsi <= 72.0:
                score += 0.15
                bull_factors.append("RSI_BULLISH_ZONE")
            elif 28.0 <= rsi <= 48.0:
                score -= 0.15
                bear_factors.append("RSI_BEARISH_ZONE")
            elif rsi < 30.0:
                bull_factors.append("RSI_OVERSOLD_EXTREME")
            elif rsi > 72.0:
                bear_factors.append("RSI_OVERBOUGHT_EXTREME")

        # 4. VWAP & Volume confirmation
        if vwap is not None:
            if close > vwap:
                score += 0.10
                bull_factors.append("ABOVE_VWAP")
            elif close < vwap:
                score -= 0.10
                bear_factors.append("BELOW_VWAP")

        # 5. Causal structure & Breakouts
        if structure == "BULLISH_HH_HL":
            score += 0.15
            bull_factors.append("STRUCTURE_HH_HL")
        elif structure == "BEARISH_LH_LL":
            score -= 0.15
            bear_factors.append("STRUCTURE_LH_LL")

        if is_brk and (vol_ratio or 0.0) >= 1.2:
            score += 0.15
            bull_factors.append("VOLUME_BREAKOUT")
        elif is_bdn and (vol_ratio or 0.0) >= 1.2:
            score -= 0.15
            bear_factors.append("VOLUME_BREAKDOWN")

        return TimeframeTechnicalSnapshot(
            timeframe=timeframe,
            close=round(close, 6),
            ema_9=e9,
            ema_20=e20,
            ema_50=e50,
            ema_200=e200,
            rsi_14=rsi,
            macd_hist=macd_h,
            atr_14=atr,
            vwap=vwap,
            volume_ratio=vol_ratio,
            bb_position=bb_pos,
            market_structure=structure,
            is_breakout=is_brk,
            is_breakdown=is_bdn,
            nearest_support=sr.nearest_support,
            nearest_resistance=sr.nearest_resistance,
            bias_score=round(max(-1.0, min(1.0, score)), 3),
            confirming_bull_factors=bull_factors,
            confirming_bear_factors=bear_factors,
        )
