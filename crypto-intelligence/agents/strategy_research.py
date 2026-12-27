"""Agent 5: Strategy Research Agent (5 Symmetric Long/Short Futures Strategies + Walk-Forward Evaluation).

Responsibilities:
  - Run all 5 configured USDT Perpetual Futures strategies on live candles:
      1. EMA trend-following
      2. RSI mean-reversion
      3. Volume-confirmed breakout
      4. Momentum trading
      5. BTC market-regime-based altcoin trading
  - Produce candidate TradingSignals (tagged RESEARCH_OPINION until Coordinator approval)
  - Perform reproducible historical backtesting, chronological OOS, and rolling walk-forward evaluation
  - Rank strategies by net-of-cost OOS durability — NEVER solely by highest raw return
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime

from agents.base import BaseAgent
from backtesting.engine import BacktestConfig
from backtesting.validation_gate import StrategyValidationGate, ValidationEvaluation
from backtesting.walk_forward import WalkForwardReport, WalkForwardValidator, rank_strategies_by_robustness
from core.config_loader import PlatformConfig
from core.models import AgentMessage, Candle, OrderType, SignalAction, SignalClass, TradingSignal
from database.repositories import TradingRepository
from paper_trading.idempotency import compute_signal_hash
from strategies.indicators import candles_to_dataframe
from strategies.registry import load_enabled_strategies


@dataclass
class ComparativeResearchReport:
    """Walk-forward comparison and preliminary validation across all strategies."""

    run_id: str
    symbol: str
    ranked_reports: list[WalkForwardReport] = field(default_factory=list)
    validations: dict[str, ValidationEvaluation] = field(default_factory=dict)
    summary: str = ""


class StrategyResearchAgent(BaseAgent):
    """Agent 5: Evaluates all 5+ symmetric strategies live and via walk-forward validation."""

    agent_name: str = "StrategyResearchAgent"

    def __init__(self, config: PlatformConfig, repo: TradingRepository | None = None) -> None:
        super().__init__(config=config, repo=repo)
        self.strategies = load_enabled_strategies(config)
        bt_cfg = BacktestConfig(
            starting_capital_usdt=config.portfolio.starting_capital_usdt,
            taker_fee_pct=config.portfolio.default_taker_fee_pct,
            slippage_bps=config.portfolio.default_slippage_bps,
            default_funding_rate_8h=config.portfolio.default_funding_rate_8h,
            funding_interval_hours=config.portfolio.funding_interval_hours,
            leverage=config.risk_limits.capital.default_leverage,
            max_leverage=config.risk_limits.capital.max_leverage,
            maintenance_margin_rate=config.portfolio.maintenance_margin_rate,
            max_risk_pct=config.risk_limits.per_trade.max_risk_pct,
            max_margin_pct_of_equity=config.risk_limits.per_trade.max_margin_pct_of_equity,
            min_notional_usdt=config.risk_limits.per_trade.default_exchange_min_notional_usdt,
            liquidation_safety_buffer_pct=config.risk_limits.per_trade.liquidation_safety_buffer_pct,
        )
        self.validator = WalkForwardValidator(backtest_config=bt_cfg)
        self.gate = StrategyValidationGate(config.validation_gates)

    def generate_signals(
        self,
        run_id: str,
        symbol: str,
        candles_by_tf: dict[str, list[Candle]],
        btc_candles_by_tf: dict[str, list[Candle]] | None = None,
    ) -> tuple[list[TradingSignal], AgentMessage]:
        """Run every enabled strategy on `symbol` and emit candidate RESEARCH_OPINION signals."""
        sym = symbol.upper()
        signals: list[TradingSignal] = []

        for strat in self.strategies:
            candles = candles_by_tf.get(strat.timeframe) or next(
                (candles_by_tf[tf] for tf in ("4h", "1h", "1d", "15m") if tf in candles_by_tf and candles_by_tf[tf]),
                [],
            )
            if len(candles) < strat.min_bars_required:
                continue

            df = candles_to_dataframe(candles)
            btc_df = None
            if btc_candles_by_tf:
                btc_c = btc_candles_by_tf.get(strat.timeframe) or btc_candles_by_tf.get("4h", [])
                if btc_c:
                    btc_df = candles_to_dataframe(btc_c)

            output = strat.evaluate(df=df, symbol=sym, btc_df=btc_df)
            bar_ts = candles[-1].open_time if candles else datetime.now(UTC)

            if output.action in (SignalAction.HOLD, SignalAction.NO_TRADE):
                continue

            # Guard: ensure >= 2 independent indicators on actionable signals
            indicators = list(output.indicators_used)
            if len(indicators) < 2:
                continue

            sig_hash = compute_signal_hash(
                symbol=sym,
                strategy_name=strat.name,
                timeframe=strat.timeframe,
                action=output.action,
                bar_timestamp=bar_ts,
            )
            sig = TradingSignal(
                signal_id=f"sig-{uuid.uuid4().hex[:14]}",
                signal_hash=sig_hash,
                run_id=run_id,
                symbol=sym,
                strategy_name=strat.name,
                timeframe=strat.timeframe,
                signal_class=SignalClass.RESEARCH_OPINION,
                action=output.action,
                entry_price=output.entry_price,
                stop_loss=output.stop_loss,
                target_price=output.target_price,
                risk_reward=output.risk_reward,
                requested_leverage=self.config.risk_limits.capital.default_leverage,
                order_type=OrderType.MARKET,
                confidence=output.confidence,
                indicators_used=indicators,
                reasoning=output.reasoning,
            )
            signals.append(sig)
            if self.repo is not None:
                self.repo.save_trading_signal(sig)

        self.record_decision(
            run_id=run_id,
            symbol=sym,
            decision=f"CANDIDATES_{len(signals)}",
            confidence=max((s.confidence for s in signals), default=0.5),
            reasoning=(
                f"Evaluated {len(self.strategies)} strategies on {sym}; produced {len(signals)} candidate signals: "
                + (", ".join(f"{s.strategy_name}:{s.action.value}" for s in signals) or "none (HOLD).")
            ),
            evidence={
                "signals": [
                    {"strategy": s.strategy_name, "action": s.action.value, "confidence": s.confidence} for s in signals
                ]
            },
        )

        msg = self.make_message(
            run_id=run_id,
            payload={
                "symbol": sym,
                "candidate_count": len(signals),
                "candidates": [
                    {
                        "strategy": s.strategy_name,
                        "action": s.action.value,
                        "entry": s.entry_price,
                        "sl": s.stop_loss,
                        "tp": s.target_price,
                        "rr": s.risk_reward,
                        "confidence": s.confidence,
                    }
                    for s in signals
                ],
            },
            confidence=max((s.confidence for s in signals), default=0.5),
            data_sources=list(candles_by_tf.keys()),
        )
        return signals, msg

    def run_comparative_research(
        self,
        run_id: str,
        symbol: str,
        candles: list[Candle],
        btc_candles: list[Candle] | None = None,
    ) -> tuple[ComparativeResearchReport, AgentMessage]:
        """Backtest and walk-forward validate all 5 strategies on historical candles."""
        sym = symbol.upper()
        df = candles_to_dataframe(candles)
        btc_df = candles_to_dataframe(btc_candles) if btc_candles else None

        reports: list[WalkForwardReport] = []
        validations: dict[str, ValidationEvaluation] = {}
        for strat in self.strategies:
            wf = self.validator.validate(strategy=strat, df=df, symbol=sym, btc_df=btc_df)
            val = self.gate.evaluate(wf_report=wf, paper_inputs=None)
            wf.full_result.metrics.validation_decision = val.decision
            wf.out_of_sample_metrics.validation_decision = val.decision
            reports.append(wf)
            validations[strat.name] = val

        ranked = rank_strategies_by_robustness(reports)
        top_name = ranked[0].strategy_name if ranked else "none"
        summary = (
            f"Walk-forward evaluation across {len(ranked)} strategies on {sym} ({len(df)} bars). "
            f"Most durable OOS candidate: {top_name} (ranked by OOS PF, consistency, drawdown, and overfitting penalty, "
            f"never raw historical return alone)."
        )

        self.record_decision(
            run_id=run_id,
            symbol=sym,
            decision="STRATEGY_RESEARCH_COMPLETE",
            confidence=0.85,
            reasoning=summary,
            evidence={
                "ranking": [
                    {
                        "strategy": r.strategy_name,
                        "robustness_score": r.robustness_score,
                        "oos_pf": r.out_of_sample_metrics.profit_factor,
                        "oos_net_pnl_usdt": r.out_of_sample_metrics.net_pnl_usdt,
                        "oos_max_dd_pct": r.out_of_sample_metrics.max_drawdown_pct,
                        "decision": validations[r.strategy_name].decision.value,
                    }
                    for r in ranked
                ]
            },
        )

        report = ComparativeResearchReport(
            run_id=run_id,
            symbol=sym,
            ranked_reports=ranked,
            validations=validations,
            summary=summary,
        )
        msg = self.make_message(
            run_id=run_id,
            payload={"symbol": sym, "top_durable_strategy": top_name, "summary": summary},
            confidence=0.85,
        )
        return report, msg
