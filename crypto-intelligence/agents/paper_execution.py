"""Agent 7: Paper Trading Execution Agent (wraps PaperTradingEngine + Agent 6 enforcement).

Never executes real exchange orders; every trade routes strictly through the internal
SQLite-backed PaperTradingEngine after RiskManagementAgent approval.
"""

from __future__ import annotations

from datetime import datetime

from agents.base import BaseAgent
from agents.risk_management import RiskManagementAgent
from core.config_loader import PlatformConfig
from core.data_providers.base import OrderBookSnapshot
from core.models import (
    Candle,
    MarketPrice,
    PositionSide,
    SignalAction,
    SymbolTradeRules,
    TradingSignal,
)
from database.repositories import TradingRepository
from paper_trading.engine import ExecutionOutcome, MarketUpdateSummary, PaperTradingEngine


class PaperTradingExecutionAgent(BaseAgent):
    """Agent 7: Executes approved paper trades and monitors open virtual positions."""

    agent_name: str = "PaperTradingExecutionAgent"

    def __init__(
        self,
        config: PlatformConfig,
        repo: TradingRepository,
        risk_agent: RiskManagementAgent | None = None,
    ) -> None:
        super().__init__(config=config, repo=repo)
        self.engine = PaperTradingEngine(config=config, repo=repo)
        self.risk_agent = risk_agent or RiskManagementAgent(config=config, repo=repo)

    def submit_signal(
        self,
        signal: TradingSignal,
        market_price: MarketPrice,
        order_book: OrderBookSnapshot | None = None,
        trade_rules: SymbolTradeRules | None = None,
        now: datetime | None = None,
    ) -> ExecutionOutcome:
        """Process an executable trading signal (entry after Agent 6 check, or position exit)."""
        assert self.repo is not None

        # Handle explicit exit signals (always permitted even if kill switch is active!)
        if signal.action in (SignalAction.CLOSE_LONG, SignalAction.CLOSE_SHORT):
            open_pos = self.repo.get_open_position_by_symbol(signal.symbol)
            if open_pos is None:
                return ExecutionOutcome(
                    executed=False,
                    status="REJECTED",
                    message=f"No open position to close on {signal.symbol}.",
                )
            expected_side = PositionSide.LONG if signal.action == SignalAction.CLOSE_LONG else PositionSide.SHORT
            if open_pos.position_side != expected_side:
                return ExecutionOutcome(
                    executed=False,
                    status="REJECTED",
                    message=f"Open position on {signal.symbol} is {open_pos.position_side.value}, not {expected_side.value}.",
                )
            outcome = self.engine.close_position_at_market(
                symbol=signal.symbol,
                market_price=market_price,
                exit_reasoning=signal.reasoning,
                order_book=order_book,
                trade_rules=trade_rules,
                now=now,
            )
            self.record_decision(
                run_id=signal.run_id,
                symbol=signal.symbol,
                decision=f"PAPER_EXIT_{outcome.status}",
                confidence=signal.confidence,
                reasoning=outcome.message,
            )
            return outcome

        # Entry signals MUST pass Agent 6 risk gate first
        snapshot = self.engine.get_current_snapshot()
        spread_bps = order_book.spread_bps if order_book is not None else None
        risk = self.risk_agent.assess_signal(
            signal=signal,
            market_price=market_price,
            snapshot=snapshot,
            trade_rules=trade_rules,
            estimated_spread_bps=spread_bps,
            now=now,
        )
        if not risk.approved:
            return ExecutionOutcome(
                executed=False,
                status="REJECTED",
                message="; ".join(risk.rejection_reasons),
                snapshot=snapshot,
            )

        outcome = self.engine.execute_approved_entry(
            signal=signal,
            risk=risk,
            market_price=market_price,
            order_book=order_book,
            trade_rules=trade_rules,
            now=now,
        )
        self.record_decision(
            run_id=signal.run_id,
            symbol=signal.symbol,
            decision=f"PAPER_ENTRY_{outcome.status}",
            confidence=signal.confidence,
            reasoning=outcome.message,
            evidence={
                "signal_hash": signal.signal_hash,
                "leverage": risk.approved_leverage,
                "margin_usdt": risk.required_margin_usdt,
            },
        )
        return outcome

    def sync_positions_with_market(
        self,
        tickers: dict[str, MarketPrice],
        latest_candles: dict[str, Candle] | None = None,
        order_books: dict[str, OrderBookSnapshot] | None = None,
        trade_rules_map: dict[str, SymbolTradeRules] | None = None,
        now: datetime | None = None,
    ) -> MarketUpdateSummary:
        """Update open positions, fill/expire limit orders, accrue 8h funding, and re-check Kill Switch."""
        summary = self.engine.process_market_update(
            tickers=tickers,
            latest_candles=latest_candles,
            order_books=order_books,
            trade_rules_map=trade_rules_map,
            now=now,
        )
        if summary.snapshot is not None:
            self.risk_agent.check_and_update_kill_switch(summary.snapshot, now=now)
        return summary
