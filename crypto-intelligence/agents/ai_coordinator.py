"""Agent 9: AI Coordinator Agent (Central Multi-Agent Orchestrator & Disagreement Resolver).

Executes the complete 10-step autonomous paper-trading workflow:
  1. Synchronize open paper positions & resting limit orders with latest market prices.
  2. Collect Agent 1 Market Research (regime, breadth, funding, sector rotation, key levels).
  3. Collect Agent 2 Fundamental Analysis (tokenomics, dilution, TVL, dev health, red flags).
  4. Collect Agent 3 Multi-Timeframe Technical Analysis (15m, 1h, 4h, 1d).
  5. Collect Agent 4 News & Sentiment Analysis (verified sources, rumours, manipulation/veto).
  6. Collect Agent 5 Strategy Research candidate signals across all 5 symmetric strategies.
  7. Resolve consensus & record any inter-agent disagreements — NEVER force a trade.
  8. Route consensus EXECUTABLE_PAPER_SIGNALs through Agent 6 (Risk) & Agent 7 (Paper Engine).
  9. Persist every signal, explanation, and disagreement trace to SQLite.
 10. Invoke Agent 8 (Performance Auditor) for independent post-cycle metrics.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime

from agents.base import BaseAgent
from agents.fundamental_analysis import FundamentalAnalysisAgent
from agents.market_research import MarketResearchAgent, MarketResearchReport
from agents.news_sentiment import NewsSentimentAgent, NewsSentimentReport
from agents.paper_execution import PaperTradingExecutionAgent
from agents.performance_auditor import PerformanceAuditorAgent, PerformanceAuditReport
from agents.risk_management import RiskManagementAgent
from agents.strategy_research import StrategyResearchAgent
from agents.technical_analysis import TechnicalAnalysisAgent, TechnicalAnalysisReport
from core.config_loader import PlatformConfig
from core.data_providers.base import OrderBookSnapshot
from core.data_providers.universe_scanner import UniverseScanResult
from core.llm_client import BaseLLMClient, build_llm_client
from core.models import (
    AgentMessage,
    Candle,
    FundamentalRecord,
    MarketPrice,
    NewsItem,
    PortfolioSnapshot,
    PositionSide,
    SignalAction,
    SignalClass,
    SymbolTradeRules,
    TradingSignal,
)
from database.repositories import TradingRepository
from paper_trading.engine import ExecutionOutcome, MarketUpdateSummary


@dataclass
class CoordinatorCycleResult:
    """Complete auditable snapshot of a single 9-agent orchestration cycle."""

    run_id: str
    started_at_utc: datetime
    completed_at_utc: datetime
    market_report: MarketResearchReport
    fundamental_records: dict[str, FundamentalRecord] = field(default_factory=dict)
    technical_reports: dict[str, TechnicalAnalysisReport] = field(default_factory=dict)
    news_report: NewsSentimentReport | None = None
    research_signals: list[TradingSignal] = field(default_factory=list)
    executable_signals: list[TradingSignal] = field(default_factory=list)
    execution_outcomes: list[ExecutionOutcome] = field(default_factory=list)
    disagreements: list[dict[str, str]] = field(default_factory=list)
    market_sync_summary: MarketUpdateSummary | None = None
    audit_report: PerformanceAuditReport | None = None
    portfolio_snapshot: PortfolioSnapshot | None = None
    messages: list[AgentMessage] = field(default_factory=list)


class AICoordinatorAgent(BaseAgent):
    """Agent 9: Central consensus decision-maker coordinating Agents 1 through 8."""

    agent_name: str = "AICoordinatorAgent"

    def __init__(
        self,
        config: PlatformConfig,
        repo: TradingRepository,
        market_agent: MarketResearchAgent | None = None,
        fundamental_agent: FundamentalAnalysisAgent | None = None,
        technical_agent: TechnicalAnalysisAgent | None = None,
        news_agent: NewsSentimentAgent | None = None,
        strategy_agent: StrategyResearchAgent | None = None,
        risk_agent: RiskManagementAgent | None = None,
        execution_agent: PaperTradingExecutionAgent | None = None,
        auditor_agent: PerformanceAuditorAgent | None = None,
        llm_client: BaseLLMClient | None = None,
    ) -> None:
        super().__init__(config=config, repo=repo)
        self.llm = llm_client or build_llm_client(config)
        self.market_agent = market_agent or MarketResearchAgent(config=config, repo=repo, llm_client=self.llm)
        self.fundamental_agent = fundamental_agent or FundamentalAnalysisAgent(
            config=config, repo=repo, llm_client=self.llm
        )
        self.technical_agent = technical_agent or TechnicalAnalysisAgent(config=config, repo=repo)
        self.news_agent = news_agent or NewsSentimentAgent(config=config, repo=repo, llm_client=self.llm)
        self.strategy_agent = strategy_agent or StrategyResearchAgent(config=config, repo=repo)
        self.risk_agent = risk_agent or RiskManagementAgent(config=config, repo=repo)
        self.execution_agent = execution_agent or PaperTradingExecutionAgent(
            config=config, repo=repo, risk_agent=self.risk_agent
        )
        self.auditor_agent = auditor_agent or PerformanceAuditorAgent(config=config, repo=repo)

    def run_cycle(
        self,
        tickers: dict[str, MarketPrice],
        candles_by_symbol_tf: dict[str, dict[str, list[Candle]]],
        order_books: dict[str, OrderBookSnapshot] | None = None,
        trade_rules_map: dict[str, SymbolTradeRules] | None = None,
        universe_scan: UniverseScanResult | None = None,
        fundamental_records: dict[str, FundamentalRecord] | None = None,
        news_items_override: list[NewsItem] | None = None,
        refresh_fundamentals: bool = False,
        run_id: str | None = None,
        now: datetime | None = None,
    ) -> CoordinatorCycleResult:
        """Run one full 10-step multi-agent analysis, consensus, paper execution, and audit cycle."""
        assert self.repo is not None
        started = now.astimezone(UTC) if now is not None else datetime.now(UTC)
        cid = run_id or f"run-{started.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
        messages: list[AgentMessage] = []

        # Step 1: Synchronize existing open positions & pending limit orders with latest prices
        latest_candles_4h = {sym: tf_map["4h"][-1] for sym, tf_map in candles_by_symbol_tf.items() if tf_map.get("4h")}
        sync_summary = self.execution_agent.sync_positions_with_market(
            tickers=tickers,
            latest_candles=latest_candles_4h,
            order_books=order_books,
            trade_rules_map=trade_rules_map,
            now=started,
        )

        # Step 2: Agent 1 — Market Research
        candles_4h_map = {sym: tf_map.get("4h", []) for sym, tf_map in candles_by_symbol_tf.items()}
        market_report, mkt_msg = self.market_agent.analyze_market(
            run_id=cid,
            tickers=tickers,
            candles_4h=candles_4h_map,
            universe_scan=universe_scan,
        )
        messages.append(mkt_msg)

        # Step 3: Agent 2 — Fundamental Analysis (use provided, cached DB, or live refresh)
        fund_map: dict[str, FundamentalRecord] = {}
        if fundamental_records is not None:
            fund_map = {k.upper(): v for k, v in fundamental_records.items()}
        elif refresh_fundamentals:
            fund_map, fund_msgs = self.fundamental_agent.analyze_watchlist(run_id=cid)
            messages.extend(fund_msgs)
        else:
            for rec in self.repo.list_latest_fundamentals():
                fund_map[rec.symbol.upper()] = rec

        # Step 4: Agent 4 — News & Sentiment
        monitored_bases = [sym[:-4] for sym in tickers if sym.upper().endswith("USDT")]
        news_report, news_msg = self.news_agent.analyze_news(
            run_id=cid,
            coins=monitored_bases or None,
            items_override=news_items_override,
        )
        messages.append(news_msg)

        # Steps 5-9: Per-symbol Agent 3 (MTF Technical) + Agent 5 (Strategies) -> Consensus -> Agent 6/7
        tech_reports: dict[str, TechnicalAnalysisReport] = {}
        all_research_signals: list[TradingSignal] = []
        executable_signals: list[TradingSignal] = []
        execution_outcomes: list[ExecutionOutcome] = []
        disagreements: list[dict[str, str]] = []

        btc_candles_by_tf = candles_by_symbol_tf.get("BTCUSDT")

        for sym, ticker in tickers.items():
            sym_u = sym.upper()
            tf_candles = candles_by_symbol_tf.get(sym_u, {})
            if not tf_candles:
                continue

            # Agent 3: Multi-timeframe Technical Analysis
            tech_rep, tech_msg = self.technical_agent.analyze_symbol(
                run_id=cid,
                symbol=sym_u,
                candles_by_tf=tf_candles,
            )
            tech_reports[sym_u] = tech_rep
            messages.append(tech_msg)

            # Agent 5: Strategy Research Candidates
            candidates, strat_msg = self.strategy_agent.generate_signals(
                run_id=cid,
                symbol=sym_u,
                candles_by_tf=tf_candles,
                btc_candles_by_tf=btc_candles_by_tf,
            )
            all_research_signals.extend(candidates)
            messages.append(strat_msg)

            if not candidates:
                self.record_decision(
                    run_id=cid,
                    symbol=sym_u,
                    decision="NO_TRADE",
                    confidence=0.80,
                    reasoning=f"No strategy triggered a confirmed entry or exit on {sym_u}; staying flat.",
                )
                continue

            # Separate exit signals vs new entry signals
            open_pos = self.repo.get_open_position_by_symbol(sym_u)
            exit_candidates = [c for c in candidates if c.action in (SignalAction.CLOSE_LONG, SignalAction.CLOSE_SHORT)]
            entry_candidates = [c for c in candidates if c.action in (SignalAction.LONG, SignalAction.SHORT)]

            # Process valid exits ONLY for the owning strategy on existing open positions
            if open_pos is not None and exit_candidates:
                matching_exit = next(
                    (
                        c
                        for c in exit_candidates
                        if c.strategy_name == open_pos.strategy_name
                        and (
                            (open_pos.position_side == PositionSide.LONG and c.action == SignalAction.CLOSE_LONG)
                            or (open_pos.position_side == PositionSide.SHORT and c.action == SignalAction.CLOSE_SHORT)
                        )
                    ),
                    None,
                )
                if matching_exit is not None:
                    exec_exit = matching_exit.model_copy(
                        update={
                            "signal_id": f"exec-{uuid.uuid4().hex[:14]}",
                            "signal_class": SignalClass.EXECUTABLE_PAPER_SIGNAL,
                        }
                    )
                    self.repo.save_trading_signal(exec_exit)
                    executable_signals.append(exec_exit)
                    outcome = self.execution_agent.submit_signal(
                        signal=exec_exit,
                        market_price=ticker,
                        order_book=(order_books or {}).get(sym_u),
                        trade_rules=(trade_rules_map or {}).get(sym_u),
                        now=started,
                    )
                    execution_outcomes.append(outcome)
                    continue

            if not entry_candidates:
                continue

            # Check for strategy-vs-strategy directional conflict on the same symbol
            has_long = any(c.action == SignalAction.LONG for c in entry_candidates)
            has_short = any(c.action == SignalAction.SHORT for c in entry_candidates)
            if has_long and has_short:
                detail = (
                    f"Conflicting strategy directions on {sym_u}: "
                    + ", ".join(f"{c.strategy_name}={c.action.value}" for c in entry_candidates)
                    + ". Trade rejected pending clear alignment."
                )
                disagreements.append({"symbol": sym_u, "reason": detail})
                self.record_decision(
                    run_id=cid,
                    symbol=sym_u,
                    decision="REJECTED_DISAGREEMENT",
                    confidence=0.90,
                    disagreement_flag=True,
                    disagreement_details=detail,
                    reasoning=detail,
                )
                continue

            # Select highest-confidence aligned candidate
            best_cand = max(entry_candidates, key=lambda c: (c.confidence, c.risk_reward or 0.0))
            base_coin = sym_u[:-4] if sym_u.endswith("USDT") else sym_u
            fund_rec = fund_map.get(sym_u)
            coin_news = news_report.coin_profiles.get(base_coin)

            # Evaluate cross-agent vetoes & disagreements
            disagreement_reasons: list[str] = []

            # (a) Fundamental severe red flag blocks LONG entries
            if best_cand.action == SignalAction.LONG and fund_rec is not None and fund_rec.severe_red_flag:
                disagreement_reasons.append(
                    f"FundamentalAnalysisAgent flagged severe red flag on {base_coin}: "
                    f"{'; '.join(fund_rec.red_flags[:2]) or fund_rec.category.value}"
                )

            # (b) News/Sentiment confirmed hack, delisting, or manipulation vetoes LONG entries
            if best_cand.action == SignalAction.LONG and coin_news is not None and coin_news.veto_long:
                disagreement_reasons.append(f"NewsSentimentAgent LONG veto on {base_coin}: {coin_news.veto_reason}")

            # (c) Strong multi-timeframe technical contradiction blocks entry
            if (
                best_cand.action == SignalAction.LONG
                and tech_rep.directional_bias == SignalAction.SHORT
                and tech_rep.alignment == "ALIGNED_BEARISH"
            ):
                disagreement_reasons.append(
                    f"TechnicalAnalysisAgent strongly ALIGNED_BEARISH ({tech_rep.weighted_bias_score:+.2f}) "
                    f"contradicts {best_cand.strategy_name} LONG."
                )
            elif (
                best_cand.action == SignalAction.SHORT
                and tech_rep.directional_bias == SignalAction.LONG
                and tech_rep.alignment == "ALIGNED_BULLISH"
            ):
                disagreement_reasons.append(
                    f"TechnicalAnalysisAgent strongly ALIGNED_BULLISH ({tech_rep.weighted_bias_score:+.2f}) "
                    f"contradicts {best_cand.strategy_name} SHORT."
                )

            if disagreement_reasons:
                detail = " | ".join(disagreement_reasons)
                disagreements.append({"symbol": sym_u, "reason": detail})
                self.record_decision(
                    run_id=cid,
                    symbol=sym_u,
                    decision="REJECTED_DISAGREEMENT",
                    confidence=best_cand.confidence,
                    disagreement_flag=True,
                    disagreement_details=detail,
                    reasoning=(
                        f"Coordinator rejected {best_cand.action.value} {sym_u} ({best_cand.strategy_name}) "
                        f"due to inter-agent disagreement: {detail}"
                    ),
                    evidence={"candidate_signal_id": best_cand.signal_id},
                )
                continue

            # Promote validated candidate to EXECUTABLE_PAPER_SIGNAL
            consensus_reason = (
                f"Coordinator APPROVED {best_cand.action.value} {sym_u} via {best_cand.strategy_name} | "
                f"Market={market_report.market_regime.value}, MTF_Tech={tech_rep.directional_bias.value} "
                f"({tech_rep.weighted_bias_score:+.2f}), "
                f"Fund={fund_rec.category.value if fund_rec else 'N/A'}, "
                f"News={coin_news.sentiment_label if coin_news else news_report.macro_sentiment_label}. "
                f"Strategy detail: {best_cand.reasoning}"
            )
            exec_signal = best_cand.model_copy(
                update={
                    "signal_id": f"exec-{uuid.uuid4().hex[:14]}",
                    "signal_class": SignalClass.EXECUTABLE_PAPER_SIGNAL,
                    "reasoning": consensus_reason,
                }
            )
            self.repo.save_trading_signal(exec_signal)
            executable_signals.append(exec_signal)

            # Route through Agent 6 (Risk) + Agent 7 (Paper Engine)
            outcome = self.execution_agent.submit_signal(
                signal=exec_signal,
                market_price=ticker,
                order_book=(order_books or {}).get(sym_u),
                trade_rules=(trade_rules_map or {}).get(sym_u),
                now=started,
            )
            execution_outcomes.append(outcome)

            self.record_decision(
                run_id=cid,
                symbol=sym_u,
                decision=f"COORDINATOR_{best_cand.action.value}_{outcome.status}",
                confidence=exec_signal.confidence,
                reasoning=f"{consensus_reason} -> Execution: {outcome.status} ({outcome.message})",
                evidence={
                    "executable_signal_id": exec_signal.signal_id,
                    "execution_status": outcome.status,
                },
            )

        # Step 10: Agent 8 — Independent Post-Cycle Performance Audit
        audit_report, audit_msg = self.auditor_agent.audit_paper_trading(run_id=cid)
        messages.append(audit_msg)
        final_snapshot = self.execution_agent.engine.get_current_snapshot()

        completed = datetime.now(UTC)
        return CoordinatorCycleResult(
            run_id=cid,
            started_at_utc=started,
            completed_at_utc=completed,
            market_report=market_report,
            fundamental_records=fund_map,
            technical_reports=tech_reports,
            news_report=news_report,
            research_signals=all_research_signals,
            executable_signals=executable_signals,
            execution_outcomes=execution_outcomes,
            disagreements=disagreements,
            market_sync_summary=sync_summary,
            audit_report=audit_report,
            portfolio_snapshot=final_snapshot,
            messages=messages,
        )
