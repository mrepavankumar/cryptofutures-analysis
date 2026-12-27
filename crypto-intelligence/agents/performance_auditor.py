"""Agent 8: Performance Auditor Agent (Independent Paper-Trading Evaluation & 4-Tier Gate).

STRICT RULES:
  - Evaluates actual SQLite paper-trading outcomes objectively — NEVER manipulates metrics
    to make unprofitable strategies look profitable.
  - Breaks down performance by strategy, coin, direction (LONG/SHORT), timeframe, fees,
    slippage, 8h funding, max drawdown, losing streaks, and consistency.
  - Feeds independent PaperAuditInputs into StrategyValidationGate to classify every strategy
    into Discontinue / Needs Testing / Extended Paper / Eligible for Manual Review.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

from agents.base import BaseAgent
from backtesting.metrics import compute_strategy_metrics
from backtesting.validation_gate import PaperAuditInputs, StrategyValidationGate, ValidationEvaluation
from backtesting.walk_forward import WalkForwardReport
from core.config_loader import PlatformConfig
from core.models import AgentMessage, ClosedTrade, PositionSide, StrategyMetrics, ValidationDecision
from database.repositories import TradingRepository


@dataclass
class PerformanceAuditReport:
    """Comprehensive independent audit output from Agent 8."""

    run_id: str
    audited_at_utc: datetime
    consecutive_paper_days: int
    risk_limit_breaches: int
    starting_capital_usdt: float
    current_equity_usdt: float
    total_net_pnl_usdt: float
    overall_metrics: StrategyMetrics
    by_strategy: dict[str, StrategyMetrics] = field(default_factory=dict)
    by_coin: dict[str, StrategyMetrics] = field(default_factory=dict)
    by_direction: dict[str, StrategyMetrics] = field(default_factory=dict)
    by_timeframe: dict[str, StrategyMetrics] = field(default_factory=dict)
    validations: dict[str, ValidationEvaluation] = field(default_factory=dict)
    strategies_to_discontinue: list[str] = field(default_factory=list)
    strategies_needing_improvement: list[str] = field(default_factory=list)
    strategies_worth_further_testing: list[str] = field(default_factory=list)
    strategies_eligible_manual_review: list[str] = field(default_factory=list)
    best_strategy: str | None = None
    worst_strategy: str | None = None
    lessons_learned: list[str] = field(default_factory=list)
    next_week_priorities: list[str] = field(default_factory=list)
    audit_summary: str = ""


class PerformanceAuditorAgent(BaseAgent):
    """Agent 8: Independent performance auditor and live-readiness gate evaluator."""

    agent_name: str = "PerformanceAuditorAgent"

    def __init__(self, config: PlatformConfig, repo: TradingRepository) -> None:
        super().__init__(config=config, repo=repo)
        self.gate = StrategyValidationGate(config.validation_gates)

    def audit_paper_trading(
        self,
        run_id: str,
        wf_reports: dict[str, WalkForwardReport] | None = None,
        since: datetime | None = None,
    ) -> tuple[PerformanceAuditReport, AgentMessage]:
        """Independently audit all closed paper trades and classify every strategy objectively."""
        assert self.repo is not None
        now_utc = datetime.now(UTC)

        closed_trades = self.repo.list_closed_trades(since=since)
        snapshots = self.repo.list_portfolio_snapshots(limit=1000)
        latest_snap = snapshots[-1] if snapshots else None

        starting_cap = self.config.portfolio.starting_capital_usdt
        current_equity = latest_snap.total_equity_usdt if latest_snap is not None else starting_cap
        equity_vals = [s.total_equity_usdt for s in snapshots] if snapshots else [starting_cap]

        consecutive_days = self.repo.count_consecutive_paper_days()
        risk_breaches = self.repo.count_risk_limit_breaches()

        overall = compute_strategy_metrics(
            strategy_name="PORTFOLIO_OVERALL",
            trades=closed_trades,
            starting_capital_usdt=starting_cap,
            equity_curve=equity_vals,
            period_label="PAPER_ALL" if since is None else f"PAPER_SINCE_{since.strftime('%Y-%m-%d')}",
        )

        # Strategy timeframe lookup from config
        tf_by_strat = {name: defn.timeframe for name, defn in self.config.strategies.items()}
        all_strat_names = sorted(set(self.config.strategies.keys()) | {t.strategy_name for t in closed_trades})

        by_strategy: dict[str, StrategyMetrics] = {}
        validations: dict[str, ValidationEvaluation] = {}
        discontinue: list[str] = []
        needs_imp: list[str] = []
        worth_testing: list[str] = []
        eligible_review: list[str] = []

        for s_name in all_strat_names:
            s_trades = [t for t in closed_trades if t.strategy_name == s_name]
            s_metrics = compute_strategy_metrics(
                strategy_name=s_name,
                trades=s_trades,
                starting_capital_usdt=starting_cap,
                period_label="PAPER",
            )
            wf = wf_reports.get(s_name) if wf_reports else None
            paper_inputs = PaperAuditInputs(
                paper_metrics=s_metrics,
                consecutive_paper_days=consecutive_days,
                risk_limit_breaches=risk_breaches,
                independent_audit_completed=True,
            )
            evaluation = self.gate.evaluate(wf_report=wf, paper_inputs=paper_inputs)
            s_metrics.validation_decision = evaluation.decision
            by_strategy[s_name] = s_metrics
            validations[s_name] = evaluation

            if evaluation.decision == ValidationDecision.REJECT_STRATEGY:
                discontinue.append(s_name)
            elif evaluation.decision == ValidationDecision.NEEDS_MORE_TESTING:
                needs_imp.append(s_name)
            elif evaluation.decision == ValidationDecision.APPROVED_FOR_EXTENDED_PAPER_TRADING:
                worth_testing.append(s_name)
            elif evaluation.decision == ValidationDecision.ELIGIBLE_FOR_MANUAL_LIVE_TRADING_REVIEW:
                eligible_review.append(s_name)

        # Breakdown by coin, direction, and timeframe
        by_coin: dict[str, StrategyMetrics] = {}
        for sym in sorted({t.symbol for t in closed_trades}):
            by_coin[sym] = compute_strategy_metrics(
                strategy_name=sym,
                trades=[t for t in closed_trades if t.symbol == sym],
                starting_capital_usdt=starting_cap,
                period_label="BY_COIN",
            )

        by_direction: dict[str, StrategyMetrics] = {}
        for side in (PositionSide.LONG, PositionSide.SHORT):
            side_trades = [t for t in closed_trades if t.position_side == side]
            by_direction[side.value] = compute_strategy_metrics(
                strategy_name=side.value,
                trades=side_trades,
                starting_capital_usdt=starting_cap,
                period_label="BY_DIRECTION",
            )

        by_timeframe: dict[str, StrategyMetrics] = {}
        tf_groups: dict[str, list[ClosedTrade]] = {}
        for tr in closed_trades:
            tf = tf_by_strat.get(tr.strategy_name, "4h")
            tf_groups.setdefault(tf, []).append(tr)
        for tf, tf_trades in sorted(tf_groups.items()):
            by_timeframe[tf] = compute_strategy_metrics(
                strategy_name=tf,
                trades=tf_trades,
                starting_capital_usdt=starting_cap,
                period_label="BY_TIMEFRAME",
            )

        # Identify best and worst strategies among those with at least 1 closed trade
        active_strats = [m for m in by_strategy.values() if m.total_trades > 0]
        best_strat = (
            max(active_strats, key=lambda m: (m.expectancy_usdt, m.profit_factor)).strategy_name
            if active_strats
            else None
        )
        worst_strat = (
            min(active_strats, key=lambda m: (m.expectancy_usdt, m.profit_factor)).strategy_name
            if active_strats
            else None
        )

        # Candid lessons learned and next-week priorities
        lessons: list[str] = []
        priorities: list[str] = []

        if not closed_trades:
            lessons.append(
                "Zero closed paper trades in this evaluation window; capital preservation rules avoided forcing low-edge setups."
            )
            priorities.append(
                "Continue collecting 4h/1d market data and verify multi-agent signal alignment across all 5 strategies."
            )
        else:
            cost_drag = overall.total_fees_usdt + overall.total_slippage_usdt - overall.total_funding_pnl_usdt
            lessons.append(
                f"Portfolio completed {overall.total_trades} closed paper trades "
                f"(Win rate {overall.win_rate_pct:.1f}%, Net PnL ${overall.net_pnl_usdt:+.4f} USDT, "
                f"Max DD {overall.max_drawdown_pct:.2f}%, Max losing streak {overall.max_losing_streak})."
            )
            lessons.append(
                f"Execution friction impact: fees=${overall.total_fees_usdt:.4f}, "
                f"slippage=${overall.total_slippage_usdt:.4f}, net funding=${overall.total_funding_pnl_usdt:+.4f} "
                f"(net drag ${cost_drag:.4f} USDT)."
            )
            if overall.max_losing_streak >= int(
                self.config.validation_gates.paper_trading_gates.get("max_consecutive_losses_warn", 5)
            ):
                lessons.append(
                    f"Elevated losing streak detected ({overall.max_losing_streak} consecutive losses) — review entry filters."
                )

        if risk_breaches > 0:
            lessons.append(
                f"CRITICAL: {risk_breaches} risk-limit / Kill Switch breach(es) occurred — disqualifies live readiness until resolved."
            )
            priorities.append("Investigate root cause of risk-limit breach before resetting Kill Switch.")

        if discontinue:
            priorities.append(f"Discontinue or overhaul rejected strategies: {', '.join(discontinue)}.")
        if needs_imp:
            priorities.append(
                f"Expand walk-forward & OOS testing for strategies needing more evidence: {', '.join(needs_imp[:3])}."
            )
        if consecutive_days < 30:
            priorities.append(
                f"Maintain continuous paper-trading telemetry ({consecutive_days}/30 consecutive days completed; "
                f"30 days is a minimum review gate, not proof of profitability)."
            )
        if not priorities:
            priorities.append("Maintain strict $100 USDT isolated-margin discipline and audit slippage vs L2 depth.")

        total_net_pnl = round(current_equity - starting_cap, 4)
        audit_summary = (
            f"Independent Audit ({consecutive_days}d paper streak, {risk_breaches} risk breaches): "
            f"Equity=${current_equity:.2f} USDT (Net ${total_net_pnl:+.4f} USDT), "
            f"Closed trades={overall.total_trades}, PF={overall.profit_factor:.2f}, MaxDD={overall.max_drawdown_pct:.2f}%. "
            f"Discontinue={len(discontinue)}, NeedsTesting={len(needs_imp)}, "
            f"ExtendedPaper={len(worth_testing)}, ManualReviewEligible={len(eligible_review)}."
        )

        report = PerformanceAuditReport(
            run_id=run_id,
            audited_at_utc=now_utc,
            consecutive_paper_days=consecutive_days,
            risk_limit_breaches=risk_breaches,
            starting_capital_usdt=starting_cap,
            current_equity_usdt=current_equity,
            total_net_pnl_usdt=total_net_pnl,
            overall_metrics=overall,
            by_strategy=by_strategy,
            by_coin=by_coin,
            by_direction=by_direction,
            by_timeframe=by_timeframe,
            validations=validations,
            strategies_to_discontinue=discontinue,
            strategies_needing_improvement=needs_imp,
            strategies_worth_further_testing=worth_testing,
            strategies_eligible_manual_review=eligible_review,
            best_strategy=best_strat,
            worst_strategy=worst_strat,
            lessons_learned=lessons,
            next_week_priorities=priorities,
            audit_summary=audit_summary,
        )

        self.record_decision(
            run_id=run_id,
            symbol="PORTFOLIO",
            decision="PERFORMANCE_AUDIT_COMPLETE",
            confidence=1.0,
            reasoning=audit_summary,
            evidence={
                "consecutive_days": consecutive_days,
                "risk_breaches": risk_breaches,
                "best_strategy": best_strat,
                "worst_strategy": worst_strat,
                "decisions": {k: v.decision.value for k, v in validations.items()},
            },
        )

        msg = self.make_message(
            run_id=run_id,
            payload={
                "audit_summary": audit_summary,
                "consecutive_paper_days": consecutive_days,
                "risk_limit_breaches": risk_breaches,
                "best_strategy": best_strat,
                "worst_strategy": worst_strat,
                "decisions": {k: v.decision.value for k, v in validations.items()},
            },
            confidence=1.0,
            data_sources=["sqlite:closed_positions", "sqlite:portfolio_snapshots"],
        )
        return report, msg
