"""Pure-Python testable data & live-refresh service backing the 8-section Streamlit dashboard."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from agents.paper_execution import PaperTradingExecutionAgent
from agents.performance_auditor import PerformanceAuditorAgent, PerformanceAuditReport
from agents.risk_management import RiskManagementAgent
from backtesting.metrics import compute_strategy_metrics
from core.config_loader import PlatformConfig, load_config
from core.data_providers.market_router import MarketDataRouter
from core.models import (
    AgentDecisionRecord,
    ClosedTrade,
    FundamentalRecord,
    MarketPrice,
    MarketRegime,
    OpenPosition,
    PendingOrder,
    PortfolioSnapshot,
    PositionSide,
    SignalAction,
    SignalClass,
    StrategyMetrics,
    TradingSignal,
    WeeklyReportRecord,
)
from database.connection import DatabaseManager
from database.repositories import TradingRepository

logger = logging.getLogger("crypto_intelligence.dashboard_service")


@dataclass
class OverviewSummary:
    """KPI metrics for Section A (Overview) in pure USDT."""

    starting_capital_usdt: float
    current_equity_usdt: float
    available_balance_usdt: float
    margin_locked_usdt: float
    total_pnl_usdt: float
    total_return_pct: float
    realized_pnl_usdt: float
    unrealized_pnl_usdt: float
    cumulative_funding_usdt: float
    open_trades_count: int
    pending_orders_count: int
    closed_trades_count: int
    win_rate_pct: float
    max_drawdown_pct: float
    kill_switch_active: bool
    kill_switch_reason: str | None
    consecutive_paper_days: int
    snapshots: list[PortfolioSnapshot] = field(default_factory=list)


@dataclass
class LiveMarketBundle:
    """Data bundle for Section B (Live Market)."""

    btc_price: MarketPrice | None
    eth_price: MarketPrice | None
    tickers: list[MarketPrice]
    market_regime: MarketRegime
    ai_market_summary: str
    data_source_label: str
    is_fallback: bool


class DashboardDataService:
    """Decoupled read & refresh layer serving all 8 Streamlit dashboard sections."""

    def __init__(self, config: PlatformConfig | None = None, repo: TradingRepository | None = None) -> None:
        self.config = config or load_config()
        if repo is None:
            from pipelines.state_sync import hydrate_repository_from_git_state

            db = DatabaseManager(self.config.sqlite_path)
            db.initialize()
            repo = TradingRepository(db)
            hydrate_repository_from_git_state(self.config, repo)
        self.repo = repo
        self.risk_agent = RiskManagementAgent(config=self.config, repo=self.repo)
        self.exec_agent = PaperTradingExecutionAgent(config=self.config, repo=self.repo, risk_agent=self.risk_agent)
        self.auditor = PerformanceAuditorAgent(config=self.config, repo=self.repo)

    # -----------------------------------------------------------------------
    # Section A: Overview
    # -----------------------------------------------------------------------

    def get_overview_summary(self) -> OverviewSummary:
        snap = self.exec_agent.engine.get_current_snapshot()
        snapshots = self.repo.list_portfolio_snapshots(limit=500)
        open_pos = self.repo.list_open_positions()
        pending = self.repo.list_pending_orders()
        closed = self.repo.list_closed_trades()
        ks_active, ks_reason = self.repo.is_kill_switch_active()
        days = self.repo.count_consecutive_paper_days()

        starting = snap.starting_capital_usdt
        total_pnl = round(snap.total_equity_usdt - starting, 4)
        ret_pct = round((total_pnl / starting) * 100.0, 2) if starting > 0 else 0.0

        wins = sum(1 for t in closed if t.net_pnl_usdt > 0)
        win_rate = round((wins / len(closed)) * 100.0, 2) if closed else 0.0

        eq_curve = [s.total_equity_usdt for s in snapshots] if snapshots else [starting]
        overall_metrics = compute_strategy_metrics(
            "OVERALL",
            closed,
            starting_capital_usdt=starting,
            equity_curve=eq_curve,
        )

        return OverviewSummary(
            starting_capital_usdt=starting,
            current_equity_usdt=round(snap.total_equity_usdt, 4),
            available_balance_usdt=round(snap.available_balance_usdt, 4),
            margin_locked_usdt=round(snap.margin_locked_usdt, 4),
            total_pnl_usdt=total_pnl,
            total_return_pct=ret_pct,
            realized_pnl_usdt=round(snap.realized_pnl_usdt, 4),
            unrealized_pnl_usdt=round(snap.unrealized_pnl_usdt, 4),
            cumulative_funding_usdt=round(snap.cumulative_funding_usdt, 4),
            open_trades_count=len(open_pos),
            pending_orders_count=len(pending),
            closed_trades_count=len(closed),
            win_rate_pct=win_rate,
            max_drawdown_pct=round(max(snap.drawdown_pct, overall_metrics.max_drawdown_pct), 2),
            kill_switch_active=ks_active,
            kill_switch_reason=ks_reason,
            consecutive_paper_days=days,
            snapshots=snapshots,
        )

    # -----------------------------------------------------------------------
    # Section B: Live Market & Manual Market Refresh
    # -----------------------------------------------------------------------

    def get_live_market_data(self) -> LiveMarketBundle:
        tickers = self.repo.list_latest_market_prices()
        by_sym = {t.symbol.upper(): t for t in tickers}

        daily_reports = self.repo.list_daily_reports(limit=1)
        decisions = self.repo.list_agent_decisions(limit=50)
        mkt_dec = next((d for d in decisions if d.agent_name == "MarketResearchAgent"), None)

        regime = MarketRegime.UNKNOWN
        summary = "No market research summary recorded yet. Click 'Refresh Live Market Data' or run the daily pipeline."
        if daily_reports:
            regime = daily_reports[0].market_regime
        if mkt_dec is not None:
            summary = mkt_dec.reasoning
            raw_reg = mkt_dec.decision.replace("REGIME_", "")
            if raw_reg in {r.value for r in MarketRegime}:
                regime = MarketRegime(raw_reg)

        sources = sorted({t.source for t in tickers})
        is_fb = any(t.is_fallback for t in tickers) if tickers else (not self.config.has_coinswitch_credentials)
        source_label = ", ".join(sources) if sources else "Not fetched yet"

        return LiveMarketBundle(
            btc_price=by_sym.get("BTCUSDT"),
            eth_price=by_sym.get("ETHUSDT"),
            tickers=tickers,
            market_regime=regime,
            ai_market_summary=summary,
            data_source_label=source_label,
            is_fallback=is_fb,
        )

    def refresh_live_market_data(self) -> tuple[bool, str]:
        """Fetch latest USDT perpetual tickers via MarketDataRouter and mark-to-market open paper trades."""
        try:
            router = MarketDataRouter.from_config(self.config, repo=self.repo)
            watchlist_syms = [c.symbol.upper() for c in self.config.watchlist.watchlist]
            open_syms = [p.symbol.upper() for p in self.repo.list_open_positions()]
            all_syms = sorted(set(watchlist_syms + open_syms))
            tickers = router.get_watchlist_tickers(all_syms, persist=True)
            if not tickers:
                return False, "No live tickers returned from primary or fallback market-data providers."
            self.exec_agent.sync_positions_with_market(tickers=tickers, now=datetime.now(UTC))
            st = router.status
            tag = "Fallback" if st.is_fallback else "Primary"
            return True, f"Refreshed {len(tickers)} USDT perpetual tickers via {st.provider_name} ({tag})."
        except Exception as exc:
            logger.warning("Dashboard manual market refresh failed: %s", exc)
            return False, f"Market refresh failed safely: {exc}"

    def run_paper_trading_cycle(self, refresh_fundamentals: bool = False) -> tuple[bool, str]:
        """Run one complete 9-agent PAPER_ONLY analysis and execution cycle on demand."""
        try:
            from pipelines.run_daily import run_daily_pipeline

            result = run_daily_pipeline(
                config=self.config,
                repo=self.repo,
                refresh_fundamentals=refresh_fundamentals,
                export_reports=False,
            )
            return (
                True,
                f"9-Agent cycle complete ({result['market_regime']}) | Feed: {result['market_provider']} | "
                f"LLM: {result['llm_provider']} | Research signals: {result['research_signals']} | "
                f"Executable: {result['executable_signals']} | Equity: ${result['equity_usdt']:.2f} USDT.",
            )
        except Exception as exc:
            logger.warning("Dashboard on-demand 9-agent cycle failed: %s", exc)
            return False, f"9-Agent cycle failed safely: {exc}"

    # -----------------------------------------------------------------------
    # Section C & D: Open Positions, Pending Orders & Filtered Trade History
    # -----------------------------------------------------------------------

    def get_open_positions(self) -> list[OpenPosition]:
        return self.repo.list_open_positions()

    def get_pending_orders(self) -> list[PendingOrder]:
        return self.repo.list_pending_orders()

    def get_filtered_trade_history(
        self,
        symbol: str | None = None,
        strategy_name: str | None = None,
        side: PositionSide | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> list[ClosedTrade]:
        trades = self.repo.list_closed_trades(
            symbol=symbol if symbol and symbol != "ALL" else None,
            strategy_name=strategy_name if strategy_name and strategy_name != "ALL" else None,
        )
        filtered: list[ClosedTrade] = []
        for tr in trades:
            if side is not None and tr.position_side != side:
                continue
            d = tr.exit_timestamp.date()
            if start_date is not None and d < start_date:
                continue
            if end_date is not None and d > end_date:
                continue
            filtered.append(tr)
        return filtered

    # -----------------------------------------------------------------------
    # Section E: Strategy Comparison (Paper + Cached Backtest Artifacts)
    # -----------------------------------------------------------------------

    def get_strategy_comparison(
        self,
    ) -> tuple[dict[str, StrategyMetrics], dict[str, pd.DataFrame], list[dict[str, Any]]]:
        """Return paper StrategyMetrics, per-strategy equity DataFrames, and any exported backtest matrix."""
        audit_rep, _ = self.auditor.audit_paper_trading(run_id="dashboard-view")
        closed = self.repo.list_closed_trades()
        starting = self.config.portfolio.starting_capital_usdt

        equity_curves: dict[str, pd.DataFrame] = {}
        for s_name in sorted(audit_rep.by_strategy.keys()):
            s_trades = sorted(
                [t for t in closed if t.strategy_name == s_name],
                key=lambda t: t.exit_timestamp,
            )
            eq = starting
            rows: list[dict[str, Any]] = [{"trade_num": 0, "timestamp": None, "equity_usdt": round(eq, 4)}]
            for idx, tr in enumerate(s_trades, start=1):
                eq += tr.net_pnl_usdt
                rows.append({"trade_num": idx, "timestamp": tr.exit_timestamp, "equity_usdt": round(eq, 4)})
            equity_curves[s_name] = pd.DataFrame(rows)

        # Load latest exported backtest comparison JSON if present
        backtest_rows: list[dict[str, Any]] = []
        strat_dir: Path = self.config.resolve_path(self.config.storage.reports_dir) / "strategy"
        if strat_dir.exists():
            json_files = sorted(strat_dir.glob("*.json"), reverse=True)
            for jf in json_files[:1]:
                try:
                    raw = json.loads(jf.read_text(encoding="utf-8"))
                    if isinstance(raw, list):
                        backtest_rows = raw
                    elif isinstance(raw, dict) and isinstance(raw.get("strategies"), list):
                        backtest_rows = raw["strategies"]
                except Exception:
                    pass

        return audit_rep.by_strategy, equity_curves, backtest_rows

    # -----------------------------------------------------------------------
    # Section F: Fundamental Research
    # -----------------------------------------------------------------------

    def get_fundamentals(self) -> list[FundamentalRecord]:
        return self.repo.list_latest_fundamentals()

    # -----------------------------------------------------------------------
    # Section G: AI Signals (Explicitly Separating Research vs Executable)
    # -----------------------------------------------------------------------

    def get_signals(
        self,
        signal_class: SignalClass | None = None,
        symbol: str | None = None,
        action: SignalAction | None = None,
        limit: int = 200,
    ) -> list[TradingSignal]:
        raw = self.repo.list_signals(signal_class=signal_class, limit=limit)
        out: list[TradingSignal] = []
        for s in raw:
            if symbol and symbol != "ALL" and s.symbol.upper() != symbol.upper():
                continue
            if action is not None and s.action != action:
                continue
            out.append(s)
        return out

    def get_recent_disagreements(self, limit: int = 50) -> list[AgentDecisionRecord]:
        decisions = self.repo.list_agent_decisions(limit=limit * 2)
        return [d for d in decisions if d.disagreement_flag][:limit]

    # -----------------------------------------------------------------------
    # Section H: Weekly Reports & Live Independent Audit
    # -----------------------------------------------------------------------

    def get_weekly_reports(self) -> list[WeeklyReportRecord]:
        return self.repo.list_weekly_reports()

    def get_live_audit_report(self) -> PerformanceAuditReport:
        rep, _ = self.auditor.audit_paper_trading(run_id="dashboard-weekly-live")
        return rep
