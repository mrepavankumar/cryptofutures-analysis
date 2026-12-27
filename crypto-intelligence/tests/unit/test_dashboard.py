"""Unit and smoke tests for Phase 6 Streamlit dashboard service, Plotly charts, and AppTest boot."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from streamlit.testing.v1 import AppTest

from core.config_loader import load_config
from core.models import (
    AgentDecisionRecord,
    ClosedTrade,
    FundamentalCategory,
    FundamentalRecord,
    MarketPrice,
    OpenPosition,
    PositionSide,
    SignalAction,
    SignalClass,
    SourceCitation,
    TradeStatus,
    TradingSignal,
    WeeklyReportRecord,
)
from dashboard.components.charts import (
    build_equity_drawdown_chart,
    build_market_movers_chart,
    build_strategy_equity_overlay,
    build_strategy_metrics_comparison_chart,
)
from dashboard.data_service import DashboardDataService
from database.connection import DatabaseManager
from database.repositories import TradingRepository


def _seeded_service(tmp_path: Path) -> DashboardDataService:
    cfg = load_config()
    db = DatabaseManager(tmp_path / "dash_test.db")
    db.initialize()
    repo = TradingRepository(db)
    now = datetime(2026, 12, 27, 14, 0, tzinfo=UTC)

    repo.upsert_market_price(
        MarketPrice(
            symbol="BTCUSDT",
            exchange="EXCHANGE_2",
            source="coinswitch_futures",
            last_price=96500.0,
            quote_volume_24h_usdt=2_100_000_000.0,
            pct_change_24h=2.8,
            funding_rate_8h=0.0001,
            data_timestamp=now,
        )
    )
    repo.upsert_market_price(
        MarketPrice(
            symbol="ETHUSDT",
            exchange="EXCHANGE_2",
            source="coinswitch_futures",
            last_price=3450.0,
            quote_volume_24h_usdt=1_100_000_000.0,
            pct_change_24h=-1.2,
            funding_rate_8h=-0.00005,
            data_timestamp=now,
        )
    )
    repo.upsert_open_position(
        OpenPosition(
            position_id="pos-1",
            trade_id="tr-open-1",
            symbol="BTCUSDT",
            strategy_name="ema_trend_following",
            position_side=PositionSide.LONG,
            leverage=1.0,
            entry_timestamp=now - timedelta(hours=3),
            entry_price=95500.0,
            quantity=0.0004,
            notional_usdt=38.2,
            margin_used_usdt=38.2,
            liquidation_price=477.5,
            stop_loss=93500.0,
            target_price=99500.0,
            current_price=96500.0,
            unrealized_pnl_usdt=0.40,
            entry_reasoning="Confirmed EMA trend long",
        )
    )
    repo.save_closed_trade(
        ClosedTrade(
            trade_id="tr-closed-1",
            symbol="ETHUSDT",
            strategy_name="volume_confirmed_breakout",
            position_side=PositionSide.SHORT,
            leverage=2.0,
            entry_timestamp=now - timedelta(days=2),
            entry_price=3520.0,
            quantity=0.01,
            notional_usdt=35.2,
            margin_used_usdt=17.6,
            stop_loss=3600.0,
            target_price=3360.0,
            exit_timestamp=now - timedelta(days=1),
            exit_price=3360.0,
            gross_pnl_usdt=1.60,
            fees_usdt=0.04,
            slippage_usdt=0.02,
            funding_pnl_usdt=0.01,
            net_pnl_usdt=1.55,
            return_on_margin_pct=8.81,
            trade_status=TradeStatus.CLOSED_TP,
            entry_reasoning="Volume breakdown short",
            exit_reasoning="Take profit hit",
        )
    )
    repo.upsert_fundamental_research(
        FundamentalRecord(
            research_id="fund-eth-1",
            coin="ETH",
            symbol="ETHUSDT",
            as_of_date="2026-12-27",
            market_cap_usd=410_000_000_000.0,
            fdv_usd=410_000_000_000.0,
            mcap_fdv_ratio=1.0,
            dev_activity_score=88.0,
            category=FundamentalCategory.FUNDAMENTALLY_STRONG,
            fundamental_score=86.5,
            catalysts=["Low dilution"],
            sources=[SourceCitation(source_name="CoinGecko API", url="https://coingecko.com")],
            summary="Strong protocol fundamentals.",
        )
    )
    repo.save_trading_signal(
        TradingSignal(
            signal_id="sig-res-1",
            signal_hash="h-res-1",
            run_id="r1",
            symbol="SOLUSDT",
            strategy_name="momentum_trading",
            timeframe="4h",
            signal_class=SignalClass.RESEARCH_OPINION,
            action=SignalAction.LONG,
            entry_price=190.0,
            stop_loss=182.0,
            target_price=206.0,
            risk_reward=2.0,
            confidence=0.72,
            indicators_used=["ROC_14_BULLISH", "MACD_HIST_EXPANDING_UP"],
            reasoning="Research opinion only",
        )
    )
    repo.save_trading_signal(
        TradingSignal(
            signal_id="sig-exec-1",
            signal_hash="h-exec-1",
            run_id="r1",
            symbol="BTCUSDT",
            strategy_name="ema_trend_following",
            timeframe="4h",
            signal_class=SignalClass.EXECUTABLE_PAPER_SIGNAL,
            action=SignalAction.LONG,
            entry_price=95500.0,
            stop_loss=93500.0,
            target_price=99500.0,
            risk_reward=2.0,
            confidence=0.81,
            indicators_used=["EMA_20_ABOVE_EMA_50", "MACD_HIST_POSITIVE"],
            reasoning="Approved consensus paper signal",
        )
    )
    repo.save_agent_decision(
        AgentDecisionRecord(
            decision_id="dec-dis-1",
            run_id="r1",
            symbol="SOLUSDT",
            agent_name="AICoordinatorAgent",
            decision="REJECTED_DISAGREEMENT",
            confidence=0.85,
            disagreement_flag=True,
            disagreement_details="News veto conflicted with LONG momentum",
            reasoning="Blocked by disagreement",
        )
    )
    repo.upsert_weekly_report(
        WeeklyReportRecord(
            iso_week="2026-W52",
            start_date="2026-12-21",
            end_date="2026-12-27",
            starting_balance_usdt=100.0,
            ending_balance_usdt=101.55,
            total_pnl_usdt=1.55,
            profitable_trades=1,
            losing_trades=0,
            best_strategy="volume_confirmed_breakout",
            worst_strategy="volume_confirmed_breakout",
            max_drawdown_pct=0.0,
            validation_decisions={"volume_confirmed_breakout": "NEEDS MORE TESTING"},
            lessons_learned=["Sample size still small."],
            next_week_priorities=["Continue 30-day paper tracking."],
            report_md_path="reports/weekly/2026-W52.md",
        )
    )
    return DashboardDataService(config=cfg, repo=repo)


def test_dashboard_data_service_covers_all_eight_sections(tmp_path: Path) -> None:
    svc = _seeded_service(tmp_path)

    # A. Overview
    ov = svc.get_overview_summary()
    assert ov.starting_capital_usdt == 100.0
    assert ov.open_trades_count == 1
    assert ov.closed_trades_count == 1
    assert ov.win_rate_pct == 100.0

    # B. Live Market
    mkt = svc.get_live_market_data()
    assert mkt.btc_price is not None and mkt.btc_price.last_price == 96500.0
    assert mkt.eth_price is not None and mkt.eth_price.last_price == 3450.0
    assert len(mkt.tickers) == 2

    # C. Open positions & D. Trade history filters
    assert len(svc.get_open_positions()) == 1
    assert len(svc.get_filtered_trade_history(symbol="ETHUSDT", side=PositionSide.SHORT)) == 1
    assert len(svc.get_filtered_trade_history(symbol="BTCUSDT")) == 0

    # E. Strategy Comparison + Plotly figures
    by_strat, curves, _ = svc.get_strategy_comparison()
    assert len(by_strat) >= 5
    assert build_equity_drawdown_chart(ov.snapshots) is not None
    assert build_market_movers_chart(mkt.tickers) is not None
    assert build_strategy_equity_overlay(curves) is not None
    assert build_strategy_metrics_comparison_chart(by_strat) is not None

    # F. Fundamentals
    funds = svc.get_fundamentals()
    assert len(funds) == 1 and funds[0].coin == "ETH"

    # G. Signals distinction (Research vs Executable) + Disagreements
    exec_sigs = svc.get_signals(signal_class=SignalClass.EXECUTABLE_PAPER_SIGNAL)
    res_sigs = svc.get_signals(signal_class=SignalClass.RESEARCH_OPINION)
    assert len(exec_sigs) == 1 and exec_sigs[0].symbol == "BTCUSDT"
    assert len(res_sigs) == 1 and res_sigs[0].symbol == "SOLUSDT"
    assert len(svc.get_recent_disagreements()) == 1

    # H. Weekly Report
    weekly = svc.get_weekly_reports()
    assert len(weekly) == 1 and weekly[0].iso_week == "2026-W52"


def test_streamlit_app_renders_cleanly_without_exceptions(tmp_path: Path, monkeypatch: object) -> None:
    db_file = tmp_path / "apptest_paper.db"
    import os

    os.environ["SQLITE_DB_PATH"] = str(db_file)
    try:
        app_path = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.run()
        assert not at.exception
        assert len(at.tabs) == 8
    finally:
        os.environ.pop("SQLITE_DB_PATH", None)
