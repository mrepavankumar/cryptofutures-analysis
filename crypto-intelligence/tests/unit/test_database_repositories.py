"""Unit tests for SQLite schema initialization and typed CRUD repositories."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from core.models import (
    AgentDecisionRecord,
    Candle,
    ClosedTrade,
    DailyReportRecord,
    FundamentalCategory,
    FundamentalRecord,
    MarketPrice,
    MarketRegime,
    NewsItem,
    OpenPosition,
    OrderSide,
    OrderType,
    PortfolioSnapshot,
    SignalAction,
    SignalClass,
    SourceCitation,
    TradeExecutionLog,
    TradeStatus,
    TradingSignal,
    VerificationStatus,
    WeeklyReportRecord,
)
from database.connection import DatabaseManager
from database.repositories import TradingRepository

EXPECTED_TABLES = {
    "system_state",
    "market_prices",
    "historical_candles",
    "fundamental_research",
    "news_sentiment",
    "strategy_configs",
    "trading_signals",
    "open_positions",
    "closed_positions",
    "trade_execution_logs",
    "portfolio_snapshots",
    "daily_reports",
    "weekly_reports",
    "agent_decisions",
}


def _repo(tmp_path: Path) -> tuple[DatabaseManager, TradingRepository]:
    db = DatabaseManager(tmp_path / "test_paper.db")
    db.initialize()
    return db, TradingRepository(db)


def test_schema_creates_all_required_tables(tmp_path: Path) -> None:
    db, _ = _repo(tmp_path)
    tables = set(db.list_tables())
    assert EXPECTED_TABLES.issubset(tables)


def test_kill_switch_persistence(tmp_path: Path) -> None:
    _, repo = _repo(tmp_path)
    assert repo.is_kill_switch_active() == (False, None)

    repo.set_kill_switch(True, "Daily loss limit ₹100 breached")
    active, reason = repo.is_kill_switch_active()
    assert active is True
    assert reason == "Daily loss limit ₹100 breached"

    repo.set_kill_switch(False)
    assert repo.is_kill_switch_active() == (False, None)


def test_market_prices_and_candles_deduplication(tmp_path: Path) -> None:
    _, repo = _repo(tmp_path)
    ts = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)

    price = MarketPrice(
        symbol="BTC/INR",
        exchange="coinswitchx",
        source="coinswitch_spot",
        last_price=8250000.0,
        bid_price=8248000.0,
        ask_price=8252000.0,
        base_volume_24h=42.5,
        quote_volume_24h=350000000.0,
        pct_change_24h=2.15,
        data_timestamp=ts,
    )
    assert repo.upsert_market_price(price) is True
    assert repo.upsert_market_price(price) is False  # deduplicated

    latest = repo.get_latest_market_price("BTC/INR")
    assert latest is not None
    assert latest.last_price == 8250000.0

    candles = [
        Candle(
            symbol="BTC/INR",
            exchange="coinswitchx",
            source="coinswitch_spot",
            timeframe="1h",
            open_time=ts + timedelta(hours=i),
            open=100.0 + i,
            high=105.0 + i,
            low=98.0 + i,
            close=102.0 + i,
            volume=50.0,
        )
        for i in range(3)
    ]
    assert repo.save_candles(candles) == 3
    assert repo.save_candles(candles) == 0  # idempotent duplicate insert
    fetched = repo.get_candles("BTC/INR", "1h", limit=10)
    assert len(fetched) == 3
    assert fetched[0].open_time < fetched[-1].open_time


def test_research_news_signals_and_trades_roundtrip(tmp_path: Path) -> None:
    _, repo = _repo(tmp_path)
    now = datetime.now(UTC)

    # Fundamentals
    fund = FundamentalRecord(
        research_id="fund-eth-1",
        coin="ETH",
        symbol="ETH/INR",
        as_of_date="2026-12-27",
        market_cap_usd=400_000_000_000.0,
        fdv_usd=400_000_000_000.0,
        mcap_fdv_ratio=1.0,
        dev_activity_score=92.0,
        tvl_usd=65_000_000_000.0,
        category=FundamentalCategory.FUNDAMENTALLY_STRONG,
        fundamental_score=86.5,
        catalysts=["L2 blob scaling adoption"],
        red_flags=[],
        sources=[SourceCitation(source_name="CoinGecko", url="https://coingecko.com")],
        summary="Strong protocol revenue and developer ecosystem.",
    )
    repo.upsert_fundamental_research(fund)
    loaded_fund = repo.get_latest_fundamental("ETH")
    assert loaded_fund is not None
    assert loaded_fund.category == FundamentalCategory.FUNDAMENTALLY_STRONG

    # News with deduplication by URL
    news = NewsItem(
        news_id="news-1",
        coin="ETH",
        headline="Ethereum protocol upgrade scheduled on mainnet",
        source_name="CoinDesk",
        source_url="https://example.com/eth-upgrade",
        published_at=now,
        sentiment_label="POSITIVE",
        sentiment_score=0.65,
        catalyst_type="PROTOCOL_UPGRADE",
        verification_status=VerificationStatus.CONFIRMED,
    )
    assert repo.save_news_item(news) is True
    assert repo.save_news_item(news) is False
    assert len(repo.list_recent_news(coin="ETH")) == 1

    # Strategy configs
    repo.save_strategy_config(
        config_id="ema_trend_following:1.0.0",
        strategy_name="ema_trend_following",
        version="1.0.0",
        timeframe="4h",
        enabled=True,
        description="EMA trend",
        parameters={"ema_fast": 9, "ema_slow": 50},
    )
    assert len(repo.list_strategy_configs()) == 1

    # Signals deduplication via signal_hash
    sig = TradingSignal(
        signal_id="sig-100",
        signal_hash="sha256-unique-100",
        run_id="run-1",
        symbol="ETH/INR",
        strategy_name="ema_trend_following",
        timeframe="4h",
        signal_class=SignalClass.EXECUTABLE_PAPER_SIGNAL,
        action=SignalAction.BUY,
        entry_price=250000.0,
        stop_loss=242500.0,
        target_price=265000.0,
        risk_reward=2.0,
        confidence=0.78,
        indicators_used=["EMA_9_20_50", "MACD", "VOLUME"],
        reasoning="Confirmed multi-timeframe trend breakout.",
    )
    assert repo.save_trading_signal(sig) is True
    assert repo.save_trading_signal(sig) is False
    assert len(repo.list_signals(signal_class=SignalClass.EXECUTABLE_PAPER_SIGNAL)) == 1

    # Open position -> atomic close -> closed_positions
    pos = OpenPosition(
        position_id="pos-1",
        trade_id="tr-1",
        symbol="ETH/INR",
        strategy_name="ema_trend_following",
        entry_timestamp=now,
        entry_price=250000.0,
        quantity=0.004,
        notional_inr=1000.0,
        stop_loss=242500.0,
        target_price=265000.0,
        current_price=255000.0,
        unrealized_pnl_inr=20.0,
        entry_fees_inr=4.72,
        entry_slippage_inr=1.50,
        entry_reasoning="Multi-agent consensus approved.",
    )
    repo.upsert_open_position(pos)
    assert len(repo.list_open_positions()) == 1

    exec_log = TradeExecutionLog(
        log_id="log-1",
        client_order_id="co-1",
        signal_hash=sig.signal_hash,
        trade_id="tr-1",
        symbol="ETH/INR",
        strategy_name="ema_trend_following",
        order_type=OrderType.MARKET,
        side=OrderSide.BUY,
        requested_price=250000.0,
        executed_price=250375.0,
        quantity=0.004,
        fee_inr=4.72,
        slippage_inr=1.50,
        status="FILLED",
    )
    assert repo.log_execution(exec_log) is True
    assert repo.has_executed_signal_hash(sig.signal_hash) is True

    closed = ClosedTrade(
        trade_id="tr-1",
        symbol="ETH/INR",
        strategy_name="ema_trend_following",
        entry_timestamp=now,
        entry_price=250000.0,
        quantity=0.004,
        stop_loss=242500.0,
        target_price=265000.0,
        exit_timestamp=now + timedelta(hours=8),
        exit_price=265000.0,
        gross_pnl_inr=60.0,
        fees_inr=9.60,
        slippage_inr=3.00,
        estimated_tds_memo_inr=10.60,
        net_pnl_inr=47.40,
        return_pct=4.74,
        trade_status=TradeStatus.CLOSED_TP,
        entry_reasoning="Multi-agent consensus approved.",
        exit_reasoning="Take-profit target ₹265,000 hit.",
    )
    repo.close_position_atomically("pos-1", closed)
    assert len(repo.list_open_positions()) == 0
    closed_list = repo.list_closed_trades(strategy_name="ema_trend_following")
    assert len(closed_list) == 1
    assert closed_list[0].net_pnl_inr == 47.40

    # Portfolio snapshot, reports, and agent decisions
    snap = PortfolioSnapshot(
        snapshot_id="snap-1",
        starting_capital_inr=5000.0,
        cash_balance_inr=5047.40,
        positions_value_inr=0.0,
        total_equity_inr=5047.40,
        realized_pnl_inr=47.40,
        unrealized_pnl_inr=0.0,
    )
    repo.save_portfolio_snapshot(snap)
    assert repo.get_latest_portfolio_snapshot() is not None

    daily = DailyReportRecord(
        report_date="2026-12-27",
        market_regime=MarketRegime.SIDEWAYS,
        top_coins=["BTC/INR", "ETH/INR"],
        summary_md_path="reports/daily/2026-12-27_daily_summary.md",
        metrics={"trades_today": 1},
    )
    repo.upsert_daily_report(daily)
    assert repo.get_daily_report("2026-12-27") is not None

    weekly = WeeklyReportRecord(
        iso_week="2026-W52",
        start_date="2026-12-21",
        end_date="2026-12-27",
        starting_balance_inr=5000.0,
        ending_balance_inr=5047.40,
        total_pnl_inr=47.40,
        profitable_trades=1,
        losing_trades=0,
        best_strategy="ema_trend_following",
        worst_strategy="ema_trend_following",
        report_md_path="reports/weekly/2026-W52_weekly_report.md",
    )
    repo.upsert_weekly_report(weekly)
    assert len(repo.list_weekly_reports()) == 1

    decision = AgentDecisionRecord(
        decision_id="dec-1",
        run_id="run-1",
        symbol="ETH/INR",
        agent_name="AICoordinator",
        decision="NEEDS_CONFIRMATION",
        confidence=0.55,
        disagreement_flag=True,
        disagreement_details="Technical BUY vs Bearish macro news sentiment",
        reasoning="Rejected entry due to inter-agent disagreement.",
    )
    repo.save_agent_decision(decision)
    decisions = repo.list_agent_decisions(run_id="run-1")
    assert len(decisions) == 1
    assert decisions[0].disagreement_flag is True
