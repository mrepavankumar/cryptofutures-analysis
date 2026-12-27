"""Unit tests for USDT Perpetual Futures SQLite schema and typed CRUD repositories."""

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
    PendingOrder,
    PortfolioSnapshot,
    PositionSide,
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
    "pending_orders",
    "closed_positions",
    "trade_execution_logs",
    "portfolio_snapshots",
    "daily_reports",
    "weekly_reports",
    "agent_decisions",
}


def _repo(tmp_path: Path) -> tuple[DatabaseManager, TradingRepository]:
    db = DatabaseManager(tmp_path / "test_futures.db")
    db.initialize()
    return db, TradingRepository(db)


def test_schema_creates_all_required_tables(tmp_path: Path) -> None:
    db, _ = _repo(tmp_path)
    assert EXPECTED_TABLES.issubset(set(db.list_tables()))


def test_kill_switch_persistence(tmp_path: Path) -> None:
    _, repo = _repo(tmp_path)
    assert repo.is_kill_switch_active() == (False, None)

    repo.set_kill_switch(True, "Daily 2% loss limit breached (-$2.05 USDT)")
    assert repo.is_kill_switch_active() == (True, "Daily 2% loss limit breached (-$2.05 USDT)")

    repo.set_kill_switch(False)
    assert repo.is_kill_switch_active() == (False, None)


def test_market_prices_and_candles_deduplication(tmp_path: Path) -> None:
    _, repo = _repo(tmp_path)
    ts = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)

    price = MarketPrice(
        symbol="BTCUSDT",
        exchange="EXCHANGE_2",
        source="coinswitch_futures",
        last_price=95000.0,
        mark_price=95010.0,
        bid_price=94995.0,
        ask_price=95005.0,
        base_volume_24h=15000.0,
        quote_volume_24h_usdt=1_425_000_000.0,
        pct_change_24h=2.15,
        funding_rate_8h=0.0001,
        open_interest_usdt=4_100_000_000.0,
        data_timestamp=ts,
    )
    assert repo.upsert_market_price(price) is True
    assert repo.upsert_market_price(price) is False

    latest = repo.get_latest_market_price("BTCUSDT")
    assert latest is not None
    assert latest.last_price == 95000.0
    assert latest.funding_rate_8h == 0.0001

    candles = [
        Candle(
            symbol="BTCUSDT",
            exchange="EXCHANGE_2",
            source="coinswitch_futures",
            timeframe="4h",
            open_time=ts + timedelta(hours=4 * i),
            open=95000.0 + i * 100,
            high=95500.0 + i * 100,
            low=94800.0 + i * 100,
            close=95200.0 + i * 100,
            volume=500.0,
            quote_volume_usdt=47_600_000.0,
        )
        for i in range(3)
    ]
    assert repo.save_candles(candles) == 3
    assert repo.save_candles(candles) == 0
    fetched = repo.get_candles("BTCUSDT", "4h", limit=10)
    assert len(fetched) == 3
    assert fetched[0].open_time < fetched[-1].open_time


def test_research_news_signals_pending_and_futures_trades_roundtrip(tmp_path: Path) -> None:
    _, repo = _repo(tmp_path)
    now = datetime.now(UTC)

    fund = FundamentalRecord(
        research_id="fund-eth-1",
        coin="ETH",
        symbol="ETHUSDT",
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

    repo.save_strategy_config(
        config_id="ema_trend_following:2.0.0",
        strategy_name="ema_trend_following",
        version="2.0.0",
        timeframe="4h",
        enabled=True,
        description="EMA trend",
        parameters={"ema_fast": 9, "ema_slow": 50},
    )
    assert len(repo.list_strategy_configs()) == 1

    sig = TradingSignal(
        signal_id="sig-100",
        signal_hash="sha256-unique-100",
        run_id="run-1",
        symbol="ETHUSDT",
        strategy_name="ema_trend_following",
        timeframe="4h",
        signal_class=SignalClass.EXECUTABLE_PAPER_SIGNAL,
        action=SignalAction.SHORT,
        entry_price=3000.0,
        stop_loss=3090.0,
        target_price=2820.0,
        risk_reward=2.0,
        requested_leverage=1.5,
        confidence=0.78,
        indicators_used=["EMA_BEAR_ALIGNED", "MACD_FALLING", "VOLUME"],
        reasoning="Confirmed multi-timeframe bearish breakdown.",
    )
    assert repo.save_trading_signal(sig) is True
    assert repo.save_trading_signal(sig) is False

    pending = PendingOrder(
        order_id="ord-1",
        client_order_id="co-lim-1",
        signal_hash="hash-lim-1",
        symbol="SOLUSDT",
        strategy_name="rsi_mean_reversion",
        position_side=PositionSide.LONG,
        limit_price=185.0,
        quantity=0.15,
        leverage=1.0,
        reserved_margin_usdt=27.75,
        stop_loss=179.0,
        target_price=198.0,
        entry_reasoning="Oversold bounce limit",
    )
    assert repo.save_pending_order(pending) is True
    assert len(repo.list_pending_orders()) == 1
    repo.update_pending_order_status("ord-1", "FILLED")
    assert len(repo.list_pending_orders()) == 0

    pos = OpenPosition(
        position_id="pos-1",
        trade_id="tr-1",
        symbol="ETHUSDT",
        strategy_name="ema_trend_following",
        position_side=PositionSide.SHORT,
        leverage=1.5,
        entry_timestamp=now,
        entry_price=3000.0,
        quantity=0.01,
        notional_usdt=30.0,
        margin_used_usdt=20.0,
        liquidation_price=4985.0,
        stop_loss=3090.0,
        target_price=2820.0,
        current_price=2940.0,
        unrealized_pnl_usdt=0.60,
        entry_fees_usdt=0.015,
        entry_slippage_usdt=0.01,
        accrued_funding_usdt=0.003,
        entry_reasoning="Multi-agent consensus approved.",
    )
    repo.upsert_open_position(pos)
    assert len(repo.list_open_positions()) == 1

    exec_log = TradeExecutionLog(
        log_id="log-1",
        client_order_id="co-1",
        signal_hash=sig.signal_hash,
        trade_id="tr-1",
        symbol="ETHUSDT",
        strategy_name="ema_trend_following",
        order_type=OrderType.MARKET,
        side=OrderSide.SELL,
        position_side=PositionSide.SHORT,
        requested_price=3000.0,
        executed_price=2998.5,
        quantity=0.01,
        leverage=1.5,
        fee_usdt=0.015,
        slippage_usdt=0.015,
        status="FILLED",
    )
    assert repo.log_execution(exec_log) is True
    assert repo.has_executed_signal_hash(sig.signal_hash) is True

    closed = ClosedTrade(
        trade_id="tr-1",
        symbol="ETHUSDT",
        strategy_name="ema_trend_following",
        position_side=PositionSide.SHORT,
        leverage=1.5,
        entry_timestamp=now,
        entry_price=2998.5,
        quantity=0.01,
        notional_usdt=29.985,
        margin_used_usdt=19.99,
        stop_loss=3090.0,
        target_price=2820.0,
        exit_timestamp=now + timedelta(hours=8),
        exit_price=2820.0,
        gross_pnl_usdt=1.785,
        fees_usdt=0.029,
        slippage_usdt=0.025,
        funding_pnl_usdt=0.003,
        net_pnl_usdt=1.759,
        return_on_margin_pct=8.80,
        trade_status=TradeStatus.CLOSED_TP,
        entry_reasoning="Multi-agent consensus approved.",
        exit_reasoning="Take-profit target $2,820 hit.",
    )
    repo.close_position_atomically("pos-1", closed)
    assert len(repo.list_open_positions()) == 0
    closed_list = repo.list_closed_trades(strategy_name="ema_trend_following")
    assert len(closed_list) == 1
    assert closed_list[0].net_pnl_usdt == 1.759

    snap = PortfolioSnapshot(
        snapshot_id="snap-1",
        starting_capital_usdt=100.0,
        available_balance_usdt=101.759,
        margin_locked_usdt=0.0,
        total_equity_usdt=101.759,
        realized_pnl_usdt=1.759,
        unrealized_pnl_usdt=0.0,
        cumulative_funding_usdt=0.003,
    )
    repo.save_portfolio_snapshot(snap)
    assert repo.get_latest_portfolio_snapshot() is not None

    daily = DailyReportRecord(
        report_date="2026-12-27",
        market_regime=MarketRegime.BEARISH,
        top_coins=["BTCUSDT", "ETHUSDT"],
        summary_md_path="reports/daily/2026-12-27_daily_summary.md",
        metrics={"trades_today": 1},
    )
    repo.upsert_daily_report(daily)
    assert repo.get_daily_report("2026-12-27") is not None

    weekly = WeeklyReportRecord(
        iso_week="2026-W52",
        start_date="2026-12-21",
        end_date="2026-12-27",
        starting_balance_usdt=100.0,
        ending_balance_usdt=101.759,
        total_pnl_usdt=1.759,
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
        symbol="ETHUSDT",
        agent_name="AICoordinator",
        decision="NEEDS_CONFIRMATION",
        confidence=0.55,
        disagreement_flag=True,
        disagreement_details="Technical SHORT vs Bullish upgrade news",
        reasoning="Rejected entry due to inter-agent disagreement.",
    )
    repo.save_agent_decision(decision)
    assert len(repo.list_agent_decisions(run_id="run-1")) == 1
