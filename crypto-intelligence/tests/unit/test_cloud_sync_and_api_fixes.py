"""Unit tests for Git-backed paper state hydration, CoinSwitch ticker fallback, auto-Gemini, and CoinGecko 429 retry."""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

from core.config_loader import WatchlistCoin, load_config
from core.data_providers.coinswitch_futures import CoinSwitchFuturesClient
from core.data_providers.fundamentals import CompositeFundamentalProvider
from core.models import (
    AgentDecisionRecord,
    ClosedTrade,
    DailyReportRecord,
    FundamentalCategory,
    FundamentalRecord,
    MarketPrice,
    MarketRegime,
    OpenPosition,
    PortfolioSnapshot,
    PositionSide,
    SignalAction,
    SignalClass,
    SourceCitation,
    TradeStatus,
    TradingSignal,
    WeeklyReportRecord,
)
from database.connection import DatabaseManager
from database.repositories import TradingRepository
from pipelines.state_sync import export_git_state_snapshot, hydrate_repository_from_git_state


def _gen_ed25519_hex() -> tuple[str, str]:
    priv = ed25519.Ed25519PrivateKey.generate()
    pub = priv.public_key()
    return (
        pub.public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
        priv.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()).hex(),
    )


def test_git_state_sync_export_and_idempotent_hydration(tmp_path: Path) -> None:
    cfg = load_config()
    cfg.storage.processed_dir = str(tmp_path / "processed")
    now = datetime(2026, 12, 27, 18, 0, tzinfo=UTC)

    # 1. Seed Database A with full paper-trading state
    db_a = DatabaseManager(tmp_path / "db_a.db")
    db_a.initialize()
    repo_a = TradingRepository(db_a)

    repo_a.set_kill_switch(True, "Daily loss test")
    repo_a.save_portfolio_snapshot(
        PortfolioSnapshot(
            snapshot_id="snap-day1",
            timestamp=now - timedelta(days=1),
            starting_capital_usdt=100.0,
            available_balance_usdt=65.0,
            margin_locked_usdt=35.0,
            total_equity_usdt=101.25,
            realized_pnl_usdt=0.80,
            unrealized_pnl_usdt=0.45,
            drawdown_pct=0.5,
            open_positions_count=1,
            kill_switch_active=False,
        )
    )
    repo_a.save_portfolio_snapshot(
        PortfolioSnapshot(
            snapshot_id="snap-day2",
            timestamp=now,
            starting_capital_usdt=100.0,
            available_balance_usdt=65.0,
            margin_locked_usdt=35.0,
            total_equity_usdt=101.60,
            realized_pnl_usdt=1.15,
            unrealized_pnl_usdt=0.45,
            drawdown_pct=0.2,
            open_positions_count=1,
            kill_switch_active=True,
            kill_switch_reason="Daily loss test",
        )
    )
    repo_a.upsert_open_position(
        OpenPosition(
            position_id="pos-sync-1",
            trade_id="tr-open-sync-1",
            symbol="BTCUSDT",
            strategy_name="ema_trend_following",
            position_side=PositionSide.LONG,
            leverage=1.0,
            entry_timestamp=now - timedelta(hours=4),
            entry_price=95000.0,
            quantity=0.00037,
            notional_usdt=35.15,
            margin_used_usdt=35.15,
            liquidation_price=475.0,
            stop_loss=93100.0,
            target_price=98800.0,
            current_price=96200.0,
            unrealized_pnl_usdt=0.444,
            entry_reasoning="Confirmed trend",
        )
    )
    repo_a.save_closed_trade(
        ClosedTrade(
            trade_id="tr-closed-sync-1",
            symbol="ETHUSDT",
            strategy_name="momentum_trading",
            position_side=PositionSide.SHORT,
            leverage=2.0,
            entry_timestamp=now - timedelta(days=1),
            entry_price=3500.0,
            quantity=0.01,
            notional_usdt=35.0,
            margin_used_usdt=17.5,
            stop_loss=3580.0,
            target_price=3340.0,
            exit_timestamp=now - timedelta(hours=6),
            exit_price=3380.0,
            gross_pnl_usdt=1.20,
            fees_usdt=0.035,
            slippage_usdt=0.015,
            funding_pnl_usdt=0.0,
            net_pnl_usdt=1.15,
            return_on_margin_pct=6.57,
            trade_status=TradeStatus.CLOSED_TP,
            entry_reasoning="Bearish momentum",
            exit_reasoning="Take profit",
        )
    )
    repo_a.upsert_market_price(
        MarketPrice(
            symbol="BTCUSDT",
            exchange="EXCHANGE_2",
            source="coinswitch_futures",
            last_price=96200.0,
            quote_volume_24h_usdt=2_000_000_000.0,
            pct_change_24h=2.1,
            funding_rate_8h=0.00012,
            data_timestamp=now,
        )
    )
    repo_a.upsert_fundamental_research(
        FundamentalRecord(
            research_id="fund-btc-sync",
            coin="BTC",
            symbol="BTCUSDT",
            as_of_date="2026-12-27",
            market_cap_usd=1_800_000_000_000.0,
            fdv_usd=1_800_000_000_000.0,
            mcap_fdv_ratio=1.0,
            category=FundamentalCategory.FUNDAMENTALLY_STRONG,
            fundamental_score=88.0,
            sources=[SourceCitation(source_name="CoinGecko API", url="https://coingecko.com")],
        )
    )
    repo_a.save_trading_signal(
        TradingSignal(
            signal_id="sig-sync-1",
            signal_hash="hash-sync-1",
            run_id="r-sync",
            symbol="BTCUSDT",
            strategy_name="ema_trend_following",
            timeframe="4h",
            signal_class=SignalClass.EXECUTABLE_PAPER_SIGNAL,
            action=SignalAction.LONG,
            entry_price=95000.0,
            stop_loss=93100.0,
            target_price=98800.0,
            risk_reward=2.0,
            confidence=0.82,
            indicators_used=["EMA_20_ABOVE_50", "MACD_POSITIVE"],
            reasoning="Consensus long",
        )
    )
    repo_a.save_agent_decision(
        AgentDecisionRecord(
            decision_id="dec-sync-1",
            run_id="r-sync",
            symbol="MARKET",
            agent_name="MarketResearchAgent",
            decision="REGIME_BULLISH",
            confidence=0.80,
            reasoning="BTC and ETH bullish",
        )
    )
    repo_a.upsert_daily_report(
        DailyReportRecord(
            report_date="2026-12-27",
            market_regime=MarketRegime.BULLISH,
            top_coins=["BTCUSDT"],
            summary_md_path="reports/daily/2026-12-27.md",
        )
    )
    repo_a.upsert_weekly_report(
        WeeklyReportRecord(
            iso_week="2026-W52",
            start_date="2026-12-21",
            end_date="2026-12-27",
            starting_balance_usdt=100.0,
            ending_balance_usdt=101.6,
            total_pnl_usdt=1.6,
            profitable_trades=1,
            losing_trades=0,
            report_md_path="reports/weekly/2026-W52.md",
        )
    )

    sync_file = export_git_state_snapshot(cfg, repo_a)
    assert sync_file.exists()

    # 2. Hydrate fresh Database B twice -> exact lossless copy & zero duplicates
    db_b = DatabaseManager(tmp_path / "db_b.db")
    db_b.initialize()
    repo_b = TradingRepository(db_b)

    hydrate_repository_from_git_state(cfg, repo_b)
    hydrate_repository_from_git_state(cfg, repo_b)

    assert len(repo_b.list_portfolio_snapshots()) == 2
    assert repo_b.count_consecutive_paper_days() == 2
    assert len(repo_b.list_open_positions()) == 1
    assert len(repo_b.list_closed_trades()) == 1
    assert len(repo_b.list_latest_market_prices()) == 1
    assert repo_b.list_latest_market_prices()[0].funding_rate_8h == 0.00012
    assert len(repo_b.list_latest_fundamentals()) == 1
    assert len(repo_b.list_signals()) == 1
    assert len(repo_b.list_agent_decisions()) == 1
    assert len(repo_b.list_daily_reports()) == 1
    assert len(repo_b.list_weekly_reports()) == 1
    ks_active, ks_reason = repo_b.is_kill_switch_active()
    assert ks_active is True and ks_reason == "Daily loss test"


def test_coinswitch_all_tickers_falls_back_to_per_symbol_futures_ticker_on_404() -> None:
    pub_hex, priv_hex = _gen_ed25519_hex()
    now_ms = int(time.time() * 1000)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path in ("/trade/api/v2/futures/all-pairs/ticker", "/trade/api/v2/futures/all_pairs/ticker"):
            return httpx.Response(404, json={"message": "Not Found"})
        if path == "/trade/api/v2/futures/instrument_info":
            return httpx.Response(
                200,
                json={"data": {"BTCUSDT": {"symbol": "BTCUSDT", "status": "ACTIVE"}}},
            )
        if path == "/trade/api/v2/futures/ticker":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "BTCUSDT": {
                            "symbol": "BTCUSDT",
                            "last_price": "95100.0",
                            "quote_volume": "1800000000",
                            "funding_rate": "0.00015",
                            "percentage_change": "1.8",
                            "timestamp": now_ms,
                        }
                    }
                },
            )
        return httpx.Response(404)

    client = CoinSwitchFuturesClient(
        api_key=pub_hex,
        secret_key=priv_hex,
        min_request_interval_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )
    tickers = client.get_all_tickers("EXCHANGE_2")
    assert "BTCUSDT" in tickers
    assert tickers["BTCUSDT"].is_fallback is False
    assert tickers["BTCUSDT"].funding_rate_8h == 0.00015


def test_gemini_auto_enables_when_api_key_set_unless_overridden() -> None:
    prev_key = os.environ.pop("GEMINI_API_KEY", None)
    prev_prov = os.environ.pop("LLM_PROVIDER", None)
    prev_model = os.environ.pop("LLM_MODEL", None)
    try:
        os.environ["GEMINI_API_KEY"] = "test-gemini-key-123456"
        cfg_auto = load_config()
        assert cfg_auto.llm.provider == "gemini"
        assert cfg_auto.llm.model == "gemini-3.5-flash-lite"

        os.environ["LLM_PROVIDER"] = "rule_based_offline"
        cfg_override = load_config()
        assert cfg_override.llm.provider == "rule_based_offline"
    finally:
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ.pop("LLM_PROVIDER", None)
        if prev_key is not None:
            os.environ["GEMINI_API_KEY"] = prev_key
        if prev_prov is not None:
            os.environ["LLM_PROVIDER"] = prev_prov
        if prev_model is not None:
            os.environ["LLM_MODEL"] = prev_model


def test_coinswitch_ticker_parses_alternate_volume_and_open_pct_fields() -> None:
    pub_hex, priv_hex = _gen_ed25519_hex()
    now_ms = int(time.time() * 1000)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/trade/api/v2/futures/ticker":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "ETHUSDT": {
                            "symbol": "ETHUSDT",
                            "last_price": "2200.0",
                            "open_24h": "2000.0",
                            "turnover": "540000000",
                            "funding_rate": "0.0001",
                            "timestamp": now_ms,
                        }
                    }
                },
            )
        return httpx.Response(404)

    client = CoinSwitchFuturesClient(
        api_key=pub_hex,
        secret_key=priv_hex,
        min_request_interval_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )
    ticker = client.get_ticker("ETHUSDT", "EXCHANGE_2")
    assert ticker.quote_volume_24h_usdt == 540_000_000.0
    assert ticker.pct_change_24h == 10.0


def test_enrich_ticker_from_candles_backfills_missing_volume_and_pct() -> None:
    from core.models import Candle
    from pipelines.run_daily import _enrich_ticker_from_candles

    now = datetime(2026, 12, 28, 12, 0, tzinfo=UTC)
    raw_ticker = MarketPrice(
        symbol="BTCUSDT",
        exchange="EXCHANGE_2",
        source="coinswitch_futures",
        last_price=55_000.0,
        quote_volume_24h_usdt=0.0,
        pct_change_24h=None,
        data_timestamp=now,
    )
    bars_1h = [
        Candle(
            symbol="BTCUSDT",
            exchange="EXCHANGE_2",
            source="coinswitch_futures",
            timeframe="1h",
            open_time=now - timedelta(hours=24 - i),
            open=50_000.0 if i == 0 else 52_000.0,
            high=55_500.0,
            low=49_900.0,
            close=55_000.0,
            volume=100.0,
            quote_volume_usdt=5_000_000.0,
        )
        for i in range(24)
    ]
    enriched = _enrich_ticker_from_candles(raw_ticker, {"1h": bars_1h})
    assert enriched.quote_volume_24h_usdt == 120_000_000.0
    assert enriched.pct_change_24h == 10.0
    assert enriched.open_24h == 50_000.0


def test_coingecko_retries_multiple_times_on_http_429() -> None:
    calls = {"cg": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if "coingecko.com" in str(request.url):
            calls["cg"] += 1
            if calls["cg"] < 3:
                return httpx.Response(429, headers={"Retry-After": "1"}, json={"status": {"error_code": 429}})
            return httpx.Response(
                200,
                json={
                    "market_data": {
                        "market_cap": {"usd": 20_000_000_000},
                        "fully_diluted_valuation": {"usd": 25_000_000_000},
                        "current_price": {"usd": 20.0},
                    },
                    "categories": ["Oracle"],
                },
            )
        return httpx.Response(404)

    provider = CompositeFundamentalProvider(
        coingecko_min_interval_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )
    snap = provider.fetch_fundamentals(
        WatchlistCoin(symbol="LINKUSDT", base="LINK", sector="Oracle", coingecko_id="chainlink")
    )
    assert calls["cg"] == 3
    assert snap.market_cap_usd == 20_000_000_000
