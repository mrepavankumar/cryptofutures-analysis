"""End-to-end 9-agent integration tests via AICoordinatorAgent (PAPER_ONLY USDT Perpetual Futures)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from agents.ai_coordinator import AICoordinatorAgent
from core.config_loader import load_config
from core.models import (
    Candle,
    FundamentalCategory,
    FundamentalRecord,
    MarketPrice,
    NewsItem,
    PositionSide,
    SignalClass,
    SourceCitation,
    VerificationStatus,
)
from database.connection import DatabaseManager
from database.repositories import TradingRepository


def _build_bullish_breakout_candles(symbol: str, timeframe: str, bar_end: datetime) -> list[Candle]:
    base_up = [1000.0 + (i * 1.2) + (18.0 * np.sin(i / 2.2)) for i in range(95)]
    last_peak = max(base_up[-20:])
    closes = base_up + [base_up[-1] - 10.0, base_up[-1] - 16.0, base_up[-1] - 6.0, last_peak - 2.0, last_peak + 24.0]
    vols = [1000.0] * 95 + [900.0, 950.0, 1100.0, 1400.0, 2400.0]
    step = {"15m": timedelta(minutes=15), "1h": timedelta(hours=1), "4h": timedelta(hours=4), "1d": timedelta(days=1)}[
        timeframe
    ]
    start = bar_end - step * (len(closes) - 1)
    out: list[Candle] = []
    for i, c in enumerate(closes):
        prev = closes[i - 1] if i > 0 else c
        out.append(
            Candle(
                symbol=symbol,
                exchange="EXCHANGE_2",
                source="integration_test",
                timeframe=timeframe,
                open_time=start + step * i,
                open=prev,
                high=max(prev, c) * 1.008,
                low=min(prev, c) * 0.992,
                close=c,
                volume=vols[i],
                quote_volume_usdt=vols[i] * c,
            )
        )
    return out


def test_full_9_agent_consensus_executes_paper_trade_and_deduplicates(tmp_path: Path) -> None:
    cfg = load_config()
    db = DatabaseManager(tmp_path / "integration_consensus.db")
    db.initialize()
    repo = TradingRepository(db)

    now = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
    eth_4h = _build_bullish_breakout_candles("ETHUSDT", "4h", now)
    eth_1h = _build_bullish_breakout_candles("ETHUSDT", "1h", now)
    btc_4h = _build_bullish_breakout_candles("BTCUSDT", "4h", now)

    tickers = {
        "BTCUSDT": MarketPrice(
            symbol="BTCUSDT",
            exchange="EXCHANGE_2",
            source="integration_test",
            last_price=btc_4h[-1].close,
            quote_volume_24h_usdt=2_000_000_000.0,
            pct_change_24h=3.1,
            funding_rate_8h=0.0001,
            data_timestamp=now,
        ),
        "ETHUSDT": MarketPrice(
            symbol="ETHUSDT",
            exchange="EXCHANGE_2",
            source="integration_test",
            last_price=eth_4h[-1].close,
            quote_volume_24h_usdt=1_200_000_000.0,
            pct_change_24h=4.5,
            funding_rate_8h=0.0001,
            data_timestamp=now,
        ),
    }
    good_fund = {
        "ETHUSDT": FundamentalRecord(
            research_id="fund-eth",
            coin="ETH",
            symbol="ETHUSDT",
            as_of_date="2026-12-27",
            market_cap_usd=400_000_000_000.0,
            fdv_usd=400_000_000_000.0,
            mcap_fdv_ratio=1.0,
            category=FundamentalCategory.FUNDAMENTALLY_STRONG,
            fundamental_score=85.0,
            severe_red_flag=False,
            sources=[SourceCitation(source_name="CoinGecko API", url="https://coingecko.com")],
        )
    }

    coordinator = AICoordinatorAgent(config=cfg, repo=repo)
    res1 = coordinator.run_cycle(
        tickers=tickers,
        candles_by_symbol_tf={"ETHUSDT": {"4h": eth_4h, "1h": eth_1h}, "BTCUSDT": {"4h": btc_4h}},
        fundamental_records=good_fund,
        news_items_override=[],
        now=now,
    )

    assert len(res1.research_signals) >= 1
    assert len(res1.executable_signals) >= 1
    assert all(s.signal_class == SignalClass.EXECUTABLE_PAPER_SIGNAL for s in res1.executable_signals)
    assert any(o.executed and o.status == "FILLED" for o in res1.execution_outcomes)

    open_positions = repo.list_open_positions()
    assert len(open_positions) >= 1
    assert open_positions[0].position_side == PositionSide.LONG
    assert res1.audit_report is not None
    assert res1.portfolio_snapshot is not None

    # Re-running the EXACT same bar MUST NOT duplicate the filled order
    pos_count_before = len(open_positions)
    res2 = coordinator.run_cycle(
        tickers=tickers,
        candles_by_symbol_tf={"ETHUSDT": {"4h": eth_4h, "1h": eth_1h}, "BTCUSDT": {"4h": btc_4h}},
        fundamental_records=good_fund,
        news_items_override=[],
        now=now,
    )
    assert len(repo.list_open_positions()) == pos_count_before
    assert not any(o.executed and o.status == "FILLED" for o in res2.execution_outcomes)


def test_coordinator_records_disagreement_and_vetoes_on_confirmed_hack(tmp_path: Path) -> None:
    cfg = load_config()
    db = DatabaseManager(tmp_path / "integration_disagreement.db")
    db.initialize()
    repo = TradingRepository(db)

    now = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
    eth_4h = _build_bullish_breakout_candles("ETHUSDT", "4h", now)
    tickers = {
        "ETHUSDT": MarketPrice(
            symbol="ETHUSDT",
            exchange="EXCHANGE_2",
            source="integration_test",
            last_price=eth_4h[-1].close,
            quote_volume_24h_usdt=1_200_000_000.0,
            pct_change_24h=4.5,
            funding_rate_8h=0.0001,
            data_timestamp=now,
        )
    }
    hack_news = [
        NewsItem(
            news_id="news-eth-exploit",
            coin="ETH",
            headline="Confirmed critical exploit drained Ethereum DeFi bridge vault",
            source_name="CoinDesk",
            source_url="https://coindesk.com/eth-exploit",
            published_at=now - timedelta(minutes=30),
            sentiment_label="NEGATIVE",
            sentiment_score=-0.95,
            catalyst_type="SECURITY_INCIDENT",
            verification_status=VerificationStatus.CONFIRMED,
        )
    ]

    coordinator = AICoordinatorAgent(config=cfg, repo=repo)
    res = coordinator.run_cycle(
        tickers=tickers,
        candles_by_symbol_tf={"ETHUSDT": {"4h": eth_4h}},
        news_items_override=hack_news,
        now=now,
    )

    assert len(res.research_signals) >= 1
    assert len(res.executable_signals) == 0
    assert len(res.disagreements) == 1
    assert "NewsSentimentAgent LONG veto" in res.disagreements[0]["reason"]
    assert repo.list_open_positions() == []

    decisions = repo.list_agent_decisions(run_id=res.run_id, limit=50)
    assert any(d.disagreement_flag and d.agent_name == "AICoordinatorAgent" for d in decisions)
