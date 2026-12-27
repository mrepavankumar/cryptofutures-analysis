"""Unit tests for LLM client and Agents 1, 2, 3, 4, 5, and 8."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np

from agents.fundamental_analysis import FundamentalAnalysisAgent
from agents.market_research import MarketResearchAgent
from agents.news_sentiment import NewsSentimentAgent
from agents.performance_auditor import PerformanceAuditorAgent
from agents.strategy_research import StrategyResearchAgent
from agents.technical_analysis import TechnicalAnalysisAgent
from core.config_loader import WatchlistCoin, load_config
from core.data_providers.base import FearGreedReading, RawFundamentalSnapshot
from core.llm_client import OpenAICompatibleLLMClient, RuleBasedOfflineLLMClient, build_llm_client
from core.models import (
    Candle,
    ClosedTrade,
    FundamentalCategory,
    MarketPrice,
    MarketRegime,
    NewsItem,
    PortfolioSnapshot,
    PositionSide,
    SignalAction,
    SourceCitation,
    TradeStatus,
    ValidationDecision,
    VerificationStatus,
)
from database.connection import DatabaseManager
from database.repositories import TradingRepository


def _make_candles(symbol: str, timeframe: str, closes: list[float], vols: list[float] | None = None) -> list[Candle]:
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    step = {"15m": timedelta(minutes=15), "1h": timedelta(hours=1), "4h": timedelta(hours=4), "1d": timedelta(days=1)}[
        timeframe
    ]
    vlist = vols if vols is not None else [1000.0] * len(closes)
    out: list[Candle] = []
    for i, c in enumerate(closes):
        prev = closes[i - 1] if i > 0 else c
        hi = max(prev, c) * 1.008
        lo = min(prev, c) * 0.992
        out.append(
            Candle(
                symbol=symbol,
                exchange="EXCHANGE_2",
                source="unit_test",
                timeframe=timeframe,
                open_time=start + step * i,
                open=prev,
                high=hi,
                low=lo,
                close=c,
                volume=vlist[i],
                quote_volume_usdt=vlist[i] * c,
            )
        )
    return out


def _repo(tmp_path: Path) -> TradingRepository:
    db = DatabaseManager(tmp_path / "agents_unit.db")
    db.initialize()
    return TradingRepository(db)


def test_llm_client_offline_and_openai_fallback() -> None:
    cfg = load_config()
    offline = build_llm_client(cfg)
    assert isinstance(offline, RuleBasedOfflineLLMClient)
    assert offline.synthesize("prompt", {"a": 1}, "FALLBACK_TXT") == "FALLBACK_TXT"

    # OpenAI-compatible client falls back safely on HTTP 500
    def fail_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "upstream down"})

    oai_fail = OpenAICompatibleLLMClient(
        base_url="https://llm.local/v1",
        api_key="test-key",
        model="test-model",
        transport=httpx.MockTransport(fail_handler),
    )
    assert oai_fail.synthesize("prompt", {"k": 2}, "SAFE_FALLBACK") == "SAFE_FALLBACK"

    # OpenAI-compatible client returns grounded content on HTTP 200
    def ok_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "Grounded summary in USDT."}}]})

    oai_ok = OpenAICompatibleLLMClient(
        base_url="https://llm.local/v1",
        api_key="test-key",
        model="test-model",
        transport=httpx.MockTransport(ok_handler),
    )
    assert oai_ok.synthesize("prompt", {"k": 2}, "SAFE_FALLBACK") == "Grounded summary in USDT."


def test_agent1_market_research_classifies_bullish_regime_and_sectors(tmp_path: Path) -> None:
    cfg = load_config()
    repo = _repo(tmp_path)
    agent = MarketResearchAgent(config=cfg, repo=repo)
    now = datetime.now(UTC)

    btc_closes = [88000.0 + i * 120.0 + 250.0 * np.sin(i / 3.0) for i in range(90)]
    eth_closes = [3000.0 + i * 5.0 + 15.0 * np.sin(i / 3.0) for i in range(90)]
    tickers = {
        "BTCUSDT": MarketPrice(
            symbol="BTCUSDT",
            exchange="EXCHANGE_2",
            source="test",
            last_price=btc_closes[-1],
            quote_volume_24h_usdt=2_500_000_000.0,
            pct_change_24h=3.2,
            funding_rate_8h=0.0001,
            data_timestamp=now,
        ),
        "ETHUSDT": MarketPrice(
            symbol="ETHUSDT",
            exchange="EXCHANGE_2",
            source="test",
            last_price=eth_closes[-1],
            quote_volume_24h_usdt=1_400_000_000.0,
            pct_change_24h=4.8,
            funding_rate_8h=0.00015,
            data_timestamp=now,
        ),
        "SOLUSDT": MarketPrice(
            symbol="SOLUSDT",
            exchange="EXCHANGE_2",
            source="test",
            last_price=195.0,
            quote_volume_24h_usdt=950_000_000.0,
            pct_change_24h=7.4,
            funding_rate_8h=0.0002,
            data_timestamp=now,
        ),
    }
    report, msg = agent.analyze_market(
        run_id="run-m1",
        tickers=tickers,
        candles_4h={
            "BTCUSDT": _make_candles("BTCUSDT", "4h", btc_closes),
            "ETHUSDT": _make_candles("ETHUSDT", "4h", eth_closes),
        },
    )
    assert report.market_regime == MarketRegime.BULLISH
    assert report.btc_regime == MarketRegime.BULLISH
    assert report.breadth_positive_pct == 100.0
    assert len(report.top_10_coins) == 3
    assert any(m["symbol"] == "SOLUSDT" for m in report.unusual_movers)
    assert "BTCUSDT" in report.important_market_levels
    assert msg.agent_name == "MarketResearchAgent"


def test_agent2_fundamental_never_undervalues_by_low_token_price(tmp_path: Path) -> None:
    cfg = load_config()
    repo = _repo(tmp_path)
    agent = FundamentalAnalysisAgent(config=cfg, repo=repo)
    now = datetime.now(UTC)

    # Low unit price ($0.0005) BUT awful dilution (MCap/FDV = 0.15) & stale repo -> MUST be WEAK_FUNDAMENTALS + severe_red_flag
    coin_bad = WatchlistCoin(symbol="LOWUSDT", base="LOW", sector="DeFi")
    snap_bad = RawFundamentalSnapshot(
        coin="LOW",
        symbol="LOWUSDT",
        as_of_date="2026-12-27",
        market_cap_usd=300_000_000.0,
        fdv_usd=2_000_000_000.0,
        price_usd=0.0005,
        github_commits_4w=0,
        github_last_push=now - timedelta(days=240),
        token_unlock_status="DATA_UNAVAILABLE",
        unavailable_fields=["token_unlock_schedule"],
        sources=[SourceCitation(source_name="CoinGecko API", url="https://coingecko.com")],
    )
    rec_bad, _ = agent.evaluate_snapshot("run-f1", coin_bad, snap_bad)
    assert rec_bad.category != FundamentalCategory.UNDERVALUED_CANDIDATE
    assert rec_bad.category == FundamentalCategory.WEAK_FUNDAMENTALS
    assert rec_bad.severe_red_flag is True

    # Strong DeFi protocol (high MCap/FDV, high TVL/MCap, active GitHub) -> UNDERVALUED_CANDIDATE
    coin_good = WatchlistCoin(symbol="AAVEUSDT", base="AAVE", sector="DeFi")
    snap_good = RawFundamentalSnapshot(
        coin="AAVE",
        symbol="AAVEUSDT",
        as_of_date="2026-12-27",
        market_cap_usd=4_200_000_000.0,
        fdv_usd=4_500_000_000.0,
        price_usd=280.0,
        tvl_usd=18_000_000_000.0,
        tvl_change_7d_pct=6.5,
        github_commits_4w=75,
        github_stars=4500,
        github_last_push=now - timedelta(days=1),
        categories=["Decentralized Finance (DeFi)", "Lending"],
        token_unlock_status="DATA_UNAVAILABLE",
        sources=[
            SourceCitation(source_name="CoinGecko API", url="https://coingecko.com"),
            SourceCitation(source_name="DefiLlama API", url="https://defillama.com"),
            SourceCitation(source_name="GitHub Public API", url="https://github.com/aave/aave-v3-core"),
        ],
    )
    rec_good, _ = agent.evaluate_snapshot("run-f1", coin_good, snap_good)
    assert rec_good.category == FundamentalCategory.UNDERVALUED_CANDIDATE
    assert rec_good.severe_red_flag is False
    assert repo.get_latest_fundamental("AAVE") is not None


def test_agent3_mtf_technical_requires_multi_factor_confirmation(tmp_path: Path) -> None:
    cfg = load_config()
    repo = _repo(tmp_path)
    agent = TechnicalAnalysisAgent(config=cfg, repo=repo)

    # Strong aligned uptrend across 15m, 1h, 4h, 1d
    up_closes = [1000.0 + i * 2.5 + 8.0 * np.sin(i / 2.5) for i in range(90)]
    up_vols = [1000.0] * 89 + [2100.0]
    candles_by_tf = {tf: _make_candles("ETHUSDT", tf, up_closes, up_vols) for tf in ("15m", "1h", "4h", "1d")}

    rep, msg = agent.analyze_symbol("run-t1", "ETHUSDT", candles_by_tf)
    assert rep.directional_bias == SignalAction.LONG
    assert rep.alignment == "ALIGNED_BULLISH"
    assert len(rep.confirming_factors) >= 2
    assert rep.stop_loss is not None and rep.entry_price is not None and rep.target_price is not None
    assert rep.stop_loss < rep.entry_price < rep.target_price
    assert msg.agent_name == "TechnicalAnalysisAgent"


def test_agent4_news_sentiment_enforces_citations_and_vetoes_hack(tmp_path: Path) -> None:
    cfg = load_config()
    repo = _repo(tmp_path)
    agent = NewsSentimentAgent(config=cfg, repo=repo)
    now = datetime.now(UTC)

    items = [
        NewsItem(
            news_id="n-hack-1",
            coin="SOL",
            headline="Major bridge exploit drained $40M on Solana ecosystem protocol",
            source_name="CoinDesk",
            source_url="https://coindesk.com/sol-exploit",
            published_at=now - timedelta(hours=1),
            sentiment_label="NEGATIVE",
            sentiment_score=-0.9,
            catalyst_type="SECURITY_INCIDENT",
            verification_status=VerificationStatus.CONFIRMED,
        ),
        NewsItem(
            news_id="n-rumour-2",
            coin="ETH",
            headline="Rumour: ETF staking approval reportedly discussed",
            source_name="Decrypt",
            source_url="https://decrypt.co/eth-rumour",
            published_at=now - timedelta(hours=2),
            sentiment_label="POSITIVE",
            sentiment_score=0.5,
            catalyst_type="REGULATORY",
            verification_status=VerificationStatus.RUMOUR,
        ),
    ]
    fg = FearGreedReading(value=44, classification="Fear", timestamp=now)
    rep, _ = agent.analyze_news("run-n1", coins=["SOL", "ETH"], items_override=items, fear_greed_override=fg)

    assert rep.total_articles == 2
    assert rep.coin_profiles["SOL"].veto_long is True
    assert rep.coin_profiles["ETH"].veto_long is False
    assert rep.coin_profiles["ETH"].rumour_count == 1
    assert len(repo.list_recent_news(limit=10)) == 2


def test_agent5_strategy_research_and_agent8_performance_auditor(tmp_path: Path) -> None:
    cfg = load_config()
    repo = _repo(tmp_path)
    now = datetime.now(UTC)

    # Seed realistic closed paper trades across 2 strategies (1 profitable, 1 poor) + snapshots across 3 days
    for d in range(3):
        repo.save_portfolio_snapshot(
            PortfolioSnapshot(
                snapshot_id=f"s-{d}",
                timestamp=now - timedelta(days=2 - d),
                starting_capital_usdt=100.0,
                available_balance_usdt=101.0 + d * 0.5,
                total_equity_usdt=101.0 + d * 0.5,
                drawdown_pct=1.0,
            )
        )
    repo.save_closed_trade(
        ClosedTrade(
            trade_id="tr-win-1",
            symbol="BTCUSDT",
            strategy_name="ema_trend_following",
            position_side=PositionSide.LONG,
            leverage=1.0,
            entry_timestamp=now - timedelta(days=2),
            entry_price=95000.0,
            quantity=0.0004,
            notional_usdt=38.0,
            margin_used_usdt=38.0,
            stop_loss=93000.0,
            target_price=99000.0,
            exit_timestamp=now - timedelta(days=1),
            exit_price=98800.0,
            gross_pnl_usdt=1.52,
            fees_usdt=0.04,
            slippage_usdt=0.03,
            funding_pnl_usdt=-0.01,
            net_pnl_usdt=1.44,
            return_on_margin_pct=3.79,
            trade_status=TradeStatus.CLOSED_TP,
            entry_reasoning="Confirmed EMA long",
            exit_reasoning="Take profit hit",
        )
    )
    repo.save_closed_trade(
        ClosedTrade(
            trade_id="tr-loss-1",
            symbol="ETHUSDT",
            strategy_name="rsi_mean_reversion",
            position_side=PositionSide.SHORT,
            leverage=1.0,
            entry_timestamp=now - timedelta(days=1, hours=4),
            entry_price=3200.0,
            quantity=0.01,
            notional_usdt=32.0,
            margin_used_usdt=32.0,
            stop_loss=3280.0,
            target_price=3040.0,
            exit_timestamp=now - timedelta(hours=2),
            exit_price=3280.0,
            gross_pnl_usdt=-0.80,
            fees_usdt=0.03,
            slippage_usdt=0.02,
            funding_pnl_usdt=0.005,
            net_pnl_usdt=-0.845,
            return_on_margin_pct=-2.64,
            trade_status=TradeStatus.CLOSED_SL,
            entry_reasoning="RSI overbought short",
            exit_reasoning="Stop loss hit",
        )
    )

    auditor = PerformanceAuditorAgent(config=cfg, repo=repo)
    audit_rep, audit_msg = auditor.audit_paper_trading(run_id="run-a1")
    assert audit_rep.consecutive_paper_days == 3
    assert audit_rep.risk_limit_breaches == 0
    assert audit_rep.best_strategy == "ema_trend_following"
    assert audit_rep.worst_strategy == "rsi_mean_reversion"
    assert "BTCUSDT" in audit_rep.by_coin and "ETHUSDT" in audit_rep.by_coin
    assert audit_rep.by_direction["LONG"].total_trades == 1
    assert audit_rep.by_direction["SHORT"].total_trades == 1
    # Never eligible for live review after only 3 days (requires >= 30 days + walk-forward!)
    assert all(
        v.decision != ValidationDecision.ELIGIBLE_FOR_MANUAL_LIVE_TRADING_REVIEW for v in audit_rep.validations.values()
    )
    assert audit_msg.agent_name == "PerformanceAuditorAgent"

    # Quick smoke check of StrategyResearchAgent live signal generation
    strat_agent = StrategyResearchAgent(config=cfg, repo=repo)
    base_up = [1000.0 + (i * 1.2) + (18.0 * np.sin(i / 2.2)) for i in range(95)]
    last_peak = max(base_up[-20:])
    closes_up = base_up + [base_up[-1] - 10.0, base_up[-1] - 16.0, base_up[-1] - 6.0, last_peak - 2.0, last_peak + 24.0]
    vols = [100.0] * 95 + [90.0, 95.0, 110.0, 140.0, 230.0]
    sigs, _ = strat_agent.generate_signals(
        run_id="run-s1",
        symbol="ETHUSDT",
        candles_by_tf={"4h": _make_candles("ETHUSDT", "4h", closes_up, vols)},
    )
    assert len(sigs) >= 1
    assert any(s.action == SignalAction.LONG for s in sigs)
