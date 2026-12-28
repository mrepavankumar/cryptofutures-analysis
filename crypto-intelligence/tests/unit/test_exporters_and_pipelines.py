"""Unit tests for Phase 7 idempotent report exporters (Markdown/CSV/JSON/PDF) and daily/weekly pipelines."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from agents.ai_coordinator import AICoordinatorAgent
from agents.performance_auditor import PerformanceAuditorAgent
from core.config_loader import load_config
from core.data_providers.base import (
    FeeSchedule,
    MarketDataProvider,
    OrderBookLevel,
    OrderBookSnapshot,
)
from core.data_providers.market_router import MarketDataRouter
from core.models import (
    Candle,
    ClosedTrade,
    FundamentalCategory,
    FundamentalRecord,
    MarketPrice,
    PositionSide,
    SourceCitation,
    SymbolTradeRules,
    TradeStatus,
)
from database.connection import DatabaseManager
from database.repositories import TradingRepository
from pipelines.report_exporter import ReportExporter
from pipelines.run_daily import run_daily_pipeline
from pipelines.run_weekly import run_weekly_audit_pipeline


def _mock_candles(symbol: str, timeframe: str, n: int = 100) -> list[Candle]:
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    step = {"15m": timedelta(minutes=15), "1h": timedelta(hours=1), "4h": timedelta(hours=4), "1d": timedelta(days=1)}[
        timeframe
    ]
    closes = [1000.0 + i * 2.0 + 12.0 * np.sin(i / 2.5) for i in range(n)]
    out: list[Candle] = []
    for i, c in enumerate(closes):
        prev = closes[i - 1] if i > 0 else c
        out.append(
            Candle(
                symbol=symbol,
                exchange="binance_futures_public",
                source="mock_provider",
                timeframe=timeframe,
                open_time=start + step * i,
                open=prev,
                high=max(prev, c) * 1.007,
                low=min(prev, c) * 0.993,
                close=c,
                volume=50000.0,
                quote_volume_usdt=65_000_000.0,
            )
        )
    return out


class _MockFuturesProvider(MarketDataProvider):
    provider_name = "mock_futures_provider"
    is_fallback = True

    def __init__(self) -> None:
        self._now = datetime(2026, 12, 27, 16, 0, tzinfo=UTC)

    def ping(self) -> bool:
        return True

    def get_supported_pairs(self, exchange: str = "EXCHANGE_2") -> list[str]:
        return ["BTCUSDT", "ETHUSDT"]

    def get_trade_rules(
        self,
        exchange: str = "EXCHANGE_2",
        symbol: str | None = None,
    ) -> dict[str, SymbolTradeRules]:
        syms = [symbol.upper()] if symbol else ["BTCUSDT", "ETHUSDT"]
        return {s: SymbolTradeRules(symbol=s, exchange=exchange) for s in syms}

    def get_ticker(self, symbol: str, exchange: str = "EXCHANGE_2") -> MarketPrice:
        price = 95500.0 if symbol.upper() == "BTCUSDT" else 3400.0
        return MarketPrice(
            symbol=symbol.upper(),
            exchange=exchange,
            source=self.provider_name,
            is_fallback=True,
            last_price=price,
            quote_volume_24h_usdt=850_000_000.0,
            pct_change_24h=2.5,
            funding_rate_8h=0.0001,
            data_timestamp=self._now,
        )

    def get_all_tickers(self, exchange: str = "EXCHANGE_2") -> dict[str, MarketPrice]:
        return {s: self.get_ticker(s, exchange) for s in ("BTCUSDT", "ETHUSDT")}

    def get_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 200,
        exchange: str = "EXCHANGE_2",
    ) -> list[Candle]:
        return _mock_candles(symbol.upper(), timeframe, n=min(limit, 100))

    def get_order_book(self, symbol: str, exchange: str = "EXCHANGE_2") -> OrderBookSnapshot | None:
        p = 95500.0 if symbol.upper() == "BTCUSDT" else 3400.0
        return OrderBookSnapshot(
            symbol=symbol.upper(),
            exchange=exchange,
            source=self.provider_name,
            is_fallback=True,
            timestamp=self._now,
            bids=[OrderBookLevel(price=p - 1.0, quantity=5.0)],
            asks=[OrderBookLevel(price=p + 1.0, quantity=5.0)],
        )

    def get_trading_fee(self, exchange: str = "EXCHANGE_2") -> FeeSchedule | None:
        return FeeSchedule(exchange=exchange, source=self.provider_name, maker_fee_pct=0.0002, taker_fee_pct=0.0005)


def _isolated_config(tmp_path: Path):
    cfg = load_config()
    cfg.storage.processed_dir = str(tmp_path / "processed")
    cfg.storage.reports_dir = str(tmp_path / "reports")
    cfg.storage.logs_dir = str(tmp_path / "logs")
    cfg.storage.sqlite_db_path = str(tmp_path / "paper.db")
    return cfg


def test_report_exporter_csv_dedup_daily_fundamental_and_weekly_pdf(tmp_path: Path) -> None:
    cfg = _isolated_config(tmp_path)
    db = DatabaseManager(tmp_path / "paper.db")
    db.initialize()
    repo = TradingRepository(db)
    now = datetime(2026, 12, 27, 16, 0, tzinfo=UTC)

    trade = ClosedTrade(
        trade_id="tr-exp-1",
        symbol="ETHUSDT",
        strategy_name="ema_trend_following",
        position_side=PositionSide.LONG,
        leverage=1.0,
        entry_timestamp=now - timedelta(hours=12),
        entry_price=3350.0,
        quantity=0.01,
        notional_usdt=33.5,
        margin_used_usdt=33.5,
        stop_loss=3280.0,
        target_price=3490.0,
        exit_timestamp=now - timedelta(hours=1),
        exit_price=3490.0,
        gross_pnl_usdt=1.40,
        fees_usdt=0.03,
        slippage_usdt=0.02,
        funding_pnl_usdt=-0.005,
        net_pnl_usdt=1.345,
        return_on_margin_pct=4.01,
        trade_status=TradeStatus.CLOSED_TP,
        entry_reasoning="Confirmed EMA trend long",
        exit_reasoning="Take profit hit",
    )
    repo.save_closed_trade(trade)

    exporter = ReportExporter(config=cfg, repo=repo)

    # Export CSV twice -> strictly 1 row (no duplicate trade_id)
    csv1 = exporter.export_trade_history_csv()
    csv2 = exporter.export_trade_history_csv()
    assert csv1 == csv2
    with csv2.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["trade_id"] == "tr-exp-1"

    # Fundamental Markdown export
    fund = FundamentalRecord(
        research_id="f-1",
        coin="ETH",
        symbol="ETHUSDT",
        as_of_date="2026-12-27",
        market_cap_usd=410_000_000_000.0,
        fdv_usd=410_000_000_000.0,
        mcap_fdv_ratio=1.0,
        category=FundamentalCategory.FUNDAMENTALLY_STRONG,
        fundamental_score=85.0,
        sources=[SourceCitation(source_name="CoinGecko API", url="https://coingecko.com")],
        summary="Strong protocol metrics.",
    )
    fund_files = exporter.export_fundamental_reports([fund])
    assert len(fund_files) == 1 and fund_files[0].exists()
    assert "DATA_UNAVAILABLE" in fund_files[0].read_text(encoding="utf-8")

    # Daily export via coordinator cycle
    coord = AICoordinatorAgent(config=cfg, repo=repo)
    eth_4h = _mock_candles("ETHUSDT", "4h", 90)
    btc_4h = _mock_candles("BTCUSDT", "4h", 90)
    cycle = coord.run_cycle(
        tickers={
            "BTCUSDT": _MockFuturesProvider().get_ticker("BTCUSDT"),
            "ETHUSDT": _MockFuturesProvider().get_ticker("ETHUSDT"),
        },
        candles_by_symbol_tf={"BTCUSDT": {"4h": btc_4h}, "ETHUSDT": {"4h": eth_4h}},
        news_items_override=[],
        now=now,
    )
    d_md, d_json, d_rec = exporter.export_daily_report(cycle)
    assert d_md.exists() and d_json.exists()
    assert json.loads(d_json.read_text(encoding="utf-8"))["report_date"] == d_rec.report_date
    assert len(d_rec.report_date) == 10
    assert repo.get_daily_report(d_rec.report_date) is not None

    # Weekly Markdown + JSON + PDF export
    auditor = PerformanceAuditorAgent(config=cfg, repo=repo)
    audit_rep, _ = auditor.audit_paper_trading("wk-run-1")
    w_md, w_json, w_pdf, w_rec = exporter.export_weekly_report(audit_rep, now=now)
    assert w_md.exists() and w_json.exists() and w_pdf.exists()
    assert w_pdf.read_bytes()[:4] == b"%PDF"
    assert repo.list_weekly_reports()[0].iso_week == w_rec.iso_week


def test_run_daily_and_weekly_pipelines_end_to_end_with_mock_provider(tmp_path: Path) -> None:
    cfg = _isolated_config(tmp_path)
    db = DatabaseManager(tmp_path / "paper.db")
    db.initialize()
    repo = TradingRepository(db)
    router = MarketDataRouter(primary=None, fallback=_MockFuturesProvider(), repo=repo)

    daily_res = run_daily_pipeline(
        config=cfg,
        repo=repo,
        router=router,
        symbols_override=["BTCUSDT", "ETHUSDT"],
        refresh_fundamentals=False,
        export_reports=True,
    )
    assert "BTCUSDT" in daily_res["monitored_symbols"]
    assert Path(daily_res["exported_files"]["daily_md"]).exists()
    assert Path(daily_res["exported_files"]["trade_history_csv"]).exists()

    weekly_res = run_weekly_audit_pipeline(
        config=cfg,
        repo=repo,
        with_walk_forward=False,
        now=datetime(2026, 12, 27, 23, 30, tzinfo=UTC),
    )
    assert Path(weekly_res["files"]["weekly_pdf"]).exists()
    assert Path(weekly_res["files"]["weekly_md"]).exists()
    assert Path(weekly_res["files"]["weekly_json"]).exists()
