"""Automated 4-Hour / Daily 9-Agent Autonomous Paper Trading Pipeline.

Executes end-to-end safely (handling API downtime, stale data, and duplicates gracefully):
  1. Bootstrap SQLite database & load validated YAML + environment configuration.
  2. Scan hybrid >$45M USDT perpetual futures universe (fallback cleanly to Core 10 on API error).
  3. Fetch live USDT tickers, multi-timeframe candles (15m, 1h, 4h, 1d), order books & trade rules.
  4. Execute AICoordinatorAgent across Agents 1 through 9 (strictly PAPER_ONLY).
  5. Export idempotent Markdown, CSV, and JSON reports ready for GitHub storage.

Usage:
  python3 -m pipelines.run_daily
  python3 -m pipelines.run_daily --refresh-fundamentals
  python3 -m pipelines.run_daily --symbols BTCUSDT ETHUSDT SOLUSDT
"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime
from typing import Any

from agents.ai_coordinator import AICoordinatorAgent
from core.config_loader import PlatformConfig, load_config
from core.data_providers.base import DataProviderError, OrderBookSnapshot
from core.data_providers.market_router import MarketDataRouter
from core.data_providers.universe_scanner import UniverseScanResult, scan_liquid_futures_universe
from core.logger import setup_logging
from core.models import Candle, MarketPrice, SymbolTradeRules
from database.connection import DatabaseManager
from database.repositories import TradingRepository
from pipelines.bootstrap import bootstrap_platform
from pipelines.report_exporter import ReportExporter
from pipelines.state_sync import hydrate_repository_from_git_state

logger = logging.getLogger("crypto_intelligence.run_daily")


def _enrich_ticker_from_candles(ticker: MarketPrice, tf_map: dict[str, list[Candle]]) -> MarketPrice:
    """Backfill 24h quote volume and 24h % change from 1h/1d candles when the REST ticker omits them."""
    updates: dict[str, Any] = {}
    bars_1h = tf_map.get("1h") or []
    bars_1d = tf_map.get("1d") or []

    if ticker.quote_volume_24h_usdt <= 0.0:
        if len(bars_1h) >= 24:
            window = bars_1h[-24:]
            quote_vol = sum(
                (b.quote_volume_usdt if b.quote_volume_usdt is not None else b.volume * b.close) for b in window
            )
            base_vol = sum(b.volume for b in window)
            if quote_vol > 0:
                updates["quote_volume_24h_usdt"] = round(quote_vol, 2)
                if ticker.base_volume_24h <= 0.0 and base_vol > 0:
                    updates["base_volume_24h"] = round(base_vol, 6)
        elif bars_1d:
            latest = bars_1d[-1]
            quote_vol = (
                latest.quote_volume_usdt if latest.quote_volume_usdt is not None else latest.volume * latest.close
            )
            if quote_vol > 0:
                updates["quote_volume_24h_usdt"] = round(quote_vol, 2)
                if ticker.base_volume_24h <= 0.0 and latest.volume > 0:
                    updates["base_volume_24h"] = round(latest.volume, 6)

    if ticker.pct_change_24h is None:
        ref_open: float | None = None
        if len(bars_1h) >= 24 and bars_1h[-24].open > 0:
            ref_open = bars_1h[-24].open
        elif bars_1d and bars_1d[-1].open > 0:
            ref_open = bars_1d[-1].open
        if ref_open is not None and ref_open > 0:
            updates["pct_change_24h"] = round(((ticker.last_price - ref_open) / ref_open) * 100.0, 4)
            if ticker.open_24h is None:
                updates["open_24h"] = ref_open

    return ticker.model_copy(update=updates) if updates else ticker


def run_daily_pipeline(
    config: PlatformConfig | None = None,
    repo: TradingRepository | None = None,
    router: MarketDataRouter | None = None,
    symbols_override: list[str] | None = None,
    refresh_fundamentals: bool = False,
    export_reports: bool = True,
) -> dict[str, Any]:
    """Execute one resilient 4-hour / daily 9-agent paper-trading & reporting cycle."""
    cfg = config or load_config()
    setup_logging(
        level=cfg.credentials.log_level,
        log_dir=cfg.resolve_path(cfg.storage.logs_dir),
        secrets=cfg.credentials.secret_values(),
    )

    if repo is None:
        db = DatabaseManager(cfg.sqlite_path)
        db.initialize()
        repo = TradingRepository(db)
        # Hydrate persisted Git paper state BEFORE bootstrap seeds an initial $100 snapshot
        hydrate_repository_from_git_state(cfg, repo)
        bootstrap_platform()

    mkt_router = router or MarketDataRouter.from_config(cfg, repo=repo)

    # 1. Discover active >$45M USDT perpetual universe (with safe fallback to Core 10)
    universe_scan: UniverseScanResult | None = None
    if symbols_override:
        active_symbols = [s.upper().replace("/", "") for s in symbols_override]
    else:
        try:
            universe_scan = scan_liquid_futures_universe(cfg, mkt_router)
            active_symbols = universe_scan.active_symbols
        except Exception as exc:
            logger.warning("Universe scan failed (%s); falling back to Core watchlist.", exc)
            active_symbols = [c.symbol.upper() for c in cfg.watchlist.watchlist]

    if not active_symbols:
        active_symbols = [c.symbol.upper() for c in cfg.watchlist.watchlist]
    if "BTCUSDT" not in active_symbols:
        active_symbols.insert(0, "BTCUSDT")

    # 2. Fetch live tickers (gracefully tolerate partial outages)
    tickers: dict[str, MarketPrice] = {}
    try:
        tickers = mkt_router.get_watchlist_tickers(active_symbols, persist=True)
    except Exception as exc:
        logger.error("Market ticker batch failed (%s); attempting cached DB tickers.", exc)
        for sym in active_symbols:
            cached = repo.get_latest_market_price(sym)
            if cached is not None:
                tickers[sym] = cached

    # 3. Fetch multi-timeframe OHLCV candles, L2 order books & exchange trade rules
    candles_by_sym_tf: dict[str, dict[str, list[Candle]]] = {}
    order_books: dict[str, OrderBookSnapshot] = {}
    trade_rules_map: dict[str, SymbolTradeRules] = {}

    for sym in tickers:
        tf_map: dict[str, list[Candle]] = {}
        for tf in cfg.market_data.timeframes:
            try:
                bars = mkt_router.get_candles(sym, timeframe=tf, limit=180, persist=True)
                if bars:
                    tf_map[tf] = bars
            except DataProviderError as exc:
                logger.warning("Candles unavailable for %s (%s): %s; trying SQLite cache.", sym, tf, exc)
                cached_bars = repo.get_candles(sym, timeframe=tf, limit=180)
                if cached_bars:
                    tf_map[tf] = cached_bars
        if tf_map:
            candles_by_sym_tf[sym] = tf_map
            enriched = _enrich_ticker_from_candles(tickers[sym], tf_map)
            if enriched is not tickers[sym]:
                tickers[sym] = enriched
                repo.upsert_market_price(enriched)

        try:
            ob = mkt_router.get_order_book(sym)
            if ob is not None:
                order_books[sym] = ob
        except Exception as exc:
            logger.debug("Order book unavailable for %s: %s", sym, exc)

        try:
            trade_rules_map[sym] = mkt_router.get_trade_rules(sym)
        except Exception as exc:
            logger.debug("Trade rules fallback for %s: %s", sym, exc)

    # 4. Run full 9-agent Coordinator Cycle
    coordinator = AICoordinatorAgent(config=cfg, repo=repo)
    cycle = coordinator.run_cycle(
        tickers=tickers,
        candles_by_symbol_tf=candles_by_sym_tf,
        order_books=order_books,
        trade_rules_map=trade_rules_map,
        universe_scan=universe_scan,
        refresh_fundamentals=refresh_fundamentals,
        now=datetime.now(UTC),
    )

    # 5. Export GitHub-ready Markdown, CSV, JSON & continuous Git state sync
    exported: dict[str, Any] = {}
    if export_reports:
        exporter = ReportExporter(config=cfg, repo=repo)
        csv_p = exporter.export_trade_history_csv()
        port_p, sig_p, strat_p = exporter.export_portfolio_and_signals_json()
        daily_md, daily_json, _ = exporter.export_daily_report(cycle)
        fund_paths = (
            exporter.export_fundamental_reports(list(cycle.fundamental_records.values()))
            if cycle.fundamental_records
            else []
        )
        state_sync_p = exporter.export_state_sync()
        exported = {
            "trade_history_csv": str(csv_p),
            "portfolio_state_json": str(port_p),
            "signals_json": str(sig_p),
            "strategy_configs_json": str(strat_p),
            "daily_md": str(daily_md),
            "daily_json": str(daily_json),
            "fundamental_mds": [str(p) for p in fund_paths],
            "state_sync_json": str(state_sync_p),
        }

    summary = {
        "run_id": cycle.run_id,
        "market_provider": mkt_router.status.provider_name,
        "market_is_fallback": mkt_router.status.is_fallback,
        "llm_provider": coordinator.llm.provider_name,
        "market_regime": cycle.market_report.market_regime.value,
        "monitored_symbols": sorted(tickers.keys()),
        "research_signals": len(cycle.research_signals),
        "executable_signals": len(cycle.executable_signals),
        "executions": [o.status for o in cycle.execution_outcomes],
        "disagreements": len(cycle.disagreements),
        "equity_usdt": cycle.portfolio_snapshot.total_equity_usdt if cycle.portfolio_snapshot else None,
        "exported_files": exported,
    }
    logger.info("Daily/4h pipeline completed cleanly: %s", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-hour / Daily AI Crypto Futures Paper Trading Pipeline")
    parser.add_argument(
        "--refresh-fundamentals", action="store_true", help="Refresh CoinGecko/DefiLlama/GitHub research"
    )
    parser.add_argument(
        "--symbols", nargs="*", default=None, help="Optional explicit USDT symbols (e.g. BTCUSDT ETHUSDT)"
    )
    parser.add_argument("--no-export", action="store_true", help="Skip exporting Markdown/CSV/JSON artifacts")
    args = parser.parse_args()

    result = run_daily_pipeline(
        symbols_override=args.symbols,
        refresh_fundamentals=args.refresh_fundamentals,
        export_reports=not args.no_export,
    )
    print(
        f"Daily pipeline complete: run_id={result['run_id']} | regime={result['market_regime']} | equity=${result['equity_usdt']} USDT"
    )


if __name__ == "__main__":
    main()
