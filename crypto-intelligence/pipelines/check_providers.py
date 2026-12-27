"""Diagnostic CLI to test live connectivity & >$45M USDT perpetual universe scan."""

from __future__ import annotations

import json

from core.config_loader import load_config
from core.data_providers.fundamentals import CompositeFundamentalProvider
from core.data_providers.market_router import MarketDataRouter
from core.data_providers.news_sentiment import CompositeNewsProvider
from core.data_providers.universe_scanner import scan_liquid_futures_universe
from core.logger import setup_logging
from database.connection import DatabaseManager
from database.repositories import TradingRepository


def run_provider_check(symbol: str = "BTCUSDT") -> dict[str, object]:
    """Check CoinSwitch Futures / Binance fallback, >$45M liquidity scan, Fundamentals, and News."""
    config = load_config()
    logger = setup_logging(
        log_dir=config.resolve_path(config.storage.logs_dir),
        level=config.credentials.log_level,
        secrets=config.credentials.secret_values(),
    )
    db = DatabaseManager(config.sqlite_path)
    db.initialize()
    repo = TradingRepository(db)

    router = MarketDataRouter.from_config(config, repo=repo)
    report: dict[str, object] = {
        "instrument_type": config.app.instrument_type,
        "coinswitch_credentials_present": config.has_coinswitch_credentials,
        "primary_exchange": config.market_data.primary_exchange,
    }

    try:
        ticker = router.get_ticker(symbol, persist=True)
        candles = router.get_candles(symbol, timeframe="1h", limit=10, persist=True)
        scan = scan_liquid_futures_universe(config, router)
        report["market_data"] = {
            "status": "OK",
            "symbol": ticker.symbol,
            "last_price_usdt": ticker.last_price,
            "funding_rate_8h": ticker.funding_rate_8h,
            "volume_24h_usdt": ticker.quote_volume_24h_usdt,
            "source": ticker.source,
            "is_fallback": ticker.is_fallback,
            "data_timestamp": ticker.data_timestamp.isoformat(),
            "candles_fetched": len(candles),
            "active_liquid_futures_count": len(scan.active_symbols),
            "active_liquid_futures": scan.active_symbols,
        }
    except Exception as exc:
        logger.error("Market data check failed: %s", exc)
        report["market_data"] = {"status": "ERROR", "error": str(exc)}

    fund_provider = CompositeFundamentalProvider(
        coingecko_api_key=config.credentials.coingecko_api_key,
        github_token=config.credentials.github_research_token,
    )
    btc_coin = config.watchlist.watchlist[0]
    snap = fund_provider.fetch_fundamentals(btc_coin)
    report["fundamentals_sample"] = {
        "coin": snap.coin,
        "market_cap_usd": snap.market_cap_usd,
        "fdv_usd": snap.fdv_usd,
        "github_stars": snap.github_stars,
        "sources": [s.source_name for s in snap.sources],
        "unavailable_fields": snap.unavailable_fields,
    }

    news_provider = CompositeNewsProvider(cryptopanic_api_key=config.credentials.cryptopanic_api_key)
    fg = news_provider.fetch_fear_greed()
    news_items = news_provider.fetch_news([c.base for c in config.watchlist.watchlist], limit_per_feed=5)
    report["news_sentiment_sample"] = {
        "fear_greed": fg.model_dump(mode="json") if fg else None,
        "articles_fetched": len(news_items),
        "sample_headline": news_items[0].headline if news_items else None,
    }
    return report


if __name__ == "__main__":
    result = run_provider_check()
    print(json.dumps(result, indent=2, default=str))
