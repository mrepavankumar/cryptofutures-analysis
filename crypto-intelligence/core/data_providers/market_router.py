"""Orchestrated MarketDataRouter selecting CoinSwitch PRO primary with seamless fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from core.config_loader import PlatformConfig
from core.data_providers.base import (
    DataProviderError,
    FeeSchedule,
    MarketDataProvider,
    OrderBookSnapshot,
)
from core.data_providers.coinswitch_spot import CoinSwitchSpotClient
from core.data_providers.fallback_market import PublicSpotFallbackProvider
from core.models import Candle, MarketPrice, SymbolTradeRules
from database.repositories import TradingRepository

logger = logging.getLogger("crypto_intelligence.market_router")


@dataclass(frozen=True)
class ActiveProviderStatus:
    provider_name: str
    is_fallback: bool
    reason: str


class MarketDataRouter:
    """Routes market-data reads to CoinSwitch PRO primary, falling back transparently if unavailable."""

    def __init__(
        self,
        primary: MarketDataProvider | None,
        fallback: MarketDataProvider,
        primary_exchange: str = "coinswitchx",
        repo: TradingRepository | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.primary_exchange = primary_exchange
        self.repo = repo
        self._last_status = ActiveProviderStatus(
            provider_name=primary.provider_name if primary else fallback.provider_name,
            is_fallback=primary is None,
            reason="CoinSwitch credentials configured" if primary else "CoinSwitch credentials not configured",
        )

    @classmethod
    def from_config(
        cls,
        config: PlatformConfig,
        repo: TradingRepository | None = None,
    ) -> MarketDataRouter:
        primary: MarketDataProvider | None = None
        if config.has_coinswitch_credentials:
            assert config.credentials.coinswitch_api_key is not None
            assert config.credentials.coinswitch_secret_key is not None
            client = CoinSwitchSpotClient(
                api_key=config.credentials.coinswitch_api_key,
                secret_key=config.credentials.coinswitch_secret_key,
                timeout_seconds=config.market_data.request_timeout_seconds,
                max_retries=config.market_data.max_retries,
                max_data_age_seconds=config.market_data.max_data_age_seconds,
                fee_gst_pct=config.portfolio.fee_gst_pct,
            )
            try:
                client.sync_server_time()
            except DataProviderError as exc:
                logger.warning("CoinSwitch initial server-time sync failed (will retry/fallback): %s", exc)
            primary = client

        fallback = PublicSpotFallbackProvider(
            static_usd_inr_fallback=config.market_data.fallback_usd_inr_rate,
            default_min_order_inr=config.risk_limits.per_trade.default_exchange_min_order_inr,
            default_maker_fee_pct=config.portfolio.default_maker_fee_pct,
            default_taker_fee_pct=config.portfolio.default_taker_fee_pct,
            fee_gst_pct=config.portfolio.fee_gst_pct,
            timeout_seconds=config.market_data.request_timeout_seconds,
            max_data_age_seconds=config.market_data.max_data_age_seconds,
        )
        return cls(
            primary=primary,
            fallback=fallback,
            primary_exchange=config.market_data.primary_exchange,
            repo=repo,
        )

    @property
    def status(self) -> ActiveProviderStatus:
        return self._last_status

    def get_ticker(self, symbol: str, persist: bool = True) -> MarketPrice:
        price: MarketPrice
        if self.primary is not None:
            try:
                price = self.primary.get_ticker(symbol, exchange=self.primary_exchange)
                self._last_status = ActiveProviderStatus(
                    provider_name=price.source,
                    is_fallback=False,
                    reason="Primary CoinSwitch PRO Spot API active",
                )
                if persist and self.repo is not None:
                    self.repo.upsert_market_price(price)
                return price
            except DataProviderError as exc:
                logger.warning(
                    "Primary provider failed for ticker %s (%s); switching to fallback provider '%s'.",
                    symbol,
                    exc,
                    self.fallback.provider_name,
                )
                self._last_status = ActiveProviderStatus(
                    provider_name=self.fallback.provider_name,
                    is_fallback=True,
                    reason=f"Primary unavailable: {exc}",
                )

        price = self.fallback.get_ticker(symbol, exchange="binance_public")
        self._last_status = ActiveProviderStatus(
            provider_name=price.source,
            is_fallback=True,
            reason=self._last_status.reason if self.primary else "CoinSwitch credentials not configured",
        )
        if persist and self.repo is not None:
            self.repo.upsert_market_price(price)
        return price

    def get_watchlist_tickers(self, symbols: list[str], persist: bool = True) -> dict[str, MarketPrice]:
        """Fetch tickers for a list of watchlist symbols with per-symbol resilience."""
        results: dict[str, MarketPrice] = {}
        if self.primary is not None:
            try:
                all_tickers = self.primary.get_all_tickers(exchange=self.primary_exchange)
                for sym in symbols:
                    if sym.upper() in all_tickers:
                        results[sym.upper()] = all_tickers[sym.upper()]
                if results:
                    self._last_status = ActiveProviderStatus(
                        provider_name=self.primary.provider_name,
                        is_fallback=False,
                        reason="Primary CoinSwitch PRO Spot API active",
                    )
                    if persist and self.repo is not None:
                        for price in results.values():
                            self.repo.upsert_market_price(price)
            except DataProviderError as exc:
                logger.warning("Primary all-tickers failed (%s); falling back per-symbol.", exc)

        missing = [s.upper() for s in symbols if s.upper() not in results]
        for sym in missing:
            try:
                results[sym] = self.get_ticker(sym, persist=persist)
            except DataProviderError as exc:
                logger.error("Failed fetching ticker for %s on all providers: %s", sym, exc)
        return results

    def get_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 200,
        persist: bool = True,
        prefer_deep_fallback: bool = False,
    ) -> list[Candle]:
        """Fetch historical OHLCV candles, using fallback for deep multi-bar backtests or outages."""
        candles: list[Candle] = []
        if self.primary is not None and not prefer_deep_fallback:
            try:
                candles = self.primary.get_candles(
                    symbol=symbol,
                    timeframe=timeframe,
                    limit=limit,
                    exchange=self.primary_exchange,
                )
                if candles:
                    if persist and self.repo is not None:
                        self.repo.save_candles(candles)
                    return candles
            except DataProviderError as exc:
                logger.warning("Primary candles failed for %s (%s): %s; using fallback.", symbol, timeframe, exc)

        candles = self.fallback.get_candles(
            symbol=symbol,
            timeframe=timeframe,
            limit=limit,
            exchange="binance_public",
        )
        if persist and self.repo is not None and candles:
            self.repo.save_candles(candles)
        return candles

    def get_order_book(self, symbol: str) -> OrderBookSnapshot | None:
        if self.primary is not None:
            try:
                book = self.primary.get_order_book(symbol, exchange=self.primary_exchange)
                if book is not None:
                    return book
            except DataProviderError as exc:
                logger.warning("Primary order book failed for %s (%s); using fallback.", symbol, exc)
        try:
            return self.fallback.get_order_book(symbol, exchange="binance_public")
        except DataProviderError as exc:
            logger.warning("Fallback order book failed for %s: %s", symbol, exc)
            return None

    def get_trade_rules(self, symbol: str) -> SymbolTradeRules:
        if self.primary is not None:
            try:
                rules_map = self.primary.get_trade_rules(exchange=self.primary_exchange, symbol=symbol)
                if symbol.upper() in rules_map:
                    return rules_map[symbol.upper()]
            except DataProviderError as exc:
                logger.warning("Primary tradeInfo failed for %s (%s); using fallback defaults.", symbol, exc)
        fallback_map = self.fallback.get_trade_rules(exchange="binance_public", symbol=symbol)
        return fallback_map[symbol.upper()]

    def get_trading_fee(self) -> FeeSchedule:
        if self.primary is not None:
            try:
                fee = self.primary.get_trading_fee(exchange=self.primary_exchange)
                if fee is not None:
                    return fee
            except DataProviderError as exc:
                logger.warning("Primary tradingFee failed (%s); using configured defaults.", exc)
        fallback_fee = self.fallback.get_trading_fee(exchange="binance_public")
        assert fallback_fee is not None
        return fallback_fee
