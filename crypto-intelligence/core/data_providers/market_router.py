"""Orchestrated MarketDataRouter selecting CoinSwitch PRO Futures v2 primary with Binance USDT-M fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from core.config_loader import PlatformConfig
from core.data_providers.base import (
    DataProviderError,
    FeeSchedule,
    MarketDataProvider,
    OrderBookSnapshot,
    normalize_futures_symbol,
)
from core.data_providers.coinswitch_futures import CoinSwitchFuturesClient
from core.data_providers.fallback_market import BinanceFuturesFallbackProvider
from core.models import Candle, MarketPrice, SymbolTradeRules
from database.repositories import TradingRepository

logger = logging.getLogger("crypto_intelligence.market_router")


@dataclass(frozen=True)
class ActiveProviderStatus:
    provider_name: str
    is_fallback: bool
    reason: str


class MarketDataRouter:
    """Routes USDT Perpetual Futures market-data reads to CoinSwitch primary with transparent fallback."""

    def __init__(
        self,
        primary: MarketDataProvider | None,
        fallback: MarketDataProvider,
        primary_exchange: str = "EXCHANGE_2",
        repo: TradingRepository | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.primary_exchange = primary_exchange.upper()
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
            client = CoinSwitchFuturesClient(
                api_key=config.credentials.coinswitch_api_key,
                secret_key=config.credentials.coinswitch_secret_key,
                timeout_seconds=config.market_data.request_timeout_seconds,
                max_retries=config.market_data.max_retries,
                max_data_age_seconds=config.market_data.max_data_age_seconds,
                default_maker_fee_pct=config.portfolio.default_maker_fee_pct,
                default_taker_fee_pct=config.portfolio.default_taker_fee_pct,
            )
            try:
                client.sync_server_time()
            except DataProviderError as exc:
                logger.warning("CoinSwitch initial server-time sync failed (will retry/fallback): %s", exc)
            primary = client

        fallback = BinanceFuturesFallbackProvider(
            default_min_notional_usdt=config.risk_limits.per_trade.default_exchange_min_notional_usdt,
            default_maker_fee_pct=config.portfolio.default_maker_fee_pct,
            default_taker_fee_pct=config.portfolio.default_taker_fee_pct,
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
        sym = normalize_futures_symbol(symbol)
        if self.primary is not None:
            try:
                price = self.primary.get_ticker(sym, exchange=self.primary_exchange)
                self._last_status = ActiveProviderStatus(
                    provider_name=price.source,
                    is_fallback=False,
                    reason="Primary CoinSwitch PRO Futures v2 API active",
                )
                if persist and self.repo is not None:
                    self.repo.upsert_market_price(price)
                return price
            except DataProviderError as exc:
                logger.warning("Primary futures ticker failed for %s (%s); using fallback.", sym, exc)
                self._last_status = ActiveProviderStatus(
                    provider_name=self.fallback.provider_name,
                    is_fallback=True,
                    reason=f"Primary unavailable: {exc}",
                )

        price = self.fallback.get_ticker(sym, exchange="binance_futures_public")
        self._last_status = ActiveProviderStatus(
            provider_name=price.source,
            is_fallback=True,
            reason=self._last_status.reason if self.primary else "CoinSwitch credentials not configured",
        )
        if persist and self.repo is not None:
            self.repo.upsert_market_price(price)
        return price

    def get_all_tickers(self, persist: bool = False) -> dict[str, MarketPrice]:
        if self.primary is not None:
            try:
                tickers = self.primary.get_all_tickers(exchange=self.primary_exchange)
                if tickers:
                    self._last_status = ActiveProviderStatus(
                        provider_name=self.primary.provider_name,
                        is_fallback=False,
                        reason="Primary CoinSwitch PRO Futures v2 API active",
                    )
                    if persist and self.repo is not None:
                        for price in tickers.values():
                            self.repo.upsert_market_price(price)
                    return tickers
            except DataProviderError as exc:
                logger.warning("Primary all-pairs futures ticker failed (%s); using fallback.", exc)

        tickers = self.fallback.get_all_tickers(exchange="binance_futures_public")
        self._last_status = ActiveProviderStatus(
            provider_name=self.fallback.provider_name,
            is_fallback=True,
            reason="Fallback Binance USDT-M Futures public API",
        )
        if persist and self.repo is not None:
            for price in tickers.values():
                self.repo.upsert_market_price(price)
        return tickers

    def get_watchlist_tickers(self, symbols: list[str], persist: bool = True) -> dict[str, MarketPrice]:
        norm_syms = [normalize_futures_symbol(s) for s in symbols]
        all_t = self.get_all_tickers(persist=False)
        results: dict[str, MarketPrice] = {}

        # If primary is configured but bulk fetch fell back, still attempt primary per-symbol ticker first
        prefer_primary_single = self.primary is not None and self._last_status.is_fallback
        for sym in norm_syms:
            if prefer_primary_single:
                try:
                    results[sym] = self.get_ticker(sym, persist=persist)
                    continue
                except DataProviderError:
                    pass
            if sym in all_t:
                results[sym] = all_t[sym]
                if persist and self.repo is not None:
                    self.repo.upsert_market_price(all_t[sym])
            else:
                try:
                    results[sym] = self.get_ticker(sym, persist=persist)
                except DataProviderError as exc:
                    logger.error("Failed fetching futures ticker for %s on all providers: %s", sym, exc)
        return results

    def get_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 200,
        persist: bool = True,
        prefer_deep_fallback: bool = False,
    ) -> list[Candle]:
        sym = normalize_futures_symbol(symbol)
        if self.primary is not None and not prefer_deep_fallback:
            try:
                candles = self.primary.get_candles(
                    symbol=sym,
                    timeframe=timeframe,
                    limit=limit,
                    exchange=self.primary_exchange,
                )
                if candles:
                    if persist and self.repo is not None:
                        self.repo.save_candles(candles)
                    return candles
            except DataProviderError as exc:
                logger.warning("Primary candles failed for %s (%s): %s; using fallback.", sym, timeframe, exc)

        candles = self.fallback.get_candles(
            symbol=sym,
            timeframe=timeframe,
            limit=limit,
            exchange="binance_futures_public",
        )
        if persist and self.repo is not None and candles:
            self.repo.save_candles(candles)
        return candles

    def get_order_book(self, symbol: str) -> OrderBookSnapshot | None:
        sym = normalize_futures_symbol(symbol)
        if self.primary is not None:
            try:
                book = self.primary.get_order_book(sym, exchange=self.primary_exchange)
                if book is not None:
                    return book
            except DataProviderError as exc:
                logger.warning("Primary order book failed for %s (%s); using fallback.", sym, exc)
        try:
            return self.fallback.get_order_book(sym, exchange="binance_futures_public")
        except DataProviderError as exc:
            logger.warning("Fallback order book failed for %s: %s", sym, exc)
            return None

    def get_trade_rules(self, symbol: str) -> SymbolTradeRules:
        sym = normalize_futures_symbol(symbol)
        if self.primary is not None:
            try:
                rules_map = self.primary.get_trade_rules(exchange=self.primary_exchange, symbol=sym)
                if sym in rules_map:
                    return rules_map[sym]
            except DataProviderError as exc:
                logger.warning("Primary instrument_info failed for %s (%s); using fallback defaults.", sym, exc)
        fallback_map = self.fallback.get_trade_rules(exchange="binance_futures_public", symbol=sym)
        return fallback_map[sym]

    def get_trading_fee(self) -> FeeSchedule:
        if self.primary is not None:
            try:
                fee = self.primary.get_trading_fee(exchange=self.primary_exchange)
                if fee is not None:
                    return fee
            except DataProviderError as exc:
                logger.warning("Primary fee lookup failed (%s); using configured defaults.", exc)
        fallback_fee = self.fallback.get_trading_fee(exchange="binance_futures_public")
        assert fallback_fee is not None
        return fallback_fee
