"""Binance USDT-M Perpetual Futures Public API Fallback Provider (Pure USDT, zero INR conversion).

Primary endpoint: `https://fapi.binance.com` (USDT-M perpetuals with mark price & 8h funding rates).
Secondary mirror: `https://data-api.binance.vision` (global non-geo-blocked USDT mirror if fapi returns HTTP 451).

Every record returned sets `is_fallback=True` and clearly tags its exact upstream source.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import httpx

from core.data_providers.base import (
    DataProviderError,
    FeeSchedule,
    MarketDataProvider,
    OrderBookLevel,
    OrderBookSnapshot,
    epoch_ms_to_utc,
    normalize_futures_symbol,
    validate_market_timestamp,
)
from core.models import Candle, MarketPrice, SymbolTradeRules

logger = logging.getLogger("crypto_intelligence.fallback_market")

BINANCE_FAPI_URL = "https://fapi.binance.com"
BINANCE_VISION_URL = "https://data-api.binance.vision"

BINANCE_INTERVAL_MAP: dict[str, str] = {
    "1m": "1m",
    "5m": "5m",
    "15m": "15m",
    "30m": "30m",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
    "1w": "1w",
}


class BinanceFuturesFallbackProvider(MarketDataProvider):
    """Read-only pure-USDT Perpetual Futures fallback via Binance USDT-M public REST API."""

    provider_name: str = "binance_futures_public"
    is_fallback: bool = True

    def __init__(
        self,
        fapi_url: str = BINANCE_FAPI_URL,
        vision_url: str = BINANCE_VISION_URL,
        default_min_notional_usdt: float = 5.0,
        default_maker_fee_pct: float = 0.0002,
        default_taker_fee_pct: float = 0.0005,
        timeout_seconds: float = 15.0,
        max_data_age_seconds: int = 600,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._fapi_url = fapi_url.rstrip("/")
        self._vision_url = vision_url.rstrip("/")
        self._default_min_notional = default_min_notional_usdt
        self._default_maker_fee = default_maker_fee_pct
        self._default_taker_fee = default_taker_fee_pct
        self._timeout = timeout_seconds
        self._max_data_age_seconds = max_data_age_seconds
        self._transport = transport

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                resp = client.get(url, params=params)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise DataProviderError(f"Fallback provider network failure for {url}: {exc}") from exc
        if resp.status_code >= 400:
            raise DataProviderError(f"Fallback provider HTTP {resp.status_code} for {url}: {resp.text[:200]}")
        return resp.json()

    def _get_fapi_or_vision(
        self,
        fapi_path: str,
        vision_path: str,
        params: dict[str, Any] | None = None,
    ) -> tuple[Any, str]:
        try:
            data = self._get_json(f"{self._fapi_url}{fapi_path}", params=params)
            return data, "binance_futures_public"
        except DataProviderError as exc:
            logger.warning("Binance fapi failed on %s (%s); trying data-api.binance.vision mirror.", fapi_path, exc)
            data = self._get_json(f"{self._vision_url}{vision_path}", params=params)
            return data, "binance_vision_usdt_fallback"

    def _fetch_premium_index_map(self, symbol: str | None = None) -> dict[str, dict[str, Any]]:
        """Fetch mark price & current 8h funding rate from Binance /fapi/v1/premiumIndex."""
        try:
            params = {"symbol": symbol} if symbol else None
            raw = self._get_json(f"{self._fapi_url}/fapi/v1/premiumIndex", params=params)
            if isinstance(raw, dict) and "symbol" in raw:
                return {str(raw["symbol"]).upper(): raw}
            if isinstance(raw, list):
                return {
                    str(item["symbol"]).upper(): item for item in raw if isinstance(item, dict) and "symbol" in item
                }
        except DataProviderError:
            pass
        return {}

    def ping(self) -> bool:
        try:
            self._get_fapi_or_vision("/fapi/v1/ping", "/api/v3/ping")
            return True
        except DataProviderError:
            return False

    def get_supported_pairs(self, exchange: str = "binance_futures_public") -> list[str]:
        data, _ = self._get_fapi_or_vision("/fapi/v1/exchangeInfo", "/api/v3/exchangeInfo")
        pairs: list[str] = []
        for sym in data.get("symbols", []):
            if sym.get("status") != "TRADING" or sym.get("quoteAsset") != "USDT":
                continue
            contract_type = sym.get("contractType")
            if contract_type and contract_type != "PERPETUAL":
                continue
            pairs.append(str(sym["symbol"]).upper())
        return sorted(set(pairs))

    def get_trade_rules(
        self,
        exchange: str = "binance_futures_public",
        symbol: str | None = None,
    ) -> dict[str, SymbolTradeRules]:
        symbols = [normalize_futures_symbol(symbol)] if symbol else []
        rules: dict[str, SymbolTradeRules] = {}
        for sym in symbols:
            rules[sym] = SymbolTradeRules(
                symbol=sym,
                exchange=exchange,
                min_notional_usdt=self._default_min_notional,
                max_notional_usdt=500_000.0,
                min_qty=0.0001,
                step_size=0.0001,
                tick_size=0.01,
                base_precision=4,
                quote_precision=4,
                min_leverage=1.0,
                max_leverage=20.0,
                maker_fee_pct=self._default_maker_fee,
                taker_fee_pct=self._default_taker_fee,
                maintenance_margin_rate=0.005,
                active=True,
            )
        return rules

    def get_trading_fee(self, exchange: str = "binance_futures_public") -> FeeSchedule | None:
        return FeeSchedule(
            exchange=exchange,
            source=f"{self.provider_name}_default",
            maker_fee_pct=self._default_maker_fee,
            taker_fee_pct=self._default_taker_fee,
        )

    def get_ticker(self, symbol: str, exchange: str = "binance_futures_public") -> MarketPrice:
        sym = normalize_futures_symbol(symbol)
        raw, source = self._get_fapi_or_vision("/fapi/v1/ticker/24hr", "/api/v3/ticker/24hr", params={"symbol": sym})
        prem = self._fetch_premium_index_map(sym).get(sym, {})

        close_ts_raw = raw.get("closeTime")
        ts = (
            validate_market_timestamp(epoch_ms_to_utc(close_ts_raw), max_age_seconds=self._max_data_age_seconds)
            if close_ts_raw
            else datetime.now(UTC)
        )
        last_p = float(raw["lastPrice"])
        bid_p = float(raw["bidPrice"]) if raw.get("bidPrice") and float(raw["bidPrice"]) > 0 else None
        ask_p = float(raw["askPrice"]) if raw.get("askPrice") and float(raw["askPrice"]) > 0 else None
        mark_p = float(prem["markPrice"]) if prem.get("markPrice") and float(prem["markPrice"]) > 0 else last_p
        index_p = float(prem["indexPrice"]) if prem.get("indexPrice") and float(prem["indexPrice"]) > 0 else None
        funding = float(prem["lastFundingRate"]) if prem.get("lastFundingRate") is not None else None
        next_fund = epoch_ms_to_utc(prem["nextFundingTime"]) if prem.get("nextFundingTime") else None

        return MarketPrice(
            symbol=sym,
            exchange=exchange,
            source=source,
            is_fallback=True,
            last_price=last_p,
            mark_price=mark_p,
            index_price=index_p,
            bid_price=bid_p,
            ask_price=ask_p,
            open_24h=float(raw["openPrice"]) if raw.get("openPrice") else None,
            high_24h=float(raw["highPrice"]) if raw.get("highPrice") else None,
            low_24h=float(raw["lowPrice"]) if raw.get("lowPrice") else None,
            base_volume_24h=float(raw.get("volume") or 0.0),
            quote_volume_24h_usdt=float(raw.get("quoteVolume") or 0.0),
            pct_change_24h=float(raw["priceChangePercent"]) if raw.get("priceChangePercent") is not None else None,
            funding_rate_8h=funding,
            next_funding_time=next_fund,
            data_timestamp=ts,
        )

    def get_all_tickers(self, exchange: str = "binance_futures_public") -> dict[str, MarketPrice]:
        raw_list, source = self._get_fapi_or_vision("/fapi/v1/ticker/24hr", "/api/v3/ticker/24hr")
        prem_map = self._fetch_premium_index_map() if source == "binance_futures_public" else {}
        tickers: dict[str, MarketPrice] = {}
        now_ts = datetime.now(UTC)

        for raw in raw_list:
            sym = str(raw.get("symbol", "")).upper()
            if not sym.endswith("USDT"):
                continue
            last_p = float(raw.get("lastPrice") or 0.0)
            if last_p <= 0:
                continue
            prem = prem_map.get(sym, {})
            close_ts_raw = raw.get("closeTime")
            ts = epoch_ms_to_utc(close_ts_raw) if close_ts_raw else now_ts
            tickers[sym] = MarketPrice(
                symbol=sym,
                exchange=exchange,
                source=source,
                is_fallback=True,
                last_price=last_p,
                mark_price=float(prem["markPrice"])
                if prem.get("markPrice") and float(prem["markPrice"]) > 0
                else last_p,
                index_price=float(prem["indexPrice"])
                if prem.get("indexPrice") and float(prem["indexPrice"]) > 0
                else None,
                bid_price=float(raw["bidPrice"]) if float(raw.get("bidPrice") or 0) > 0 else None,
                ask_price=float(raw["askPrice"]) if float(raw.get("askPrice") or 0) > 0 else None,
                open_24h=float(raw["openPrice"]) if float(raw.get("openPrice") or 0) > 0 else None,
                high_24h=float(raw["highPrice"]) if float(raw.get("highPrice") or 0) > 0 else None,
                low_24h=float(raw["lowPrice"]) if float(raw.get("lowPrice") or 0) > 0 else None,
                base_volume_24h=float(raw.get("volume") or 0.0),
                quote_volume_24h_usdt=float(raw.get("quoteVolume") or 0.0),
                pct_change_24h=float(raw["priceChangePercent"]) if raw.get("priceChangePercent") is not None else None,
                funding_rate_8h=float(prem["lastFundingRate"]) if prem.get("lastFundingRate") is not None else None,
                next_funding_time=epoch_ms_to_utc(prem["nextFundingTime"]) if prem.get("nextFundingTime") else None,
                data_timestamp=ts,
            )
        return tickers

    def get_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 200,
        exchange: str = "binance_futures_public",
    ) -> list[Candle]:
        if timeframe not in BINANCE_INTERVAL_MAP:
            raise ValueError(f"Unsupported timeframe '{timeframe}'.")
        sym = normalize_futures_symbol(symbol)
        bounded = min(max(limit, 1), 1000)

        raw_klines, source = self._get_fapi_or_vision(
            "/fapi/v1/klines",
            "/api/v3/klines",
            params={"symbol": sym, "interval": BINANCE_INTERVAL_MAP[timeframe], "limit": bounded},
        )
        candles: list[Candle] = []
        for row in raw_klines:
            if not isinstance(row, list) or len(row) < 6:
                continue
            o, h, low_val, c, v = float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5])
            if o <= 0 or h <= 0 or low_val <= 0 or c <= 0:
                continue
            qv = float(row[7]) if len(row) >= 8 and row[7] is not None else (v * c)
            candles.append(
                Candle(
                    symbol=sym,
                    exchange=exchange,
                    source=source,
                    timeframe=timeframe,
                    open_time=epoch_ms_to_utc(row[0]),
                    open=o,
                    high=max(h, o, c),
                    low=min(low_val, o, c),
                    close=c,
                    volume=v,
                    quote_volume_usdt=round(qv, 2),
                )
            )
        candles.sort(key=lambda item: item.open_time)
        return candles

    def get_order_book(self, symbol: str, exchange: str = "binance_futures_public") -> OrderBookSnapshot | None:
        sym = normalize_futures_symbol(symbol)
        raw, source = self._get_fapi_or_vision(
            "/fapi/v1/depth",
            "/api/v3/depth",
            params={"symbol": sym, "limit": 20},
        )
        bids = [OrderBookLevel(price=float(p), quantity=float(q)) for p, q in raw.get("bids", []) if float(p) > 0]
        asks = [OrderBookLevel(price=float(p), quantity=float(q)) for p, q in raw.get("asks", []) if float(p) > 0]
        bids.sort(key=lambda lvl: lvl.price, reverse=True)
        asks.sort(key=lambda lvl: lvl.price)
        return OrderBookSnapshot(
            symbol=sym,
            exchange=exchange,
            source=source,
            is_fallback=True,
            timestamp=datetime.now(UTC),
            bids=bids,
            asks=asks,
        )
