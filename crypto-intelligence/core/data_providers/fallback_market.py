"""Configurable Public Spot Market-Data Fallback Provider (with INR FX conversion).

Used automatically when CoinSwitch PRO API keys are not yet configured, when
CoinSwitch API experiences downtime, or when deep multi-year OHLCV history is
needed for walk-forward backtesting.

Every record produced by this module sets `is_fallback=True` and clearly labels
its exact upstream source (e.g. `binance_public_fx_inr`) for 100% transparency.
"""

from __future__ import annotations

import logging
import time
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
    validate_market_timestamp,
)
from core.models import Candle, MarketPrice, SymbolTradeRules

logger = logging.getLogger("crypto_intelligence.fallback_market")

# Global public Binance market-data mirror (accessible globally without geo-blocks)
DEFAULT_BINANCE_PUBLIC_URL = "https://data-api.binance.vision"
DEFAULT_FX_API_URL = "https://open.er-api.com/v6/latest/USD"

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


class PublicSpotFallbackProvider(MarketDataProvider):
    """Read-only public spot market data via Binance Vision public API + live USD/INR FX."""

    provider_name: str = "binance_public_fx_inr"
    is_fallback: bool = True

    def __init__(
        self,
        base_url: str = DEFAULT_BINANCE_PUBLIC_URL,
        fx_api_url: str = DEFAULT_FX_API_URL,
        static_usd_inr_fallback: float = 84.5,
        default_min_order_inr: float = 150.0,
        default_maker_fee_pct: float = 0.002,
        default_taker_fee_pct: float = 0.004,
        fee_gst_pct: float = 0.18,
        timeout_seconds: float = 15.0,
        max_data_age_seconds: int = 600,
        fx_cache_ttl_seconds: int = 3600,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._fx_api_url = fx_api_url
        self._static_usd_inr = static_usd_inr_fallback
        self._default_min_order_inr = default_min_order_inr
        self._default_maker_fee = default_maker_fee_pct
        self._default_taker_fee = default_taker_fee_pct
        self._fee_gst_pct = fee_gst_pct
        self._timeout = timeout_seconds
        self._max_data_age_seconds = max_data_age_seconds
        self._fx_cache_ttl = fx_cache_ttl_seconds
        self._transport = transport

        self._cached_fx_rate: float | None = None
        self._cached_fx_time: float = 0.0
        self._fx_is_static: bool = False

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                resp = client.get(url, params=params)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise DataProviderError(f"Fallback provider network failure for {url}: {exc}") from exc

        if resp.status_code >= 400:
            raise DataProviderError(f"Fallback provider HTTP {resp.status_code} for {url}: {resp.text[:200]}")
        return resp.json()

    def get_usd_inr_rate(self) -> tuple[float, bool]:
        """Return (usd_to_inr_rate, is_live_fx). Falls back to configured static FX if unreachable."""
        now_mono = time.monotonic()
        if self._cached_fx_rate is not None and (now_mono - self._cached_fx_time) < self._fx_cache_ttl:
            return self._cached_fx_rate, not self._fx_is_static

        try:
            data = self._get_json(self._fx_api_url)
            inr = float(data["rates"]["INR"])
            if inr > 40.0:
                self._cached_fx_rate = inr
                self._cached_fx_time = now_mono
                self._fx_is_static = False
                return inr, True
        except Exception as exc:
            logger.warning(
                "Live USD/INR FX fetch failed (%s); using configured static fallback rate=%.2f",
                exc,
                self._static_usd_inr,
            )

        self._cached_fx_rate = self._static_usd_inr
        self._cached_fx_time = now_mono
        self._fx_is_static = True
        return self._static_usd_inr, False

    @staticmethod
    def _to_binance_symbol(symbol: str) -> tuple[str, str]:
        """Convert 'BTC/INR' or 'BTC/USDT' -> ('BTCUSDT', quote_currency)."""
        cleaned = symbol.upper().strip()
        if "/" not in cleaned:
            raise ValueError(f"Symbol must be BASE/QUOTE format, got '{symbol}'.")
        base, quote = cleaned.split("/", 1)
        return f"{base}USDT", quote

    def _quote_multiplier(self, quote: str) -> tuple[float, str]:
        if quote == "INR":
            rate, is_live = self.get_usd_inr_rate()
            source = "binance_public_fx_inr" if is_live else "binance_public_static_fx_inr"
            return rate, source
        return 1.0, "binance_public_usdt"

    def ping(self) -> bool:
        try:
            self._get_json(f"{self._base_url}/api/v3/ping")
            return True
        except DataProviderError:
            return False

    def get_supported_pairs(self, exchange: str = "binance_public") -> list[str]:
        data = self._get_json(f"{self._base_url}/api/v3/exchangeInfo")
        pairs: list[str] = []
        for sym in data.get("symbols", []):
            if sym.get("status") == "TRADING" and sym.get("quoteAsset") == "USDT":
                pairs.append(f"{sym['baseAsset']}/INR")
        return sorted(set(pairs))

    def get_trade_rules(
        self,
        exchange: str = "binance_public",
        symbol: str | None = None,
    ) -> dict[str, SymbolTradeRules]:
        symbols = [symbol.upper()] if symbol else []
        rules: dict[str, SymbolTradeRules] = {}
        for sym in symbols:
            rules[sym] = SymbolTradeRules(
                symbol=sym,
                exchange=exchange,
                min_order_quote=self._default_min_order_inr,
                max_order_quote=2_500_000.0,
                base_precision=6,
                quote_precision=2,
                active=True,
            )
        return rules

    def get_trading_fee(self, exchange: str = "binance_public") -> FeeSchedule | None:
        return FeeSchedule(
            exchange=exchange,
            source=f"{self.provider_name}_config_default",
            maker_fee_pct=self._default_maker_fee,
            taker_fee_pct=self._default_taker_fee,
            gst_pct=self._fee_gst_pct,
        )

    def get_ticker(self, symbol: str, exchange: str = "binance_public") -> MarketPrice:
        binance_sym, quote = self._to_binance_symbol(symbol)
        mult, source = self._quote_multiplier(quote)
        raw = self._get_json(f"{self._base_url}/api/v3/ticker/24hr", params={"symbol": binance_sym})

        close_ts_raw = raw.get("closeTime")
        ts = (
            validate_market_timestamp(epoch_ms_to_utc(close_ts_raw), max_age_seconds=self._max_data_age_seconds)
            if close_ts_raw
            else datetime.now(UTC)
        )
        bid_raw = float(raw["bidPrice"]) if raw.get("bidPrice") and float(raw["bidPrice"]) > 0 else None
        ask_raw = float(raw["askPrice"]) if raw.get("askPrice") and float(raw["askPrice"]) > 0 else None
        return MarketPrice(
            symbol=symbol.upper(),
            exchange=exchange,
            source=source,
            is_fallback=True,
            last_price=round(float(raw["lastPrice"]) * mult, 4),
            bid_price=round(bid_raw * mult, 4) if bid_raw else None,
            ask_price=round(ask_raw * mult, 4) if ask_raw else None,
            open_24h=round(float(raw["openPrice"]) * mult, 4) if raw.get("openPrice") else None,
            high_24h=round(float(raw["highPrice"]) * mult, 4) if raw.get("highPrice") else None,
            low_24h=round(float(raw["lowPrice"]) * mult, 4) if raw.get("lowPrice") else None,
            base_volume_24h=float(raw.get("volume") or 0.0),
            quote_volume_24h=round(float(raw.get("quoteVolume") or 0.0) * mult, 2),
            pct_change_24h=float(raw["priceChangePercent"]) if raw.get("priceChangePercent") is not None else None,
            data_timestamp=ts,
        )

    def get_all_tickers(self, exchange: str = "binance_public") -> dict[str, MarketPrice]:
        mult, source = self._quote_multiplier("INR")
        raw_list = self._get_json(f"{self._base_url}/api/v3/ticker/24hr")
        tickers: dict[str, MarketPrice] = {}
        now_ts = datetime.now(UTC)
        for raw in raw_list:
            sym = str(raw.get("symbol", ""))
            if not sym.endswith("USDT"):
                continue
            last_p = float(raw.get("lastPrice") or 0.0)
            if last_p <= 0:
                continue
            base = sym[:-4]
            pair = f"{base}/INR"
            close_ts_raw = raw.get("closeTime")
            ts = epoch_ms_to_utc(close_ts_raw) if close_ts_raw else now_ts
            tickers[pair] = MarketPrice(
                symbol=pair,
                exchange=exchange,
                source=source,
                is_fallback=True,
                last_price=round(last_p * mult, 4),
                bid_price=round(float(raw["bidPrice"]) * mult, 4) if float(raw.get("bidPrice") or 0) > 0 else None,
                ask_price=round(float(raw["askPrice"]) * mult, 4) if float(raw.get("askPrice") or 0) > 0 else None,
                open_24h=round(float(raw["openPrice"]) * mult, 4) if float(raw.get("openPrice") or 0) > 0 else None,
                high_24h=round(float(raw["highPrice"]) * mult, 4) if float(raw.get("highPrice") or 0) > 0 else None,
                low_24h=round(float(raw["lowPrice"]) * mult, 4) if float(raw.get("lowPrice") or 0) > 0 else None,
                base_volume_24h=float(raw.get("volume") or 0.0),
                quote_volume_24h=round(float(raw.get("quoteVolume") or 0.0) * mult, 2),
                pct_change_24h=float(raw["priceChangePercent"]) if raw.get("priceChangePercent") is not None else None,
                data_timestamp=ts,
            )
        return tickers

    def get_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 200,
        exchange: str = "binance_public",
    ) -> list[Candle]:
        if timeframe not in BINANCE_INTERVAL_MAP:
            raise ValueError(f"Unsupported timeframe '{timeframe}'.")
        binance_sym, quote = self._to_binance_symbol(symbol)
        mult, source = self._quote_multiplier(quote)
        bounded_limit = min(max(limit, 1), 1000)

        raw_klines = self._get_json(
            f"{self._base_url}/api/v3/klines",
            params={
                "symbol": binance_sym,
                "interval": BINANCE_INTERVAL_MAP[timeframe],
                "limit": bounded_limit,
            },
        )
        candles: list[Candle] = []
        for row in raw_klines:
            if not isinstance(row, list) or len(row) < 6:
                continue
            o = float(row[1]) * mult
            h = float(row[2]) * mult
            low_val = float(row[3]) * mult
            c = float(row[4]) * mult
            v = float(row[5])
            if o <= 0 or h <= 0 or low_val <= 0 or c <= 0:
                continue
            candles.append(
                Candle(
                    symbol=symbol.upper(),
                    exchange=exchange,
                    source=source,
                    timeframe=timeframe,
                    open_time=epoch_ms_to_utc(row[0]),
                    open=round(o, 4),
                    high=round(max(h, o, c), 4),
                    low=round(min(low_val, o, c), 4),
                    close=round(c, 4),
                    volume=v,
                )
            )
        candles.sort(key=lambda item: item.open_time)
        return candles

    def get_order_book(self, symbol: str, exchange: str = "binance_public") -> OrderBookSnapshot | None:
        binance_sym, quote = self._to_binance_symbol(symbol)
        mult, source = self._quote_multiplier(quote)
        raw = self._get_json(
            f"{self._base_url}/api/v3/depth",
            params={"symbol": binance_sym, "limit": 20},
        )
        bids = [
            OrderBookLevel(price=round(float(p) * mult, 4), quantity=float(q))
            for p, q in raw.get("bids", [])
            if float(p) > 0
        ]
        asks = [
            OrderBookLevel(price=round(float(p) * mult, 4), quantity=float(q))
            for p, q in raw.get("asks", [])
            if float(p) > 0
        ]
        bids.sort(key=lambda lvl: lvl.price, reverse=True)
        asks.sort(key=lambda lvl: lvl.price)
        return OrderBookSnapshot(
            symbol=symbol.upper(),
            exchange=exchange,
            source=source,
            is_fallback=True,
            timestamp=datetime.now(UTC),
            bids=bids,
            asks=asks,
        )
