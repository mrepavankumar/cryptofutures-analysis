"""CoinSwitch PRO Spot v2 READ-ONLY Market Data Client.

Implements the official CoinSwitch PRO Spot REST v2 authentication scheme:
  - Curve: Ed25519 (API key = hex public key, secret key = hex 32-byte private seed)
  - Headers: Content-Type, X-AUTH-APIKEY, X-AUTH-SIGNATURE, X-AUTH-EPOCH (Unix ms)
  - Signed message: METHOD + URL_DECODED_PATH_WITH_QUERY + EPOCH (UTF-8 bytes)
  - Clock sync via unauthenticated GET /trade/api/v2/time to stay within ±5,000 ms drift

SAFETY GUARANTEE:
  This client implements MARKET-DATA READ endpoints ONLY. Live order placement,
  cancellation, futures, and HFT endpoints are intentionally omitted so the paper
  trading platform cannot execute real exchange orders.
"""

from __future__ import annotations

import logging
import random
import time
import urllib.parse
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from cryptography.hazmat.primitives.asymmetric import ed25519

from core.data_providers.base import (
    DataProviderError,
    FeeSchedule,
    MarketDataProvider,
    OrderBookLevel,
    OrderBookSnapshot,
    ProviderAuthError,
    ProviderRateLimitError,
    epoch_ms_to_utc,
    validate_market_timestamp,
)
from core.models import Candle, MarketPrice, SymbolTradeRules

logger = logging.getLogger("crypto_intelligence.coinswitch")

COINSWITCH_BASE_URL = "https://coinswitch.co"

# Timeframe string -> interval in minutes (CoinSwitch Spot candles convention)
TIMEFRAME_MINUTES: dict[str, int] = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}


def build_signed_request(
    method: str,
    path: str,
    api_key: str,
    secret_key_hex: str,
    params: dict[str, Any] | None = None,
    epoch_ms: int | None = None,
) -> tuple[dict[str, str], str]:
    """Compute CoinSwitch PRO Ed25519 signature headers and decoded path+query.

    Matches the official CoinSwitch Reference Client specification verbatim:
        signed_message = METHOD + urllib.parse.unquote_plus(path_with_query) + epoch
    """
    method_upper = method.upper()
    full_path = path
    if params:
        filtered = {k: str(v) for k, v in params.items() if v is not None}
        if filtered:
            sep = "&" if "?" in full_path else "?"
            full_path = f"{full_path}{sep}{urllib.parse.urlencode(filtered)}"

    decoded_path = urllib.parse.unquote_plus(full_path)
    epoch_str = str(epoch_ms if epoch_ms is not None else int(time.time() * 1000))
    signed_message = f"{method_upper}{decoded_path}{epoch_str}"

    try:
        secret_bytes = bytes.fromhex(secret_key_hex)
        private_key = ed25519.Ed25519PrivateKey.from_private_bytes(secret_bytes)
    except ValueError as exc:
        raise ProviderAuthError("Invalid CoinSwitch Ed25519 secret key format (expected 32-byte hex).") from exc

    signature_hex = private_key.sign(signed_message.encode("utf-8")).hex()
    headers = {
        "Content-Type": "application/json",
        "X-AUTH-APIKEY": api_key,
        "X-AUTH-SIGNATURE": signature_hex,
        "X-AUTH-EPOCH": epoch_str,
    }
    return headers, decoded_path


class CoinSwitchSpotClient(MarketDataProvider):
    """Read-only Spot v2 market-data adapter for CoinSwitch PRO."""

    provider_name: str = "coinswitch_spot"
    is_fallback: bool = False

    def __init__(
        self,
        api_key: str,
        secret_key: str,
        base_url: str = COINSWITCH_BASE_URL,
        timeout_seconds: float = 15.0,
        max_retries: int = 4,
        max_data_age_seconds: int = 600,
        min_request_interval_seconds: float = 0.15,
        fee_gst_pct: float = 0.18,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key or not secret_key:
            raise ProviderAuthError("CoinSwitch API key and secret key are required.")
        self._api_key = api_key.strip()
        self._secret_key = secret_key.strip()
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._max_data_age_seconds = max_data_age_seconds
        self._min_request_interval = min_request_interval_seconds
        self._fee_gst_pct = fee_gst_pct
        self._transport = transport
        self._clock_offset_ms: int = 0
        self._last_request_monotonic: float = 0.0

    # -----------------------------------------------------------------------
    # Transport, Rate Limiting, Clock Sync & Retries
    # -----------------------------------------------------------------------

    def _throttle(self) -> None:
        if self._min_request_interval <= 0:
            return
        elapsed = time.monotonic() - self._last_request_monotonic
        if elapsed < self._min_request_interval:
            time.sleep(self._min_request_interval - elapsed)
        self._last_request_monotonic = time.monotonic()

    def _current_epoch_ms(self) -> int:
        return int(time.time() * 1000) + self._clock_offset_ms

    def _request_json(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        signed: bool = True,
    ) -> dict[str, Any]:
        """Execute a READ-ONLY HTTP GET request with rate-limit backoff and fresh-connection retry."""
        if method.upper() != "GET":
            raise DataProviderError(
                f"Read-only safety violation: CoinSwitchSpotClient only allows GET requests, got '{method}'."
            )

        last_error: Exception | None = None
        for attempt in range(self._max_retries):
            self._throttle()
            if signed:
                headers, target_path = build_signed_request(
                    method="GET",
                    path=path,
                    api_key=self._api_key,
                    secret_key_hex=self._secret_key,
                    params=params,
                    epoch_ms=self._current_epoch_ms(),
                )
            else:
                headers = {"Content-Type": "application/json"}
                if params:
                    sep = "&" if "?" in path else "?"
                    target_path = f"{path}{sep}{urllib.parse.urlencode(params)}"
                else:
                    target_path = path

            url = f"{self._base_url}{target_path}"
            try:
                # Open a fresh client per retry attempt per CoinSwitch load-shedding guidance
                with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                    response = client.get(url, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                wait = self._backoff_seconds(attempt)
                logger.warning(
                    "CoinSwitch network error on %s (attempt %d/%d): %s; retrying in %.2fs",
                    path,
                    attempt + 1,
                    self._max_retries,
                    exc,
                    wait,
                )
                if attempt + 1 < self._max_retries:
                    time.sleep(wait)
                continue

            if response.status_code == 401:
                logger.error("CoinSwitch authentication failed (401) on %s: %s", path, response.text[:200])
                raise ProviderAuthError(
                    "CoinSwitch API authentication failed (HTTP 401). Check Ed25519 keys and clock sync."
                )

            if response.status_code == 429:
                wait = self._backoff_seconds(attempt, base=2.0)
                logger.warning(
                    "CoinSwitch rate limit hit (429) on %s (attempt %d/%d); backing off %.2fs",
                    path,
                    attempt + 1,
                    self._max_retries,
                    wait,
                )
                last_error = ProviderRateLimitError(f"HTTP 429 on {path}")
                if attempt + 1 < self._max_retries:
                    time.sleep(wait)
                    continue
                raise last_error

            if response.status_code >= 500:
                wait = self._backoff_seconds(attempt)
                logger.warning(
                    "CoinSwitch server error (%d) on %s (attempt %d/%d); retrying in %.2fs",
                    response.status_code,
                    path,
                    attempt + 1,
                    self._max_retries,
                    wait,
                )
                last_error = DataProviderError(f"HTTP {response.status_code} on {path}: {response.text[:200]}")
                if attempt + 1 < self._max_retries:
                    time.sleep(wait)
                    continue
                raise last_error

            if response.status_code >= 400:
                logger.error("CoinSwitch client error (%d) on %s: %s", response.status_code, path, response.text[:200])
                raise DataProviderError(f"HTTP {response.status_code} on {path}: {response.text[:200]}")

            payload = response.json()
            if not isinstance(payload, dict):
                raise DataProviderError(f"Unexpected non-object JSON payload from {path}")
            return payload

        raise DataProviderError(f"CoinSwitch request failed after {self._max_retries} retries on {path}: {last_error}")

    @staticmethod
    def _backoff_seconds(attempt: int, base: float = 0.75, cap: float = 60.0) -> float:
        raw = min(cap, base * (2**attempt))
        jitter = raw * random.uniform(-0.25, 0.25)
        return max(0.05, raw + jitter)

    # -----------------------------------------------------------------------
    # Connectivity, Time Sync & Key Validation
    # -----------------------------------------------------------------------

    def sync_server_time(self) -> int:
        """Query unauthenticated /trade/api/v2/time and store local-to-server offset (ms)."""
        local_before = int(time.time() * 1000)
        payload = self._request_json("GET", "/trade/api/v2/time", signed=False)
        server_ms = int(payload.get("serverTime") or payload.get("data", {}).get("serverTime") or local_before)
        local_after = int(time.time() * 1000)
        midpoint = (local_before + local_after) // 2
        self._clock_offset_ms = server_ms - midpoint
        logger.info("CoinSwitch server time synced | clock_offset_ms=%d", self._clock_offset_ms)
        return self._clock_offset_ms

    def ping(self) -> bool:
        try:
            payload = self._request_json("GET", "/trade/api/v2/ping", signed=False)
            return bool(payload)
        except DataProviderError as exc:
            logger.warning("CoinSwitch ping failed: %s", exc)
            return False

    def validate_keys(self) -> bool:
        """Verify Ed25519 credentials against GET /trade/api/v2/validate/keys."""
        payload = self._request_json("GET", "/trade/api/v2/validate/keys", signed=True)
        message = str(payload.get("message", "")).lower()
        return "valid" in message or bool(payload.get("data"))

    # -----------------------------------------------------------------------
    # Spot Market Data Read Endpoints
    # -----------------------------------------------------------------------

    def get_supported_pairs(self, exchange: str = "coinswitchx") -> list[str]:
        payload = self._request_json("GET", "/trade/api/v2/coins", params={"exchange": exchange}, signed=True)
        data = payload.get("data", {})
        if isinstance(data, dict):
            raw_list = data.get(exchange, [])
            if isinstance(raw_list, list):
                return [str(sym).upper() for sym in raw_list]
        if isinstance(data, list):
            return [str(sym).upper() for sym in data]
        return []

    def get_trade_rules(
        self,
        exchange: str = "coinswitchx",
        symbol: str | None = None,
    ) -> dict[str, SymbolTradeRules]:
        params: dict[str, Any] = {"exchange": exchange}
        if symbol:
            params["symbol"] = symbol.upper()
        payload = self._request_json("GET", "/trade/api/v2/tradeInfo", params=params, signed=True)
        ex_map = payload.get("data", {}).get(exchange, {})
        rules: dict[str, SymbolTradeRules] = {}
        for sym, info in ex_map.items():
            quote_cfg = info.get("quote", {})
            prec_cfg = info.get("precision", {})
            min_quote = float(quote_cfg.get("min", 150.0))
            max_quote_raw = quote_cfg.get("max")
            rules[sym.upper()] = SymbolTradeRules(
                symbol=sym.upper(),
                exchange=exchange,
                min_order_quote=min_quote,
                max_order_quote=float(max_quote_raw) if max_quote_raw is not None else None,
                base_precision=int(prec_cfg.get("base", 6)),
                quote_precision=int(prec_cfg.get("quote", 2)),
                active=bool(info.get("status", "ACTIVE") != "INACTIVE"),
            )
        return rules

    def get_trading_fee(self, exchange: str = "coinswitchx") -> FeeSchedule | None:
        payload = self._request_json("GET", "/trade/api/v2/tradingFee", params={"exchange": exchange}, signed=True)
        data = payload.get("data", {})
        ex_fee = data.get(exchange, data) if isinstance(data, dict) else {}
        if not isinstance(ex_fee, dict):
            return None
        maker_raw = ex_fee.get("maker_fee") or ex_fee.get("maker") or ex_fee.get("post_discount_maker_fee")
        taker_raw = ex_fee.get("taker_fee") or ex_fee.get("taker") or ex_fee.get("post_discount_taker_fee")
        if maker_raw is None or taker_raw is None:
            return None
        maker = float(maker_raw)
        taker = float(taker_raw)
        # CoinSwitch sometimes reports percentages (e.g. 0.4 for 0.4%); normalize if > 0.05
        if maker > 0.05:
            maker /= 100.0
        if taker > 0.05:
            taker /= 100.0
        return FeeSchedule(
            exchange=exchange,
            source=self.provider_name,
            maker_fee_pct=maker,
            taker_fee_pct=taker,
            gst_pct=self._fee_gst_pct,
        )

    def _parse_ticker_item(self, symbol: str, raw: dict[str, Any], exchange: str) -> MarketPrice:
        ts_raw = raw.get("at") or raw.get("timestamp")
        if ts_raw is None:
            raise DataProviderError(f"CoinSwitch ticker for {symbol} is missing timestamp field 'at'.")
        data_ts = validate_market_timestamp(
            epoch_ms_to_utc(ts_raw),
            max_age_seconds=self._max_data_age_seconds,
        )
        return MarketPrice(
            symbol=str(raw.get("symbol", symbol)).upper(),
            exchange=exchange,
            source=self.provider_name,
            is_fallback=False,
            last_price=float(raw["lastPrice"]),
            bid_price=float(raw["bidPrice"]) if raw.get("bidPrice") else None,
            ask_price=float(raw["askPrice"]) if raw.get("askPrice") else None,
            open_24h=float(raw["openPrice"]) if raw.get("openPrice") else None,
            high_24h=float(raw["highPrice"]) if raw.get("highPrice") else None,
            low_24h=float(raw["lowPrice"]) if raw.get("lowPrice") else None,
            base_volume_24h=float(raw.get("baseVolume") or 0.0),
            quote_volume_24h=float(raw.get("quoteVolume") or 0.0),
            pct_change_24h=float(raw["percentageChange"]) if raw.get("percentageChange") is not None else None,
            data_timestamp=data_ts,
        )

    def get_ticker(self, symbol: str, exchange: str = "coinswitchx") -> MarketPrice:
        sym = symbol.upper()
        payload = self._request_json(
            "GET",
            "/trade/api/v2/24hr/ticker",
            params={"exchange": exchange, "symbol": sym},
            signed=True,
        )
        data = payload.get("data", {})
        raw = data.get(sym) or data.get(sym.lower()) or next(iter(data.values()), None)
        if not isinstance(raw, dict):
            raise DataProviderError(f"CoinSwitch ticker missing symbol '{sym}' on exchange '{exchange}'.")
        return self._parse_ticker_item(sym, raw, exchange)

    def get_all_tickers(self, exchange: str = "coinswitchx") -> dict[str, MarketPrice]:
        payload = self._request_json(
            "GET",
            "/trade/api/v2/24hr/all-pairs/ticker",
            params={"exchange": exchange},
            signed=True,
        )
        data = payload.get("data", {})
        tickers: dict[str, MarketPrice] = {}
        for sym, raw in data.items():
            if not isinstance(raw, dict) or not raw.get("lastPrice"):
                continue
            try:
                tickers[sym.upper()] = self._parse_ticker_item(sym, raw, exchange)
            except DataProviderError as exc:
                logger.warning("Skipping invalid/stale CoinSwitch ticker for %s: %s", sym, exc)
        return tickers

    def get_order_book(self, symbol: str, exchange: str = "coinswitchx") -> OrderBookSnapshot | None:
        sym = symbol.upper()
        payload = self._request_json(
            "GET",
            "/trade/api/v2/depth",
            params={"exchange": exchange, "symbol": sym},
            signed=True,
        )
        data = payload.get("data", {})
        if not isinstance(data, dict):
            return None
        ts_raw = data.get("timestamp")
        ts = (
            validate_market_timestamp(epoch_ms_to_utc(ts_raw), max_age_seconds=self._max_data_age_seconds)
            if ts_raw is not None
            else datetime.now(UTC)
        )
        bids = [OrderBookLevel(price=float(p), quantity=float(q)) for p, q in data.get("bids", []) if float(p) > 0]
        asks = [OrderBookLevel(price=float(p), quantity=float(q)) for p, q in data.get("asks", []) if float(p) > 0]
        bids.sort(key=lambda lvl: lvl.price, reverse=True)
        asks.sort(key=lambda lvl: lvl.price)
        return OrderBookSnapshot(
            symbol=sym,
            exchange=exchange,
            source=self.provider_name,
            is_fallback=False,
            timestamp=ts,
            bids=bids,
            asks=asks,
        )

    def get_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 200,
        exchange: str = "coinswitchx",
    ) -> list[Candle]:
        if timeframe not in TIMEFRAME_MINUTES:
            raise ValueError(f"Unsupported timeframe '{timeframe}'. Choose from {list(TIMEFRAME_MINUTES)}.")
        interval_min = TIMEFRAME_MINUTES[timeframe]
        end_dt = datetime.now(UTC)
        start_dt = end_dt - timedelta(minutes=interval_min * max(limit, 10))

        payload = self._request_json(
            "GET",
            "/trade/api/v2/candles",
            params={
                "exchange": exchange,
                "symbol": symbol.upper(),
                "interval": str(interval_min),
                "start_time": str(int(start_dt.timestamp() * 1000)),
                "end_time": str(int(end_dt.timestamp() * 1000)),
            },
            signed=True,
        )
        raw_candles = payload.get("data", [])
        if isinstance(raw_candles, dict):
            raw_candles = raw_candles.get("candles") or raw_candles.get(symbol.upper()) or []

        parsed: list[Candle] = []
        for item in raw_candles:
            try:
                if isinstance(item, dict):
                    ts_val = item.get("start_time") or item.get("open_time") or item.get("t") or item.get("end_time")
                    if ts_val is None:
                        continue
                    o = float(item["o"] if "o" in item else item["open"])
                    h = float(item["h"] if "h" in item else item["high"])
                    low_val = float(item["l"] if "l" in item else item["low"])
                    c = float(item["c"] if "c" in item else item["close"])
                    raw_v = item.get("volume") if item.get("volume") is not None else item.get("v", 0.0)
                    v = float(raw_v if raw_v is not None else 0.0)
                elif isinstance(item, (list, tuple)) and len(item) >= 6:
                    ts_val, o, h, low_val, c, v = (
                        item[0],
                        float(item[1]),
                        float(item[2]),
                        float(item[3]),
                        float(item[4]),
                        float(item[5]),
                    )
                else:
                    continue
                parsed.append(
                    Candle(
                        symbol=symbol.upper(),
                        exchange=exchange,
                        source=self.provider_name,
                        timeframe=timeframe,
                        open_time=epoch_ms_to_utc(ts_val),
                        open=o,
                        high=h,
                        low=low_val,
                        close=c,
                        volume=v,
                    )
                )
            except (KeyError, ValueError, TypeError) as exc:
                logger.warning("Skipping malformed CoinSwitch candle for %s: %s", symbol, exc)

        parsed.sort(key=lambda candle: candle.open_time)
        return parsed[-limit:]
