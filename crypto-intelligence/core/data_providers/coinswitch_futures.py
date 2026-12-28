"""CoinSwitch PRO Futures v2 READ-ONLY Market Data Client (EXCHANGE_2, USDT-Margined).

Implements official CoinSwitch PRO Futures REST v2 authentication:
  - Curve: Ed25519 (API key = hex public key, secret key = hex 32-byte private seed)
  - Headers: Content-Type, X-AUTH-APIKEY, X-AUTH-SIGNATURE, X-AUTH-EPOCH (Unix ms)
  - Signed message: METHOD + URL_DECODED_PATH_WITH_QUERY + EPOCH (UTF-8 bytes)
  - Clock sync via unauthenticated GET /trade/api/v2/time (±5,000 ms drift guard)

SAFETY GUARANTEE:
  Implements READ-ONLY Futures market-data endpoints ONLY (`GET` requests strictly).
  Order placement, cancellation, leverage updates, and margin transfers are intentionally
  absent so live exchange execution is technically impossible.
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
    normalize_futures_symbol,
    validate_market_timestamp,
)
from core.models import Candle, MarketPrice, SymbolTradeRules

logger = logging.getLogger("crypto_intelligence.coinswitch_futures")

COINSWITCH_BASE_URL = "https://coinswitch.co"

# CoinSwitch Futures KLines interval mapping (minutes)
FUTURES_INTERVAL_MINUTES: dict[str, int] = {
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
    """Compute CoinSwitch PRO Ed25519 signature headers and URL-decoded path+query."""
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


class CoinSwitchFuturesClient(MarketDataProvider):
    """Read-only CoinSwitch PRO Futures v2 (EXCHANGE_2) USDT perpetual market-data adapter."""

    provider_name: str = "coinswitch_futures"
    is_fallback: bool = False

    def __init__(
        self,
        api_key: str,
        secret_key: str,
        base_url: str = COINSWITCH_BASE_URL,
        timeout_seconds: float = 15.0,
        max_retries: int = 4,
        max_data_age_seconds: int = 600,
        min_request_interval_seconds: float = 0.25,
        default_maker_fee_pct: float = 0.0002,
        default_taker_fee_pct: float = 0.0005,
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
        self._default_maker_fee = default_maker_fee_pct
        self._default_taker_fee = default_taker_fee_pct
        self._transport = transport
        self._clock_offset_ms: int = 0
        self._last_request_monotonic: float = 0.0
        self._logged_missing_vol_keys: bool = False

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
        """Execute a strictly READ-ONLY HTTP GET request with backoff & fresh-connection retry."""
        if method.upper() != "GET":
            raise DataProviderError(
                f"Read-only safety violation: CoinSwitchFuturesClient only allows GET requests, got '{method}'."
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
                with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                    response = client.get(url, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                wait = self._backoff_seconds(attempt)
                logger.warning(
                    "CoinSwitch Futures network error on %s (%d/%d): %s", path, attempt + 1, self._max_retries, exc
                )
                if attempt + 1 < self._max_retries:
                    time.sleep(wait)
                continue

            if response.status_code == 401:
                raise ProviderAuthError(
                    "CoinSwitch API authentication failed (HTTP 401). Check Ed25519 keys and clock sync."
                )

            if response.status_code == 429:
                wait = self._backoff_seconds(attempt, base=2.0)
                logger.warning(
                    "CoinSwitch Futures 429 on %s (%d/%d); backing off %.2fs",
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
                last_error = DataProviderError(f"HTTP {response.status_code} on {path}: {response.text[:200]}")
                if attempt + 1 < self._max_retries:
                    time.sleep(wait)
                    continue
                raise last_error

            if response.status_code >= 400:
                raise DataProviderError(f"HTTP {response.status_code} on {path}: {response.text[:200]}")

            payload = response.json()
            if not isinstance(payload, dict):
                raise DataProviderError(f"Unexpected non-object JSON payload from {path}")
            return payload

        raise DataProviderError(f"CoinSwitch Futures request failed after {self._max_retries} attempts: {last_error}")

    @staticmethod
    def _backoff_seconds(attempt: int, base: float = 0.75, cap: float = 60.0) -> float:
        raw = min(cap, base * (2**attempt))
        jitter = raw * random.uniform(-0.25, 0.25)
        return max(0.05, raw + jitter)

    # -----------------------------------------------------------------------
    # Connectivity, Time Sync & Key Validation
    # -----------------------------------------------------------------------

    def sync_server_time(self) -> int:
        local_before = int(time.time() * 1000)
        payload = self._request_json("GET", "/trade/api/v2/time", signed=False)
        server_ms = int(payload.get("serverTime") or payload.get("data", {}).get("serverTime") or local_before)
        local_after = int(time.time() * 1000)
        self._clock_offset_ms = server_ms - ((local_before + local_after) // 2)
        return self._clock_offset_ms

    def ping(self) -> bool:
        try:
            return bool(self._request_json("GET", "/trade/api/v2/ping", signed=False))
        except DataProviderError:
            return False

    def validate_keys(self) -> bool:
        payload = self._request_json("GET", "/trade/api/v2/validate/keys", signed=True)
        return "valid" in str(payload.get("message", "")).lower() or bool(payload.get("data"))

    # -----------------------------------------------------------------------
    # Futures v2 Read-Only Market Data Endpoints (EXCHANGE_2)
    # -----------------------------------------------------------------------

    def get_trade_rules(
        self,
        exchange: str = "EXCHANGE_2",
        symbol: str | None = None,
    ) -> dict[str, SymbolTradeRules]:
        params: dict[str, Any] = {"exchange": exchange.upper()}
        if symbol:
            params["symbol"] = normalize_futures_symbol(symbol)
        payload = self._request_json("GET", "/trade/api/v2/futures/instrument_info", params=params, signed=True)
        data = payload.get("data", {})
        items = data.values() if isinstance(data, dict) else (data if isinstance(data, list) else [])

        rules: dict[str, SymbolTradeRules] = {}
        for raw in items:
            if not isinstance(raw, dict):
                continue
            sym_raw = str(raw.get("symbol", "")).upper()
            if not sym_raw.endswith("USDT"):
                continue
            min_notional = float(raw.get("min_notional_value") or raw.get("min_order_value") or 5.0)
            min_qty = float(raw.get("min_base_quantity") or raw.get("min_quantity") or 0.001)
            step = float(raw.get("quantity_step_size") or raw.get("step_size") or min_qty)
            tick = float(raw.get("price_tick_size") or raw.get("tick_size") or 0.01)
            maker = _norm_fee(raw.get("maker_fee"), self._default_maker_fee)
            taker = _norm_fee(raw.get("taker_fee"), self._default_taker_fee)
            rules[sym_raw] = SymbolTradeRules(
                symbol=sym_raw,
                exchange=exchange.upper(),
                min_notional_usdt=max(min_notional, 1.0),
                max_notional_usdt=float(raw["max_notional_value"]) if raw.get("max_notional_value") else None,
                min_qty=max(min_qty, 1e-8),
                step_size=max(step, 1e-8),
                tick_size=max(tick, 1e-8),
                base_precision=int(raw.get("quantity_precision", 4)),
                quote_precision=int(raw.get("price_precision", 4)),
                min_leverage=max(1.0, float(raw.get("min_leverage", 1.0))),
                max_leverage=max(1.0, float(raw.get("max_leverage", 20.0))),
                maker_fee_pct=maker,
                taker_fee_pct=taker,
                maintenance_margin_rate=float(raw.get("maint_margin_rate", 0.005)),
                active=str(raw.get("status", "ACTIVE")).upper() != "INACTIVE",
            )
        return rules

    def get_supported_pairs(self, exchange: str = "EXCHANGE_2") -> list[str]:
        rules = self.get_trade_rules(exchange=exchange)
        return sorted(sym for sym, rule in rules.items() if rule.active)

    def get_trading_fee(self, exchange: str = "EXCHANGE_2") -> FeeSchedule | None:
        return FeeSchedule(
            exchange=exchange.upper(),
            source=self.provider_name,
            maker_fee_pct=self._default_maker_fee,
            taker_fee_pct=self._default_taker_fee,
        )

    def _parse_futures_ticker(self, symbol: str, raw: dict[str, Any], exchange: str) -> MarketPrice:
        ts_raw = raw.get("timestamp") or raw.get("at") or raw.get("E")
        data_ts = (
            validate_market_timestamp(epoch_ms_to_utc(ts_raw), max_age_seconds=self._max_data_age_seconds)
            if ts_raw is not None
            else datetime.now(UTC)
        )
        last_raw = raw.get("last_price") or raw.get("lastPrice") or raw.get("c")
        if last_raw is None:
            raise DataProviderError(f"CoinSwitch Futures ticker missing last_price for {symbol}")
        last_price = float(last_raw)
        mark_raw = raw.get("mark_price") or raw.get("p")
        index_raw = raw.get("index_price") or raw.get("i")
        bid_raw = raw.get("bid_price") or raw.get("bidPrice") or raw.get("b")
        ask_raw = raw.get("ask_price") or raw.get("askPrice") or raw.get("a")
        open_raw = (
            raw.get("open_price") or raw.get("openPrice") or raw.get("open") or raw.get("open_24h") or raw.get("o")
        )
        high_raw = raw.get("high_price") or raw.get("highPrice") or raw.get("high") or raw.get("h")
        low_raw = raw.get("low_price") or raw.get("lowPrice") or raw.get("low") or raw.get("l")
        base_vol = float(
            raw.get("base_volume")
            or raw.get("baseVolume")
            or raw.get("volume")
            or raw.get("volume_24h")
            or raw.get("volume24h")
            or raw.get("vol")
            or raw.get("bv")
            or raw.get("v")
            or 0.0
        )
        quote_vol = float(
            raw.get("quote_volume")
            or raw.get("quoteVolume")
            or raw.get("quote_volume_24h")
            or raw.get("quoteVolume24h")
            or raw.get("turnover")
            or raw.get("turnover_24h")
            or raw.get("volume_usdt")
            or raw.get("qv")
            or raw.get("q")
            or (base_vol * last_price)
        )
        pct_raw: Any = None
        for pct_key in (
            "percentage_change",
            "percentageChange",
            "price_change_percent",
            "priceChangePercent",
            "change_24h",
            "change_percentage",
            "pct_change",
            "P",
        ):
            if raw.get(pct_key) is not None and raw.get(pct_key) != "":
                pct_raw = raw.get(pct_key)
                break
        if pct_raw is None and open_raw is not None:
            open_val = float(open_raw)
            if open_val > 0:
                pct_raw = round(((last_price - open_val) / open_val) * 100.0, 4)

        if (quote_vol <= 0.0 or pct_raw is None) and not getattr(self, "_logged_missing_vol_keys", False):
            self._logged_missing_vol_keys = True
            logger.info(
                "CoinSwitch Futures ticker for %s missing volume/pct fields; observed keys=%s",
                symbol,
                sorted(raw.keys()),
            )

        funding_raw = raw.get("funding_rate") if raw.get("funding_rate") is not None else raw.get("r")
        next_fund_raw = raw.get("next_funding_timestamp") or raw.get("T")
        oi_usdt_raw = raw.get("open_interest_value") or raw.get("oiv")

        return MarketPrice(
            symbol=normalize_futures_symbol(str(raw.get("symbol") or raw.get("s") or symbol)),
            exchange=exchange.upper(),
            source=self.provider_name,
            is_fallback=False,
            last_price=last_price,
            mark_price=float(mark_raw) if mark_raw else None,
            index_price=float(index_raw) if index_raw else None,
            bid_price=float(bid_raw) if bid_raw and float(bid_raw) > 0 else None,
            ask_price=float(ask_raw) if ask_raw and float(ask_raw) > 0 else None,
            open_24h=float(open_raw) if open_raw and float(open_raw) > 0 else None,
            high_24h=float(high_raw) if high_raw and float(high_raw) > 0 else None,
            low_24h=float(low_raw) if low_raw and float(low_raw) > 0 else None,
            base_volume_24h=base_vol,
            quote_volume_24h_usdt=quote_vol,
            pct_change_24h=float(pct_raw) if pct_raw is not None else None,
            funding_rate_8h=float(funding_raw) if funding_raw is not None else None,
            next_funding_time=epoch_ms_to_utc(next_fund_raw) if next_fund_raw else None,
            open_interest_usdt=float(oi_usdt_raw) if oi_usdt_raw is not None else None,
            data_timestamp=data_ts,
        )

    def get_ticker(self, symbol: str, exchange: str = "EXCHANGE_2") -> MarketPrice:
        sym = normalize_futures_symbol(symbol)
        payload = self._request_json(
            "GET",
            "/trade/api/v2/futures/ticker",
            params={"exchange": exchange.upper(), "symbol": sym},
            signed=True,
        )
        data = payload.get("data", {})
        raw = (
            data.get(sym)
            or data.get(sym.lower())
            or (data if "last_price" in data or "c" in data else next(iter(data.values()), None))
        )
        if not isinstance(raw, dict):
            raise DataProviderError(f"CoinSwitch Futures ticker missing '{sym}' on {exchange}.")
        return self._parse_futures_ticker(sym, raw, exchange)

    def get_all_tickers(self, exchange: str = "EXCHANGE_2") -> dict[str, MarketPrice]:
        ex = exchange.upper()
        payload: dict[str, Any] | None = None
        last_err: DataProviderError | None = None

        for path in ("/trade/api/v2/futures/all-pairs/ticker", "/trade/api/v2/futures/all_pairs/ticker"):
            try:
                payload = self._request_json("GET", path, params={"exchange": ex}, signed=True)
                break
            except DataProviderError as exc:
                last_err = exc
                if "HTTP 404" not in str(exc):
                    raise

        tickers: dict[str, MarketPrice] = {}
        if payload is not None:
            data = payload.get("data", {})
            items = data.items() if isinstance(data, dict) else []
            for sym, raw in items:
                if not isinstance(raw, dict):
                    continue
                try:
                    parsed = self._parse_futures_ticker(str(sym), raw, ex)
                    tickers[parsed.symbol] = parsed
                except (DataProviderError, ValueError, KeyError, TypeError) as exc:
                    logger.warning("Skipping invalid CoinSwitch Futures ticker for %s: %s", sym, exc)
            if tickers:
                return tickers

        # If CoinSwitch all-pairs bulk route is unavailable (404), query per-symbol futures tickers
        try:
            supported = self.get_supported_pairs(exchange=ex)
        except DataProviderError as exc:
            if last_err is not None:
                raise last_err from exc
            return tickers

        for sym in supported[:25]:
            try:
                t = self.get_ticker(sym, exchange=ex)
                tickers[t.symbol] = t
            except DataProviderError as exc:
                logger.debug("Per-symbol CoinSwitch Futures ticker failed for %s: %s", sym, exc)

        if not tickers and last_err is not None:
            raise last_err
        return tickers

    def get_order_book(self, symbol: str, exchange: str = "EXCHANGE_2") -> OrderBookSnapshot | None:
        sym = normalize_futures_symbol(symbol)
        payload = self._request_json(
            "GET",
            "/trade/api/v2/futures/order_book",
            params={"exchange": exchange.upper(), "symbol": sym, "l2Orderbook": "true"},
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
            exchange=exchange.upper(),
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
        exchange: str = "EXCHANGE_2",
    ) -> list[Candle]:
        if timeframe not in FUTURES_INTERVAL_MINUTES:
            raise ValueError(f"Unsupported timeframe '{timeframe}'.")
        sym = normalize_futures_symbol(symbol)
        interval_min = FUTURES_INTERVAL_MINUTES[timeframe]
        end_dt = datetime.now(UTC)
        start_dt = end_dt - timedelta(minutes=interval_min * max(limit, 10))

        payload = self._request_json(
            "GET",
            "/trade/api/v2/futures/klines",
            params={
                "exchange": exchange.upper(),
                "symbol": sym,
                "interval": str(interval_min),
                "start_time": str(int(start_dt.timestamp() * 1000)),
                "end_time": str(int(end_dt.timestamp() * 1000)),
                "limit": str(limit),
            },
            signed=True,
        )
        raw_candles = payload.get("data", [])
        if isinstance(raw_candles, dict):
            raw_candles = raw_candles.get("candles") or raw_candles.get("klines") or raw_candles.get(sym) or []

        parsed: list[Candle] = []
        for item in raw_candles:
            try:
                if isinstance(item, dict):
                    ts_val = item.get("start_time") or item.get("open_time") or item.get("t") or item.get("close_time")
                    if ts_val is None:
                        continue
                    o = float(item["o"] if "o" in item else item["open"])
                    h = float(item["h"] if "h" in item else item["high"])
                    low_val = float(item["l"] if "l" in item else item["low"])
                    c = float(item["c"] if "c" in item else item["close"])
                    raw_v = item.get("volume") if item.get("volume") is not None else item.get("v", 0.0)
                    v = float(raw_v if raw_v is not None else 0.0)
                    qv_raw = item.get("quote_volume") or item.get("qv")
                    qv = float(qv_raw) if qv_raw is not None else (v * c)
                elif isinstance(item, (list, tuple)) and len(item) >= 6:
                    ts_val, o, h, low_val, c, v = (
                        item[0],
                        float(item[1]),
                        float(item[2]),
                        float(item[3]),
                        float(item[4]),
                        float(item[5]),
                    )
                    qv = float(item[7]) if len(item) >= 8 and item[7] is not None else (v * c)
                else:
                    continue
                parsed.append(
                    Candle(
                        symbol=sym,
                        exchange=exchange.upper(),
                        source=self.provider_name,
                        timeframe=timeframe,
                        open_time=epoch_ms_to_utc(ts_val),
                        open=o,
                        high=max(h, o, c),
                        low=min(low_val, o, c),
                        close=c,
                        volume=v,
                        quote_volume_usdt=round(qv, 2),
                    )
                )
            except (KeyError, ValueError, TypeError) as exc:
                logger.warning("Skipping malformed CoinSwitch Futures candle for %s: %s", sym, exc)

        parsed.sort(key=lambda candle: candle.open_time)
        return parsed[-limit:]


def _norm_fee(raw: Any, default: float) -> float:
    if raw is None:
        return default
    val = float(raw)
    return val / 100.0 if val >= 0.005 else val
