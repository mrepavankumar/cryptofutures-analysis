"""Unit tests for CoinSwitch Futures v2 read-only client, Binance USDT-M fallback, router, and >$45M scanner."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

from core.config_loader import load_config
from core.data_providers.base import (
    DataProviderError,
    ProviderAuthError,
    ProviderRateLimitError,
    StaleDataError,
    normalize_futures_symbol,
    validate_market_timestamp,
)
from core.data_providers.coinswitch_futures import CoinSwitchFuturesClient, build_signed_request
from core.data_providers.fallback_market import BinanceFuturesFallbackProvider
from core.data_providers.market_router import MarketDataRouter
from core.data_providers.universe_scanner import is_excluded_symbol, scan_liquid_futures_universe
from database.connection import DatabaseManager
from database.repositories import TradingRepository


def _generate_test_ed25519_hex() -> tuple[str, str, ed25519.Ed25519PublicKey]:
    priv = ed25519.Ed25519PrivateKey.generate()
    pub = priv.public_key()
    priv_hex = priv.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()).hex()
    pub_hex = pub.public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
    return pub_hex, priv_hex, pub


def test_ed25519_signature_matches_official_spec_and_verifies() -> None:
    pub_hex, priv_hex, pub_key = _generate_test_ed25519_hex()
    epoch = 1719905777483
    headers, decoded_path = build_signed_request(
        method="GET",
        path="/trade/api/v2/futures/ticker",
        api_key=pub_hex,
        secret_key_hex=priv_hex,
        params={"exchange": "EXCHANGE_2", "symbol": "BTCUSDT"},
        epoch_ms=epoch,
    )
    assert headers["X-AUTH-APIKEY"] == pub_hex
    assert headers["X-AUTH-EPOCH"] == str(epoch)
    assert decoded_path == "/trade/api/v2/futures/ticker?exchange=EXCHANGE_2&symbol=BTCUSDT"
    pub_key.verify(bytes.fromhex(headers["X-AUTH-SIGNATURE"]), f"GET{decoded_path}{epoch}".encode())


def test_coinswitch_futures_client_is_strictly_read_only() -> None:
    pub_hex, priv_hex, _ = _generate_test_ed25519_hex()
    client = CoinSwitchFuturesClient(api_key=pub_hex, secret_key=priv_hex)
    for forbidden in ("place_order", "create_order", "cancel_order", "update_leverage", "add_margin"):
        assert not hasattr(client, forbidden)

    with pytest.raises(DataProviderError, match="Read-only safety violation"):
        client._request_json("POST", "/trade/api/v2/futures/order")


def test_symbol_normalization_and_timestamp_validation() -> None:
    assert normalize_futures_symbol("btc/usdt") == "BTCUSDT"
    assert normalize_futures_symbol("eth-usdt") == "ETHUSDT"
    with pytest.raises(ValueError, match="must end with 'USDT'"):
        normalize_futures_symbol("BTC/INR")

    now = datetime(2026, 12, 27, 15, 0, 0, tzinfo=UTC)
    assert validate_market_timestamp(now - timedelta(seconds=30), max_age_seconds=600, now=now) == (
        now - timedelta(seconds=30)
    )
    with pytest.raises(StaleDataError, match="stale"):
        validate_market_timestamp(now - timedelta(seconds=900), max_age_seconds=600, now=now)
    with pytest.raises(StaleDataError, match="future"):
        validate_market_timestamp(now + timedelta(seconds=300), max_age_seconds=600, now=now)


def test_coinswitch_futures_endpoints_and_clock_sync() -> None:
    pub_hex, priv_hex, _ = _generate_test_ed25519_hex()
    now_ms = int(time.time() * 1000)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/trade/api/v2/time":
            return httpx.Response(200, json={"serverTime": now_ms + 1500})
        if path == "/trade/api/v2/futures/instrument_info":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "BTCUSDT": {
                            "symbol": "BTCUSDT",
                            "min_notional_value": "5",
                            "min_base_quantity": "0.001",
                            "quantity_step_size": "0.001",
                            "price_tick_size": "0.1",
                            "min_leverage": "1",
                            "max_leverage": "50",
                            "maker_fee": "0.02",
                            "taker_fee": "0.05",
                            "status": "ACTIVE",
                        }
                    }
                },
            )
        if path == "/trade/api/v2/futures/ticker":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "BTCUSDT": {
                            "symbol": "BTCUSDT",
                            "last_price": "95000.0",
                            "mark_price": "95010.0",
                            "index_price": "95005.0",
                            "bid_price": "94999.0",
                            "ask_price": "95001.0",
                            "base_volume": "15000",
                            "quote_volume": "1425000000",
                            "percentage_change": "2.4",
                            "funding_rate": "0.00012",
                            "next_funding_timestamp": now_ms + 3600_000,
                            "open_interest_value": "4100000000",
                            "timestamp": now_ms,
                        }
                    }
                },
            )
        if path == "/trade/api/v2/futures/order_book":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "symbol": "BTCUSDT",
                        "timestamp": now_ms,
                        "bids": [["94999.0", "2.0"]],
                        "asks": [["95001.0", "1.5"]],
                    }
                },
            )
        if path == "/trade/api/v2/futures/klines":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "start_time": now_ms - 14400_000,
                            "o": "94500",
                            "h": "95200",
                            "l": "94300",
                            "c": "95000",
                            "volume": "500",
                            "quote_volume": "47500000",
                        }
                    ]
                },
            )
        return httpx.Response(404)

    client = CoinSwitchFuturesClient(
        api_key=pub_hex,
        secret_key=priv_hex,
        min_request_interval_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )

    assert abs(client.sync_server_time() - 1500) < 1000
    assert client.get_supported_pairs("EXCHANGE_2") == ["BTCUSDT"]

    rules = client.get_trade_rules("EXCHANGE_2", "BTCUSDT")
    assert rules["BTCUSDT"].min_notional_usdt == 5.0
    assert rules["BTCUSDT"].maker_fee_pct == pytest.approx(0.0002, rel=1e-4)
    assert rules["BTCUSDT"].taker_fee_pct == pytest.approx(0.0005, rel=1e-4)

    ticker = client.get_ticker("BTCUSDT", "EXCHANGE_2")
    assert ticker.is_fallback is False
    assert ticker.last_price == 95000.0
    assert ticker.funding_rate_8h == 0.00012
    assert ticker.quote_volume_24h_usdt == 1_425_000_000.0

    book = client.get_order_book("BTCUSDT", "EXCHANGE_2")
    assert book is not None and book.best_bid == 94999.0 and book.best_ask == 95001.0

    candles = client.get_candles("BTCUSDT", "4h", limit=10, exchange="EXCHANGE_2")
    assert len(candles) == 1 and candles[0].quote_volume_usdt == 47_500_000.0


def test_coinswitch_retry_on_429_and_fail_fast_on_401(monkeypatch: pytest.MonkeyPatch) -> None:
    pub_hex, priv_hex, _ = _generate_test_ed25519_hex()
    monkeypatch.setattr("time.sleep", lambda _: None)

    calls = {"n": 0}

    def flaky(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"message": "Too many requests"})
        return httpx.Response(200, json={"data": {}})

    client = CoinSwitchFuturesClient(
        api_key=pub_hex,
        secret_key=priv_hex,
        max_retries=3,
        min_request_interval_seconds=0.0,
        transport=httpx.MockTransport(flaky),
    )
    assert client.get_supported_pairs() == []
    assert calls["n"] == 2

    always_429 = CoinSwitchFuturesClient(
        api_key=pub_hex,
        secret_key=priv_hex,
        max_retries=2,
        min_request_interval_seconds=0.0,
        transport=httpx.MockTransport(lambda req: httpx.Response(429)),
    )
    with pytest.raises(ProviderRateLimitError):
        always_429.get_supported_pairs()

    bad_401 = CoinSwitchFuturesClient(
        api_key=pub_hex,
        secret_key=priv_hex,
        max_retries=4,
        min_request_interval_seconds=0.0,
        transport=httpx.MockTransport(lambda req: httpx.Response(401)),
    )
    with pytest.raises(ProviderAuthError):
        bad_401.validate_keys()


def test_binance_futures_fallback_and_45m_dual_liquidity_scanner(tmp_path: Path) -> None:
    now_ms = int(time.time() * 1000)

    # Universe test matrix:
    # - BTCUSDT, ETHUSDT: Core, 24h=$1B, 7d avg=$900M -> PASS
    # - DOGEUSDT, 1000PEPEUSDT, USDCUSDT: High volume, but excluded memes/1000*/stables -> EXCLUDED
    # - PUMPCOINUSDT: 24h=$80M, 7d avg=$20M (1-day pump spike!) -> REJECTED by 7d avg gate!
    # - NEARUSDT, INJUSDT: Non-meme, 24h=$70M/$60M, 7d avg=$65M/$55M -> PASS as dynamic additions!
    ticker_rows = [
        {
            "symbol": "BTCUSDT",
            "lastPrice": "95000",
            "quoteVolume": "1500000000",
            "volume": "15789",
            "priceChangePercent": "2.1",
            "closeTime": now_ms,
        },
        {
            "symbol": "ETHUSDT",
            "lastPrice": "3400",
            "quoteVolume": "900000000",
            "volume": "264705",
            "priceChangePercent": "1.8",
            "closeTime": now_ms,
        },
        {
            "symbol": "DOGEUSDT",
            "lastPrice": "0.35",
            "quoteVolume": "800000000",
            "volume": "2280000000",
            "priceChangePercent": "5.0",
            "closeTime": now_ms,
        },
        {
            "symbol": "1000PEPEUSDT",
            "lastPrice": "0.02",
            "quoteVolume": "600000000",
            "volume": "30000000000",
            "priceChangePercent": "9.0",
            "closeTime": now_ms,
        },
        {
            "symbol": "USDCUSDT",
            "lastPrice": "1.0",
            "quoteVolume": "300000000",
            "volume": "300000000",
            "priceChangePercent": "0.0",
            "closeTime": now_ms,
        },
        {
            "symbol": "PUMPCOINUSDT",
            "lastPrice": "2.5",
            "quoteVolume": "80000000",
            "volume": "32000000",
            "priceChangePercent": "40.0",
            "closeTime": now_ms,
        },
        {
            "symbol": "NEARUSDT",
            "lastPrice": "6.0",
            "quoteVolume": "70000000",
            "volume": "11666666",
            "priceChangePercent": "3.2",
            "closeTime": now_ms,
        },
        {
            "symbol": "INJUSDT",
            "lastPrice": "25.0",
            "quoteVolume": "60000000",
            "volume": "2400000",
            "priceChangePercent": "2.8",
            "closeTime": now_ms,
        },
        {
            "symbol": "THINUSDT",
            "lastPrice": "1.2",
            "quoteVolume": "12000000",
            "volume": "10000000",
            "priceChangePercent": "0.5",
            "closeTime": now_ms,
        },
    ]
    daily_avg_map = {
        "BTCUSDT": 1_200_000_000.0,
        "ETHUSDT": 850_000_000.0,
        "PUMPCOINUSDT": 20_000_000.0,  # fails 7d avg >= $45M!
        "NEARUSDT": 65_000_000.0,
        "INJUSDT": 55_000_000.0,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/fapi/v1/ticker/24hr" in url:
            sym = request.url.params.get("symbol")
            if sym:
                match = next((r for r in ticker_rows if r["symbol"] == sym), None)
                return httpx.Response(200, json=match) if match else httpx.Response(404)
            return httpx.Response(200, json=ticker_rows)
        if "/fapi/v1/premiumIndex" in url:
            return httpx.Response(
                200,
                json=[
                    {"symbol": r["symbol"], "markPrice": r["lastPrice"], "lastFundingRate": "0.0001"}
                    for r in ticker_rows
                ],
            )
        if "/fapi/v1/klines" in url:
            sym = request.url.params.get("symbol", "BTCUSDT")
            qv = daily_avg_map.get(sym, 10_000_000.0)
            bars = [
                [now_ms - (86400_000 * (7 - i)), "100", "105", "95", "102", str(qv / 102.0), 0, str(qv)]
                for i in range(7)
            ]
            return httpx.Response(200, content=json.dumps(bars))
        return httpx.Response(404)

    cfg = load_config()
    db = DatabaseManager(tmp_path / "scanner.db")
    db.initialize()
    repo = TradingRepository(db)

    fallback = BinanceFuturesFallbackProvider(transport=httpx.MockTransport(handler))
    router = MarketDataRouter(primary=None, fallback=fallback, repo=repo)

    # Confirm meme & 1000* exclusion helper directly
    excl_bases = {b.upper() for b in cfg.watchlist.exclusions.excluded_bases}
    excl_pref = tuple(p.upper() for p in cfg.watchlist.exclusions.excluded_prefixes)
    assert is_excluded_symbol("DOGEUSDT", excl_bases, excl_pref) is True
    assert is_excluded_symbol("1000PEPEUSDT", excl_bases, excl_pref) is True
    assert is_excluded_symbol("USDCUSDT", excl_bases, excl_pref) is True
    assert is_excluded_symbol("NEARUSDT", excl_bases, excl_pref) is False

    scan = scan_liquid_futures_universe(cfg, router)
    assert "BTCUSDT" in scan.active_symbols
    assert "ETHUSDT" in scan.active_symbols
    assert "NEARUSDT" in scan.active_symbols
    assert "INJUSDT" in scan.active_symbols
    # Excluded memes, stablecoins, thin pairs, and 1-day pump spikes must NEVER enter active_symbols
    for blocked in ("DOGEUSDT", "1000PEPEUSDT", "USDCUSDT", "PUMPCOINUSDT", "THINUSDT"):
        assert blocked not in scan.active_symbols
    assert scan.excluded_count >= 3
    assert scan.failed_liquidity_count >= 1
