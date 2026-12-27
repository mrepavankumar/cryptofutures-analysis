"""Unit tests for CoinSwitch PRO Spot v2 read-only client, fallback provider, and MarketDataRouter."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

from core.data_providers.base import (
    DataProviderError,
    ProviderAuthError,
    ProviderRateLimitError,
    StaleDataError,
    validate_market_timestamp,
)
from core.data_providers.coinswitch_spot import CoinSwitchSpotClient, build_signed_request
from core.data_providers.fallback_market import PublicSpotFallbackProvider
from core.data_providers.market_router import MarketDataRouter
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
        path="/trade/api/v2/24hr/ticker",
        api_key=pub_hex,
        secret_key_hex=priv_hex,
        params={"exchange": "coinswitchx,c2c1", "symbol": "BTC/INR"},
        epoch_ms=epoch,
    )

    assert headers["X-AUTH-APIKEY"] == pub_hex
    assert headers["X-AUTH-EPOCH"] == str(epoch)
    assert decoded_path == "/trade/api/v2/24hr/ticker?exchange=coinswitchx,c2c1&symbol=BTC/INR"

    expected_msg = f"GET{decoded_path}{epoch}".encode()
    # Cryptographically verifies signature matches official CoinSwitch signed_message format
    pub_key.verify(bytes.fromhex(headers["X-AUTH-SIGNATURE"]), expected_msg)


def test_coinswitch_client_is_strictly_read_only() -> None:
    pub_hex, priv_hex, _ = _generate_test_ed25519_hex()
    client = CoinSwitchSpotClient(api_key=pub_hex, secret_key=priv_hex)

    # Ensure no live execution methods exist anywhere on the client
    for forbidden in ("create_order", "place_order", "cancel_order", "submit_order"):
        assert not hasattr(client, forbidden)

    with pytest.raises(DataProviderError, match="Read-only safety violation"):
        client._request_json("POST", "/trade/api/v2/order")


def test_timestamp_validator_rejects_stale_and_future_quotes() -> None:
    now = datetime(2026, 12, 27, 15, 0, 0, tzinfo=UTC)
    assert validate_market_timestamp(now - timedelta(seconds=30), max_age_seconds=600, now=now) == (
        now - timedelta(seconds=30)
    )

    with pytest.raises(StaleDataError, match="stale"):
        validate_market_timestamp(now - timedelta(seconds=900), max_age_seconds=600, now=now)

    with pytest.raises(StaleDataError, match="future"):
        validate_market_timestamp(now + timedelta(seconds=300), max_age_seconds=600, now=now)


def test_coinswitch_endpoints_and_clock_sync() -> None:
    pub_hex, priv_hex, _ = _generate_test_ed25519_hex()
    now_ms = int(time.time() * 1000)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/trade/api/v2/time":
            return httpx.Response(200, json={"serverTime": now_ms + 2500})
        if path == "/trade/api/v2/coins":
            return httpx.Response(200, json={"data": {"coinswitchx": ["BTC/INR", "ETH/INR"]}})
        if path == "/trade/api/v2/tradeInfo":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "coinswitchx": {
                            "BTC/INR": {
                                "quote": {"min": "150", "max": "2500000"},
                                "precision": {"base": 6, "quote": 2},
                            }
                        }
                    }
                },
            )
        if path == "/trade/api/v2/tradingFee":
            return httpx.Response(
                200,
                json={"data": {"coinswitchx": {"maker_fee": "0.1", "taker_fee": "0.2"}}},
            )
        if path == "/trade/api/v2/24hr/ticker":
            assert "X-AUTH-SIGNATURE" in request.headers
            return httpx.Response(
                200,
                json={
                    "data": {
                        "BTC/INR": {
                            "symbol": "BTC/INR",
                            "openPrice": "8100000",
                            "lowPrice": "8050000",
                            "highPrice": "8300000",
                            "lastPrice": "8250000",
                            "baseVolume": "12.5",
                            "quoteVolume": "103125000",
                            "percentageChange": "1.85",
                            "bidPrice": "8249000",
                            "askPrice": "8251000",
                            "at": now_ms,
                        }
                    }
                },
            )
        if path == "/trade/api/v2/depth":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "symbol": "BTC/INR",
                        "timestamp": now_ms,
                        "bids": [["8249000", "0.5"]],
                        "asks": [["8251000", "0.4"]],
                    }
                },
            )
        if path == "/trade/api/v2/candles":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "start_time": now_ms - 3600_000,
                            "o": "8200000",
                            "h": "8260000",
                            "l": "8190000",
                            "c": "8250000",
                            "volume": "4.2",
                        }
                    ]
                },
            )
        return httpx.Response(404, json={"message": "not found"})

    client = CoinSwitchSpotClient(
        api_key=pub_hex,
        secret_key=priv_hex,
        min_request_interval_seconds=0.0,
        transport=httpx.MockTransport(handler),
    )

    offset = client.sync_server_time()
    assert abs(offset - 2500) < 1000

    pairs = client.get_supported_pairs("coinswitchx")
    assert pairs == ["BTC/INR", "ETH/INR"]

    rules = client.get_trade_rules("coinswitchx", "BTC/INR")
    assert rules["BTC/INR"].min_order_quote == 150.0
    assert rules["BTC/INR"].base_precision == 6

    fee = client.get_trading_fee("coinswitchx")
    assert fee is not None
    assert pytest.approx(fee.maker_fee_pct, rel=1e-4) == 0.001
    assert pytest.approx(fee.taker_fee_pct, rel=1e-4) == 0.002

    ticker = client.get_ticker("BTC/INR", "coinswitchx")
    assert ticker.is_fallback is False
    assert ticker.last_price == 8250000.0

    book = client.get_order_book("BTC/INR", "coinswitchx")
    assert book is not None
    assert book.best_bid == 8249000.0
    assert book.best_ask == 8251000.0
    assert book.spread_bps is not None and book.spread_bps > 0

    candles = client.get_candles("BTC/INR", "1h", limit=10, exchange="coinswitchx")
    assert len(candles) == 1
    assert candles[0].close == 8250000.0


def test_coinswitch_retry_on_429_and_5xx_and_fail_fast_on_401(monkeypatch: pytest.MonkeyPatch) -> None:
    pub_hex, priv_hex, _ = _generate_test_ed25519_hex()
    monkeypatch.setattr("time.sleep", lambda _: None)

    attempts = {"count": 0}

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, json={"message": "Too many requests"})
        if attempts["count"] == 2:
            return httpx.Response(503, json={"message": "Service unavailable"})
        return httpx.Response(200, json={"data": {"coinswitchx": ["BTC/INR"]}})

    client = CoinSwitchSpotClient(
        api_key=pub_hex,
        secret_key=priv_hex,
        max_retries=4,
        min_request_interval_seconds=0.0,
        transport=httpx.MockTransport(flaky_handler),
    )
    assert client.get_supported_pairs("coinswitchx") == ["BTC/INR"]
    assert attempts["count"] == 3

    # Exhausted 429 raises ProviderRateLimitError
    rate_limited = CoinSwitchSpotClient(
        api_key=pub_hex,
        secret_key=priv_hex,
        max_retries=2,
        min_request_interval_seconds=0.0,
        transport=httpx.MockTransport(lambda req: httpx.Response(429, json={"message": "limit"})),
    )
    with pytest.raises(ProviderRateLimitError):
        rate_limited.get_supported_pairs("coinswitchx")

    # 401 fails fast without retrying
    auth_calls = {"n": 0}

    def auth_fail(req: httpx.Request) -> httpx.Response:
        auth_calls["n"] += 1
        return httpx.Response(401, json={"message": "Invalid Access"})

    bad_auth = CoinSwitchSpotClient(
        api_key=pub_hex,
        secret_key=priv_hex,
        max_retries=4,
        min_request_interval_seconds=0.0,
        transport=httpx.MockTransport(auth_fail),
    )
    with pytest.raises(ProviderAuthError):
        bad_auth.validate_keys()
    assert auth_calls["n"] == 1


def test_fallback_provider_and_market_router_with_sqlite_persistence(tmp_path: Path) -> None:
    now_ms = int(time.time() * 1000)

    def fallback_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "open.er-api.com" in url:
            return httpx.Response(200, json={"rates": {"INR": 85.0}})
        if "/api/v3/ticker/24hr" in url:
            return httpx.Response(
                200,
                json={
                    "symbol": "ETHUSDT",
                    "openPrice": "3000.0",
                    "highPrice": "3150.0",
                    "lowPrice": "2950.0",
                    "lastPrice": "3100.0",
                    "bidPrice": "3099.5",
                    "askPrice": "3100.5",
                    "volume": "15000.0",
                    "quoteVolume": "46500000.0",
                    "priceChangePercent": "3.33",
                    "closeTime": now_ms,
                },
            )
        if "/api/v3/klines" in url:
            return httpx.Response(
                200,
                content=json.dumps(
                    [
                        [now_ms - 7200_000, "3000", "3060", "2980", "3050", "500.0"],
                        [now_ms - 3600_000, "3050", "3120", "3040", "3100", "620.0"],
                    ]
                ),
            )
        if "/api/v3/depth" in url:
            return httpx.Response(
                200,
                json={"bids": [["3099.0", "10.0"]], "asks": [["3101.0", "8.0"]]},
            )
        return httpx.Response(404)

    pub_hex, priv_hex, _ = _generate_test_ed25519_hex()
    broken_primary = CoinSwitchSpotClient(
        api_key=pub_hex,
        secret_key=priv_hex,
        max_retries=1,
        min_request_interval_seconds=0.0,
        transport=httpx.MockTransport(lambda req: httpx.Response(503, json={"message": "down"})),
    )
    fallback = PublicSpotFallbackProvider(transport=httpx.MockTransport(fallback_handler))

    db = DatabaseManager(tmp_path / "router.db")
    db.initialize()
    repo = TradingRepository(db)

    router = MarketDataRouter(primary=broken_primary, fallback=fallback, repo=repo)
    ticker = router.get_ticker("ETH/INR", persist=True)

    assert ticker.is_fallback is True
    assert ticker.source == "binance_public_fx_inr"
    assert ticker.last_price == pytest.approx(3100.0 * 85.0, rel=1e-4)
    assert router.status.is_fallback is True

    stored = repo.get_latest_market_price("ETH/INR")
    assert stored is not None
    assert stored.is_fallback is True

    candles = router.get_candles("ETH/INR", timeframe="1h", limit=10, persist=True)
    assert len(candles) == 2
    assert len(repo.get_candles("ETH/INR", "1h", limit=10)) == 2
