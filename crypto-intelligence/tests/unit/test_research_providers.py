"""Unit tests for fundamental data adapter and news/sentiment provider."""

from __future__ import annotations

import httpx

from core.config_loader import WatchlistCoin
from core.data_providers.fundamentals import CompositeFundamentalProvider
from core.data_providers.news_sentiment import CompositeNewsProvider, classify_news_text
from core.models import VerificationStatus


def test_fundamental_provider_collects_verified_sources_and_flags_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "api.coingecko.com" in url:
            return httpx.Response(
                200,
                json={
                    "market_cap_rank": 15,
                    "categories": ["DeFi", "Lending"],
                    "market_data": {
                        "current_price": {"usd": 210.0},
                        "market_cap": {"usd": 3_150_000_000.0},
                        "fully_diluted_valuation": {"usd": 3_360_000_000.0},
                        "circulating_supply": 15_000_000.0,
                        "total_supply": 16_000_000.0,
                        "max_supply": 16_000_000.0,
                    },
                    "developer_data": {"commit_count_4_weeks": 42},
                },
            )
        if "api.llama.fi" in url:
            return httpx.Response(
                200,
                json={
                    "tvl": [
                        {"date": i, "totalLiquidityUSD": 10_000_000_000.0 + (i * 200_000_000.0)}
                        for i in range(10)
                    ]
                },
            )
        if "api.github.com/repos/aave/aave-v3-core" in url:
            return httpx.Response(
                200,
                json={
                    "stargazers_count": 1400,
                    "forks_count": 720,
                    "open_issues_count": 35,
                    "pushed_at": "2026-12-26T10:00:00Z",
                },
            )
        return httpx.Response(404)

    provider = CompositeFundamentalProvider(transport=httpx.MockTransport(handler))
    coin = WatchlistCoin(
        symbol="AAVE/INR",
        base="AAVE",
        quote="INR",
        sector="DeFi Lending",
        coingecko_id="aave",
        defillama_slug="aave",
        github_repo="aave/aave-v3-core",
    )
    snap = provider.fetch_fundamentals(coin)

    assert snap.coin == "AAVE"
    assert snap.market_cap_usd == 3_150_000_000.0
    assert snap.fdv_usd == 3_360_000_000.0
    assert snap.tvl_usd is not None and snap.tvl_usd > 10_000_000_000.0
    assert snap.tvl_change_7d_pct is not None and snap.tvl_change_7d_pct > 0
    assert snap.github_stars == 1400
    assert snap.github_commits_4w == 42
    # Must explicitly mark token unlock cliff tables unavailable rather than fabricating
    assert "token_unlock_schedule" in snap.unavailable_fields
    assert "DATA_UNAVAILABLE" in snap.token_unlock_status
    source_names = {s.source_name for s in snap.sources}
    assert source_names == {"CoinGecko API", "DefiLlama API", "GitHub Public API"}


def test_news_classifier_identifies_security_delisting_rumour_and_manipulation() -> None:
    coin, label, score, catalyst, verif, manip = classify_news_text(
        "Solana DeFi bridge reportedly drained in unconfirmed exploit rumor",
        "Sources say attackers drained funds.",
        ["BTC", "ETH", "SOL"],
    )
    assert coin == "SOL"
    assert label == "NEGATIVE"
    assert score < 0
    assert catalyst == "SECURITY_INCIDENT"
    assert verif == VerificationStatus.RUMOUR
    assert manip is False

    coin2, label2, score2, catalyst2, verif2, manip2 = classify_news_text(
        "Ethereum officially launches mainnet protocol upgrade following confirmed approval",
        "Major scaling upgrade is now live on mainnet.",
        ["BTC", "ETH", "SOL"],
    )
    assert coin2 == "ETH"
    assert label2 == "POSITIVE"
    assert score2 > 0
    assert catalyst2 == "PROTOCOL_UPGRADE"
    assert verif2 == VerificationStatus.CONFIRMED
    assert manip2 is False

    _, _, _, _, _, manip3 = classify_news_text(
        "Alert: Regulators investigate coordinated pump and dump and wash trading on thin altcoin",
        "",
        ["BTC"],
    )
    assert manip3 is True


def test_composite_news_provider_parses_rss_and_fear_greed() -> None:
    sample_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>Test Crypto Feed</title>
        <item>
          <title>Bitcoin institutional ETF inflows officially confirmed at record milestone</title>
          <link>https://example.com/btc-etf-inflows</link>
          <pubDate>Sun, 27 Dec 2026 10:00:00 GMT</pubDate>
          <description>Bitcoin sees positive inflows after regulatory clarity.</description>
        </item>
        <item>
          <title>Duplicate URL entry should be ignored</title>
          <link>https://example.com/btc-etf-inflows</link>
          <pubDate>Sun, 27 Dec 2026 10:05:00 GMT</pubDate>
        </item>
      </channel>
    </rss>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "alternative.me" in url:
            return httpx.Response(
                200,
                json={"data": [{"value": "62", "value_classification": "Greed", "timestamp": "1798365600"}]},
            )
        return httpx.Response(200, text=sample_rss)

    provider = CompositeNewsProvider(
        rss_feeds=[("TestFeed", "https://example.com/rss")],
        transport=httpx.MockTransport(handler),
    )
    items = provider.fetch_news(["BTC", "ETH"])
    assert len(items) == 1  # deduplicated URL
    assert items[0].coin == "BTC"
    assert items[0].source_name == "TestFeed"
    assert items[0].source_url == "https://example.com/btc-etf-inflows"
    assert items[0].published_at.year == 2026
    assert items[0].verification_status == VerificationStatus.CONFIRMED

    fg = provider.fetch_fear_greed()
    assert fg is not None
    assert fg.value == 62
    assert fg.classification == "Greed"
