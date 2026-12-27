"""Composite Crypto News & Macro Sentiment Provider (RSS Feeds + Fear & Greed + CryptoPanic).

Every item returned carries a verified `source_name`, `source_url`, and UTC `published_at`.
Classifies catalyst types, rumour vs confirmed status, and potential manipulation warnings.
"""

from __future__ import annotations

import hashlib
import logging
import re
from calendar import timegm
from datetime import UTC, datetime
from typing import Any

import feedparser
import httpx

from core.data_providers.base import FearGreedReading, NewsDataProvider
from core.models import NewsItem, VerificationStatus

logger = logging.getLogger("crypto_intelligence.news_provider")

DEFAULT_RSS_FEEDS: list[tuple[str, str]] = [
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("CoinTelegraph", "https://cointelegraph.com/rss"),
    ("Decrypt", "https://decrypt.co/feed"),
]

FEAR_GREED_URL = "https://api.alternative.me/fng/?limit=1"
CRYPTOPANIC_URL = "https://cryptopanic.com/api/v1/posts/"

COIN_ALIASES: dict[str, list[str]] = {
    "BTC": ["bitcoin", "btc"],
    "ETH": ["ethereum", "ether", "eth"],
    "SOL": ["solana", "sol"],
    "LINK": ["chainlink", "link"],
    "AAVE": ["aave"],
    "UNI": ["uniswap", "uni"],
    "ARB": ["arbitrum", "arb"],
    "AVAX": ["avalanche", "avax"],
    "ADA": ["cardano", "ada"],
    "XRP": ["ripple", "xrp"],
    "DOT": ["polkadot", "dot"],
    "RENDER": ["render network", "render token", "rndr"],
}

POSITIVE_KEYWORDS = {
    "approved",
    "adoption",
    "partnership",
    "upgrade",
    "mainnet",
    "launch",
    "listing",
    "inflows",
    "surges",
    "rally",
    "integration",
    "institutional",
    "milestone",
    "record",
}

NEGATIVE_KEYWORDS = {
    "hack",
    "hacked",
    "exploit",
    "drained",
    "breach",
    "vulnerability",
    "delist",
    "delisting",
    "lawsuit",
    "sec sues",
    "ban",
    "crackdown",
    "insolvent",
    "bankruptcy",
    "outflows",
    "plunge",
    "crash",
    "fraud",
    "scam",
    "rug pull",
    "sanction",
}

RUMOUR_KEYWORDS = {
    "rumor",
    "rumour",
    "reportedly",
    "unconfirmed",
    "allegedly",
    "sources say",
    "speculation",
    "could be",
    "may launch",
    "might",
}

CONFIRMED_KEYWORDS = {
    "officially",
    "confirmed",
    "announces",
    "announced",
    "goes live",
    "live on mainnet",
    "approved by",
    "releases",
    "published",
}

MANIPULATION_KEYWORDS = {
    "wash trading",
    "pump and dump",
    "spoofing",
    "market manipulation",
    "fake announcement",
    "whale manipulation",
    "coordinated pump",
}


def classify_news_text(
    headline: str,
    summary: str,
    monitored_coins: list[str],
) -> tuple[str | None, str, float, str, VerificationStatus, bool]:
    """Deterministically tag coin, sentiment, catalyst, verification, and manipulation flags."""
    combined = f"{headline} {summary}".lower()

    # 1. Coin attribution
    matched_coin: str | None = "MARKET"
    for ticker in monitored_coins:
        upper = ticker.upper()
        aliases = COIN_ALIASES.get(upper, [upper.lower()])
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", combined):
                matched_coin = upper
                break
        if matched_coin != "MARKET":
            break

    # 2. Catalyst classification (highest severity first)
    catalyst = "GENERAL"
    if any(k in combined for k in ("hack", "hacked", "exploit", "drained", "breach", "vulnerability", "rug pull")):
        catalyst = "SECURITY_INCIDENT"
    elif any(k in combined for k in ("delist", "delisting", "removed from exchange")):
        catalyst = "DELISTING"
    elif any(
        k in combined
        for k in ("sec ", "rbi", "sebi", "fiu", "regulatory", "regulation", "lawsuit", "etf", "tax", "ban")
    ):
        catalyst = "REGULATORY"
    elif any(k in combined for k in ("listing", "listed on", "adds trading pair")):
        catalyst = "LISTING"
    elif any(k in combined for k in ("upgrade", "mainnet", "hard fork", "eip-", "v4", "v3", "protocol update")):
        catalyst = "PROTOCOL_UPGRADE"
    elif any(k in combined for k in ("partnership", "collaborates", "integration", "integrates")):
        catalyst = "PARTNERSHIP"

    # 3. Sentiment score
    pos_hits = sum(1 for kw in POSITIVE_KEYWORDS if kw in combined)
    neg_hits = sum(1 for kw in NEGATIVE_KEYWORDS if kw in combined)
    if catalyst in ("SECURITY_INCIDENT", "DELISTING"):
        neg_hits += 2

    if pos_hits == 0 and neg_hits == 0:
        score = 0.0
        label = "NEUTRAL"
    else:
        raw = (pos_hits - neg_hits) / max(pos_hits + neg_hits, 1)
        score = round(max(-1.0, min(1.0, raw)), 3)
        if score >= 0.2:
            label = "POSITIVE"
        elif score <= -0.2:
            label = "NEGATIVE"
        else:
            label = "NEUTRAL"

    # 4. Rumour vs confirmed tagging
    if any(kw in combined for kw in RUMOUR_KEYWORDS):
        verification = VerificationStatus.RUMOUR
    elif any(kw in combined for kw in CONFIRMED_KEYWORDS):
        verification = VerificationStatus.CONFIRMED
    else:
        verification = VerificationStatus.UNVERIFIED

    # 5. Manipulation flag
    manipulation_flag = any(kw in combined for kw in MANIPULATION_KEYWORDS)

    return matched_coin, label, score, catalyst, verification, manipulation_flag


class CompositeNewsProvider(NewsDataProvider):
    """Fetches timestamped RSS feeds, optional CryptoPanic posts, and Fear & Greed index."""

    def __init__(
        self,
        rss_feeds: list[tuple[str, str]] | None = None,
        cryptopanic_api_key: str | None = None,
        timeout_seconds: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._rss_feeds = rss_feeds if rss_feeds is not None else DEFAULT_RSS_FEEDS
        self._cryptopanic_api_key = cryptopanic_api_key
        self._timeout = timeout_seconds
        self._transport = transport

    def fetch_news(self, coins: list[str], limit_per_feed: int = 15) -> list[NewsItem]:
        items: list[NewsItem] = []
        seen_urls: set[str] = set()
        now_utc = datetime.now(UTC)

        for source_name, feed_url in self._rss_feeds:
            try:
                with httpx.Client(timeout=self._timeout, transport=self._transport, follow_redirects=True) as client:
                    resp = client.get(feed_url, headers={"User-Agent": "crypto-intelligence-news-agent/1.0"})
                if resp.status_code >= 400:
                    logger.warning("RSS feed %s returned HTTP %d", source_name, resp.status_code)
                    continue
                parsed = feedparser.parse(resp.text)
                for entry in parsed.entries[:limit_per_feed]:
                    link = str(entry.get("link") or "").strip()
                    title = str(entry.get("title") or "").strip()
                    if not link or len(title) < 5 or link in seen_urls:
                        continue
                    seen_urls.add(link)

                    published_dt = _parse_feed_datetime(entry) or now_utc
                    summary_raw = str(entry.get("summary") or entry.get("description") or "")
                    clean_summary = re.sub(r"<[^>]+>", " ", summary_raw).strip()[:400]

                    coin, label, score, catalyst, verification, manip = classify_news_text(
                        title, clean_summary, coins
                    )
                    news_id = hashlib.sha256(link.encode("utf-8")).hexdigest()[:16]
                    items.append(
                        NewsItem(
                            news_id=f"news-{news_id}",
                            coin=coin,
                            headline=title,
                            source_name=source_name,
                            source_url=link,
                            published_at=published_dt,
                            fetched_at=now_utc,
                            sentiment_label=label,
                            sentiment_score=score,
                            catalyst_type=catalyst,
                            verification_status=verification,
                            manipulation_flag=manip,
                            summary=clean_summary,
                        )
                    )
            except Exception as exc:
                logger.warning("Failed fetching RSS feed '%s' (%s): %s", source_name, feed_url, exc)

        # Optional CryptoPanic enrichment if API key is provided
        if self._cryptopanic_api_key:
            items.extend(self._fetch_cryptopanic(coins, seen_urls, now_utc))

        items.sort(key=lambda item: item.published_at, reverse=True)
        return items

    def _fetch_cryptopanic(
        self,
        coins: list[str],
        seen_urls: set[str],
        now_utc: datetime,
    ) -> list[NewsItem]:
        results: list[NewsItem] = []
        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                resp = client.get(
                    CRYPTOPANIC_URL,
                    params={
                        "auth_token": self._cryptopanic_api_key,
                        "currencies": ",".join(c.upper() for c in coins[:10]),
                        "public": "true",
                    },
                )
            if resp.status_code >= 400:
                logger.warning("CryptoPanic API returned HTTP %d", resp.status_code)
                return results
            payload = resp.json()
            for post in payload.get("results", []):
                url = str(post.get("url") or "").strip()
                title = str(post.get("title") or "").strip()
                if not url or len(title) < 5 or url in seen_urls:
                    continue
                seen_urls.add(url)
                pub_raw = post.get("published_at")
                pub_dt = (
                    datetime.fromisoformat(str(pub_raw).replace("Z", "+00:00")).astimezone(UTC)
                    if pub_raw
                    else now_utc
                )
                src = str(post.get("source", {}).get("title") or "CryptoPanic")
                coin, label, score, catalyst, verification, manip = classify_news_text(title, "", coins)
                news_id = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
                results.append(
                    NewsItem(
                        news_id=f"cp-{news_id}",
                        coin=coin,
                        headline=title,
                        source_name=src,
                        source_url=url,
                        published_at=pub_dt,
                        fetched_at=now_utc,
                        sentiment_label=label,
                        sentiment_score=score,
                        catalyst_type=catalyst,
                        verification_status=verification,
                        manipulation_flag=manip,
                        summary="",
                    )
                )
        except Exception as exc:
            logger.warning("CryptoPanic fetch failed: %s", exc)
        return results

    def fetch_fear_greed(self) -> FearGreedReading | None:
        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                resp = client.get(FEAR_GREED_URL)
            if resp.status_code >= 400:
                logger.warning("Fear & Greed endpoint returned HTTP %d", resp.status_code)
                return None
            payload = resp.json()
            rows = payload.get("data", [])
            if not rows:
                return None
            first = rows[0]
            ts = datetime.fromtimestamp(int(first["timestamp"]), tz=UTC)
            return FearGreedReading(
                value=int(first["value"]),
                classification=str(first["value_classification"]),
                timestamp=ts,
            )
        except Exception as exc:
            logger.warning("Fear & Greed fetch failed: %s", exc)
            return None


def _parse_feed_datetime(entry: Any) -> datetime | None:
    for attr in ("published_parsed", "updated_parsed"):
        parsed_struct = entry.get(attr)
        if parsed_struct is not None:
            try:
                return datetime.fromtimestamp(timegm(parsed_struct), tz=UTC)
            except (TypeError, ValueError, OverflowError):
                continue
    return None
