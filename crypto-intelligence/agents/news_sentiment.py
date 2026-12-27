"""Agent 4: News & Sentiment Agent (Verified Source + Timestamp Catalysts & Risk Veto).

Responsibilities:
  - Monitor crypto news, protocol upgrades, listings/delistings, security incidents, and regulation
  - Monitor macro Fear & Greed sentiment where available
  - Distinguish confirmed catalysts from rumours and flag potential market manipulation
  - Enforce mandatory source URL + UTC timestamp on every item
  - Expose deterministic per-coin veto signals (e.g., confirmed exploit/delisting blocks LONG entries)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from agents.base import BaseAgent
from core.config_loader import PlatformConfig
from core.data_providers.base import FearGreedReading, NewsDataProvider
from core.data_providers.news_sentiment import CompositeNewsProvider
from core.llm_client import BaseLLMClient, build_llm_client
from core.models import AgentMessage, NewsItem, VerificationStatus
from database.repositories import TradingRepository


@dataclass
class CoinSentimentProfile:
    """Aggregated news & catalyst state for one coin or macro MARKET."""

    coin: str
    article_count: int
    avg_sentiment_score: float
    sentiment_label: str
    positive_catalysts: list[dict[str, str]] = field(default_factory=list)
    negative_catalysts: list[dict[str, str]] = field(default_factory=list)
    rumour_count: int = 0
    confirmed_count: int = 0
    manipulation_warnings: list[dict[str, str]] = field(default_factory=list)
    veto_long: bool = False
    veto_reason: str | None = None


@dataclass
class NewsSentimentReport:
    """Complete Agent 4 output covering macro sentiment and per-coin catalysts."""

    run_id: str
    as_of_utc: datetime
    fear_greed: FearGreedReading | None
    total_articles: int
    macro_sentiment_score: float
    macro_sentiment_label: str
    coin_profiles: dict[str, CoinSentimentProfile] = field(default_factory=dict)
    items: list[NewsItem] = field(default_factory=list)
    summary: str = ""


class NewsSentimentAgent(BaseAgent):
    """Agent 4: Collects timestamped news, separates rumours from confirmed catalysts, and flags vetoes."""

    agent_name: str = "NewsSentimentAgent"

    def __init__(
        self,
        config: PlatformConfig,
        repo: TradingRepository | None = None,
        provider: NewsDataProvider | None = None,
        llm_client: BaseLLMClient | None = None,
    ) -> None:
        super().__init__(config=config, repo=repo)
        self.provider = provider or CompositeNewsProvider(
            cryptopanic_api_key=config.credentials.cryptopanic_api_key,
            timeout_seconds=config.market_data.request_timeout_seconds,
        )
        self.llm = llm_client or build_llm_client(config)

    def analyze_news(
        self,
        run_id: str,
        coins: list[str] | None = None,
        items_override: list[NewsItem] | None = None,
        fear_greed_override: FearGreedReading | None = None,
    ) -> tuple[NewsSentimentReport, AgentMessage]:
        """Fetch/process verified news items, persist them, and compute per-coin catalyst profiles."""
        now_utc = datetime.now(UTC)
        monitored = coins if coins is not None else [c.base.upper() for c in self.config.watchlist.watchlist]

        raw_items = items_override if items_override is not None else self.provider.fetch_news(monitored)
        # Strictly filter out any item lacking source_url or published_at
        verified_items = [it for it in raw_items if it.source_url and it.published_at is not None]
        fear_greed = fear_greed_override if fear_greed_override is not None else self.provider.fetch_fear_greed()

        if self.repo is not None:
            for item in verified_items:
                self.repo.save_news_item(item)

        buckets: dict[str, list[NewsItem]] = {}
        for item in verified_items:
            key = (item.coin or "MARKET").upper()
            buckets.setdefault(key, []).append(item)

        coin_profiles: dict[str, CoinSentimentProfile] = {}
        for coin_key, coin_items in buckets.items():
            coin_profiles[coin_key] = self._build_profile(coin_key, coin_items)

        all_scores = [it.sentiment_score for it in verified_items]
        macro_score = round(sum(all_scores) / len(all_scores), 3) if all_scores else 0.0
        if fear_greed is not None:
            fg_norm = (fear_greed.value - 50.0) / 50.0
            macro_score = round((macro_score * 0.7) + (fg_norm * 0.3), 3)

        macro_label = "POSITIVE" if macro_score >= 0.18 else ("NEGATIVE" if macro_score <= -0.18 else "NEUTRAL")

        fg_txt = f"{fear_greed.value}/100 ({fear_greed.classification})" if fear_greed else "DATA_UNAVAILABLE"
        veto_coins = [c for c, prof in coin_profiles.items() if prof.veto_long]
        fallback_summary = (
            f"Analyzed {len(verified_items)} verified news items; macro sentiment is {macro_label} ({macro_score:+.2f}), "
            f"Fear & Greed: {fg_txt}. "
            f"Coins with severe negative catalyst/manipulation LONG veto: {', '.join(veto_coins) if veto_coins else 'None'}."
        )
        evidence: dict[str, Any] = {
            "total_articles": len(verified_items),
            "macro_sentiment_score": macro_score,
            "macro_sentiment_label": macro_label,
            "fear_greed": fear_greed.model_dump(mode="json") if fear_greed else "DATA_UNAVAILABLE",
            "vetoed_coins": veto_coins,
            "top_headlines": [
                {
                    "coin": it.coin,
                    "headline": it.headline,
                    "source": it.source_name,
                    "url": it.source_url,
                    "published_at": it.published_at.isoformat(),
                    "catalyst": it.catalyst_type,
                    "verification": it.verification_status.value,
                }
                for it in verified_items[:8]
            ],
        }
        summary = self.llm.synthesize(
            task_prompt=(
                "Write a concise 3-sentence crypto news and sentiment briefing using ONLY the verified headlines "
                "and Fear & Greed reading. Distinguish confirmed events from rumours and highlight any security/delisting risks."
            ),
            evidence=evidence,
            fallback_text=fallback_summary,
        )

        report = NewsSentimentReport(
            run_id=run_id,
            as_of_utc=now_utc,
            fear_greed=fear_greed,
            total_articles=len(verified_items),
            macro_sentiment_score=macro_score,
            macro_sentiment_label=macro_label,
            coin_profiles=coin_profiles,
            items=verified_items,
            summary=summary,
        )

        confidence = round(min(0.88, 0.45 + min(0.30, len(verified_items) * 0.02) + (0.10 if fear_greed else 0.0)), 3)
        self.record_decision(
            run_id=run_id,
            symbol="MARKET",
            decision=f"SENTIMENT_{macro_label}",
            confidence=confidence,
            reasoning=summary,
            evidence={"total_articles": len(verified_items), "vetoed_coins": veto_coins},
        )

        sources = sorted({it.source_name for it in verified_items})
        if fear_greed is not None:
            sources.append(fear_greed.source_name)

        msg = self.make_message(
            run_id=run_id,
            payload={
                "macro_sentiment_label": macro_label,
                "macro_sentiment_score": macro_score,
                "fear_greed_value": fear_greed.value if fear_greed else None,
                "vetoed_coins": veto_coins,
                "summary": summary,
            },
            confidence=confidence,
            data_sources=sources,
        )
        return report, msg

    @staticmethod
    def _build_profile(coin: str, items: list[NewsItem]) -> CoinSentimentProfile:
        avg_score = round(sum(it.sentiment_score for it in items) / len(items), 3) if items else 0.0
        label = "POSITIVE" if avg_score >= 0.20 else ("NEGATIVE" if avg_score <= -0.20 else "NEUTRAL")

        pos_cats: list[dict[str, str]] = []
        neg_cats: list[dict[str, str]] = []
        manip_warns: list[dict[str, str]] = []
        rumours = 0
        confirmed = 0
        veto_long = False
        veto_reasons: list[str] = []

        for it in items:
            ref = {
                "headline": it.headline,
                "catalyst_type": it.catalyst_type,
                "verification": it.verification_status.value,
                "source": it.source_name,
                "url": it.source_url,
                "published_at": it.published_at.isoformat(),
            }
            if it.verification_status == VerificationStatus.RUMOUR:
                rumours += 1
            elif it.verification_status == VerificationStatus.CONFIRMED:
                confirmed += 1

            if it.manipulation_flag:
                manip_warns.append(ref)
                veto_long = True
                veto_reasons.append(f"Potential manipulation alert ({it.source_name}): {it.headline}")

            if it.sentiment_label == "POSITIVE":
                pos_cats.append(ref)
            elif it.sentiment_label == "NEGATIVE":
                neg_cats.append(ref)

            # Confirmed security incident or delisting strictly vetoes LONG entries
            if it.catalyst_type in ("SECURITY_INCIDENT", "DELISTING") and (
                it.verification_status != VerificationStatus.RUMOUR
            ):
                veto_long = True
                veto_reasons.append(f"{it.catalyst_type} ({it.source_name}, {it.published_at.date()}): {it.headline}")

        return CoinSentimentProfile(
            coin=coin,
            article_count=len(items),
            avg_sentiment_score=avg_score,
            sentiment_label=label,
            positive_catalysts=pos_cats,
            negative_catalysts=neg_cats,
            rumour_count=rumours,
            confirmed_count=confirmed,
            manipulation_warnings=manip_warns,
            veto_long=veto_long,
            veto_reason="; ".join(veto_reasons[:3]) if veto_reasons else None,
        )
