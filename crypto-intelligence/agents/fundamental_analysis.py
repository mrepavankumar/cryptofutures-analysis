"""Agent 2: Fundamental Analysis Agent (Anti-Fabrication Tokenomics & Protocol Scoring).

STRICT RULES:
  - NEVER classify a coin as undervalued based solely on a low unit token price.
  - NEVER fabricate token unlock schedules, TVL, or partnerships; unavailable data is
    explicitly documented (`DATA_UNAVAILABLE`).
  - Every assessment cites verified API sources (CoinGecko, DefiLlama, GitHub).
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any

from agents.base import BaseAgent
from core.config_loader import PlatformConfig, WatchlistCoin
from core.data_providers.base import FundamentalDataProvider, RawFundamentalSnapshot
from core.data_providers.fundamentals import CompositeFundamentalProvider
from core.llm_client import BaseLLMClient, build_llm_client
from core.models import AgentMessage, FundamentalCategory, FundamentalRecord
from database.repositories import TradingRepository


class FundamentalAnalysisAgent(BaseAgent):
    """Agent 2: Evaluates token utility, supply distribution, dilution overhang, TVL, and dev health."""

    agent_name: str = "FundamentalAnalysisAgent"

    def __init__(
        self,
        config: PlatformConfig,
        repo: TradingRepository | None = None,
        provider: FundamentalDataProvider | None = None,
        llm_client: BaseLLMClient | None = None,
    ) -> None:
        super().__init__(config=config, repo=repo)
        self.provider = provider or CompositeFundamentalProvider(
            coingecko_api_key=config.credentials.coingecko_api_key,
            github_token=config.credentials.github_research_token,
            timeout_seconds=config.market_data.request_timeout_seconds,
        )
        self.llm = llm_client or build_llm_client(config)

    def evaluate_snapshot(
        self,
        run_id: str,
        coin_cfg: WatchlistCoin,
        snap: RawFundamentalSnapshot,
    ) -> tuple[FundamentalRecord, AgentMessage]:
        """Score a verified RawFundamentalSnapshot deterministically and persist FundamentalRecord."""
        now_utc = datetime.now(UTC)
        catalysts: list[str] = []
        red_flags: list[str] = []
        severe_red_flag = False

        # 1. Supply distribution & Market Cap / FDV dilution ratio (NEVER unit price!)
        mcap = snap.market_cap_usd
        fdv = snap.fdv_usd
        mcap_fdv_ratio: float | None = None
        if mcap is not None and fdv is not None and fdv > 0:
            mcap_fdv_ratio = round(min(1.5, mcap / fdv), 4)

        supply_score = 50.0
        if mcap_fdv_ratio is not None:
            if mcap_fdv_ratio >= 0.85:
                supply_score = 90.0
                catalysts.append(f"Low future dilution overhang (MCap/FDV ratio {mcap_fdv_ratio:.2f}).")
            elif mcap_fdv_ratio >= 0.65:
                supply_score = 75.0
                catalysts.append(f"Healthy circulating supply share (MCap/FDV ratio {mcap_fdv_ratio:.2f}).")
            elif mcap_fdv_ratio >= 0.40:
                supply_score = 52.0
                red_flags.append(f"Moderate unlock/emission overhang (MCap/FDV ratio {mcap_fdv_ratio:.2f}).")
            else:
                supply_score = 22.0
                red_flags.append(
                    f"Severe token dilution risk: circulating MCap is only {mcap_fdv_ratio * 100:.1f}% of FDV."
                )
                if fdv is not None and fdv >= 1_000_000_000:
                    severe_red_flag = True
        elif snap.max_supply and snap.circulating_supply and snap.max_supply > 0:
            circ_pct = snap.circulating_supply / snap.max_supply
            supply_score = min(92.0, 35.0 + circ_pct * 55.0)
        else:
            red_flags.append("FDV or supply schedule incomplete (DATA_UNAVAILABLE for unlock cliffs).")

        # 2. Developer activity score (0-100 from GitHub commits, recency, and stars)
        dev_score: float | None = None
        if snap.github_commits_4w is not None or snap.github_stars is not None or snap.github_last_push is not None:
            pts = 35.0
            if snap.github_commits_4w is not None:
                pts += min(35.0, snap.github_commits_4w * 0.45)
                if snap.github_commits_4w >= 40:
                    catalysts.append(f"Active protocol engineering ({snap.github_commits_4w} commits in 4 weeks).")
            if snap.github_stars is not None:
                pts += min(20.0, (snap.github_stars / 5000.0) * 15.0)
            if snap.github_last_push is not None:
                days_since_push = (now_utc - snap.github_last_push.astimezone(UTC)).days
                if days_since_push <= 14:
                    pts += 10.0
                elif days_since_push > 180 and (snap.github_commits_4w or 0) == 0:
                    pts = min(pts, 18.0)
                    red_flags.append(f"Stale core repository: no commits pushed in {days_since_push} days.")
                    severe_red_flag = True
            dev_score = round(max(0.0, min(100.0, pts)), 1)

        # 3. Ecosystem & TVL valuation efficiency (where applicable)
        eco_score = 55.0
        tvl_ratio: float | None = None
        if snap.tvl_usd is not None and snap.tvl_usd > 0:
            if mcap is not None and mcap > 0:
                tvl_ratio = snap.tvl_usd / mcap
                if tvl_ratio >= 1.0:
                    eco_score = 88.0
                    catalysts.append(
                        f"Strong on-chain capital efficiency: TVL (${snap.tvl_usd / 1e9:.2f}B) >= Market Cap (TVL/MCap={tvl_ratio:.2f})."
                    )
                elif tvl_ratio >= 0.35:
                    eco_score = 72.0
                    catalysts.append(f"Verified DeFi ecosystem traction (TVL ${snap.tvl_usd / 1e9:.2f}B).")
                else:
                    eco_score = 56.0
            else:
                eco_score = 68.0
            if snap.tvl_change_7d_pct is not None:
                if snap.tvl_change_7d_pct >= 5.0:
                    catalysts.append(f"Growing ecosystem liquidity (+{snap.tvl_change_7d_pct:.1f}% 7d TVL).")
                    eco_score = min(96.0, eco_score + 6.0)
                elif snap.tvl_change_7d_pct <= -10.0:
                    red_flags.append(f"Sharp 7d TVL contraction ({snap.tvl_change_7d_pct:.1f}%).")
                    eco_score = max(20.0, eco_score - 12.0)

        # 4. Utility vs Hype check (categories + liquidity/maturity)
        cats_lower = " ".join(snap.categories).lower()
        utility_notes = (
            f"Sector: {coin_cfg.sector}. Verified CoinGecko categories: "
            f"{', '.join(snap.categories[:4]) if snap.categories else 'DATA_UNAVAILABLE'}."
        )
        if "meme" in cats_lower:
            red_flags.append("Categorized as meme/speculative token rather than core protocol utility.")
            severe_red_flag = True

        # 5. Composite Fundamental Score (0-100)
        weights_used: list[tuple[float, float]] = [(supply_score, 0.40), (eco_score, 0.30)]
        if dev_score is not None:
            weights_used.append((dev_score, 0.30))
        total_w = sum(w for _, w in weights_used)
        score = round(sum(val * w for val, w in weights_used) / total_w, 1)
        if severe_red_flag:
            score = min(score, 39.0)

        # 6. Category Classification (STRICTLY multi-factor; NEVER based on low token price)
        has_core_metrics = mcap is not None and len(snap.sources) > 0
        if not has_core_metrics:
            category = FundamentalCategory.INSUFFICIENT_DATA
        elif severe_red_flag or score < 42.0:
            category = FundamentalCategory.WEAK_FUNDAMENTALS
        elif mcap_fdv_ratio is not None and mcap_fdv_ratio < 0.38 and score < 60.0:
            category = FundamentalCategory.OVERVALUED
        elif (
            mcap_fdv_ratio is not None
            and mcap_fdv_ratio >= 0.70
            and (dev_score is None or dev_score >= 60.0)
            and ((tvl_ratio is not None and tvl_ratio >= 0.80) or score >= 78.0)
            and not red_flags
        ):
            category = FundamentalCategory.UNDERVALUED_CANDIDATE
        elif score >= 68.0:
            category = FundamentalCategory.FUNDAMENTALLY_STRONG
        elif mcap is not None and mcap < 5_000_000_000 and (dev_score or 0.0) >= 65.0:
            category = FundamentalCategory.EMERGING_PROTOCOL
        else:
            category = FundamentalCategory.FAIRLY_VALUED

        eco_notes_parts: list[str] = []
        if snap.tvl_usd is not None:
            eco_notes_parts.append(f"DefiLlama TVL: ${snap.tvl_usd:,.0f} USD")
        if snap.tvl_change_7d_pct is not None:
            eco_notes_parts.append(f"7d TVL delta: {snap.tvl_change_7d_pct:+.2f}%")
        if snap.github_commits_4w is not None:
            eco_notes_parts.append(f"GitHub 4w commits: {snap.github_commits_4w}")
        if snap.unavailable_fields:
            eco_notes_parts.append(f"Unavailable fields: {', '.join(snap.unavailable_fields)}")
        ecosystem_notes = " | ".join(eco_notes_parts) or "DATA_UNAVAILABLE"

        evidence: dict[str, Any] = {
            "coin": snap.coin,
            "symbol": snap.symbol,
            "sector": coin_cfg.sector,
            "market_cap_usd": mcap,
            "fdv_usd": fdv,
            "mcap_fdv_ratio": mcap_fdv_ratio,
            "tvl_usd": snap.tvl_usd,
            "dev_activity_score": dev_score,
            "token_unlock_status": snap.token_unlock_status,
            "category": category.value,
            "fundamental_score": score,
            "catalysts": catalysts,
            "red_flags": red_flags,
            "severe_red_flag": severe_red_flag,
        }
        mcap_str = f"${mcap / 1e9:.2f}B" if mcap else "DATA_UNAVAILABLE"
        fdv_str = f"${fdv / 1e9:.2f}B" if fdv else "DATA_UNAVAILABLE"
        fallback_summary = (
            f"{snap.coin} ({coin_cfg.sector}) classified as {category.value} (score {score:.1f}/100). "
            f"MCap={mcap_str}, FDV={fdv_str}, MCap/FDV={mcap_fdv_ratio if mcap_fdv_ratio is not None else 'N/A'}, "
            f"DevScore={dev_score if dev_score is not None else 'N/A'}. "
            f"Unlocks: {snap.token_unlock_status}."
        )
        summary = self.llm.synthesize(
            task_prompt=(
                "Write a 2-3 sentence objective fundamental assessment from the verified JSON evidence only. "
                "Do not reference unit token price as proof of undervaluation and explicitly note unavailable unlock data."
            ),
            evidence=evidence,
            fallback_text=fallback_summary,
        )

        rid = hashlib.sha256(f"{snap.coin}:{snap.as_of_date}".encode()).hexdigest()[:16]
        record = FundamentalRecord(
            research_id=f"fund-{rid}",
            coin=snap.coin,
            symbol=snap.symbol,
            as_of_date=snap.as_of_date,
            market_cap_usd=mcap,
            fdv_usd=fdv,
            circulating_supply=snap.circulating_supply,
            total_supply=snap.total_supply,
            max_supply=snap.max_supply,
            mcap_fdv_ratio=mcap_fdv_ratio,
            token_unlock_status=snap.token_unlock_status,
            dev_activity_score=dev_score,
            tvl_usd=snap.tvl_usd,
            ecosystem_notes=ecosystem_notes,
            token_utility_notes=utility_notes,
            category=category,
            fundamental_score=score,
            catalysts=catalysts,
            red_flags=red_flags,
            severe_red_flag=severe_red_flag,
            sources=snap.sources,
            summary=summary,
        )

        if self.repo is not None:
            self.repo.upsert_fundamental_research(record)

        confidence = round(min(0.92, 0.45 + 0.15 * len(snap.sources)), 3)
        self.record_decision(
            run_id=run_id,
            symbol=snap.symbol,
            decision=category.value,
            confidence=confidence,
            reasoning=summary,
            evidence=evidence,
        )

        msg = self.make_message(
            run_id=run_id,
            payload={
                "coin": record.coin,
                "symbol": record.symbol,
                "category": record.category.value,
                "fundamental_score": record.fundamental_score,
                "severe_red_flag": record.severe_red_flag,
                "red_flags": record.red_flags,
                "catalysts": record.catalysts,
            },
            confidence=confidence,
            data_sources=[s.source_name for s in record.sources],
            warnings=[f"Unavailable: {', '.join(snap.unavailable_fields)}"] if snap.unavailable_fields else [],
        )
        return record, msg

    def analyze_watchlist(
        self,
        run_id: str,
        coins: list[WatchlistCoin] | None = None,
    ) -> tuple[dict[str, FundamentalRecord], list[AgentMessage]]:
        """Fetch live verified metrics and score all configured watchlist protocols."""
        targets = coins if coins is not None else self.config.watchlist.watchlist
        records: dict[str, FundamentalRecord] = {}
        messages: list[AgentMessage] = []
        for coin_cfg in targets:
            snap = self.provider.fetch_fundamentals(coin_cfg)
            rec, msg = self.evaluate_snapshot(run_id, coin_cfg, snap)
            records[coin_cfg.symbol.upper()] = rec
            messages.append(msg)
        return records, messages
