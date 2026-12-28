"""Composite Fundamental Data Provider (CoinGecko + DefiLlama + GitHub API).

Strictly adheres to the anti-fabrication rule:
  - Every metric is sourced from live APIs with explicit URL + UTC timestamp citations.
  - Missing or paywalled metrics (such as private vesting/unlock cliffs) are explicitly
    recorded in `unavailable_fields` and `token_unlock_status = 'DATA_UNAVAILABLE'`.
"""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from typing import Any

import httpx

from core.config_loader import WatchlistCoin
from core.data_providers.base import FundamentalDataProvider, RawFundamentalSnapshot
from core.models import SourceCitation

logger = logging.getLogger("crypto_intelligence.fundamentals_provider")

COINGECKO_BASE_URL = "https://api.coingecko.com/api/v3"
DEFILLAMA_BASE_URL = "https://api.llama.fi"
GITHUB_API_BASE_URL = "https://api.github.com"


class CompositeFundamentalProvider(FundamentalDataProvider):
    """Aggregates verifiable market-cap, FDV, supply, TVL, and GitHub dev metrics."""

    def __init__(
        self,
        coingecko_api_key: str | None = None,
        github_token: str | None = None,
        timeout_seconds: float = 15.0,
        coingecko_min_interval_seconds: float | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._coingecko_api_key = coingecko_api_key
        self._github_token = github_token
        self._timeout = timeout_seconds
        self._transport = transport
        # Polite free-tier pacing on live CoinGecko (zero delay when mock transport is used in tests)
        if coingecko_min_interval_seconds is not None:
            self._cg_interval = coingecko_min_interval_seconds
        elif transport is not None:
            self._cg_interval = 0.0
        else:
            self._cg_interval = 1.0 if coingecko_api_key else 6.5
        self._last_cg_call: float = 0.0

    def _get_json(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        pace_coingecko: bool = False,
    ) -> Any:
        attempts = 4 if pace_coingecko else 1
        for attempt in range(attempts):
            if pace_coingecko and self._cg_interval > 0:
                elapsed = time.monotonic() - self._last_cg_call
                if elapsed < self._cg_interval:
                    time.sleep(self._cg_interval - elapsed)
                self._last_cg_call = time.monotonic()

            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                resp = client.get(url, headers=headers, params=params)

            if resp.status_code == 429 and pace_coingecko and attempt + 1 < attempts:
                retry_raw = resp.headers.get("Retry-After")
                wait_s = min(30.0, float(retry_raw)) if retry_raw and retry_raw.isdigit() else 12.0 * (attempt + 1)
                if self._transport is None:
                    time.sleep(wait_s)
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code} from {url}: {resp.text[:160]}")
            return resp.json()
        raise RuntimeError(f"Exhausted retries fetching {url}")

    def fetch_fundamentals(self, coin: WatchlistCoin) -> RawFundamentalSnapshot:
        now_utc = datetime.now(UTC)
        as_of_date = now_utc.strftime("%Y-%m-%d")
        unavailable: list[str] = ["token_unlock_schedule"]
        sources: list[SourceCitation] = []
        raw_meta: dict[str, Any] = {}

        market_cap_usd: float | None = None
        fdv_usd: float | None = None
        circ_supply: float | None = None
        total_supply: float | None = None
        max_supply: float | None = None
        price_usd: float | None = None
        categories: list[str] = []
        cg_commits_4w: int | None = None

        # 1. CoinGecko Market, Supply & Developer Snapshot
        if coin.coingecko_id:
            cg_url = f"{COINGECKO_BASE_URL}/coins/{coin.coingecko_id}"
            cg_headers = {"Accept": "application/json"}
            if self._coingecko_api_key:
                cg_headers["x-cg-demo-api-key"] = self._coingecko_api_key
            try:
                cg = self._get_json(
                    cg_url,
                    headers=cg_headers,
                    params={
                        "localization": "false",
                        "tickers": "false",
                        "market_data": "true",
                        "community_data": "true",
                        "developer_data": "true",
                        "sparkline": "false",
                    },
                    pace_coingecko=True,
                )
                md = cg.get("market_data", {})
                market_cap_usd = _to_opt_float(md.get("market_cap", {}).get("usd"))
                fdv_usd = _to_opt_float(md.get("fully_diluted_valuation", {}).get("usd"))
                circ_supply = _to_opt_float(md.get("circulating_supply"))
                total_supply = _to_opt_float(md.get("total_supply"))
                max_supply = _to_opt_float(md.get("max_supply"))
                price_usd = _to_opt_float(md.get("current_price", {}).get("usd"))
                categories = [str(c) for c in cg.get("categories", []) if c]

                dev = cg.get("developer_data", {})
                if isinstance(dev, dict) and dev.get("commit_count_4_weeks") is not None:
                    cg_commits_4w = int(dev["commit_count_4_weeks"])

                sources.append(
                    SourceCitation(
                        source_name="CoinGecko API",
                        url=f"https://www.coingecko.com/en/coins/{coin.coingecko_id}",
                        published_at=now_utc,
                        fetched_at=now_utc,
                    )
                )
                raw_meta["coingecko_rank"] = cg.get("market_cap_rank")
            except Exception as exc:
                logger.warning("CoinGecko fetch failed for %s (%s): %s", coin.base, coin.coingecko_id, exc)
                unavailable.append("coingecko_market_data")
        else:
            unavailable.append("coingecko_id_unmapped")

        # 2. DefiLlama Protocol TVL (for DeFi protocols with a slug)
        tvl_usd: float | None = None
        tvl_change_7d_pct: float | None = None
        if coin.defillama_slug:
            llama_url = f"{DEFILLAMA_BASE_URL}/protocol/{coin.defillama_slug}"
            try:
                llama = self._get_json(llama_url)
                tvl_series = llama.get("tvl", [])
                if isinstance(tvl_series, list) and tvl_series:
                    latest_tvl = _to_opt_float(tvl_series[-1].get("totalLiquidityUSD"))
                    tvl_usd = latest_tvl
                    if len(tvl_series) >= 8 and latest_tvl is not None:
                        prev_tvl = _to_opt_float(tvl_series[-8].get("totalLiquidityUSD"))
                        if prev_tvl and prev_tvl > 0:
                            tvl_change_7d_pct = round(((latest_tvl - prev_tvl) / prev_tvl) * 100.0, 2)
                elif isinstance(llama.get("currentChainTvls"), dict):
                    tvl_usd = sum(float(v) for v in llama["currentChainTvls"].values() if isinstance(v, (int, float)))
                sources.append(
                    SourceCitation(
                        source_name="DefiLlama API",
                        url=f"https://defillama.com/protocol/{coin.defillama_slug}",
                        published_at=now_utc,
                        fetched_at=now_utc,
                    )
                )
            except Exception as exc:
                logger.warning("DefiLlama fetch failed for %s (%s): %s", coin.base, coin.defillama_slug, exc)
                unavailable.append("defillama_tvl")
        else:
            unavailable.append("tvl_not_applicable_or_unmapped")

        # 3. GitHub Public Repository Activity
        gh_stars: int | None = None
        gh_forks: int | None = None
        gh_issues: int | None = None
        gh_last_push: datetime | None = None
        gh_commits_4w: int | None = cg_commits_4w
        if coin.github_repo:
            gh_url = f"{GITHUB_API_BASE_URL}/repos/{coin.github_repo}"
            gh_headers = {"Accept": "application/vnd.github+json", "User-Agent": "crypto-intelligence-research"}
            if self._github_token:
                gh_headers["Authorization"] = f"Bearer {self._github_token}"
            try:
                gh = self._get_json(gh_url, headers=gh_headers)
                gh_stars = int(gh["stargazers_count"]) if gh.get("stargazers_count") is not None else None
                gh_forks = int(gh["forks_count"]) if gh.get("forks_count") is not None else None
                gh_issues = int(gh["open_issues_count"]) if gh.get("open_issues_count") is not None else None
                pushed_raw = gh.get("pushed_at")
                if isinstance(pushed_raw, str):
                    gh_last_push = datetime.fromisoformat(pushed_raw.replace("Z", "+00:00")).astimezone(UTC)

                # Attempt lightweight participation stats for 4-week commit count if missing
                if gh_commits_4w is None:
                    try:
                        part = self._get_json(f"{gh_url}/stats/participation", headers=gh_headers)
                        all_weeks = part.get("all", [])
                        if isinstance(all_weeks, list) and len(all_weeks) >= 4:
                            gh_commits_4w = int(sum(all_weeks[-4:]))
                    except Exception:
                        pass

                sources.append(
                    SourceCitation(
                        source_name="GitHub Public API",
                        url=f"https://github.com/{coin.github_repo}",
                        published_at=gh_last_push or now_utc,
                        fetched_at=now_utc,
                    )
                )
            except Exception as exc:
                logger.warning("GitHub API fetch failed for %s (%s): %s", coin.base, coin.github_repo, exc)
                unavailable.append("github_dev_activity")
        else:
            unavailable.append("github_repo_unmapped")

        if fdv_usd is None:
            unavailable.append("fdv_usd")
        if max_supply is None:
            unavailable.append("max_supply")

        return RawFundamentalSnapshot(
            coin=coin.base.upper(),
            symbol=coin.symbol.upper(),
            as_of_date=as_of_date,
            market_cap_usd=market_cap_usd,
            fdv_usd=fdv_usd,
            circulating_supply=circ_supply,
            total_supply=total_supply,
            max_supply=max_supply,
            price_usd=price_usd,
            tvl_usd=tvl_usd,
            tvl_change_7d_pct=tvl_change_7d_pct,
            github_stars=gh_stars,
            github_forks=gh_forks,
            github_open_issues=gh_issues,
            github_commits_4w=gh_commits_4w,
            github_last_push=gh_last_push,
            categories=categories,
            token_unlock_status="DATA_UNAVAILABLE (public free-tier APIs do not provide verified cliff vesting tables)",
            unavailable_fields=sorted(set(unavailable)),
            sources=sources,
            raw_metadata=raw_meta,
        )


def _to_opt_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
        return parsed if parsed >= 0 else None
    except (TypeError, ValueError):
        return None
