"""Hybrid >$45M USDT Perpetual Futures Universe Scanner.

Strictly enforces the user's dual liquidity gate & non-meme rules:
  1. Current 24h rolling quote volume >= $45,000,000 USDT
  2. 7-day rolling average daily quote volume >= $45,000,000 USDT (blocks 1-day pump spikes)
  3. Excludes meme coins, 1000*/10000* multiplier contracts, and stablecoin pairs
  4. Combines Core 10 vetted majors + up to 5 dynamic highest-volume non-meme additions
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from core.config_loader import PlatformConfig
from core.data_providers.base import DataProviderError
from core.data_providers.market_router import MarketDataRouter

logger = logging.getLogger("crypto_intelligence.universe_scanner")


@dataclass(frozen=True)
class LiquidFuturesCandidate:
    """Verified liquidity & metadata record for a tradeable USDT perpetual contract."""

    symbol: str
    base: str
    is_core: bool
    volume_24h_usdt: float
    avg_daily_volume_7d_usdt: float
    passed_dual_liquidity_gate: bool
    last_price: float
    funding_rate_8h: float | None = None
    pct_change_24h: float | None = None
    rejection_reason: str | None = None


@dataclass
class UniverseScanResult:
    """Output of a daily hybrid universe scan."""

    active_symbols: list[str] = field(default_factory=list)
    core_candidates: list[LiquidFuturesCandidate] = field(default_factory=list)
    dynamic_additions: list[LiquidFuturesCandidate] = field(default_factory=list)
    excluded_count: int = 0
    failed_liquidity_count: int = 0


def is_excluded_symbol(
    symbol: str,
    excluded_bases: set[str],
    excluded_prefixes: tuple[str, ...],
) -> bool:
    """Return True if a USDT contract is a meme coin, 1000* contract, or stablecoin."""
    sym = symbol.upper().strip()
    if not sym.endswith("USDT"):
        return True
    base = sym[:-4]
    if base in excluded_bases:
        return True
    if any(base.startswith(pref) for pref in excluded_prefixes):
        return True
    return False


def compute_7d_avg_daily_volume_usdt(router: MarketDataRouter, symbol: str, lookback_days: int = 7) -> float:
    """Compute mean daily quote volume (USDT) over the most recent `lookback_days` daily candles."""
    candles = router.get_candles(symbol, timeframe="1d", limit=lookback_days + 1, persist=False)
    if not candles:
        return 0.0
    # Use the most recent closed/current `lookback_days` daily bars
    recent = candles[-lookback_days:]
    daily_vols = [(c.quote_volume_usdt if c.quote_volume_usdt is not None else c.volume * c.close) for c in recent]
    return sum(daily_vols) / len(daily_vols) if daily_vols else 0.0


def scan_liquid_futures_universe(
    config: PlatformConfig,
    router: MarketDataRouter,
) -> UniverseScanResult:
    """Discover the active USDT perpetual futures universe passing both >$45M liquidity gates."""
    liq_cfg = config.watchlist.liquidity_filter
    min_24h = liq_cfg.min_24h_volume_usdt
    min_avg_7d = liq_cfg.min_avg_daily_volume_usdt
    lookback = liq_cfg.avg_volume_lookback_days
    max_dynamic = liq_cfg.max_dynamic_additions

    excluded_bases = {b.upper() for b in config.watchlist.exclusions.excluded_bases}
    excluded_prefixes = tuple(p.upper() for p in config.watchlist.exclusions.excluded_prefixes)
    core_symbols = [c.symbol.upper() for c in config.watchlist.watchlist]
    core_set = set(core_symbols)

    all_tickers = router.get_all_tickers(persist=False)

    core_candidates: list[LiquidFuturesCandidate] = []
    dynamic_additions: list[LiquidFuturesCandidate] = []
    active_symbols: list[str] = []
    excluded_count = 0
    failed_liq_count = 0

    # 1. Evaluate Core 10 vetted majors against BOTH >$45M gates
    for sym in core_symbols:
        ticker = all_tickers.get(sym)
        if ticker is None:
            try:
                ticker = router.get_ticker(sym, persist=False)
            except DataProviderError as exc:
                logger.warning("Core symbol %s ticker unavailable: %s", sym, exc)
                continue

        vol_24h = ticker.quote_volume_24h_usdt
        pct_24h = ticker.pct_change_24h
        try:
            daily_candles = router.get_candles(sym, timeframe="1d", limit=lookback + 1, persist=False)
            recent = daily_candles[-lookback:] if daily_candles else []
            daily_vols = [
                (c.quote_volume_usdt if c.quote_volume_usdt is not None else c.volume * c.close) for c in recent
            ]
            avg_7d = sum(daily_vols) / len(daily_vols) if daily_vols else 0.0
            if vol_24h <= 0.0 and daily_vols:
                vol_24h = daily_vols[-1]
            if pct_24h is None and recent and recent[-1].open > 0:
                pct_24h = round(((ticker.last_price - recent[-1].open) / recent[-1].open) * 100.0, 2)
        except DataProviderError:
            avg_7d = 0.0

        passed = vol_24h >= min_24h and avg_7d >= min_avg_7d
        reason = None
        if not passed:
            failed_liq_count += 1
            reason = f"Below $45M dual liquidity gate (24h=${vol_24h / 1e6:.1f}M, {lookback}d avg=${avg_7d / 1e6:.1f}M)"
        else:
            active_symbols.append(sym)

        core_candidates.append(
            LiquidFuturesCandidate(
                symbol=sym,
                base=sym[:-4],
                is_core=True,
                volume_24h_usdt=round(vol_24h, 2),
                avg_daily_volume_7d_usdt=round(avg_7d, 2),
                passed_dual_liquidity_gate=passed,
                last_price=ticker.last_price,
                funding_rate_8h=ticker.funding_rate_8h,
                pct_change_24h=pct_24h,
                rejection_reason=reason,
            )
        )

    # 2. Scan remaining non-meme USDT perpetuals sorted by 24h quote volume descending
    remaining = sorted(
        (t for sym, t in all_tickers.items() if sym not in core_set),
        key=lambda t: t.quote_volume_24h_usdt,
        reverse=True,
    )

    for ticker in remaining:
        if len(dynamic_additions) >= max_dynamic:
            break
        if is_excluded_symbol(ticker.symbol, excluded_bases, excluded_prefixes):
            excluded_count += 1
            continue
        if ticker.quote_volume_24h_usdt < min_24h:
            # Remaining list is sorted descending by 24h volume -> early stop
            break

        try:
            avg_7d = compute_7d_avg_daily_volume_usdt(router, ticker.symbol, lookback_days=lookback)
        except DataProviderError:
            continue

        if avg_7d < min_avg_7d:
            failed_liq_count += 1
            continue

        cand = LiquidFuturesCandidate(
            symbol=ticker.symbol,
            base=ticker.symbol[:-4],
            is_core=False,
            volume_24h_usdt=round(ticker.quote_volume_24h_usdt, 2),
            avg_daily_volume_7d_usdt=round(avg_7d, 2),
            passed_dual_liquidity_gate=True,
            last_price=ticker.last_price,
            funding_rate_8h=ticker.funding_rate_8h,
            pct_change_24h=ticker.pct_change_24h,
        )
        dynamic_additions.append(cand)
        active_symbols.append(ticker.symbol)

    logger.info(
        "Universe scan complete | active=%d (core_passed=%d, dynamic=%d) | excluded_memes_stables=%d | failed_45M_gate=%d",
        len(active_symbols),
        sum(1 for c in core_candidates if c.passed_dual_liquidity_gate),
        len(dynamic_additions),
        excluded_count,
        failed_liq_count,
    )
    return UniverseScanResult(
        active_symbols=active_symbols,
        core_candidates=core_candidates,
        dynamic_additions=dynamic_additions,
        excluded_count=excluded_count,
        failed_liquidity_count=failed_liq_count,
    )
