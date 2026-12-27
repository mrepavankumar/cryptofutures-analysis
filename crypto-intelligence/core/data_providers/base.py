"""Base protocols, models, timestamp validation, and exceptions for USDT Perpetual Futures providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from core.config_loader import WatchlistCoin
from core.models import Candle, MarketPrice, NewsItem, SourceCitation, SymbolTradeRules


class DataProviderError(RuntimeError):
    """Base exception for external market or research API failures."""


class ProviderAuthError(DataProviderError):
    """Raised on HTTP 401/403 credential or signature errors."""


class ProviderRateLimitError(DataProviderError):
    """Raised when an upstream API returns HTTP 429 after exhausting retries."""


class StaleDataError(DataProviderError):
    """Raised when market-data timestamps fail freshness or future-skew checks."""


def normalize_futures_symbol(symbol: str) -> str:
    """Normalize 'BTC/USDT', 'btcusdt', or 'BTC-USDT' into canonical 'BTCUSDT'."""
    cleaned = symbol.upper().strip().replace("/", "").replace("-", "").replace("_", "")
    if not cleaned.endswith("USDT"):
        raise ValueError(f"USDT Perpetual Futures symbol must end with 'USDT', got '{symbol}'.")
    return cleaned


class OrderBookLevel(BaseModel):
    model_config = ConfigDict(frozen=True)

    price: float = Field(..., gt=0)
    quantity: float = Field(..., ge=0)


class OrderBookSnapshot(BaseModel):
    """Perpetual futures order book depth snapshot in USDT."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    exchange: str
    source: str
    is_fallback: bool = False
    timestamp: datetime
    bids: list[OrderBookLevel] = Field(default_factory=list)
    asks: list[OrderBookLevel] = Field(default_factory=list)

    @property
    def best_bid(self) -> float | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> float | None:
        return self.asks[0].price if self.asks else None

    @property
    def mid_price(self) -> float | None:
        if self.best_bid is not None and self.best_ask is not None:
            return (self.best_bid + self.best_ask) / 2.0
        return None

    @property
    def spread_bps(self) -> float | None:
        if self.best_bid is not None and self.best_ask is not None and self.mid_price:
            return ((self.best_ask - self.best_bid) / self.mid_price) * 10_000.0
        return None


class FeeSchedule(BaseModel):
    """USDT Perpetual Futures maker/taker trading fee schedule."""

    model_config = ConfigDict(frozen=True)

    exchange: str
    source: str
    maker_fee_pct: float = Field(..., ge=0.0, le=0.05)
    taker_fee_pct: float = Field(..., ge=0.0, le=0.05)
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def effective_taker_fee_pct(self) -> float:
        return self.taker_fee_pct

    @property
    def effective_maker_fee_pct(self) -> float:
        return self.maker_fee_pct


class RawFundamentalSnapshot(BaseModel):
    """Raw verifiable metrics gathered from CoinGecko, DefiLlama, and GitHub APIs."""

    coin: str
    symbol: str
    as_of_date: str
    market_cap_usd: float | None = None
    fdv_usd: float | None = None
    circulating_supply: float | None = None
    total_supply: float | None = None
    max_supply: float | None = None
    price_usd: float | None = None
    tvl_usd: float | None = None
    tvl_change_7d_pct: float | None = None
    github_stars: int | None = None
    github_forks: int | None = None
    github_open_issues: int | None = None
    github_commits_4w: int | None = None
    github_last_push: datetime | None = None
    categories: list[str] = Field(default_factory=list)
    token_unlock_status: str = "DATA_UNAVAILABLE"
    unavailable_fields: list[str] = Field(default_factory=list)
    sources: list[SourceCitation] = Field(default_factory=list)
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class FearGreedReading(BaseModel):
    """Macro crypto sentiment reading from Alternative.me Fear & Greed Index."""

    model_config = ConfigDict(frozen=True)

    value: int = Field(..., ge=0, le=100)
    classification: str
    timestamp: datetime
    source_name: str = "Alternative.me Fear & Greed Index"
    source_url: str = "https://api.alternative.me/fng/"


def validate_market_timestamp(
    ts: datetime,
    max_age_seconds: int = 600,
    max_future_skew_seconds: int = 120,
    now: datetime | None = None,
) -> datetime:
    """Validate that a market-data timestamp is timezone-aware, not stale, and not future-dated."""
    utc_ts = ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)
    ref = now.astimezone(UTC) if now is not None else datetime.now(UTC)

    if utc_ts > ref + timedelta(seconds=max_future_skew_seconds):
        raise StaleDataError(
            f"Market-data timestamp {utc_ts.isoformat()} is more than {max_future_skew_seconds}s in the future."
        )
    age = (ref - utc_ts).total_seconds()
    if age > max_age_seconds:
        raise StaleDataError(
            f"Market-data timestamp {utc_ts.isoformat()} is stale ({age:.1f}s old > max {max_age_seconds}s)."
        )
    return utc_ts


def epoch_ms_to_utc(epoch_ms: int | float | str) -> datetime:
    """Convert Unix epoch milliseconds (or seconds if < 1e11) to timezone-aware UTC datetime."""
    val = float(epoch_ms)
    if val < 1e11:
        return datetime.fromtimestamp(val, tz=UTC)
    return datetime.fromtimestamp(val / 1000.0, tz=UTC)


class MarketDataProvider(ABC):
    """Read-only USDT Perpetual Futures market-data provider (NO live order execution methods)."""

    provider_name: str
    is_fallback: bool

    @abstractmethod
    def ping(self) -> bool:
        """Check upstream market-data connectivity."""

    @abstractmethod
    def get_supported_pairs(self, exchange: str = "EXCHANGE_2") -> list[str]:
        """Return active USDT perpetual futures symbols (e.g. ['BTCUSDT', 'ETHUSDT'])."""

    @abstractmethod
    def get_trade_rules(
        self,
        exchange: str = "EXCHANGE_2",
        symbol: str | None = None,
    ) -> dict[str, SymbolTradeRules]:
        """Return min notional, step size, tick size, leverage bounds, and fee schedule."""

    @abstractmethod
    def get_ticker(self, symbol: str, exchange: str = "EXCHANGE_2") -> MarketPrice:
        """Fetch latest 24h futures ticker including funding rate & quote volume in USDT."""

    @abstractmethod
    def get_all_tickers(self, exchange: str = "EXCHANGE_2") -> dict[str, MarketPrice]:
        """Fetch 24h futures tickers across all active USDT perpetual symbols."""

    @abstractmethod
    def get_candles(
        self,
        symbol: str,
        timeframe: str,
        limit: int = 200,
        exchange: str = "EXCHANGE_2",
    ) -> list[Candle]:
        """Fetch historical OHLCV candles in USDT sorted ascending by open_time."""

    @abstractmethod
    def get_order_book(self, symbol: str, exchange: str = "EXCHANGE_2") -> OrderBookSnapshot | None:
        """Fetch perpetual order-book bids/asks snapshot."""

    @abstractmethod
    def get_trading_fee(self, exchange: str = "EXCHANGE_2") -> FeeSchedule | None:
        """Fetch effective maker/taker futures fee schedule."""


class FundamentalDataProvider(ABC):
    """Interface for gathering verifiable project fundamental metrics."""

    @abstractmethod
    def fetch_fundamentals(self, coin: WatchlistCoin) -> RawFundamentalSnapshot:
        """Fetch raw supply, valuation, TVL, and developer activity with source citations."""


class NewsDataProvider(ABC):
    """Interface for fetching timestamped crypto news and macro sentiment."""

    @abstractmethod
    def fetch_news(self, coins: list[str], limit_per_feed: int = 15) -> list[NewsItem]:
        """Fetch recent news articles with mandatory source URLs and timestamps."""

    @abstractmethod
    def fetch_fear_greed(self) -> FearGreedReading | None:
        """Fetch macro crypto Fear & Greed index reading."""
