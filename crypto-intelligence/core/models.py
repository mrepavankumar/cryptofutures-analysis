"""Canonical Pydantic data schemas for the AI Crypto Futures Intelligence platform.

Pure USDT-Margined Perpetual Futures models (PAPER_ONLY).
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class MarketRegime(StrEnum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    SIDEWAYS = "SIDEWAYS"
    UNKNOWN = "UNKNOWN"


class PositionSide(StrEnum):
    LONG = "LONG"
    SHORT = "SHORT"


class SignalAction(StrEnum):
    LONG = "LONG"
    SHORT = "SHORT"
    CLOSE_LONG = "CLOSE_LONG"
    CLOSE_SHORT = "CLOSE_SHORT"
    HOLD = "HOLD"
    NO_TRADE = "NO_TRADE"


class SignalClass(StrEnum):
    RESEARCH_OPINION = "RESEARCH_OPINION"
    EXECUTABLE_PAPER_SIGNAL = "EXECUTABLE_PAPER_SIGNAL"


class OrderSide(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(StrEnum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP_LOSS = "STOP_LOSS"
    TAKE_PROFIT = "TAKE_PROFIT"
    LIQUIDATION = "LIQUIDATION"


class TradeStatus(StrEnum):
    OPEN = "OPEN"
    CLOSED_TP = "CLOSED_TP"
    CLOSED_SL = "CLOSED_SL"
    CLOSED_SIGNAL = "CLOSED_SIGNAL"
    CLOSED_LIQUIDATION = "CLOSED_LIQUIDATION"
    CLOSED_MANUAL = "CLOSED_MANUAL"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"


class VerificationStatus(StrEnum):
    CONFIRMED = "CONFIRMED"
    RUMOUR = "RUMOUR"
    UNVERIFIED = "UNVERIFIED"


class FundamentalCategory(StrEnum):
    FUNDAMENTALLY_STRONG = "FUNDAMENTALLY_STRONG"
    UNDERVALUED_CANDIDATE = "UNDERVALUED_CANDIDATE"
    FAIRLY_VALUED = "FAIRLY_VALUED"
    OVERVALUED = "OVERVALUED"
    WEAK_FUNDAMENTALS = "WEAK_FUNDAMENTALS"
    EMERGING_PROTOCOL = "EMERGING_PROTOCOL"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class ValidationDecision(StrEnum):
    REJECT_STRATEGY = "REJECT STRATEGY"
    NEEDS_MORE_TESTING = "NEEDS MORE TESTING"
    APPROVED_FOR_EXTENDED_PAPER_TRADING = "APPROVED FOR EXTENDED PAPER TRADING"
    ELIGIBLE_FOR_MANUAL_LIVE_TRADING_REVIEW = "ELIGIBLE FOR MANUAL LIVE-TRADING REVIEW"


# ---------------------------------------------------------------------------
# 1. Market Data Models (Pure USDT Perpetual Futures)
# ---------------------------------------------------------------------------


class MarketPrice(BaseModel):
    """Perpetual futures market ticker in USDT with funding rate and provenance."""

    model_config = ConfigDict(frozen=True)

    symbol: str = Field(..., min_length=4, description="Perpetual contract symbol, e.g. BTCUSDT")
    exchange: str = Field(..., description="Exchange venue, e.g. EXCHANGE_2, binance_futures_public")
    source: str = Field(..., description="Provider identifier for transparency")
    is_fallback: bool = Field(default=False)
    last_price: float = Field(..., gt=0)
    mark_price: float | None = Field(default=None, gt=0)
    index_price: float | None = Field(default=None, gt=0)
    bid_price: float | None = Field(default=None, gt=0)
    ask_price: float | None = Field(default=None, gt=0)
    open_24h: float | None = Field(default=None, gt=0)
    high_24h: float | None = Field(default=None, gt=0)
    low_24h: float | None = Field(default=None, gt=0)
    base_volume_24h: float = Field(default=0.0, ge=0)
    quote_volume_24h_usdt: float = Field(default=0.0, ge=0)
    pct_change_24h: float | None = Field(default=None)
    funding_rate_8h: float | None = Field(
        default=None, description="Per-8h funding rate as decimal (e.g. 0.0001 = 0.01%)"
    )
    next_funding_time: datetime | None = Field(default=None)
    open_interest_usdt: float | None = Field(default=None, ge=0)
    data_timestamp: datetime = Field(..., description="Exchange/source timestamp (UTC)")
    fetched_at: datetime = Field(default_factory=utc_now)


class Candle(BaseModel):
    """Single OHLCV candle bar in USDT."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    exchange: str
    source: str
    timeframe: str = Field(..., pattern=r"^(1m|5m|15m|30m|1h|4h|1d|1w)$")
    open_time: datetime
    open: float = Field(..., gt=0)
    high: float = Field(..., gt=0)
    low: float = Field(..., gt=0)
    close: float = Field(..., gt=0)
    volume: float = Field(..., ge=0)
    quote_volume_usdt: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_ohlc_bounds(self) -> Candle:
        if self.high < max(self.open, self.close):
            raise ValueError("Candle high must be >= max(open, close)")
        if self.low > min(self.open, self.close):
            raise ValueError("Candle low must be <= min(open, close)")
        return self


class SymbolTradeRules(BaseModel):
    """Perpetual contract trading constraints from CoinSwitch /instrument_info or fallback."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    exchange: str
    min_notional_usdt: float = Field(default=5.0, gt=0, description="Minimum order notional in USDT")
    max_notional_usdt: float | None = Field(default=None, gt=0)
    min_qty: float = Field(default=0.0001, gt=0)
    step_size: float = Field(default=0.0001, gt=0)
    tick_size: float = Field(default=0.01, gt=0)
    base_precision: int = Field(default=4, ge=0)
    quote_precision: int = Field(default=4, ge=0)
    min_leverage: float = Field(default=1.0, ge=1.0)
    max_leverage: float = Field(default=20.0, ge=1.0)
    maker_fee_pct: float = Field(default=0.0002, ge=0.0)
    taker_fee_pct: float = Field(default=0.0005, ge=0.0)
    maintenance_margin_rate: float = Field(default=0.005, gt=0.0, lt=0.5)
    active: bool = True


# ---------------------------------------------------------------------------
# 2. Research Models (Fundamentals & News/Sentiment)
# ---------------------------------------------------------------------------


class SourceCitation(BaseModel):
    """Mandatory citation attached to every fundamental or news claim."""

    model_config = ConfigDict(frozen=True)

    source_name: str
    url: str | None = None
    published_at: datetime | None = None
    fetched_at: datetime = Field(default_factory=utc_now)


class FundamentalRecord(BaseModel):
    """Structured output of Agent 2 (Fundamental Analysis)."""

    research_id: str
    coin: str
    symbol: str
    as_of_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    market_cap_usd: float | None = Field(default=None, ge=0)
    fdv_usd: float | None = Field(default=None, ge=0)
    circulating_supply: float | None = Field(default=None, ge=0)
    total_supply: float | None = Field(default=None, ge=0)
    max_supply: float | None = Field(default=None, ge=0)
    mcap_fdv_ratio: float | None = Field(default=None, ge=0, le=1.5)
    token_unlock_status: str = Field(default="DATA_UNAVAILABLE")
    dev_activity_score: float | None = Field(default=None, ge=0, le=100)
    tvl_usd: float | None = Field(default=None, ge=0)
    ecosystem_notes: str = ""
    token_utility_notes: str = ""
    category: FundamentalCategory = FundamentalCategory.INSUFFICIENT_DATA
    fundamental_score: float = Field(..., ge=0, le=100)
    catalysts: list[str] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list)
    severe_red_flag: bool = False
    sources: list[SourceCitation] = Field(default_factory=list)
    summary: str = ""
    created_at: datetime = Field(default_factory=utc_now)


class NewsItem(BaseModel):
    """Verified news or sentiment item with mandatory source and timestamp."""

    news_id: str
    coin: str | None = Field(default=None, description="Coin base ticker or 'MARKET' for macro news")
    headline: str = Field(..., min_length=5)
    source_name: str = Field(..., min_length=1)
    source_url: str = Field(..., min_length=8)
    published_at: datetime
    fetched_at: datetime = Field(default_factory=utc_now)
    sentiment_label: str = Field(..., pattern=r"^(POSITIVE|NEGATIVE|NEUTRAL)$")
    sentiment_score: float = Field(..., ge=-1.0, le=1.0)
    catalyst_type: str = Field(
        default="GENERAL",
        description="PROTOCOL_UPGRADE | LISTING | DELISTING | REGULATORY | SECURITY_INCIDENT | PARTNERSHIP | GENERAL",
    )
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED
    manipulation_flag: bool = False
    summary: str = ""


# ---------------------------------------------------------------------------
# 3. Signals, Risk, Paper Execution & Futures Positions (Pure USDT)
# ---------------------------------------------------------------------------


class TradingSignal(BaseModel):
    """Symmetric Long/Short Perpetual Futures signal with multi-indicator enforcement."""

    signal_id: str
    signal_hash: str = Field(..., description="Deterministic idempotency hash preventing duplicate orders")
    run_id: str
    symbol: str
    strategy_name: str
    timeframe: str
    signal_class: SignalClass
    action: SignalAction
    entry_price: float | None = Field(default=None, gt=0)
    stop_loss: float | None = Field(default=None, gt=0)
    target_price: float | None = Field(default=None, gt=0)
    risk_reward: float | None = Field(default=None, ge=0)
    requested_leverage: float = Field(default=1.0, ge=1.0, le=2.0)
    order_type: OrderType = OrderType.MARKET
    confidence: float = Field(..., ge=0.0, le=1.0)
    indicators_used: list[str] = Field(default_factory=list)
    reasoning: str = Field(..., min_length=5)
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def enforce_multi_indicator_and_direction_bounds(self) -> TradingSignal:
        active_actions = (
            SignalAction.LONG,
            SignalAction.SHORT,
            SignalAction.CLOSE_LONG,
            SignalAction.CLOSE_SHORT,
        )
        if self.action in active_actions and len(self.indicators_used) < 2:
            raise ValueError("Entry/exit signals must be confirmed by at least 2 independent indicators/factors.")
        if self.action == SignalAction.LONG and self.entry_price:
            if self.stop_loss is not None and self.stop_loss >= self.entry_price:
                raise ValueError("For LONG signals, stop_loss must be strictly below entry_price.")
            if self.target_price is not None and self.target_price <= self.entry_price:
                raise ValueError("For LONG signals, target_price must be strictly above entry_price.")
        if self.action == SignalAction.SHORT and self.entry_price:
            if self.stop_loss is not None and self.stop_loss <= self.entry_price:
                raise ValueError("For SHORT signals, stop_loss must be strictly above entry_price.")
            if self.target_price is not None and self.target_price >= self.entry_price:
                raise ValueError("For SHORT signals, target_price must be strictly below entry_price.")
        return self


class RiskAssessment(BaseModel):
    """Output of Agent 6 (Risk Management) approving or rejecting a futures trade."""

    approved: bool
    signal_id: str
    symbol: str
    strategy_name: str
    position_side: PositionSide | None = None
    approved_leverage: float = Field(default=1.0, ge=1.0, le=2.0)
    recommended_quantity: float = Field(default=0.0, ge=0)
    recommended_notional_usdt: float = Field(default=0.0, ge=0)
    required_margin_usdt: float = Field(default=0.0, ge=0)
    estimated_liquidation_price: float | None = Field(default=None, gt=0)
    estimated_risk_usdt: float = Field(default=0.0, ge=0)
    estimated_fees_usdt: float = Field(default=0.0, ge=0)
    estimated_slippage_usdt: float = Field(default=0.0, ge=0)
    kill_switch_triggered: bool = False
    rejection_reasons: list[str] = Field(default_factory=list)
    checked_at: datetime = Field(default_factory=utc_now)


class PendingOrder(BaseModel):
    """Resting simulated Limit order awaiting price touch in the paper engine."""

    order_id: str
    client_order_id: str
    signal_hash: str
    symbol: str
    strategy_name: str
    position_side: PositionSide
    order_type: OrderType = OrderType.LIMIT
    limit_price: float = Field(..., gt=0)
    quantity: float = Field(..., gt=0)
    leverage: float = Field(default=1.0, ge=1.0, le=2.0)
    reserved_margin_usdt: float = Field(..., gt=0)
    stop_loss: float = Field(..., gt=0)
    target_price: float = Field(..., gt=0)
    entry_reasoning: str = ""
    status: str = Field(default="PENDING", pattern=r"^(PENDING|FILLED|CANCELLED|EXPIRED)$")
    created_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime | None = None


class OpenPosition(BaseModel):
    """Active isolated-margin virtual USDT perpetual futures position."""

    position_id: str
    trade_id: str
    symbol: str
    strategy_name: str
    position_side: PositionSide
    margin_mode: str = "ISOLATED"
    leverage: float = Field(default=1.0, ge=1.0, le=2.0)
    entry_timestamp: datetime
    entry_price: float = Field(..., gt=0)
    quantity: float = Field(..., gt=0)
    notional_usdt: float = Field(..., gt=0)
    margin_used_usdt: float = Field(..., gt=0)
    liquidation_price: float = Field(..., gt=0)
    stop_loss: float = Field(..., gt=0)
    target_price: float = Field(..., gt=0)
    current_price: float = Field(..., gt=0)
    unrealized_pnl_usdt: float = 0.0
    entry_fees_usdt: float = Field(default=0.0, ge=0)
    entry_slippage_usdt: float = Field(default=0.0, ge=0)
    accrued_funding_usdt: float = 0.0
    last_funding_applied_at: datetime | None = None
    entry_reasoning: str = ""
    status: TradeStatus = TradeStatus.OPEN


class ClosedTrade(BaseModel):
    """Completed virtual USDT perpetual futures trade with full cost attribution."""

    trade_id: str
    symbol: str
    strategy_name: str
    position_side: PositionSide
    leverage: float = Field(default=1.0, ge=1.0, le=2.0)
    entry_timestamp: datetime
    entry_price: float = Field(..., gt=0)
    quantity: float = Field(..., gt=0)
    notional_usdt: float = Field(..., gt=0)
    margin_used_usdt: float = Field(..., gt=0)
    stop_loss: float = Field(..., gt=0)
    target_price: float = Field(..., gt=0)
    exit_timestamp: datetime
    exit_price: float = Field(..., gt=0)
    gross_pnl_usdt: float
    fees_usdt: float = Field(..., ge=0)
    slippage_usdt: float = Field(..., ge=0)
    funding_pnl_usdt: float = 0.0
    net_pnl_usdt: float
    return_on_margin_pct: float
    trade_status: TradeStatus
    entry_reasoning: str
    exit_reasoning: str

    @field_validator("trade_status")
    @classmethod
    def validate_closed_status(cls, value: TradeStatus) -> TradeStatus:
        if value == TradeStatus.OPEN:
            raise ValueError("ClosedTrade cannot have status OPEN")
        return value


class TradeExecutionLog(BaseModel):
    """Audit trail entry for every simulated futures order attempt."""

    log_id: str
    client_order_id: str
    signal_hash: str
    trade_id: str | None = None
    symbol: str
    strategy_name: str
    order_type: OrderType
    side: OrderSide
    position_side: PositionSide
    requested_price: float = Field(..., gt=0)
    executed_price: float | None = Field(default=None, gt=0)
    quantity: float = Field(..., ge=0)
    leverage: float = Field(default=1.0, ge=1.0, le=2.0)
    fee_usdt: float = Field(default=0.0, ge=0)
    slippage_usdt: float = Field(default=0.0, ge=0)
    status: str = Field(..., description="FILLED | PENDING | REJECTED | DUPLICATE_BLOCKED | CANCELLED")
    rejection_reason: str | None = None
    executed_at: datetime = Field(default_factory=utc_now)


class PortfolioSnapshot(BaseModel):
    """Point-in-time virtual USDT futures wallet snapshot."""

    snapshot_id: str
    timestamp: datetime = Field(default_factory=utc_now)
    starting_capital_usdt: float = Field(default=100.0, gt=0)
    available_balance_usdt: float = Field(..., ge=0)
    margin_locked_usdt: float = Field(default=0.0, ge=0)
    total_equity_usdt: float = Field(..., ge=0)
    realized_pnl_usdt: float = 0.0
    unrealized_pnl_usdt: float = 0.0
    cumulative_funding_usdt: float = 0.0
    drawdown_pct: float = Field(default=0.0, ge=0.0)
    open_positions_count: int = Field(default=0, ge=0)
    kill_switch_active: bool = False
    kill_switch_reason: str | None = None


# ---------------------------------------------------------------------------
# 4. Agent Communication, Backtesting & Reporting Models
# ---------------------------------------------------------------------------


class AgentDecisionRecord(BaseModel):
    """Persisted trace of an agent's output and any inter-agent disagreement."""

    decision_id: str
    run_id: str
    symbol: str
    agent_name: str
    decision: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    disagreement_flag: bool = False
    disagreement_details: str | None = None
    reasoning: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class AgentMessage(BaseModel):
    """Typed envelope passed between agents during orchestration."""

    run_id: str
    agent_name: str
    timestamp_utc: datetime = Field(default_factory=utc_now)
    confidence: float = Field(..., ge=0.0, le=1.0)
    data_sources: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)


class StrategyMetrics(BaseModel):
    """Standardized net-of-costs USDT performance summary for backtests, WF, and paper audits."""

    strategy_name: str
    strategy_version: str = "2.0.0"
    period_label: str = "FULL"
    total_trades: int = Field(default=0, ge=0)
    winning_trades: int = Field(default=0, ge=0)
    losing_trades: int = Field(default=0, ge=0)
    long_trades: int = Field(default=0, ge=0)
    short_trades: int = Field(default=0, ge=0)
    win_rate_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    profit_factor: float = Field(default=0.0, ge=0.0)
    avg_win_usdt: float = 0.0
    avg_loss_usdt: float = 0.0
    expectancy_usdt: float = 0.0
    avg_risk_reward: float = 0.0
    max_drawdown_pct: float = Field(default=0.0, ge=0.0)
    max_losing_streak: int = Field(default=0, ge=0)
    gross_pnl_usdt: float = 0.0
    total_fees_usdt: float = Field(default=0.0, ge=0.0)
    total_slippage_usdt: float = Field(default=0.0, ge=0.0)
    total_funding_pnl_usdt: float = 0.0
    net_pnl_usdt: float = 0.0
    net_return_pct: float = 0.0
    validation_decision: ValidationDecision = ValidationDecision.NEEDS_MORE_TESTING


class DailyReportRecord(BaseModel):
    """Metadata record for daily market & trading summaries."""

    report_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    market_regime: MarketRegime
    top_coins: list[str] = Field(default_factory=list)
    summary_md_path: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class WeeklyReportRecord(BaseModel):
    """Metadata record for weekly independent audit reports in USDT."""

    iso_week: str = Field(..., pattern=r"^\d{4}-W\d{2}$")
    start_date: str
    end_date: str
    starting_balance_usdt: float
    ending_balance_usdt: float
    total_pnl_usdt: float
    profitable_trades: int = Field(default=0, ge=0)
    losing_trades: int = Field(default=0, ge=0)
    best_strategy: str | None = None
    worst_strategy: str | None = None
    max_drawdown_pct: float = Field(default=0.0, ge=0.0)
    validation_decisions: dict[str, str] = Field(default_factory=dict)
    lessons_learned: list[str] = Field(default_factory=list)
    next_week_priorities: list[str] = Field(default_factory=list)
    report_md_path: str
    created_at: datetime = Field(default_factory=utc_now)
