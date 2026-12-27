"""Base strategy contract for symmetric Long/Short USDT Perpetual Futures strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field, model_validator

from core.models import SignalAction


class StrategyOutput(BaseModel):
    """Typed output produced by a strategy on the latest closed candle."""

    strategy_name: str
    strategy_version: str
    symbol: str
    timeframe: str
    action: SignalAction = SignalAction.HOLD
    entry_price: float | None = Field(default=None, gt=0)
    stop_loss: float | None = Field(default=None, gt=0)
    target_price: float | None = Field(default=None, gt=0)
    risk_reward: float | None = Field(default=None, ge=0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    indicators_used: list[str] = Field(default_factory=list)
    reasoning: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def enforce_multi_indicator_and_bounds(self) -> StrategyOutput:
        active_actions = (
            SignalAction.LONG,
            SignalAction.SHORT,
            SignalAction.CLOSE_LONG,
            SignalAction.CLOSE_SHORT,
        )
        if self.action in active_actions and len(self.indicators_used) < 2:
            raise ValueError(
                f"Strategy '{self.strategy_name}' attempted {self.action} with fewer than 2 confirming indicators."
            )
        if self.action == SignalAction.LONG:
            if self.entry_price is None or self.stop_loss is None or self.target_price is None:
                raise ValueError("LONG signal must specify entry_price, stop_loss, and target_price.")
            if self.stop_loss >= self.entry_price:
                raise ValueError("LONG signal stop_loss must be strictly below entry_price.")
            if self.target_price <= self.entry_price:
                raise ValueError("LONG signal target_price must be strictly above entry_price.")
        if self.action == SignalAction.SHORT:
            if self.entry_price is None or self.stop_loss is None or self.target_price is None:
                raise ValueError("SHORT signal must specify entry_price, stop_loss, and target_price.")
            if self.stop_loss <= self.entry_price:
                raise ValueError("SHORT signal stop_loss must be strictly above entry_price.")
            if self.target_price >= self.entry_price:
                raise ValueError("SHORT signal target_price must be strictly below entry_price.")
        return self


class BaseStrategy(ABC):
    """Abstract base class for deterministic symmetric Long/Short USDT Perpetual Futures strategies."""

    name: str
    version: str
    timeframe: str
    min_bars_required: int = 60

    def __init__(
        self,
        version: str = "2.0.0",
        timeframe: str = "4h",
        params: dict[str, Any] | None = None,
        allow_short: bool = True,
    ) -> None:
        self.version = version
        self.timeframe = timeframe
        self.params: dict[str, Any] = dict(params or {})
        self.allow_short = allow_short

    def _hold(self, symbol: str, reasoning: str, metadata: dict[str, Any] | None = None) -> StrategyOutput:
        return StrategyOutput(
            strategy_name=self.name,
            strategy_version=self.version,
            symbol=symbol,
            timeframe=self.timeframe,
            action=SignalAction.HOLD,
            confidence=0.0,
            indicators_used=[],
            reasoning=reasoning,
            metadata=metadata or {},
        )

    @abstractmethod
    def evaluate(
        self,
        df: pd.DataFrame,
        symbol: str,
        btc_df: pd.DataFrame | None = None,
    ) -> StrategyOutput:
        """Evaluate the strategy using ONLY historical rows in `df` up to `df.iloc[-1]`."""
