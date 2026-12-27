"""Event-driven, strictly zero-lookahead USDT-Margined Perpetual Futures Backtesting Engine.

Anti-bias & Futures safety guarantees:
  1. Signals computed on bar `i` close NEVER execute at bar `i` close; they fill on bar `i+1` open.
  2. Supports symmetric LONG & SHORT isolated-margin positions (`leverage` capped <= 2.0x).
  3. Deducts futures taker fees, adverse slippage, AND 8-hour perpetual funding payments.
  4. Computes isolated liquidation price; intra-bar collisions resolve conservatively:
     LIQUIDATION -> STOP-LOSS -> TAKE-PROFIT.
  5. Enforces $100 USDT percentage-based risk sizing (0.5-1% risk, <=45% margin cap, >= $5 min notional).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd

from backtesting.metrics import compute_strategy_metrics
from core.models import ClosedTrade, PositionSide, SignalAction, StrategyMetrics, TradeStatus
from strategies.base import BaseStrategy, StrategyOutput
from strategies.indicators import compute_all_indicators


def compute_isolated_liquidation_price(
    entry_price: float,
    side: PositionSide,
    leverage: float,
    maintenance_margin_rate: float = 0.005,
) -> float:
    """Compute realistic isolated-margin liquidation price for a USDT perpetual contract."""
    lev = max(1.0, min(2.0, leverage))
    if side == PositionSide.LONG:
        liq = entry_price * (1.0 - (1.0 / lev) + maintenance_margin_rate)
        return max(liq, entry_price * 0.0001)
    return entry_price * (1.0 + (1.0 / lev) - maintenance_margin_rate)


@dataclass(frozen=True)
class BacktestConfig:
    """Reproducible cost, leverage, margin, and funding parameters for USDT Futures backtests."""

    starting_capital_usdt: float = 100.0
    taker_fee_pct: float = 0.0005
    slippage_bps: float = 8.0
    default_funding_rate_8h: float = 0.0001
    funding_interval_hours: int = 8
    leverage: float = 1.0
    max_leverage: float = 2.0
    maintenance_margin_rate: float = 0.005
    max_risk_pct: float = 0.01
    max_margin_pct_of_equity: float = 0.45
    min_notional_usdt: float = 5.0
    liquidation_safety_buffer_pct: float = 0.05

    @property
    def effective_leverage(self) -> float:
        return max(1.0, min(self.max_leverage, self.leverage))

    @property
    def slippage_rate(self) -> float:
        return self.slippage_bps / 10_000.0


@dataclass
class BacktestResult:
    """Complete deterministic output of a historical USDT Futures backtest run."""

    strategy_name: str
    strategy_version: str
    symbol: str
    timeframe: str
    period_label: str
    metrics: StrategyMetrics
    trades: list[ClosedTrade] = field(default_factory=list)
    equity_timestamps: list[datetime] = field(default_factory=list)
    equity_values: list[float] = field(default_factory=list)
    final_equity_usdt: float = 100.0
    config_snapshot: dict[str, Any] = field(default_factory=dict)


@dataclass
class _SimFuturesPosition:
    trade_id: str
    symbol: str
    strategy_name: str
    side: PositionSide
    leverage: float
    entry_time: datetime
    entry_price: float
    raw_open_price: float
    quantity: float
    notional_usdt: float
    margin_used_usdt: float
    liquidation_price: float
    stop_loss: float
    target_price: float
    entry_fee_usdt: float
    entry_slippage_usdt: float
    accrued_funding_usdt: float
    last_bar_time: datetime
    entry_reasoning: str


class BacktestEngine:
    """Deterministic isolated-margin Long/Short USDT Perpetual Futures backtester."""

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()

    def _size_position(
        self,
        available_balance_usdt: float,
        equity_usdt: float,
        entry_price: float,
        stop_loss: float,
        side: PositionSide,
    ) -> tuple[float, float, float]:
        """Return (quantity, notional_usdt, margin_usdt) enforcing risk, margin, and min-notional rules."""
        stop_dist_pct = (
            (entry_price - stop_loss) / entry_price
            if side == PositionSide.LONG
            else (stop_loss - entry_price) / entry_price
        )
        if stop_dist_pct <= 0:
            return 0.0, 0.0, 0.0

        lev = self.config.effective_leverage
        risk_budget = equity_usdt * self.config.max_risk_pct
        round_trip_cost_pct = 2.0 * (self.config.taker_fee_pct + self.config.slippage_rate)
        notional_by_risk = risk_budget / (stop_dist_pct + round_trip_cost_pct)

        max_margin = min(equity_usdt * self.config.max_margin_pct_of_equity, available_balance_usdt * 0.98)
        max_notional_by_margin = max_margin * lev
        notional = min(notional_by_risk, max_notional_by_margin)

        if notional < self.config.min_notional_usdt:
            return 0.0, 0.0, 0.0

        margin = notional / lev
        fee = notional * self.config.taker_fee_pct
        if margin + fee > available_balance_usdt:
            return 0.0, 0.0, 0.0

        return notional / entry_price, notional, margin

    def _sl_safe_from_liquidation(self, side: PositionSide, stop_loss: float, liq_price: float) -> bool:
        buf = self.config.liquidation_safety_buffer_pct
        if side == PositionSide.LONG:
            return stop_loss > liq_price * (1.0 + buf)
        return stop_loss < liq_price * (1.0 - buf)

    def run(
        self,
        strategy: BaseStrategy,
        df: pd.DataFrame,
        symbol: str,
        btc_df: pd.DataFrame | None = None,
        period_label: str = "FULL",
    ) -> BacktestResult:
        """Execute a strictly causal bar-by-bar isolated-margin perpetual futures backtest."""
        if df.empty or len(df) < max(strategy.min_bars_required + 2, 10):
            empty_metrics = compute_strategy_metrics(
                strategy_name=strategy.name,
                trades=[],
                starting_capital_usdt=self.config.starting_capital_usdt,
                strategy_version=strategy.version,
                period_label=period_label,
            )
            return BacktestResult(
                strategy_name=strategy.name,
                strategy_version=strategy.version,
                symbol=symbol,
                timeframe=strategy.timeframe,
                period_label=period_label,
                metrics=empty_metrics,
                final_equity_usdt=self.config.starting_capital_usdt,
                config_snapshot={"strategy_params": strategy.params, "backtest": self.config.__dict__},
            )

        ind_df = compute_all_indicators(df.reset_index(drop=True))
        ind_btc = (
            compute_all_indicators(btc_df.reset_index(drop=True)) if btc_df is not None and not btc_df.empty else None
        )

        available_balance = self.config.starting_capital_usdt
        position: _SimFuturesPosition | None = None
        pending_signal: StrategyOutput | None = None
        trades: list[ClosedTrade] = []
        eq_times: list[datetime] = []
        eq_vals: list[float] = []
        trade_seq = 0

        warmup = max(strategy.min_bars_required, 2)
        fee_rate = self.config.taker_fee_pct
        slip_rate = self.config.slippage_rate
        lev = self.config.effective_leverage

        for idx in range(warmup, len(ind_df)):
            bar = ind_df.iloc[idx]
            bar_time = (
                bar["open_time"].to_pydatetime() if hasattr(bar["open_time"], "to_pydatetime") else bar["open_time"]
            )
            bar_open = float(bar["open"])
            bar_high = float(bar["high"])
            bar_low = float(bar["low"])
            bar_close = float(bar["close"])

            # 0. Apply simulated 8-hour funding settlement to open position based on elapsed hours
            if position is not None:
                elapsed_hours = max(0.0, (bar_time - position.last_bar_time).total_seconds() / 3600.0)
                funding_periods = elapsed_hours / float(self.config.funding_interval_hours)
                if funding_periods > 0:
                    mark_notional = position.quantity * bar_open
                    # Positive funding rate: LONG pays (-), SHORT receives (+)
                    direction_sign = -1.0 if position.side == PositionSide.LONG else 1.0
                    funding_delta = (
                        direction_sign * mark_notional * self.config.default_funding_rate_8h * funding_periods
                    )
                    position.accrued_funding_usdt += funding_delta
                    available_balance += funding_delta
                position.last_bar_time = bar_time

            # 1. Execute queued signal from previous bar close on current bar OPEN (zero look-ahead)
            if pending_signal is not None:
                if position is not None and (
                    (
                        pending_signal.action in (SignalAction.CLOSE_LONG, SignalAction.SHORT)
                        and position.side == PositionSide.LONG
                    )
                    or (
                        pending_signal.action in (SignalAction.CLOSE_SHORT, SignalAction.LONG)
                        and position.side == PositionSide.SHORT
                    )
                ):
                    exit_fill = (
                        bar_open * (1.0 - slip_rate)
                        if position.side == PositionSide.LONG
                        else bar_open * (1.0 + slip_rate)
                    )
                    closed, release = self._close_position(
                        pos=position,
                        exit_time=bar_time,
                        raw_exit_ref=bar_open,
                        exit_fill=exit_fill,
                        status=TradeStatus.CLOSED_SIGNAL,
                        exit_reason=pending_signal.reasoning,
                    )
                    trades.append(closed)
                    available_balance = max(0.0, available_balance + release)
                    position = None

                if position is None and pending_signal.action in (SignalAction.LONG, SignalAction.SHORT):
                    side = PositionSide.LONG if pending_signal.action == SignalAction.LONG else PositionSide.SHORT
                    fill_price = (
                        bar_open * (1.0 + slip_rate) if side == PositionSide.LONG else bar_open * (1.0 - slip_rate)
                    )
                    orig_entry = pending_signal.entry_price or bar_open
                    orig_sl = pending_signal.stop_loss or (orig_entry * (0.97 if side == PositionSide.LONG else 1.03))
                    orig_tp = pending_signal.target_price or (
                        orig_entry * (1.06 if side == PositionSide.LONG else 0.94)
                    )

                    sl_pct = max(0.005, abs(orig_entry - orig_sl) / orig_entry)
                    tp_pct = max(0.01, abs(orig_tp - orig_entry) / orig_entry)
                    adj_sl = fill_price * (1.0 - sl_pct) if side == PositionSide.LONG else fill_price * (1.0 + sl_pct)
                    adj_tp = (
                        fill_price * (1.0 + tp_pct)
                        if side == PositionSide.LONG
                        else max(fill_price * (1.0 - tp_pct), fill_price * 0.1)
                    )

                    liq_price = compute_isolated_liquidation_price(
                        fill_price, side, lev, self.config.maintenance_margin_rate
                    )
                    if self._sl_safe_from_liquidation(side, adj_sl, liq_price):
                        qty, notional, margin = self._size_position(
                            available_balance_usdt=available_balance,
                            equity_usdt=available_balance,
                            entry_price=fill_price,
                            stop_loss=adj_sl,
                            side=side,
                        )
                        if qty > 0:
                            entry_fee = notional * fee_rate
                            entry_slip = qty * abs(fill_price - bar_open)
                            available_balance -= margin + entry_fee
                            trade_seq += 1
                            position = _SimFuturesPosition(
                                trade_id=f"bt-{strategy.name}-{trade_seq:04d}",
                                symbol=symbol.upper(),
                                strategy_name=strategy.name,
                                side=side,
                                leverage=lev,
                                entry_time=bar_time,
                                entry_price=fill_price,
                                raw_open_price=bar_open,
                                quantity=qty,
                                notional_usdt=notional,
                                margin_used_usdt=margin,
                                liquidation_price=liq_price,
                                stop_loss=adj_sl,
                                target_price=adj_tp,
                                entry_fee_usdt=entry_fee,
                                entry_slippage_usdt=entry_slip,
                                accrued_funding_usdt=0.0,
                                last_bar_time=bar_time,
                                entry_reasoning=pending_signal.reasoning,
                            )

                pending_signal = None

            # 2. Check intra-bar Liquidation -> Stop-Loss -> Take-Profit (worst-case conservative order)
            if position is not None:
                is_long = position.side == PositionSide.LONG
                hit_liq = (
                    (bar_low <= position.liquidation_price) if is_long else (bar_high >= position.liquidation_price)
                )
                hit_sl = (bar_low <= position.stop_loss) if is_long else (bar_high >= position.stop_loss)
                hit_tp = (bar_high >= position.target_price) if is_long else (bar_low <= position.target_price)

                if hit_liq:
                    raw_ref = position.liquidation_price
                    exit_fill = raw_ref * (1.0 - slip_rate) if is_long else raw_ref * (1.0 + slip_rate)
                    closed, _ = self._close_position(
                        pos=position,
                        exit_time=bar_time,
                        raw_exit_ref=raw_ref,
                        exit_fill=exit_fill,
                        status=TradeStatus.CLOSED_LIQUIDATION,
                        exit_reason=f"Isolated liquidation triggered at ${position.liquidation_price:.4f}.",
                    )
                    trades.append(closed)
                    # Isolated margin caps loss at allocated margin
                    position = None
                elif hit_sl:
                    raw_ref = min(bar_open, position.stop_loss) if is_long else max(bar_open, position.stop_loss)
                    exit_fill = raw_ref * (1.0 - slip_rate) if is_long else raw_ref * (1.0 + slip_rate)
                    closed, release = self._close_position(
                        pos=position,
                        exit_time=bar_time,
                        raw_exit_ref=raw_ref,
                        exit_fill=exit_fill,
                        status=TradeStatus.CLOSED_SL,
                        exit_reason=f"Stop-loss triggered at ${position.stop_loss:.4f}.",
                    )
                    trades.append(closed)
                    available_balance = max(0.0, available_balance + release)
                    position = None
                elif hit_tp:
                    raw_ref = max(bar_open, position.target_price) if is_long else min(bar_open, position.target_price)
                    exit_fill = raw_ref * (1.0 - slip_rate) if is_long else raw_ref * (1.0 + slip_rate)
                    closed, release = self._close_position(
                        pos=position,
                        exit_time=bar_time,
                        raw_exit_ref=raw_ref,
                        exit_fill=exit_fill,
                        status=TradeStatus.CLOSED_TP,
                        exit_reason=f"Take-profit hit at ${position.target_price:.4f}.",
                    )
                    trades.append(closed)
                    available_balance = max(0.0, available_balance + release)
                    position = None

            # 3. Mark-to-market USDT equity snapshot
            if position is not None:
                unr = (
                    (bar_close - position.entry_price) * position.quantity
                    if position.side == PositionSide.LONG
                    else (position.entry_price - bar_close) * position.quantity
                )
                equity = available_balance + max(0.0, position.margin_used_usdt + unr)
            else:
                equity = available_balance
            eq_times.append(bar_time)
            eq_vals.append(round(equity, 4))

            # 4. Evaluate strategy strictly on bars `0..idx` ONLY and queue for bar `idx + 1` open
            if idx + 1 < len(ind_df):
                btc_slice = ind_btc[ind_btc["open_time"] <= bar["open_time"]] if ind_btc is not None else None
                sig = strategy.evaluate(ind_df.iloc[: idx + 1], symbol=symbol, btc_df=btc_slice)
                if sig.action != SignalAction.HOLD:
                    pending_signal = sig

        final_eq = eq_vals[-1] if eq_vals else self.config.starting_capital_usdt
        metrics = compute_strategy_metrics(
            strategy_name=strategy.name,
            trades=trades,
            starting_capital_usdt=self.config.starting_capital_usdt,
            equity_curve=eq_vals,
            strategy_version=strategy.version,
            period_label=period_label,
        )
        return BacktestResult(
            strategy_name=strategy.name,
            strategy_version=strategy.version,
            symbol=symbol,
            timeframe=strategy.timeframe,
            period_label=period_label,
            metrics=metrics,
            trades=trades,
            equity_timestamps=eq_times,
            equity_values=eq_vals,
            final_equity_usdt=round(final_eq, 4),
            config_snapshot={"strategy_params": strategy.params, "backtest": self.config.__dict__},
        )

    def _close_position(
        self,
        pos: _SimFuturesPosition,
        exit_time: datetime,
        raw_exit_ref: float,
        exit_fill: float,
        status: TradeStatus,
        exit_reason: str,
    ) -> tuple[ClosedTrade, float]:
        is_long = pos.side == PositionSide.LONG
        gross_pnl = (
            (raw_exit_ref - pos.raw_open_price) * pos.quantity
            if is_long
            else (pos.raw_open_price - raw_exit_ref) * pos.quantity
        )
        price_pnl_after_slip = (
            (exit_fill - pos.entry_price) * pos.quantity if is_long else (pos.entry_price - exit_fill) * pos.quantity
        )
        exit_notional = pos.quantity * exit_fill
        exit_fee = exit_notional * self.config.taker_fee_pct
        exit_slip = pos.quantity * abs(raw_exit_ref - exit_fill)
        total_fees = pos.entry_fee_usdt + exit_fee
        total_slippage = pos.entry_slippage_usdt + exit_slip
        net_pnl = price_pnl_after_slip - total_fees + pos.accrued_funding_usdt

        # Isolated margin caps wallet debit at allocated margin
        margin_release = max(0.0, pos.margin_used_usdt + price_pnl_after_slip - exit_fee)
        rom_pct = (net_pnl / pos.margin_used_usdt) * 100.0 if pos.margin_used_usdt > 0 else 0.0

        closed = ClosedTrade(
            trade_id=pos.trade_id,
            symbol=pos.symbol,
            strategy_name=pos.strategy_name,
            position_side=pos.side,
            leverage=pos.leverage,
            entry_timestamp=pos.entry_time,
            entry_price=round(pos.entry_price, 6),
            quantity=round(pos.quantity, 8),
            notional_usdt=round(pos.notional_usdt, 4),
            margin_used_usdt=round(pos.margin_used_usdt, 4),
            stop_loss=round(pos.stop_loss, 6),
            target_price=round(pos.target_price, 6),
            exit_timestamp=exit_time,
            exit_price=round(exit_fill, 6),
            gross_pnl_usdt=round(gross_pnl, 4),
            fees_usdt=round(total_fees, 4),
            slippage_usdt=round(total_slippage, 4),
            funding_pnl_usdt=round(pos.accrued_funding_usdt, 4),
            net_pnl_usdt=round(net_pnl, 4),
            return_on_margin_pct=round(rom_pct, 2),
            trade_status=status,
            entry_reasoning=pos.entry_reasoning,
            exit_reasoning=exit_reason,
        )
        return closed, margin_release
