"""Standardized USDT Perpetual Futures performance metrics calculator (net of fees, slippage & funding)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from core.models import ClosedTrade, PositionSide, StrategyMetrics, ValidationDecision


def compute_max_drawdown_pct(equity_values: Sequence[float]) -> float:
    """Compute maximum peak-to-trough percentage drawdown (0-100 scale)."""
    if not equity_values:
        return 0.0
    peak = float(equity_values[0])
    max_dd = 0.0
    for eq in equity_values:
        val = float(eq)
        if val > peak:
            peak = val
        if peak > 0:
            dd = ((peak - val) / peak) * 100.0
            if dd > max_dd:
                max_dd = dd
    return round(max_dd, 4)


def compute_max_losing_streak(trades: Sequence[ClosedTrade]) -> int:
    """Return longest consecutive streak of net-negative closed trades."""
    ordered = sorted(trades, key=lambda t: t.exit_timestamp)
    longest = 0
    current = 0
    for tr in ordered:
        if tr.net_pnl_usdt <= 0:
            current += 1
            if current > longest:
                longest = current
        else:
            current = 0
    return longest


def compute_strategy_metrics(
    strategy_name: str,
    trades: Sequence[ClosedTrade],
    starting_capital_usdt: float = 100.0,
    equity_curve: Sequence[float] | None = None,
    strategy_version: str = "2.0.0",
    period_label: str = "FULL",
    validation_decision: ValidationDecision = ValidationDecision.NEEDS_MORE_TESTING,
) -> StrategyMetrics:
    """Calculate complete net-of-costs USDT futures statistics from closed trades and equity curve."""
    ordered = sorted(trades, key=lambda t: t.exit_timestamp)
    total_trades = len(ordered)

    if total_trades == 0:
        max_dd = compute_max_drawdown_pct(equity_curve) if equity_curve else 0.0
        return StrategyMetrics(
            strategy_name=strategy_name,
            strategy_version=strategy_version,
            period_label=period_label,
            max_drawdown_pct=max_dd,
            validation_decision=validation_decision,
        )

    wins = [t for t in ordered if t.net_pnl_usdt > 0]
    losses = [t for t in ordered if t.net_pnl_usdt <= 0]
    long_trades = sum(1 for t in ordered if t.position_side == PositionSide.LONG)
    short_trades = sum(1 for t in ordered if t.position_side == PositionSide.SHORT)

    win_count = len(wins)
    loss_count = len(losses)
    win_rate_pct = (win_count / total_trades) * 100.0

    gross_profit = sum(t.net_pnl_usdt for t in wins)
    gross_loss = abs(sum(t.net_pnl_usdt for t in losses))
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = 10.0
    else:
        profit_factor = 0.0

    avg_win = (gross_profit / win_count) if win_count > 0 else 0.0
    avg_loss = (-gross_loss / loss_count) if loss_count > 0 else 0.0
    expectancy = sum(t.net_pnl_usdt for t in ordered) / total_trades

    if avg_loss < 0 and avg_win > 0:
        avg_rr = avg_win / abs(avg_loss)
    else:
        planned_rrs: list[float] = []
        for t in ordered:
            risk = abs(t.entry_price - t.stop_loss)
            reward = abs(t.target_price - t.entry_price)
            if risk > 0:
                planned_rrs.append(reward / risk)
        avg_rr = (sum(planned_rrs) / len(planned_rrs)) if planned_rrs else 0.0

    gross_pnl = sum(t.gross_pnl_usdt for t in ordered)
    total_fees = sum(t.fees_usdt for t in ordered)
    total_slippage = sum(t.slippage_usdt for t in ordered)
    total_funding = sum(t.funding_pnl_usdt for t in ordered)
    net_pnl = sum(t.net_pnl_usdt for t in ordered)
    net_return_pct = (net_pnl / starting_capital_usdt) * 100.0 if starting_capital_usdt > 0 else 0.0

    if equity_curve is not None and len(equity_curve) > 0:
        curve_vals = list(equity_curve)
    else:
        eq = starting_capital_usdt
        curve_vals = [eq]
        for tr in ordered:
            eq += tr.net_pnl_usdt
            curve_vals.append(eq)

    max_dd = compute_max_drawdown_pct(curve_vals)
    max_streak = compute_max_losing_streak(ordered)

    return StrategyMetrics(
        strategy_name=strategy_name,
        strategy_version=strategy_version,
        period_label=period_label,
        total_trades=total_trades,
        winning_trades=win_count,
        losing_trades=loss_count,
        long_trades=long_trades,
        short_trades=short_trades,
        win_rate_pct=round(win_rate_pct, 2),
        profit_factor=round(profit_factor, 3) if math.isfinite(profit_factor) else 0.0,
        avg_win_usdt=round(avg_win, 4),
        avg_loss_usdt=round(avg_loss, 4),
        expectancy_usdt=round(expectancy, 4),
        avg_risk_reward=round(avg_rr, 2),
        max_drawdown_pct=round(max_dd, 2),
        max_losing_streak=max_streak,
        gross_pnl_usdt=round(gross_pnl, 4),
        total_fees_usdt=round(total_fees, 4),
        total_slippage_usdt=round(total_slippage, 4),
        total_funding_pnl_usdt=round(total_funding, 4),
        net_pnl_usdt=round(net_pnl, 4),
        net_return_pct=round(net_return_pct, 2),
        validation_decision=validation_decision,
    )
