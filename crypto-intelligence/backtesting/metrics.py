"""Standardized strategy performance metrics calculator (gross vs net after fees & slippage)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from core.models import ClosedTrade, StrategyMetrics, ValidationDecision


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
        if tr.net_pnl_inr <= 0:
            current += 1
            if current > longest:
                longest = current
        else:
            current = 0
    return longest


def compute_strategy_metrics(
    strategy_name: str,
    trades: Sequence[ClosedTrade],
    starting_capital_inr: float = 5000.0,
    equity_curve: Sequence[float] | None = None,
    strategy_version: str = "1.0.0",
    period_label: str = "FULL",
    validation_decision: ValidationDecision = ValidationDecision.NEEDS_MORE_TESTING,
) -> StrategyMetrics:
    """Calculate complete net-of-costs strategy statistics from closed trades and equity history."""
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

    wins = [t for t in ordered if t.net_pnl_inr > 0]
    losses = [t for t in ordered if t.net_pnl_inr <= 0]

    win_count = len(wins)
    loss_count = len(losses)
    win_rate_pct = (win_count / total_trades) * 100.0

    gross_profit = sum(t.net_pnl_inr for t in wins)
    gross_loss = abs(sum(t.net_pnl_inr for t in losses))
    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        # Cap infinite PF to a realistic finite upper bound for numeric comparison
        profit_factor = 10.0
    else:
        profit_factor = 0.0

    avg_win = (gross_profit / win_count) if win_count > 0 else 0.0
    avg_loss = (-gross_loss / loss_count) if loss_count > 0 else 0.0
    expectancy = sum(t.net_pnl_inr for t in ordered) / total_trades

    # Realized average risk/reward: avg_win / abs(avg_loss)
    if avg_loss < 0 and avg_win > 0:
        avg_rr = avg_win / abs(avg_loss)
    else:
        # Fallback to planned R:R if no losing trades yet
        planned_rrs = [
            (t.target_price - t.entry_price) / (t.entry_price - t.stop_loss)
            for t in ordered
            if t.entry_price > t.stop_loss
        ]
        avg_rr = (sum(planned_rrs) / len(planned_rrs)) if planned_rrs else 0.0

    gross_pnl = sum(t.gross_pnl_inr for t in ordered)
    total_fees = sum(t.fees_inr for t in ordered)
    total_slippage = sum(t.slippage_inr for t in ordered)
    net_pnl = sum(t.net_pnl_inr for t in ordered)
    net_return_pct = (net_pnl / starting_capital_inr) * 100.0 if starting_capital_inr > 0 else 0.0

    if equity_curve is not None and len(equity_curve) > 0:
        curve_vals = list(equity_curve)
    else:
        eq = starting_capital_inr
        curve_vals = [eq]
        for tr in ordered:
            eq += tr.net_pnl_inr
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
        win_rate_pct=round(win_rate_pct, 2),
        profit_factor=round(profit_factor, 3) if math.isfinite(profit_factor) else 0.0,
        avg_win_inr=round(avg_win, 2),
        avg_loss_inr=round(avg_loss, 2),
        expectancy_inr=round(expectancy, 2),
        avg_risk_reward=round(avg_rr, 2),
        max_drawdown_pct=round(max_dd, 2),
        max_losing_streak=max_streak,
        gross_pnl_inr=round(gross_pnl, 2),
        total_fees_inr=round(total_fees, 2),
        total_slippage_inr=round(total_slippage, 2),
        net_pnl_inr=round(net_pnl, 2),
        net_return_pct=round(net_return_pct, 2),
        validation_decision=validation_decision,
    )
