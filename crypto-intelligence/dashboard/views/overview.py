"""Section A: Portfolio Overview (Pure USDT Virtual Equity, P&L, Win Rate & Drawdown)."""

from __future__ import annotations

import streamlit as st

from dashboard.components.charts import build_equity_drawdown_chart
from dashboard.data_service import DashboardDataService


def render_overview(service: DashboardDataService) -> None:
    """Render Section A: Virtual capital, portfolio value, P&L breakdown, and equity curve."""
    st.subheader("A. Virtual Portfolio Overview (USDT)")
    ov = service.get_overview_summary()

    r1 = st.columns(5)
    r1[0].metric("Starting Capital", f"${ov.starting_capital_usdt:,.2f} USDT")
    r1[1].metric(
        "Current Portfolio Value",
        f"${ov.current_equity_usdt:,.2f} USDT",
        delta=f"{ov.total_pnl_usdt:+.2f} USDT ({ov.total_return_pct:+.2f}%)",
    )
    r1[2].metric("Realized P&L", f"${ov.realized_pnl_usdt:+.4f} USDT")
    r1[3].metric("Unrealized P&L", f"${ov.unrealized_pnl_usdt:+.4f} USDT")
    r1[4].metric("Cumulative Funding", f"${ov.cumulative_funding_usdt:+.4f} USDT")

    r2 = st.columns(5)
    r2[0].metric("Available Balance", f"${ov.available_balance_usdt:,.2f} USDT")
    r2[1].metric("Margin Locked", f"${ov.margin_locked_usdt:,.2f} USDT")
    r2[2].metric("Open / Closed Trades", f"{ov.open_trades_count} open / {ov.closed_trades_count} closed")
    r2[3].metric("Win Rate", f"{ov.win_rate_pct:.1f}%")
    r2[4].metric(
        "Max Drawdown",
        f"{ov.max_drawdown_pct:.2f}%",
        help="Hard Kill Switch triggers at 10.0% peak-to-trough drawdown, -2.0% daily loss, or -5.0% weekly loss.",
    )

    st.caption(
        f"30-Day Minimum Paper-Trading Gate Progress: **{ov.consecutive_paper_days} / 30 consecutive days** "
        f"| Pending Limit Orders: **{ov.pending_orders_count}**"
    )
    st.progress(min(1.0, ov.consecutive_paper_days / 30.0))

    fig = build_equity_drawdown_chart(ov.snapshots)
    st.plotly_chart(fig, use_container_width=True)
