"""Section C: Active Dummy / Paper Positions & Resting Limit Orders."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.models import PositionSide
from dashboard.data_service import DashboardDataService


def render_dummy_trades(service: DashboardDataService) -> None:
    """Render Section C: Open virtual futures positions and pending limit orders."""
    st.subheader("C. Active Dummy Trades (Open Paper Positions)")
    positions = service.get_open_positions()
    pending = service.get_pending_orders()

    if not positions:
        st.info("No open paper positions right now (max 2 concurrent isolated-margin positions allowed).")
    else:
        rows = []
        for p in positions:
            action_label = "BUY / LONG" if p.position_side == PositionSide.LONG else "SELL / SHORT"
            rom = (p.unrealized_pnl_usdt / p.margin_used_usdt) * 100.0 if p.margin_used_usdt > 0 else 0.0
            rows.append(
                {
                    "Coin": p.symbol,
                    "Strategy": p.strategy_name,
                    "Side": action_label,
                    "Leverage": f"{p.leverage:.1f}x Isolated",
                    "Entry Price": round(p.entry_price, 4),
                    "Current Price": round(p.current_price, 4),
                    "Stop-Loss": round(p.stop_loss, 4),
                    "Target": round(p.target_price, 4),
                    "Liquidation": round(p.liquidation_price, 4),
                    "Margin (USDT)": round(p.margin_used_usdt, 2),
                    "Funding (USDT)": round(p.accrued_funding_usdt, 4),
                    "Unrealized P&L (USDT)": round(p.unrealized_pnl_usdt, 4),
                    "ROM (%)": round(rom, 2),
                    "Status": p.status.value,
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        with st.expander("Entry Reasoning for Open Positions"):
            for p in positions:
                st.markdown(f"- **{p.symbol} ({p.strategy_name}, {p.position_side.value}):** {p.entry_reasoning}")

    st.markdown("#### Resting Simulated Limit Orders")
    if not pending:
        st.caption("No pending limit orders.")
    else:
        p_rows = [
            {
                "Order ID": o.order_id,
                "Coin": o.symbol,
                "Strategy": o.strategy_name,
                "Side": o.position_side.value,
                "Limit Price": round(o.limit_price, 4),
                "Quantity": o.quantity,
                "Leverage": f"{o.leverage:.1f}x",
                "Reserved Margin (USDT)": round(o.reserved_margin_usdt, 2),
                "Stop-Loss": round(o.stop_loss, 4),
                "Target": round(o.target_price, 4),
                "Expires (UTC)": o.expires_at.strftime("%Y-%m-%d %H:%M") if o.expires_at else "GTC",
                "Status": o.status,
            }
            for o in pending
        ]
        st.dataframe(pd.DataFrame(p_rows), use_container_width=True, hide_index=True)
