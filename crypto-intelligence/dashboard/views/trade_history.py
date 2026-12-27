"""Section D: Complete Paper Trade History with Coin, Strategy, Direction & Date Filters."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.models import PositionSide
from dashboard.data_service import DashboardDataService


def render_trade_history(service: DashboardDataService) -> None:
    """Render Section D: Filterable closed paper trade ledger and CSV export."""
    st.subheader("D. Complete Paper Trade History (USDT)")
    all_trades = service.get_filtered_trade_history()

    symbols = ["ALL"] + sorted({t.symbol for t in all_trades})
    strategies = ["ALL"] + sorted({t.strategy_name for t in all_trades})

    fcols = st.columns(5)
    sel_coin = fcols[0].selectbox("Filter by Coin", options=symbols, key="hist_coin")
    sel_strat = fcols[1].selectbox("Filter by Strategy", options=strategies, key="hist_strat")
    sel_side_str = fcols[2].selectbox("Direction", options=["ALL", "LONG", "SHORT"], key="hist_side")
    use_dates = fcols[3].checkbox("Filter by Date Range", value=False, key="hist_use_dates")
    start_d = None
    end_d = None
    if use_dates:
        start_d = fcols[3].date_input("From Date", key="hist_start")
        end_d = fcols[4].date_input("To Date", key="hist_end")

    side_enum = PositionSide(sel_side_str) if sel_side_str in ("LONG", "SHORT") else None
    trades = service.get_filtered_trade_history(
        symbol=sel_coin,
        strategy_name=sel_strat,
        side=side_enum,
        start_date=start_d,
        end_date=end_d,
    )

    if not trades:
        st.info("No closed paper trades match the selected filters yet.")
        return

    total_net = sum(t.net_pnl_usdt for t in trades)
    total_fees = sum(t.fees_usdt for t in trades)
    total_slip = sum(t.slippage_usdt for t in trades)
    total_fund = sum(t.funding_pnl_usdt for t in trades)
    mcols = st.columns(4)
    mcols[0].metric("Filtered Trades", str(len(trades)))
    mcols[1].metric("Net P&L (USDT)", f"${total_net:+.4f}")
    mcols[2].metric("Fees + Slippage", f"${total_fees + total_slip:.4f}")
    mcols[3].metric("Net Funding P&L", f"${total_fund:+.4f}")

    df = pd.DataFrame(
        [
            {
                "Trade ID": t.trade_id,
                "Coin": t.symbol,
                "Strategy": t.strategy_name,
                "Side": t.position_side.value,
                "Lev": f"{t.leverage:.1f}x",
                "Entry (UTC)": t.entry_timestamp.strftime("%Y-%m-%d %H:%M"),
                "Entry Price": round(t.entry_price, 4),
                "Exit (UTC)": t.exit_timestamp.strftime("%Y-%m-%d %H:%M"),
                "Exit Price": round(t.exit_price, 4),
                "Gross P&L": round(t.gross_pnl_usdt, 4),
                "Fees": round(t.fees_usdt, 4),
                "Slippage": round(t.slippage_usdt, 4),
                "Funding": round(t.funding_pnl_usdt, 4),
                "Net P&L (USDT)": round(t.net_pnl_usdt, 4),
                "ROM (%)": round(t.return_on_margin_pct, 2),
                "Status": t.trade_status.value,
                "Entry Reason": t.entry_reasoning,
                "Exit Reason": t.exit_reasoning,
            }
            for t in trades
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.download_button(
        label="Download Filtered Trade History (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="paper_trade_history_usdt.csv",
        mime="text/csv",
    )
