"""Section E: Five-Strategy Comparison Matrix, Charts & Equity Curves."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.charts import (
    build_strategy_equity_overlay,
    build_strategy_metrics_comparison_chart,
)
from dashboard.data_service import DashboardDataService


def render_strategy_comparison(service: DashboardDataService) -> None:
    """Render Section E: Side-by-side comparison across all 5 symmetric Long/Short strategies."""
    st.subheader("E. Strategy Comparison (All 5 Symmetric Long/Short Strategies)")
    by_strategy, equity_curves, backtest_rows = service.get_strategy_comparison()

    rows = [
        {
            "Strategy": name,
            "Trades": m.total_trades,
            "Long / Short": f"{m.long_trades}L / {m.short_trades}S",
            "Win Rate (%)": m.win_rate_pct,
            "Profit Factor": m.profit_factor,
            "Expectancy (USDT)": m.expectancy_usdt,
            "Avg R/R": m.avg_risk_reward,
            "Net Return (%)": m.net_return_pct,
            "Net P&L (USDT)": m.net_pnl_usdt,
            "Max Drawdown (%)": m.max_drawdown_pct,
            "Max Losing Streak": m.max_losing_streak,
            "Validation Verdict": m.validation_decision.value,
        }
        for name, m in sorted(by_strategy.items())
    ]
    st.markdown("#### Live Paper-Trading Strategy Metrics (Net of Fees, Slippage & 8h Funding)")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(build_strategy_metrics_comparison_chart(by_strategy), use_container_width=True)
    with c2:
        st.plotly_chart(build_strategy_equity_overlay(equity_curves), use_container_width=True)

    if backtest_rows:
        st.markdown("#### Latest Walk-Forward Backtest Research Snapshot")
        st.dataframe(pd.DataFrame(backtest_rows), use_container_width=True, hide_index=True)
    else:
        st.caption(
            "Tip: Run `python3 -m pipelines.run_backtest` to populate historical Out-of-Sample & Walk-Forward artifacts in `reports/strategy/`."
        )
