"""Interactive Plotly charts for portfolio equity, live market movers, and strategy comparisons."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.models import MarketPrice, PortfolioSnapshot, StrategyMetrics


def build_equity_drawdown_chart(snapshots: list[PortfolioSnapshot]) -> go.Figure:
    """Create dual-panel Portfolio Equity (USDT) and Drawdown (%) time-series chart."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.70, 0.30],
        subplot_titles=("Virtual Portfolio Equity (USDT)", "Drawdown (%)"),
    )
    if snapshots:
        times = [s.timestamp for s in snapshots]
        equities = [s.total_equity_usdt for s in snapshots]
        dds = [-abs(s.drawdown_pct) for s in snapshots]
        starting = snapshots[0].starting_capital_usdt
    else:
        times = []
        equities = []
        dds = []
        starting = 100.0

    fig.add_trace(
        go.Scatter(
            x=times,
            y=equities,
            mode="lines+markers",
            name="Total Equity (USDT)",
            line=dict(color="#38bdf8", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.12)",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=starting, line_dash="dot", line_color="#94a3b8", row=1, col=1)
    fig.add_trace(
        go.Scatter(
            x=times,
            y=dds,
            mode="lines",
            name="Drawdown (%)",
            line=dict(color="#f87171", width=2.0),
            fill="tozeroy",
            fillcolor="rgba(248, 113, 113, 0.18)",
        ),
        row=2,
        col=1,
    )
    fig.update_layout(
        template="plotly_dark",
        height=430,
        margin=dict(l=40, r=20, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.update_yaxes(title_text="USDT", row=1, col=1)
    fig.update_yaxes(title_text="%", row=2, col=1)
    return fig


def build_market_movers_chart(tickers: list[MarketPrice]) -> go.Figure:
    """Horizontal bar chart of 24h percentage change across monitored USDT perpetuals."""
    ordered = sorted(
        [t for t in tickers if t.pct_change_24h is not None],
        key=lambda t: t.pct_change_24h or 0.0,
    )[:15]
    symbols = [t.symbol for t in ordered]
    changes = [round(t.pct_change_24h or 0.0, 2) for t in ordered]
    colors = ["#34d399" if v >= 0 else "#f87171" for v in changes]

    fig = go.Figure(
        go.Bar(
            x=changes,
            y=symbols,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f}%" for v in changes],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="24h Price Performance (%) — Active Liquid USDT Perpetuals",
        template="plotly_dark",
        height=380,
        margin=dict(l=80, r=40, t=45, b=30),
        xaxis_title="24h Change (%)",
    )
    return fig


def build_strategy_equity_overlay(equity_curves: dict[str, pd.DataFrame]) -> go.Figure:
    """Overlay cumulative paper equity curves for all 5 strategies."""
    palette = ["#38bdf8", "#34d399", "#fbbf24", "#c084fc", "#f87171", "#2dd4bf"]
    fig = go.Figure()
    for idx, (name, df) in enumerate(sorted(equity_curves.items())):
        if df.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=df["trade_num"],
                y=df["equity_usdt"],
                mode="lines+markers",
                name=name,
                line=dict(color=palette[idx % len(palette)], width=2.2),
            )
        )
    fig.add_hline(y=100.0, line_dash="dot", line_color="#94a3b8")
    fig.update_layout(
        title="Strategy Cumulative Paper Equity Curves (USDT, Net of Fees/Slippage/Funding)",
        template="plotly_dark",
        height=380,
        margin=dict(l=45, r=20, t=45, b=35),
        xaxis_title="Closed Trade Sequence #",
        yaxis_title="Virtual Equity (USDT)",
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
    )
    return fig


def build_strategy_metrics_comparison_chart(by_strategy: dict[str, StrategyMetrics]) -> go.Figure:
    """Grouped bar chart comparing Win Rate (%), Profit Factor (x10 scaled), and Max Drawdown (%)."""
    names = sorted(by_strategy.keys())
    win_rates = [by_strategy[n].win_rate_pct for n in names]
    net_returns = [by_strategy[n].net_return_pct for n in names]
    max_dds = [by_strategy[n].max_drawdown_pct for n in names]

    fig = go.Figure(
        data=[
            go.Bar(name="Win Rate (%)", x=names, y=win_rates, marker_color="#38bdf8"),
            go.Bar(name="Net Return (%)", x=names, y=net_returns, marker_color="#34d399"),
            go.Bar(name="Max Drawdown (%)", x=names, y=max_dds, marker_color="#f87171"),
        ]
    )
    fig.update_layout(
        title="Strategy Comparison: Win Rate vs Net Return vs Max Drawdown (%)",
        barmode="group",
        template="plotly_dark",
        height=360,
        margin=dict(l=40, r=20, t=45, b=40),
        yaxis_title="Percentage (%)",
    )
    return fig
