"""Main Streamlit entry point for the AI Crypto Futures Intelligence & Paper Trading Dashboard.

Run locally from `crypto-intelligence/`:
    streamlit run dashboard/app.py

Deploy on Streamlit Community Cloud (`https://share.streamlit.io`):
    Repository:     mrepavankumar/cryptofutures-analysis
    Branch:         main
    Main file path: crypto-intelligence/dashboard/app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

# Ensure `crypto-intelligence/` root is importable when launched via `streamlit run dashboard/app.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard.components.styling import inject_theme, render_safety_header  # noqa: E402
from dashboard.data_service import DashboardDataService  # noqa: E402
from dashboard.views.ai_signals import render_ai_signals  # noqa: E402
from dashboard.views.dummy_trades import render_dummy_trades  # noqa: E402
from dashboard.views.fundamentals import render_fundamentals  # noqa: E402
from dashboard.views.live_market import render_live_market  # noqa: E402
from dashboard.views.overview import render_overview  # noqa: E402
from dashboard.views.strategy_comparison import render_strategy_comparison  # noqa: E402
from dashboard.views.trade_history import render_trade_history  # noqa: E402
from dashboard.views.weekly_report import render_weekly_report  # noqa: E402

_CLOUD_SECRET_KEYS = (
    "COINSWITCH_API_KEY",
    "COINSWITCH_SECRET_KEY",
    "COINSWITCH_EXCHANGE",
    "GEMINI_API_KEY",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "COINGECKO_API_KEY",
    "CRYPTOPANIC_API_KEY",
    "GITHUB_RESEARCH_TOKEN",
)


def _sync_streamlit_cloud_secrets() -> None:
    """Safely load optional Streamlit Cloud secrets into os.environ without logging values."""
    try:
        for key in _CLOUD_SECRET_KEYS:
            if key not in os.environ and key in st.secrets:
                val = str(st.secrets[key]).strip()
                if val:
                    os.environ[key] = val
    except Exception:
        # Local runs without .streamlit/secrets.toml safely ignore missing secrets file
        pass


def main() -> None:
    st.set_page_config(
        page_title="AI Crypto Futures Intelligence — Paper Trading",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()
    _sync_streamlit_cloud_secrets()

    service = DashboardDataService()

    # Sidebar controls: manual refresh, on-demand 9-agent cycle, auto-refresh & guardrails
    with st.sidebar:
        st.title("AI Crypto Futures")
        st.caption("Autonomous Paper Trading Platform (Pure USDT)")
        st.divider()

        if st.button("Refresh Live Market Data", type="primary", use_container_width=True):
            with st.spinner("Fetching live USDT perpetual tickers & updating paper PnL..."):
                ok, msg = service.refresh_live_market_data()
            if ok:
                st.success(msg)
            else:
                st.warning(msg)

        if st.button("Run 9-Agent Paper Cycle Now", use_container_width=True):
            with st.spinner("Running Agents 1-9 (Market, Technical, News, 5 Strategies, Risk & Paper Engine)..."):
                ok, msg = service.run_paper_trading_cycle(refresh_fundamentals=False)
            if ok:
                st.success(msg)
            else:
                st.warning(msg)

        auto_refresh_choice = st.selectbox(
            "Auto-Refresh Interval",
            options=["Off", "30s", "60s", "300s"],
            index=0,
            help="Automatically refreshes live dashboard views on the selected cadence.",
        )
        interval_map = {"Off": None, "30s": 30, "60s": 60, "300s": 300}
        run_every = interval_map[auto_refresh_choice]

        st.divider()
        ov_side = service.get_overview_summary()
        st.markdown("**Risk & Safety Guardrails**")
        st.caption(
            f"- Mode: `PAPER_ONLY` (Live Disabled)\n"
            f"- Capital: `${ov_side.starting_capital_usdt:.2f} USDT`\n"
            f"- Margin: `Isolated 1x–2x Max`\n"
            f"- Risk/Trade: `0.5%–1.0%` | Max Slots: `2`\n"
            f"- Kill Switch: `{'ACTIVE' if ov_side.kill_switch_active else 'ARMED (OK)'}`\n"
            f"- LLM Engine: `{service.config.llm.provider}`"
        )

    def _render_dashboard_body() -> None:
        ov = service.get_overview_summary()
        mkt = service.get_live_market_data()

        st.title("AI Crypto Futures Intelligence — Paper Trading Monitor")
        render_safety_header(
            kill_switch_active=ov.kill_switch_active,
            kill_switch_reason=ov.kill_switch_reason,
            source_label=mkt.data_source_label,
            is_fallback=mkt.is_fallback,
        )

        tabs = st.tabs(
            [
                "A. Overview",
                "B. Live Market",
                "C. Dummy Trades",
                "D. Trade History",
                "E. Strategy Comparison",
                "F. Fundamental Research",
                "G. AI Signals",
                "H. Weekly Report",
            ]
        )
        with tabs[0]:
            render_overview(service)
        with tabs[1]:
            render_live_market(service)
        with tabs[2]:
            render_dummy_trades(service)
        with tabs[3]:
            render_trade_history(service)
        with tabs[4]:
            render_strategy_comparison(service)
        with tabs[5]:
            render_fundamentals(service)
        with tabs[6]:
            render_ai_signals(service)
        with tabs[7]:
            render_weekly_report(service)

    if run_every is not None:

        @st.fragment(run_every=run_every)
        def _auto_refreshing_panel() -> None:
            service.refresh_live_market_data()
            _render_dashboard_body()

        _auto_refreshing_panel()
    else:
        _render_dashboard_body()


if __name__ == "__main__":
    main()
