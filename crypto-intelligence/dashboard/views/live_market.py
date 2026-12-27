"""Section B: Live Market (BTC, ETH, >$45M Liquid USDT Perpetuals, Regime & AI Brief)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.models import MarketRegime
from dashboard.components.charts import build_market_movers_chart
from dashboard.data_service import DashboardDataService


def render_live_market(service: DashboardDataService) -> None:
    """Render Section B: BTC/ETH tickers, monitored liquid perpetuals, market regime, and AI summary."""
    st.subheader("B. Live Crypto Futures Market (Pure USDT)")
    mkt = service.get_live_market_data()

    cols = st.columns(3)
    if mkt.btc_price is not None:
        btc_chg = f"{mkt.btc_price.pct_change_24h:+.2f}%" if mkt.btc_price.pct_change_24h is not None else None
        cols[0].metric("BTCUSDT Perpetual", f"${mkt.btc_price.last_price:,.2f}", delta=btc_chg)
    else:
        cols[0].metric("BTCUSDT Perpetual", "Not fetched yet")

    if mkt.eth_price is not None:
        eth_chg = f"{mkt.eth_price.pct_change_24h:+.2f}%" if mkt.eth_price.pct_change_24h is not None else None
        cols[1].metric("ETHUSDT Perpetual", f"${mkt.eth_price.last_price:,.2f}", delta=eth_chg)
    else:
        cols[1].metric("ETHUSDT Perpetual", "Not fetched yet")

    regime_cls = (
        "regime-bull"
        if mkt.market_regime == MarketRegime.BULLISH
        else ("regime-bear" if mkt.market_regime == MarketRegime.BEARISH else "regime-side")
    )
    cols[2].markdown(
        f"**Market Regime**<br><span class='{regime_cls}' style='font-size:1.5rem'>{mkt.market_regime.value}</span>",
        unsafe_allow_html=True,
    )

    st.info(f"**AI Market Summary:** {mkt.ai_market_summary}")

    if not mkt.tickers:
        st.warning("No cached market tickers in SQLite yet. Click **Refresh Market Data** in the sidebar.")
        return

    rows = [
        {
            "Symbol": t.symbol,
            "Last Price (USDT)": round(t.last_price, 4),
            "24h Change (%)": round(t.pct_change_24h, 2) if t.pct_change_24h is not None else None,
            "24h Volume ($M USDT)": round(t.quote_volume_24h_usdt / 1_000_000.0, 2),
            "8h Funding (bps)": round(t.funding_rate_8h * 10_000.0, 2) if t.funding_rate_8h is not None else None,
            "Source": f"{t.source} ({'Fallback' if t.is_fallback else 'Primary'})",
            "Updated (UTC)": t.data_timestamp.strftime("%Y-%m-%d %H:%M"),
        }
        for t in mkt.tickers
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.plotly_chart(build_market_movers_chart(mkt.tickers), use_container_width=True)
