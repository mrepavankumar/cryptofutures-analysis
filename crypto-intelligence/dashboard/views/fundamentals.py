"""Section F: Fundamental Research (Anti-Fabrication Tokenomics, FDV, TVL, Dev Activity & Citations)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.data_service import DashboardDataService


def render_fundamentals(service: DashboardDataService) -> None:
    """Render Section F: Verified fundamental research records with explicit DATA_UNAVAILABLE transparency."""
    st.subheader("F. Fundamental Project Research (Evidence-Grounded)")
    records = service.get_fundamentals()

    if not records:
        st.info(
            "No fundamental research records stored yet. Run the daily pipeline (`python3 -m pipelines.run_daily --refresh-fundamentals`) "
            "to fetch CoinGecko, DefiLlama, and GitHub metrics."
        )
        return

    table_rows = [
        {
            "Coin": r.coin,
            "Contract": r.symbol,
            "Category": r.category.value,
            "Score (/100)": r.fundamental_score,
            "Market Cap ($B)": round(r.market_cap_usd / 1e9, 2) if r.market_cap_usd else None,
            "FDV ($B)": round(r.fdv_usd / 1e9, 2) if r.fdv_usd else None,
            "MCap / FDV": r.mcap_fdv_ratio,
            "TVL ($B)": round(r.tvl_usd / 1e9, 2) if r.tvl_usd else None,
            "Dev Score": r.dev_activity_score,
            "Severe Red Flag": "YES" if r.severe_red_flag else "No",
            "As Of": r.as_of_date,
        }
        for r in records
    ]
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    st.markdown("#### Detailed Protocol Breakdown & Verified Citations")
    for r in records:
        flag_prefix = "[RED FLAG] " if r.severe_red_flag else ""
        with st.expander(f"{flag_prefix}{r.coin} ({r.symbol}) — {r.category.value} | Score {r.fundamental_score}/100"):
            st.markdown(f"**AI Research Conclusion:** {r.summary}")
            st.markdown(f"**Token Utility:** {r.token_utility_notes or 'DATA_UNAVAILABLE'}")
            st.markdown(f"**Adoption & Ecosystem:** {r.ecosystem_notes or 'DATA_UNAVAILABLE'}")
            st.markdown(f"**Token Unlock Schedule:** `{r.token_unlock_status}`")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Growth Catalysts**")
                if r.catalysts:
                    for item in r.catalysts:
                        st.markdown(f"- {item}")
                else:
                    st.caption("No confirmed growth catalysts flagged.")
            with c2:
                st.markdown("**Risks & Red Flags**")
                if r.red_flags:
                    for item in r.red_flags:
                        st.markdown(f"- {item}")
                else:
                    st.caption("No major fundamental red flags detected.")
            if r.sources:
                links = " | ".join(f"[{s.source_name}]({s.url})" if s.url else s.source_name for s in r.sources)
                st.caption(f"Verified Sources: {links}")
