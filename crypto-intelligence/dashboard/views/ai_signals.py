"""Section G: AI Signals (Strict Distinction: Research Recommendations vs Executable Paper Signals)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.models import SignalAction, SignalClass
from dashboard.data_service import DashboardDataService


def render_ai_signals(service: DashboardDataService) -> None:
    """Render Section G: AI signals separated cleanly by RESEARCH_OPINION vs EXECUTABLE_PAPER_SIGNAL."""
    st.subheader("G. AI Trading Signals & Inter-Agent Consensus")
    st.markdown(
        """
        <span class="badge-exec">EXECUTABLE_PAPER_SIGNAL</span> Passed Agent 9 multi-agent consensus and routed to Agent 6 (Risk) & Agent 7 (Paper Engine).
        &nbsp;&nbsp;
        <span class="badge-research">RESEARCH_OPINION</span> Individual strategy or analytical opinion — informational only, <strong>not executed</strong>.
        """,
        unsafe_allow_html=True,
    )
    st.write("")

    all_sigs = service.get_signals(limit=250)
    f1, f2, f3 = st.columns(3)
    cls_choice = f1.selectbox(
        "Signal Classification",
        options=["ALL", SignalClass.EXECUTABLE_PAPER_SIGNAL.value, SignalClass.RESEARCH_OPINION.value],
        key="sig_cls",
    )
    sym_options = ["ALL"] + sorted({s.symbol for s in all_sigs})
    sel_sym = f2.selectbox("Coin", options=sym_options, key="sig_sym")
    act_options = ["ALL"] + [a.value for a in SignalAction]
    sel_act = f3.selectbox("Action", options=act_options, key="sig_act")

    cls_filter = SignalClass(cls_choice) if cls_choice != "ALL" else None
    act_filter = SignalAction(sel_act) if sel_act != "ALL" else None
    signals = service.get_signals(signal_class=cls_filter, symbol=sel_sym, action=act_filter, limit=250)

    if not signals:
        st.info("No AI signals recorded for the selected filter yet.")
    else:
        rows = [
            {
                "Time (UTC)": s.created_at.strftime("%Y-%m-%d %H:%M"),
                "Coin": s.symbol,
                "Class": s.signal_class.value,
                "Action": s.action.value,
                "Strategy": s.strategy_name,
                "TF": s.timeframe,
                "Entry": round(s.entry_price, 4) if s.entry_price else None,
                "Stop-Loss": round(s.stop_loss, 4) if s.stop_loss else None,
                "Target": round(s.target_price, 4) if s.target_price else None,
                "R/R": s.risk_reward,
                "Lev": f"{s.requested_leverage:.1f}x",
                "Confidence": f"{s.confidence:.0%}",
                "Confirming Indicators": ", ".join(s.indicators_used),
                "Explanation": s.reasoning,
            }
            for s in signals
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("#### Inter-Agent Disagreements & Safety Vetoes")
    disagreements = service.get_recent_disagreements(limit=30)
    if not disagreements:
        st.caption("No inter-agent disagreements recorded yet.")
    else:
        d_rows = [
            {
                "Time (UTC)": d.created_at.strftime("%Y-%m-%d %H:%M"),
                "Symbol": d.symbol,
                "Agent": d.agent_name,
                "Decision": d.decision,
                "Disagreement Details": d.disagreement_details or d.reasoning,
            }
            for d in disagreements
        ]
        st.dataframe(pd.DataFrame(d_rows), use_container_width=True, hide_index=True)
