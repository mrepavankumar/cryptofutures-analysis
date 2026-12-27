"""Section H: Weekly Independent Performance Audit Report & 30-Day Readiness Tracker."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.data_service import DashboardDataService


def render_weekly_report(service: DashboardDataService) -> None:
    """Render Section H: Saved weekly reports or live Agent 8 audit summary."""
    st.subheader("H. Weekly Performance Audit & Strategy Validation Gate")
    reports = service.get_weekly_reports()

    if reports:
        week_labels = [f"{r.iso_week} ({r.start_date} → {r.end_date})" for r in reports]
        sel_idx = st.selectbox(
            "Select Weekly Report", options=range(len(reports)), format_func=lambda i: week_labels[i]
        )
        rep = reports[sel_idx]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Starting Balance", f"${rep.starting_balance_usdt:,.2f} USDT")
        c2.metric("Ending Balance", f"${rep.ending_balance_usdt:,.2f} USDT", delta=f"${rep.total_pnl_usdt:+.4f} USDT")
        c3.metric("Profitable / Losing", f"{rep.profitable_trades}W / {rep.losing_trades}L")
        c4.metric("Best / Worst Strategy", f"{rep.best_strategy or 'N/A'} / {rep.worst_strategy or 'N/A'}")
        c5.metric("Max Drawdown", f"{rep.max_drawdown_pct:.2f}%")

        st.markdown("#### Strategy Live-Readiness Verdicts (Live Trading Remains Hard-Locked OFF)")
        verdict_rows = [{"Strategy": k, "Validation Decision": v} for k, v in sorted(rep.validation_decisions.items())]
        if verdict_rows:
            st.dataframe(pd.DataFrame(verdict_rows), use_container_width=True, hide_index=True)

        lcol, pcol = st.columns(2)
        with lcol:
            st.markdown("#### Lessons Learned")
            for item in rep.lessons_learned:
                st.markdown(f"- {item}")
        with pcol:
            st.markdown("#### Next Week's Research Priorities")
            for item in rep.next_week_priorities:
                st.markdown(f"- {item}")

        md_path = Path(rep.report_md_path)
        if not md_path.is_absolute():
            md_path = service.config.resolve_path(rep.report_md_path)
        if md_path.exists():
            md_text = md_path.read_text(encoding="utf-8")
            with st.expander("Full Weekly Markdown Report"):
                st.markdown(md_text)
            st.download_button(
                "Download Weekly Report (Markdown)",
                data=md_text.encode("utf-8"),
                file_name=md_path.name,
                mime="text/markdown",
            )
    else:
        st.info(
            "No archived weekly report yet — displaying live independent audit from Agent 8 (`PerformanceAuditorAgent`)."
        )
        live = service.get_live_audit_report()

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Starting Balance", f"${live.starting_capital_usdt:,.2f} USDT")
        c2.metric(
            "Current Equity", f"${live.current_equity_usdt:,.2f} USDT", delta=f"${live.total_net_pnl_usdt:+.4f} USDT"
        )
        c3.metric(
            "Profitable / Losing",
            f"{live.overall_metrics.winning_trades}W / {live.overall_metrics.losing_trades}L",
        )
        c4.metric("Best / Worst Strategy", f"{live.best_strategy or 'N/A'} / {live.worst_strategy or 'N/A'}")
        c5.metric("Max Drawdown", f"{live.overall_metrics.max_drawdown_pct:.2f}%")

        st.markdown(f"**Audit Summary:** {live.audit_summary}")
        v_rows = [
            {
                "Strategy": s,
                "Decision": ev.decision.value,
                "Passed Checks": len(ev.passed_checks),
                "Failed Checks": "; ".join(ev.failed_checks[:2]) or "None",
            }
            for s, ev in sorted(live.validations.items())
        ]
        st.dataframe(pd.DataFrame(v_rows), use_container_width=True, hide_index=True)

        lcol, pcol = st.columns(2)
        with lcol:
            st.markdown("#### Lessons Learned")
            for item in live.lessons_learned:
                st.markdown(f"- {item}")
        with pcol:
            st.markdown("#### Next Week's Research Priorities")
            for item in live.next_week_priorities:
                st.markdown(f"- {item}")
