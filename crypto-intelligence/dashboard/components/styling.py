"""Responsive institutional theme, safety banners, and badge helpers for Streamlit."""

from __future__ import annotations

import streamlit as st

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1420px;
    }
    .safety-banner {
        background: linear-gradient(90deg, rgba(16,185,129,0.14) 0%, rgba(14,165,233,0.12) 100%);
        border: 1px solid rgba(16,185,129,0.45);
        border-radius: 10px;
        padding: 0.65rem 1.0rem;
        margin-bottom: 1.0rem;
        font-size: 0.90rem;
    }
    .killswitch-banner {
        background: rgba(239,68,68,0.16);
        border: 1px solid rgba(239,68,68,0.65);
        border-radius: 10px;
        padding: 0.80rem 1.05rem;
        margin-bottom: 1.0rem;
        color: #fecaca;
        font-weight: 600;
    }
    .badge-exec {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        background: rgba(14,165,233,0.20);
        color: #38bdf8;
        border: 1px solid rgba(56,189,248,0.50);
    }
    .badge-research {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        background: rgba(245,158,11,0.18);
        color: #fbbf24;
        border: 1px solid rgba(251,191,36,0.45);
    }
    .regime-bull { color: #34d399; font-weight: 700; }
    .regime-bear { color: #f87171; font-weight: 700; }
    .regime-side { color: #fbbf24; font-weight: 700; }
    [data-testid="stMetric"] {
        background-color: rgba(30, 41, 59, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.22);
        padding: 0.85rem 1.0rem;
        border-radius: 10px;
    }
</style>
"""


def inject_theme() -> None:
    """Apply clean institutional dark-slate styling to the Streamlit app."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_safety_header(
    kill_switch_active: bool,
    kill_switch_reason: str | None,
    source_label: str,
    is_fallback: bool,
) -> None:
    """Display permanent PAPER_ONLY safety banner and active Kill Switch warning if triggered."""
    src_tag = f"{source_label} (Public Fallback)" if is_fallback else f"{source_label} (Primary)"
    st.markdown(
        f"""
        <div class="safety-banner">
            <strong>PAPER TRADING ONLY — LIVE EXECUTION DISABLED</strong> &nbsp;|&nbsp;
            Instrument: <code>USDT-M Perpetual Futures</code> &nbsp;|&nbsp;
            Margin: <code>Isolated 1x–2x Max</code> &nbsp;|&nbsp;
            Market Feed: <code>{src_tag}</code>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if kill_switch_active:
        st.markdown(
            f"""
            <div class="killswitch-banner">
                KILL SWITCH ACTIVE — New paper trade entries are halted until manual audit reset.
                Reason: {kill_switch_reason or "Risk limit breached"}
            </div>
            """,
            unsafe_allow_html=True,
        )
