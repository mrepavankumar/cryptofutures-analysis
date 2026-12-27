"""Idempotent GitHub-backed Markdown, CSV, JSON, and PDF report exporters (Pure USDT).

Maintains clean historical records without duplicates across local runs and GitHub Actions:
  - data/processed/trade_history.csv       (deduplicated by trade_id)
  - data/processed/portfolio_state.json    (latest snapshot + open positions)
  - data/processed/signals_latest.json     (structured AI signals)
  - reports/strategy/strategy_configs.json (versioned strategy definitions)
  - reports/daily/YYYY-MM-DD.md + .json    (daily market & 9-agent summary)
  - reports/fundamental/<COIN>_YYYY-MM-DD.md
  - reports/weekly/<ISO_WEEK>.md + .json + .pdf (independent weekly audit)
"""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from agents.ai_coordinator import CoordinatorCycleResult
from agents.performance_auditor import PerformanceAuditReport
from core.config_loader import PlatformConfig
from core.models import ClosedTrade, DailyReportRecord, FundamentalRecord, WeeklyReportRecord
from database.repositories import TradingRepository

TRADE_CSV_COLUMNS = [
    "trade_id",
    "symbol",
    "strategy_name",
    "position_side",
    "leverage",
    "entry_timestamp",
    "entry_price",
    "quantity",
    "notional_usdt",
    "margin_used_usdt",
    "stop_loss",
    "target_price",
    "exit_timestamp",
    "exit_price",
    "gross_pnl_usdt",
    "fees_usdt",
    "slippage_usdt",
    "funding_pnl_usdt",
    "net_pnl_usdt",
    "return_on_margin_pct",
    "trade_status",
    "entry_reasoning",
    "exit_reasoning",
]


def _pdf_safe(text: str) -> str:
    """Sanitize text to Latin-1 safe characters for FPDF core fonts."""
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2192": "->",
        "\u2022": "*",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
    cleaned = text
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def _safe_rel_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


class ReportExporter:
    """Generates deduplicated Markdown, CSV, JSON, and PDF artifacts backed by Git."""

    def __init__(self, config: PlatformConfig, repo: TradingRepository) -> None:
        self.config = config
        self.repo = repo
        self.processed_dir = config.resolve_path(config.storage.processed_dir)
        self.reports_dir = config.resolve_path(config.storage.reports_dir)
        for sub in (
            self.processed_dir,
            self.reports_dir / "daily",
            self.reports_dir / "weekly",
            self.reports_dir / "fundamental",
            self.reports_dir / "strategy",
        ):
            sub.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 1. Deduplicated Trade History CSV + Structured Portfolio & Signal JSONs
    # -----------------------------------------------------------------------

    def export_trade_history_csv(self) -> Path:
        """Merge DB closed trades with any existing CSV rows without duplicating `trade_id`."""
        csv_path = self.processed_dir / "trade_history.csv"
        merged: dict[str, dict[str, Any]] = {}

        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    tid = (row.get("trade_id") or "").strip()
                    if tid:
                        merged[tid] = dict(row)

        for tr in self.repo.list_closed_trades():
            merged[tr.trade_id] = _trade_to_row(tr)

        ordered_rows = sorted(merged.values(), key=lambda r: str(r.get("exit_timestamp", "")))
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=TRADE_CSV_COLUMNS)
            writer.writeheader()
            for row in ordered_rows:
                writer.writerow({col: row.get(col, "") for col in TRADE_CSV_COLUMNS})
        return csv_path

    def export_portfolio_and_signals_json(self) -> tuple[Path, Path, Path]:
        """Export current portfolio snapshot, recent AI signals, and strategy configurations as JSON."""
        snap = self.repo.get_latest_portfolio_snapshot()
        open_positions = self.repo.list_open_positions()
        pending_orders = self.repo.list_pending_orders()
        signals = self.repo.list_signals(limit=200)

        portfolio_path = self.processed_dir / "portfolio_state.json"
        portfolio_payload = {
            "exported_at_utc": datetime.now(UTC).isoformat(),
            "trading_mode": self.config.app.trading_mode,
            "instrument_type": self.config.app.instrument_type,
            "quote_currency": self.config.app.quote_currency,
            "snapshot": snap.model_dump(mode="json") if snap else None,
            "open_positions": [p.model_dump(mode="json") for p in open_positions],
            "pending_orders": [o.model_dump(mode="json") for o in pending_orders],
        }
        portfolio_path.write_text(json.dumps(portfolio_payload, indent=2), encoding="utf-8")

        signals_path = self.processed_dir / "signals_latest.json"
        signals_payload = {
            "exported_at_utc": datetime.now(UTC).isoformat(),
            "count": len(signals),
            "signals": [s.model_dump(mode="json") for s in signals],
        }
        signals_path.write_text(json.dumps(signals_payload, indent=2), encoding="utf-8")

        strat_cfg_path = self.reports_dir / "strategy" / "strategy_configs.json"
        strat_payload = {
            "exported_at_utc": datetime.now(UTC).isoformat(),
            "strategies": {name: defn.model_dump(mode="json") for name, defn in self.config.strategies.items()},
        }
        strat_cfg_path.write_text(json.dumps(strat_payload, indent=2), encoding="utf-8")

        return portfolio_path, signals_path, strat_cfg_path

    def export_state_sync(self) -> Path:
        """Export complete non-secret Git state snapshot for ephemeral runners and Streamlit Cloud."""
        from pipelines.state_sync import export_git_state_snapshot

        return export_git_state_snapshot(self.config, self.repo)

    # -----------------------------------------------------------------------
    # 2. Fundamental Research Markdown Reports
    # -----------------------------------------------------------------------

    def export_fundamental_reports(self, records: list[FundamentalRecord]) -> list[Path]:
        """Write one Markdown report per researched coin with explicit citations and DATA_UNAVAILABLE notices."""
        written: list[Path] = []
        for rec in records:
            md_path = self.reports_dir / "fundamental" / f"{rec.coin.upper()}_{rec.as_of_date}.md"
            mcap_s = f"${rec.market_cap_usd:,.0f} USD" if rec.market_cap_usd is not None else "DATA_UNAVAILABLE"
            fdv_s = f"${rec.fdv_usd:,.0f} USD" if rec.fdv_usd is not None else "DATA_UNAVAILABLE"
            tvl_s = f"${rec.tvl_usd:,.0f} USD" if rec.tvl_usd is not None else "DATA_UNAVAILABLE"
            ratio_s = f"{rec.mcap_fdv_ratio:.4f}" if rec.mcap_fdv_ratio is not None else "DATA_UNAVAILABLE"
            dev_s = f"{rec.dev_activity_score:.1f}/100" if rec.dev_activity_score is not None else "DATA_UNAVAILABLE"

            lines = [
                f"# Fundamental Research Report: {rec.coin} ({rec.symbol})",
                "",
                f"- **As-Of Date:** {rec.as_of_date}",
                f"- **Category:** `{rec.category.value}`",
                f"- **Fundamental Score:** `{rec.fundamental_score:.1f} / 100`",
                f"- **Severe Red Flag:** `{'YES' if rec.severe_red_flag else 'NO'}`",
                "",
                "## Core Verified Metrics",
                "",
                "| Metric | Value |",
                "| :--- | :--- |",
                f"| Market Cap | {mcap_s} |",
                f"| Fully Diluted Valuation (FDV) | {fdv_s} |",
                f"| MCap / FDV Ratio | {ratio_s} |",
                f"| Protocol TVL | {tvl_s} |",
                f"| Developer Activity Score | {dev_s} |",
                f"| Token Unlock Schedule | {rec.token_unlock_status} |",
                "",
                "## AI Research Conclusion",
                "",
                rec.summary or "No summary recorded.",
                "",
                "## Token Utility & Ecosystem",
                "",
                f"- **Utility:** {rec.token_utility_notes or 'DATA_UNAVAILABLE'}",
                f"- **Ecosystem:** {rec.ecosystem_notes or 'DATA_UNAVAILABLE'}",
                "",
                "## Catalysts",
                "",
            ]
            if rec.catalysts:
                lines.extend(f"- {c}" for c in rec.catalysts)
            else:
                lines.append("- None identified.")

            lines.extend(["", "## Risks & Red Flags", ""])
            if rec.red_flags:
                lines.extend(f"- {rf}" for rf in rec.red_flags)
            else:
                lines.append("- No major fundamental red flags detected.")

            lines.extend(["", "## Verified Sources", ""])
            if rec.sources:
                for src in rec.sources:
                    url_part = f" ({src.url})" if src.url else ""
                    lines.append(f"- {src.source_name}{url_part} — fetched `{src.fetched_at.isoformat()}`")
            else:
                lines.append("- No external source citations returned.")

            md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            written.append(md_path)
        return written

    # -----------------------------------------------------------------------
    # 3. Daily Market & 9-Agent Summary (Markdown + JSON + DB metadata)
    # -----------------------------------------------------------------------

    def export_daily_report(self, cycle: CoordinatorCycleResult) -> tuple[Path, Path, DailyReportRecord]:
        """Export daily Markdown + JSON report from a CoordinatorCycleResult and upsert DB record."""
        report_date = cycle.completed_at_utc.strftime("%Y-%m-%d")
        md_path = self.reports_dir / "daily" / f"{report_date}.md"
        json_path = self.reports_dir / "daily" / f"{report_date}.json"

        mkt = cycle.market_report
        snap = cycle.portfolio_snapshot
        top_syms = [c["symbol"] for c in mkt.top_10_coins]

        lines = [
            f"# Daily Crypto Futures Intelligence Report — {report_date}",
            "",
            "> **Safety Notice:** Strictly `PAPER_ONLY` USDT-Margined Perpetual Futures (`live_trading_enabled: false`). "
            "No guarantees of future profitability.",
            "",
            f"- **Run ID:** `{cycle.run_id}`",
            f"- **Timestamp (UTC):** `{cycle.completed_at_utc.isoformat()}`",
            f"- **Market Regime:** `{mkt.market_regime.value}` (BTC: `{mkt.btc_regime.value}`, ETH: `{mkt.eth_regime.value}`, Confidence: `{mkt.confidence:.0%}`)",
            f"- **24h Breadth Positive:** `{mkt.breadth_positive_pct:.1f}%`",
            f"- **Data Sources:** `{', '.join(mkt.data_sources) or 'N/A'}`",
            "",
            "## Executive Market Summary",
            "",
            mkt.daily_summary,
            "",
            "## Virtual Portfolio Snapshot (USDT)",
            "",
        ]
        if snap is not None:
            lines.extend(
                [
                    "| Metric | Value |",
                    "| :--- | :--- |",
                    f"| Starting Capital | ${snap.starting_capital_usdt:,.2f} USDT |",
                    f"| Total Equity | ${snap.total_equity_usdt:,.2f} USDT |",
                    f"| Available Balance | ${snap.available_balance_usdt:,.2f} USDT |",
                    f"| Margin Locked | ${snap.margin_locked_usdt:,.2f} USDT |",
                    f"| Realized P&L | ${snap.realized_pnl_usdt:+.4f} USDT |",
                    f"| Unrealized P&L | ${snap.unrealized_pnl_usdt:+.4f} USDT |",
                    f"| Cumulative Funding | ${snap.cumulative_funding_usdt:+.4f} USDT |",
                    f"| Drawdown | {snap.drawdown_pct:.2f}% |",
                    f"| Open Positions | {snap.open_positions_count} |",
                    f"| Kill Switch | {'ACTIVE: ' + (snap.kill_switch_reason or '') if snap.kill_switch_active else 'NORMAL'} |",
                ]
            )

        lines.extend(["", "## Top Liquid USDT Perpetuals Worth Investigating", ""])
        if mkt.top_10_coins:
            lines.append("| Symbol | Sector | Last Price (USDT) | 24h % | 24h Vol ($M) | 8h Funding (bps) |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
            for c in mkt.top_10_coins:
                lines.append(
                    f"| {c['symbol']} | {c['sector']} | ${c['last_price']:,.4f} | "
                    f"{c['pct_change_24h']:+.2f}% | ${c['quote_volume_24h_usdt'] / 1e6:,.2f}M | "
                    f"{c['funding_rate_8h_bps'] if c['funding_rate_8h_bps'] is not None else 'N/A'} |"
                )
        else:
            lines.append("_No active tickers available._")

        lines.extend(["", "## Bullish & Bearish Observations", ""])
        lines.append("### Bullish Evidence")
        lines.extend([f"- {obs}" for obs in mkt.bullish_observations] or ["- None recorded."])
        lines.append("")
        lines.append("### Bearish Evidence")
        lines.extend([f"- {obs}" for obs in mkt.bearish_observations] or ["- None recorded."])

        lines.extend(["", "## News & Macro Sentiment", ""])
        if cycle.news_report is not None:
            lines.append(cycle.news_report.summary)
        else:
            lines.append("_No news report collected in this run._")

        lines.extend(
            [
                "",
                "## AI Signals, Paper Executions & Disagreements",
                "",
                f"- Research Opinion Signals Generated: **{len(cycle.research_signals)}**",
                f"- Approved Executable Paper Signals: **{len(cycle.executable_signals)}**",
                f"- Paper Orders Executed / Processed: **{len(cycle.execution_outcomes)}**",
                f"- Inter-Agent Disagreements / Vetoes Recorded: **{len(cycle.disagreements)}**",
            ]
        )
        if cycle.disagreements:
            lines.append("")
            for d in cycle.disagreements:
                lines.append(f"- **VETO ({d['symbol']}):** {d['reason']}")

        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        json_payload: dict[str, Any] = {
            "report_date": report_date,
            "run_id": cycle.run_id,
            "completed_at_utc": cycle.completed_at_utc.isoformat(),
            "market_regime": mkt.market_regime.value,
            "btc_regime": mkt.btc_regime.value,
            "eth_regime": mkt.eth_regime.value,
            "breadth_positive_pct": mkt.breadth_positive_pct,
            "top_10_coins": mkt.top_10_coins,
            "sector_rotation": mkt.sector_rotation,
            "important_market_levels": mkt.important_market_levels,
            "portfolio_snapshot": snap.model_dump(mode="json") if snap else None,
            "research_signals_count": len(cycle.research_signals),
            "executable_signals_count": len(cycle.executable_signals),
            "disagreements": cycle.disagreements,
        }
        json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

        rel_md = _safe_rel_path(md_path, self.config.project_root)
        record = DailyReportRecord(
            report_date=report_date,
            market_regime=mkt.market_regime,
            top_coins=top_syms,
            summary_md_path=rel_md,
            metrics={
                "equity_usdt": snap.total_equity_usdt if snap else self.config.portfolio.starting_capital_usdt,
                "open_positions": snap.open_positions_count if snap else 0,
                "executable_signals": len(cycle.executable_signals),
                "disagreements": len(cycle.disagreements),
            },
        )
        self.repo.upsert_daily_report(record)
        return md_path, json_path, record

    # -----------------------------------------------------------------------
    # 4. Weekly Independent Audit Report (Markdown + JSON + PDF + DB metadata)
    # -----------------------------------------------------------------------

    def export_weekly_report(
        self,
        audit: PerformanceAuditReport,
        now: datetime | None = None,
    ) -> tuple[Path, Path, Path, WeeklyReportRecord]:
        """Export Weekly Independent Audit in Markdown, JSON, and PDF formats and upsert DB record."""
        ref = now.astimezone(UTC) if now is not None else audit.audited_at_utc
        iso_year, iso_wk, _ = ref.isocalendar()
        iso_week = f"{iso_year}-W{iso_wk:02d}"
        week_end = ref.date()
        week_start = week_end - timedelta(days=6)

        md_path = self.reports_dir / "weekly" / f"{iso_week}.md"
        json_path = self.reports_dir / "weekly" / f"{iso_week}.json"
        pdf_path = self.reports_dir / "weekly" / f"{iso_week}.pdf"

        om = audit.overall_metrics
        val_decisions = {name: ev.decision.value for name, ev in sorted(audit.validations.items())}

        lines = [
            f"# Weekly Independent Performance Audit — {iso_week}",
            "",
            f"**Period:** `{week_start.isoformat()}` to `{week_end.isoformat()}` | "
            f"**Mode:** `PAPER_ONLY` (USDT Perpetual Futures, Isolated `<= 2x`)",
            "",
            "> **Validation Notice:** The 30-day paper-trading window is a minimum review gate, "
            "not proof of future profitability. Live trading remains technically disabled.",
            "",
            "## Portfolio Summary (Pure USDT)",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Starting Balance | ${audit.starting_capital_usdt:,.2f} USDT |",
            f"| Ending Balance | ${audit.current_equity_usdt:,.2f} USDT |",
            f"| Total Net P&L | ${audit.total_net_pnl_usdt:+.4f} USDT |",
            f"| Profitable Trades | {om.winning_trades} |",
            f"| Losing Trades | {om.losing_trades} |",
            f"| Win Rate | {om.win_rate_pct:.2f}% |",
            f"| Profit Factor | {om.profit_factor:.3f} |",
            f"| Maximum Drawdown | {om.max_drawdown_pct:.2f}% |",
            f"| Best Strategy | {audit.best_strategy or 'N/A'} |",
            f"| Worst Strategy | {audit.worst_strategy or 'N/A'} |",
            f"| Consecutive Paper Days | {audit.consecutive_paper_days} / 30 |",
            f"| Risk Limit Breaches | {audit.risk_limit_breaches} |",
            "",
            "## Strategy Comparison & 4-Tier Validation Verdicts",
            "",
            "| Strategy | Trades | Win Rate | PF | Net P&L (USDT) | Max DD % | Verdict |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
        for s_name, m in sorted(audit.by_strategy.items()):
            lines.append(
                f"| {s_name} | {m.total_trades} | {m.win_rate_pct:.1f}% | {m.profit_factor:.2f} | "
                f"${m.net_pnl_usdt:+.4f} | {m.max_drawdown_pct:.2f}% | `{val_decisions.get(s_name, 'N/A')}` |"
            )

        lines.extend(["", "## Lessons Learned", ""])
        lines.extend(f"- {item}" for item in audit.lessons_learned)

        lines.extend(["", "## Next Week's Research Priorities", ""])
        lines.extend(f"- {item}" for item in audit.next_week_priorities)

        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        json_payload: dict[str, Any] = {
            "iso_week": iso_week,
            "start_date": week_start.isoformat(),
            "end_date": week_end.isoformat(),
            "starting_balance_usdt": audit.starting_capital_usdt,
            "ending_balance_usdt": audit.current_equity_usdt,
            "total_pnl_usdt": audit.total_net_pnl_usdt,
            "overall_metrics": om.model_dump(mode="json"),
            "by_strategy": {k: v.model_dump(mode="json") for k, v in audit.by_strategy.items()},
            "by_coin": {k: v.model_dump(mode="json") for k, v in audit.by_coin.items()},
            "by_direction": {k: v.model_dump(mode="json") for k, v in audit.by_direction.items()},
            "validation_decisions": val_decisions,
            "consecutive_paper_days": audit.consecutive_paper_days,
            "risk_limit_breaches": audit.risk_limit_breaches,
            "lessons_learned": audit.lessons_learned,
            "next_week_priorities": audit.next_week_priorities,
        }
        json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

        self._write_weekly_pdf(
            pdf_path=pdf_path, iso_week=iso_week, start=week_start.isoformat(), end=week_end.isoformat(), audit=audit
        )

        rel_md = _safe_rel_path(md_path, self.config.project_root)
        record = WeeklyReportRecord(
            iso_week=iso_week,
            start_date=week_start.isoformat(),
            end_date=week_end.isoformat(),
            starting_balance_usdt=audit.starting_capital_usdt,
            ending_balance_usdt=audit.current_equity_usdt,
            total_pnl_usdt=audit.total_net_pnl_usdt,
            profitable_trades=om.winning_trades,
            losing_trades=om.losing_trades,
            best_strategy=audit.best_strategy,
            worst_strategy=audit.worst_strategy,
            max_drawdown_pct=om.max_drawdown_pct,
            validation_decisions=val_decisions,
            lessons_learned=audit.lessons_learned,
            next_week_priorities=audit.next_week_priorities,
            report_md_path=rel_md,
        )
        self.repo.upsert_weekly_report(record)
        return md_path, json_path, pdf_path, record

    @staticmethod
    def _write_weekly_pdf(
        pdf_path: Path,
        iso_week: str,
        start: str,
        end: str,
        audit: PerformanceAuditReport,
    ) -> None:
        """Render clean executive PDF weekly audit report via fpdf2."""
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        pdf.set_font("Helvetica", "B", 15)
        pdf.cell(
            0,
            10,
            _pdf_safe(f"Weekly Crypto Futures Paper-Trading Audit - {iso_week}"),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

        pdf.set_font("Helvetica", "", 10)
        pdf.cell(
            0,
            6,
            _pdf_safe(f"Period: {start} to {end} | Mode: PAPER_ONLY (USDT Perpetual Futures, Isolated <= 2x)"),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.ln(3)

        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, "1. Portfolio Summary (Pure USDT)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 10)
        om = audit.overall_metrics
        summary_lines = [
            f"Starting Balance: ${audit.starting_capital_usdt:,.2f} USDT | Ending Equity: ${audit.current_equity_usdt:,.2f} USDT",
            f"Total Net P&L: ${audit.total_net_pnl_usdt:+.4f} USDT | Max Drawdown: {om.max_drawdown_pct:.2f}%",
            f"Closed Trades: {om.total_trades} ({om.winning_trades}W / {om.losing_trades}L, Win Rate {om.win_rate_pct:.1f}%, PF {om.profit_factor:.2f})",
            f"Best Strategy: {audit.best_strategy or 'N/A'} | Worst Strategy: {audit.worst_strategy or 'N/A'}",
            f"30-Day Review Streak: {audit.consecutive_paper_days}/30 days | Risk Breaches: {audit.risk_limit_breaches}",
        ]
        for ln in summary_lines:
            pdf.multi_cell(pdf.epw, 5.5, _pdf_safe(ln), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(3)

        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, "2. Strategy Validation Verdicts", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 9)
        for s_name, m in sorted(audit.by_strategy.items()):
            verdict = audit.validations[s_name].decision.value if s_name in audit.validations else "N/A"
            row_txt = (
                f"- {s_name}: Trades={m.total_trades}, WR={m.win_rate_pct:.1f}%, PF={m.profit_factor:.2f}, "
                f"Net=${m.net_pnl_usdt:+.4f}, DD={m.max_drawdown_pct:.2f}% -> [{verdict}]"
            )
            pdf.multi_cell(pdf.epw, 5, _pdf_safe(row_txt), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(3)

        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, "3. Lessons Learned & Next Week's Priorities", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 9.5)
        for item in audit.lessons_learned:
            pdf.multi_cell(pdf.epw, 5, _pdf_safe(f"* Lesson: {item}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        for item in audit.next_week_priorities:
            pdf.multi_cell(pdf.epw, 5, _pdf_safe(f"* Priority: {item}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        pdf.output(str(pdf_path))


def _trade_to_row(t: ClosedTrade) -> dict[str, Any]:
    return {
        "trade_id": t.trade_id,
        "symbol": t.symbol,
        "strategy_name": t.strategy_name,
        "position_side": t.position_side.value,
        "leverage": t.leverage,
        "entry_timestamp": t.entry_timestamp.isoformat(),
        "entry_price": t.entry_price,
        "quantity": t.quantity,
        "notional_usdt": t.notional_usdt,
        "margin_used_usdt": t.margin_used_usdt,
        "stop_loss": t.stop_loss,
        "target_price": t.target_price,
        "exit_timestamp": t.exit_timestamp.isoformat(),
        "exit_price": t.exit_price,
        "gross_pnl_usdt": t.gross_pnl_usdt,
        "fees_usdt": t.fees_usdt,
        "slippage_usdt": t.slippage_usdt,
        "funding_pnl_usdt": t.funding_pnl_usdt,
        "net_pnl_usdt": t.net_pnl_usdt,
        "return_on_margin_pct": t.return_on_margin_pct,
        "trade_status": t.trade_status.value,
        "entry_reasoning": t.entry_reasoning,
        "exit_reasoning": t.exit_reasoning,
    }
