"""Automated Weekly Independent Performance Audit & Validation Report Pipeline.

Executes every week (or manually):
  1. Audits all closed & open paper trades independently via Agent 8 (PerformanceAuditorAgent).
  2. Optionally refreshes walk-forward validation across all 5 strategies on cached BTC/ETH candles.
  3. Evaluates every strategy through the 4-tier 30-day StrategyValidationGate (live trading hard-locked OFF).
  4. Exports Weekly Markdown, JSON, and PDF reports + deduplicated trade_history.csv.

Usage:
  python3 -m pipelines.run_weekly
  python3 -m pipelines.run_weekly --with-walk-forward
"""

from __future__ import annotations

import argparse
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

from agents.performance_auditor import PerformanceAuditorAgent
from agents.strategy_research import StrategyResearchAgent
from backtesting.walk_forward import WalkForwardReport
from core.config_loader import PlatformConfig, load_config
from core.logger import setup_logging
from database.connection import DatabaseManager
from database.repositories import TradingRepository
from pipelines.bootstrap import bootstrap_platform
from pipelines.report_exporter import ReportExporter
from pipelines.state_sync import hydrate_repository_from_git_state

logger = logging.getLogger("crypto_intelligence.run_weekly")


def run_weekly_audit_pipeline(
    config: PlatformConfig | None = None,
    repo: TradingRepository | None = None,
    with_walk_forward: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Run independent weekly strategy audit and generate Markdown, JSON, and PDF artifacts."""
    cfg = config or load_config()
    setup_logging(
        level=cfg.credentials.log_level,
        log_dir=cfg.resolve_path(cfg.storage.logs_dir),
        secrets=cfg.credentials.secret_values(),
    )

    if repo is None:
        db = DatabaseManager(cfg.sqlite_path)
        db.initialize()
        repo = TradingRepository(db)
        hydrate_repository_from_git_state(cfg, repo)
        bootstrap_platform()

    ref_now = now.astimezone(UTC) if now is not None else datetime.now(UTC)
    run_id = f"weekly-{ref_now.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"

    wf_reports: dict[str, WalkForwardReport] | None = None
    if with_walk_forward:
        eth_bars = repo.get_candles("ETHUSDT", timeframe="4h", limit=500)
        btc_bars = repo.get_candles("BTCUSDT", timeframe="4h", limit=500)
        if len(eth_bars) >= 140:
            strat_agent = StrategyResearchAgent(config=cfg, repo=repo)
            comp, _ = strat_agent.run_comparative_research(
                run_id=run_id,
                symbol="ETHUSDT",
                candles=eth_bars,
                btc_candles=btc_bars if len(btc_bars) >= 140 else None,
            )
            wf_reports = {r.strategy_name: r for r in comp.ranked_reports}

    auditor = PerformanceAuditorAgent(config=cfg, repo=repo)
    audit_report, _ = auditor.audit_paper_trading(run_id=run_id, wf_reports=wf_reports)

    exporter = ReportExporter(config=cfg, repo=repo)
    csv_path = exporter.export_trade_history_csv()
    exporter.export_portfolio_and_signals_json()
    md_path, json_path, pdf_path, weekly_rec = exporter.export_weekly_report(audit_report, now=ref_now)
    state_sync_path = exporter.export_state_sync()

    result = {
        "run_id": run_id,
        "iso_week": weekly_rec.iso_week,
        "starting_balance_usdt": weekly_rec.starting_balance_usdt,
        "ending_balance_usdt": weekly_rec.ending_balance_usdt,
        "total_pnl_usdt": weekly_rec.total_pnl_usdt,
        "best_strategy": weekly_rec.best_strategy,
        "worst_strategy": weekly_rec.worst_strategy,
        "consecutive_paper_days": audit_report.consecutive_paper_days,
        "risk_limit_breaches": audit_report.risk_limit_breaches,
        "validation_decisions": weekly_rec.validation_decisions,
        "files": {
            "weekly_md": str(md_path),
            "weekly_json": str(json_path),
            "weekly_pdf": str(pdf_path),
            "trade_history_csv": str(csv_path),
            "state_sync_json": str(state_sync_path),
        },
    }
    logger.info("Weekly audit complete: %s", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Weekly Independent Paper-Trading Audit & Report Generator")
    parser.add_argument(
        "--with-walk-forward",
        action="store_true",
        help="Include walk-forward backtest refresh on cached historical candles",
    )
    args = parser.parse_args()
    res = run_weekly_audit_pipeline(with_walk_forward=args.with_walk_forward)
    print(
        f"Weekly audit complete: {res['iso_week']} | Equity=${res['ending_balance_usdt']:.2f} USDT | "
        f"PDF={res['files']['weekly_pdf']}"
    )


if __name__ == "__main__":
    main()
