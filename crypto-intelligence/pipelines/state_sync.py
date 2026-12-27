"""Idempotent Git-backed state export & hydration for ephemeral GitHub Actions & Streamlit Cloud.

Stores ONLY non-secret paper-trading state (zero API keys, zero raw tick data) in
`data/processed/paper_state_sync.json` so that:
  1. Every 4-hour GitHub Actions run restores open positions, pending orders, closed trades,
     equity snapshots, Kill Switch status, and 30-day streak continuity across fresh runners.
  2. Streamlit Community Cloud immediately displays live automated results committed to GitHub.
"""

from __future__ import annotations

import csv
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core.config_loader import PlatformConfig
from core.models import (
    AgentDecisionRecord,
    ClosedTrade,
    DailyReportRecord,
    FundamentalRecord,
    MarketPrice,
    OpenPosition,
    PendingOrder,
    PortfolioSnapshot,
    PositionSide,
    TradeStatus,
    TradingSignal,
    WeeklyReportRecord,
)
from database.repositories import TradingRepository

logger = logging.getLogger("crypto_intelligence.state_sync")

STATE_SYNC_FILENAME = "paper_state_sync.json"


def export_git_state_snapshot(config: PlatformConfig, repo: TradingRepository) -> Path:
    """Persist complete non-secret paper-trading state to `data/processed/paper_state_sync.json`."""
    processed_dir = config.resolve_path(config.storage.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    sync_path = processed_dir / STATE_SYNC_FILENAME

    ks_active, ks_reason = repo.is_kill_switch_active()
    snapshots = repo.list_portfolio_snapshots(limit=1000)
    open_positions = repo.list_open_positions()
    pending_orders = repo.list_pending_orders()
    closed_trades = repo.list_closed_trades()
    market_prices = repo.list_latest_market_prices()
    fundamentals = repo.list_latest_fundamentals()
    signals = repo.list_signals(limit=250)
    decisions = repo.list_agent_decisions(limit=250)
    daily_reports = repo.list_daily_reports(limit=60)
    weekly_reports = repo.list_weekly_reports()[:52]

    payload: dict[str, Any] = {
        "schema_version": 1,
        "exported_at_utc": datetime.now(UTC).isoformat(),
        "trading_mode": config.app.trading_mode,
        "instrument_type": config.app.instrument_type,
        "quote_currency": config.app.quote_currency,
        "kill_switch_active": ks_active,
        "kill_switch_reason": ks_reason,
        "portfolio_snapshots": [s.model_dump(mode="json") for s in snapshots],
        "open_positions": [p.model_dump(mode="json") for p in open_positions],
        "pending_orders": [o.model_dump(mode="json") for o in pending_orders],
        "closed_trades": [t.model_dump(mode="json") for t in closed_trades],
        "latest_market_prices": [m.model_dump(mode="json") for m in market_prices],
        "latest_fundamentals": [f.model_dump(mode="json") for f in fundamentals],
        "recent_signals": [s.model_dump(mode="json") for s in signals],
        "recent_decisions": [d.model_dump(mode="json") for d in decisions],
        "daily_reports": [r.model_dump(mode="json") for r in daily_reports],
        "weekly_reports": [w.model_dump(mode="json") for w in weekly_reports],
    }
    sync_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return sync_path


def hydrate_repository_from_git_state(
    config: PlatformConfig,
    repo: TradingRepository,
) -> dict[str, int]:
    """Idempotently restore SQLite state from Git-committed processed JSON/CSV artifacts."""
    processed_dir = config.resolve_path(config.storage.processed_dir)
    sync_path = processed_dir / STATE_SYNC_FILENAME
    counts: dict[str, int] = {
        "snapshots": 0,
        "open_positions": 0,
        "pending_orders": 0,
        "closed_trades": 0,
        "market_prices": 0,
        "fundamentals": 0,
        "signals": 0,
        "decisions": 0,
        "daily_reports": 0,
        "weekly_reports": 0,
    }

    if sync_path.exists():
        try:
            raw = json.loads(sync_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed reading %s (%s); skipping full state hydrate.", sync_path, exc)
            return counts

        if isinstance(raw, dict):
            if raw.get("kill_switch_active"):
                repo.set_kill_switch(True, str(raw.get("kill_switch_reason") or "Restored from Git state"))

            for item in raw.get("portfolio_snapshots", []):
                try:
                    repo.save_portfolio_snapshot(PortfolioSnapshot.model_validate(item))
                    counts["snapshots"] += 1
                except Exception:
                    continue

            for item in raw.get("open_positions", []):
                try:
                    repo.upsert_open_position(OpenPosition.model_validate(item))
                    counts["open_positions"] += 1
                except Exception:
                    continue

            for item in raw.get("pending_orders", []):
                try:
                    repo.save_pending_order(PendingOrder.model_validate(item))
                    counts["pending_orders"] += 1
                except Exception:
                    continue

            for item in raw.get("closed_trades", []):
                try:
                    repo.save_closed_trade(ClosedTrade.model_validate(item))
                    counts["closed_trades"] += 1
                except Exception:
                    continue

            for item in raw.get("latest_market_prices", []):
                try:
                    repo.upsert_market_price(MarketPrice.model_validate(item))
                    counts["market_prices"] += 1
                except Exception:
                    continue

            for item in raw.get("latest_fundamentals", []):
                try:
                    repo.upsert_fundamental_research(FundamentalRecord.model_validate(item))
                    counts["fundamentals"] += 1
                except Exception:
                    continue

            for item in raw.get("recent_signals", []):
                try:
                    repo.save_trading_signal(TradingSignal.model_validate(item))
                    counts["signals"] += 1
                except Exception:
                    continue

            for item in raw.get("recent_decisions", []):
                try:
                    repo.save_agent_decision(AgentDecisionRecord.model_validate(item))
                    counts["decisions"] += 1
                except Exception:
                    continue

            for item in raw.get("daily_reports", []):
                try:
                    repo.upsert_daily_report(DailyReportRecord.model_validate(item))
                    counts["daily_reports"] += 1
                except Exception:
                    continue

            for item in raw.get("weekly_reports", []):
                try:
                    repo.upsert_weekly_report(WeeklyReportRecord.model_validate(item))
                    counts["weekly_reports"] += 1
                except Exception:
                    continue

            logger.info("Hydrated SQLite from %s: %s", sync_path.name, counts)
            return counts

    # Legacy fallback hydration (when only portfolio_state.json / signals_latest.json / trade_history.csv exist)
    port_path = processed_dir / "portfolio_state.json"
    if port_path.exists():
        try:
            pdata = json.loads(port_path.read_text(encoding="utf-8"))
            if isinstance(pdata, dict):
                if isinstance(pdata.get("snapshot"), dict):
                    repo.save_portfolio_snapshot(PortfolioSnapshot.model_validate(pdata["snapshot"]))
                    counts["snapshots"] += 1
                for pos in pdata.get("open_positions", []):
                    repo.upsert_open_position(OpenPosition.model_validate(pos))
                    counts["open_positions"] += 1
                for order in pdata.get("pending_orders", []):
                    repo.save_pending_order(PendingOrder.model_validate(order))
                    counts["pending_orders"] += 1
        except Exception as exc:
            logger.warning("Fallback portfolio_state.json hydration skipped: %s", exc)

    sig_path = processed_dir / "signals_latest.json"
    if sig_path.exists():
        try:
            sdata = json.loads(sig_path.read_text(encoding="utf-8"))
            for sig in sdata.get("signals", []) if isinstance(sdata, dict) else []:
                repo.save_trading_signal(TradingSignal.model_validate(sig))
                counts["signals"] += 1
        except Exception as exc:
            logger.warning("Fallback signals_latest.json hydration skipped: %s", exc)

    csv_path = processed_dir / "trade_history.csv"
    if csv_path.exists():
        try:
            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    if not row.get("trade_id"):
                        continue
                    tr = ClosedTrade(
                        trade_id=row["trade_id"],
                        symbol=row["symbol"],
                        strategy_name=row["strategy_name"],
                        position_side=PositionSide(row["position_side"]),
                        leverage=float(row["leverage"]),
                        entry_timestamp=datetime.fromisoformat(row["entry_timestamp"]),
                        entry_price=float(row["entry_price"]),
                        quantity=float(row["quantity"]),
                        notional_usdt=float(row["notional_usdt"]),
                        margin_used_usdt=float(row["margin_used_usdt"]),
                        stop_loss=float(row["stop_loss"]),
                        target_price=float(row["target_price"]),
                        exit_timestamp=datetime.fromisoformat(row["exit_timestamp"]),
                        exit_price=float(row["exit_price"]),
                        gross_pnl_usdt=float(row["gross_pnl_usdt"]),
                        fees_usdt=float(row["fees_usdt"]),
                        slippage_usdt=float(row["slippage_usdt"]),
                        funding_pnl_usdt=float(row["funding_pnl_usdt"]),
                        net_pnl_usdt=float(row["net_pnl_usdt"]),
                        return_on_margin_pct=float(row["return_on_margin_pct"]),
                        trade_status=TradeStatus(row["trade_status"]),
                        entry_reasoning=row.get("entry_reasoning", ""),
                        exit_reasoning=row.get("exit_reasoning", ""),
                    )
                    repo.save_closed_trade(tr)
                    counts["closed_trades"] += 1
        except Exception as exc:
            logger.warning("Fallback trade_history.csv hydration skipped: %s", exc)

    return counts
