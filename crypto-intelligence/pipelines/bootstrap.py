"""CLI helper to bootstrap/verify configuration and initialize the SQLite database."""

from __future__ import annotations

import uuid

from core.config_loader import load_config
from core.logger import setup_logging
from core.models import PortfolioSnapshot
from database.connection import DatabaseManager
from database.repositories import TradingRepository


def bootstrap_platform() -> dict[str, object]:
    """Validate configuration, initialize SQLite tables, seed strategy configs & opening balance."""
    config = load_config()
    logger = setup_logging(
        log_dir=config.resolve_path(config.storage.logs_dir),
        level=config.credentials.log_level,
        secrets=config.credentials.secret_values(),
    )

    db = DatabaseManager(config.sqlite_path)
    db.initialize()
    repo = TradingRepository(db)

    # Seed configured strategies into strategy_configs table
    for name, defn in config.strategies.items():
        repo.save_strategy_config(
            config_id=f"{name}:{defn.version}",
            strategy_name=name,
            version=defn.version,
            timeframe=defn.timeframe,
            enabled=defn.enabled,
            description=defn.description,
            parameters=defn.params,
        )

    # Seed initial ₹5,000 portfolio snapshot if none exists yet
    if repo.get_latest_portfolio_snapshot() is None:
        starting_cap = config.portfolio.starting_capital_inr
        repo.save_portfolio_snapshot(
            PortfolioSnapshot(
                snapshot_id=f"init-{uuid.uuid4().hex[:12]}",
                starting_capital_inr=starting_cap,
                cash_balance_inr=starting_cap,
                positions_value_inr=0.0,
                total_equity_inr=starting_cap,
                realized_pnl_inr=0.0,
                unrealized_pnl_inr=0.0,
                drawdown_pct=0.0,
                open_positions_count=0,
                kill_switch_active=False,
            )
        )

    tables = db.list_tables()
    logger.info(
        "Platform bootstrapped | mode=%s | capital_inr=%.2f | strategies=%d | tables=%d | coinswitch_keys=%s",
        config.app.trading_mode,
        config.portfolio.starting_capital_inr,
        len(config.strategies),
        len(tables),
        config.has_coinswitch_credentials,
    )
    return {
        "trading_mode": config.app.trading_mode,
        "starting_capital_inr": config.portfolio.starting_capital_inr,
        "strategies_loaded": list(config.strategies.keys()),
        "tables": tables,
        "sqlite_path": str(config.sqlite_path),
    }


if __name__ == "__main__":
    summary = bootstrap_platform()
    print("Bootstrap verified:", summary)
