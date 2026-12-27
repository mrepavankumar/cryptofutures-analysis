"""CLI helper to bootstrap/verify configuration and initialize the USDT Futures SQLite database."""

from __future__ import annotations

import uuid

from core.config_loader import load_config
from core.logger import setup_logging
from core.models import PortfolioSnapshot
from database.connection import DatabaseManager
from database.repositories import TradingRepository


def bootstrap_platform() -> dict[str, object]:
    """Validate configuration, initialize SQLite tables, seed strategy configs & $100 USDT balance."""
    config = load_config()
    logger = setup_logging(
        log_dir=config.resolve_path(config.storage.logs_dir),
        level=config.credentials.log_level,
        secrets=config.credentials.secret_values(),
    )

    db = DatabaseManager(config.sqlite_path)
    db.initialize()
    repo = TradingRepository(db)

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

    if repo.get_latest_portfolio_snapshot() is None:
        starting_cap = config.portfolio.starting_capital_usdt
        repo.save_portfolio_snapshot(
            PortfolioSnapshot(
                snapshot_id=f"init-{uuid.uuid4().hex[:12]}",
                starting_capital_usdt=starting_cap,
                available_balance_usdt=starting_cap,
                margin_locked_usdt=0.0,
                total_equity_usdt=starting_cap,
                realized_pnl_usdt=0.0,
                unrealized_pnl_usdt=0.0,
                cumulative_funding_usdt=0.0,
                drawdown_pct=0.0,
                open_positions_count=0,
                kill_switch_active=False,
            )
        )

    tables = db.list_tables()
    logger.info(
        "Platform bootstrapped | instrument=%s | mode=%s | capital=%.2f USDT | strategies=%d | tables=%d | coinswitch_keys=%s",
        config.app.instrument_type,
        config.app.trading_mode,
        config.portfolio.starting_capital_usdt,
        len(config.strategies),
        len(tables),
        config.has_coinswitch_credentials,
    )
    return {
        "instrument_type": config.app.instrument_type,
        "trading_mode": config.app.trading_mode,
        "starting_capital_usdt": config.portfolio.starting_capital_usdt,
        "strategies_loaded": list(config.strategies.keys()),
        "tables": tables,
        "sqlite_path": str(config.sqlite_path),
    }


if __name__ == "__main__":
    summary = bootstrap_platform()
    print("Bootstrap verified:", summary)
