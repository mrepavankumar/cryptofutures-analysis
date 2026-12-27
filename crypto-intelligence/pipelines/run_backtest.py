"""Reproducible CLI runner for historical and walk-forward comparison across all 5 Futures strategies."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

from backtesting.engine import BacktestConfig
from backtesting.validation_gate import StrategyValidationGate
from backtesting.walk_forward import WalkForwardValidator
from core.config_loader import load_config
from core.data_providers.market_router import MarketDataRouter
from core.logger import setup_logging
from database.connection import DatabaseManager
from database.repositories import TradingRepository
from strategies.indicators import candles_to_dataframe
from strategies.registry import load_enabled_strategies


def run_strategy_comparison(
    symbol: str = "ETHUSDT",
    timeframe: str = "4h",
    limit: int = 500,
    leverage: float = 1.0,
    prefer_deep_fallback: bool = True,
) -> list[dict[str, object]]:
    """Run all 5+ configured Long/Short USDT Futures strategies through walk-forward validation."""
    config = load_config()
    logger = setup_logging(
        log_dir=config.resolve_path(config.storage.logs_dir),
        level=config.credentials.log_level,
        secrets=config.credentials.secret_values(),
    )
    db = DatabaseManager(config.sqlite_path)
    db.initialize()
    repo = TradingRepository(db)

    router = MarketDataRouter.from_config(config, repo=repo)
    candles = router.get_candles(
        symbol, timeframe=timeframe, limit=limit, persist=True, prefer_deep_fallback=prefer_deep_fallback
    )
    btc_symbol = config.watchlist.benchmark_symbols.get("btc", "BTCUSDT")
    btc_candles = router.get_candles(
        btc_symbol, timeframe=timeframe, limit=limit, persist=True, prefer_deep_fallback=prefer_deep_fallback
    )

    df = candles_to_dataframe(candles)
    btc_df = candles_to_dataframe(btc_candles)

    bt_cfg = BacktestConfig(
        starting_capital_usdt=config.portfolio.starting_capital_usdt,
        taker_fee_pct=config.portfolio.default_taker_fee_pct,
        slippage_bps=config.portfolio.default_slippage_bps,
        default_funding_rate_8h=config.portfolio.default_funding_rate_8h,
        funding_interval_hours=config.portfolio.funding_interval_hours,
        leverage=min(leverage, config.risk_limits.capital.max_leverage),
        max_leverage=config.risk_limits.capital.max_leverage,
        maintenance_margin_rate=config.portfolio.maintenance_margin_rate,
        max_risk_pct=config.risk_limits.per_trade.max_risk_pct,
        max_margin_pct_of_equity=config.risk_limits.per_trade.max_margin_pct_of_equity,
        min_notional_usdt=config.risk_limits.per_trade.default_exchange_min_notional_usdt,
        liquidation_safety_buffer_pct=config.risk_limits.per_trade.liquidation_safety_buffer_pct,
    )
    validator = WalkForwardValidator(backtest_config=bt_cfg)
    gate = StrategyValidationGate(config.validation_gates)
    strategies = load_enabled_strategies(config)

    rows: list[dict[str, object]] = []
    for strat in strategies:
        wf = validator.validate(strat, df, symbol=symbol, btc_df=btc_df)
        eval_res = gate.evaluate(wf_report=wf, paper_inputs=None)
        rows.append(
            {
                "strategy": strat.name,
                "version": strat.version,
                "symbol": symbol,
                "timeframe": timeframe,
                "leverage": bt_cfg.effective_leverage,
                "full_trades": wf.full_result.metrics.total_trades,
                "long_trades": wf.full_result.metrics.long_trades,
                "short_trades": wf.full_result.metrics.short_trades,
                "full_win_rate_pct": wf.full_result.metrics.win_rate_pct,
                "full_profit_factor": wf.full_result.metrics.profit_factor,
                "full_net_pnl_usdt": wf.full_result.metrics.net_pnl_usdt,
                "full_funding_pnl_usdt": wf.full_result.metrics.total_funding_pnl_usdt,
                "full_max_dd_pct": wf.full_result.metrics.max_drawdown_pct,
                "oos_trades": wf.out_of_sample_metrics.total_trades,
                "oos_profit_factor": wf.out_of_sample_metrics.profit_factor,
                "oos_expectancy_usdt": wf.out_of_sample_metrics.expectancy_usdt,
                "wf_positive_ratio": wf.positive_window_ratio,
                "oos_degradation_ratio": wf.oos_degradation_ratio,
                "robustness_score": wf.robustness_score,
                "gate_decision": eval_res.decision.value,
                "evaluated_at_utc": datetime.now(UTC).isoformat(),
            }
        )

    rows.sort(key=lambda r: float(r["robustness_score"]), reverse=True)  # type: ignore[arg-type]
    logger.info("Completed walk-forward Futures comparison for %d strategies on %s (%s).", len(rows), symbol, timeframe)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible 5-strategy USDT Futures walk-forward comparison.")
    parser.add_argument("--symbol", default="ETHUSDT", help="Perpetual symbol (default: ETHUSDT)")
    parser.add_argument("--timeframe", default="4h", help="Candle timeframe (15m, 1h, 4h, 1d)")
    parser.add_argument("--limit", type=int, default=500, help="Historical bars to fetch (default: 500)")
    parser.add_argument("--leverage", type=float, default=1.0, help="Isolated leverage 1.0-2.0 (default: 1.0)")
    args = parser.parse_args()

    results = run_strategy_comparison(
        symbol=args.symbol, timeframe=args.timeframe, limit=args.limit, leverage=args.leverage
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
