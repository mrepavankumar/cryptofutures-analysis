"""Reproducible CLI runner for historical and walk-forward comparison across all 5 strategies."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

from backtesting.engine import BacktestConfig
from backtesting.validation_gate import StrategyValidationGate
from backtesting.walk_forward import WalkForwardReport, WalkForwardValidator
from core.config_loader import load_config
from core.data_providers.market_router import MarketDataRouter
from core.logger import setup_logging
from database.connection import DatabaseManager
from database.repositories import TradingRepository
from strategies.indicators import candles_to_dataframe
from strategies.registry import load_enabled_strategies


def run_strategy_comparison(
    symbol: str = "ETH/INR",
    timeframe: str = "4h",
    limit: int = 500,
    prefer_deep_fallback: bool = True,
) -> list[dict[str, object]]:
    """Run all 5+ configured strategies through backtest + walk-forward validation."""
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
    btc_symbol = config.watchlist.benchmark_symbols.get("btc", "BTC/INR")
    btc_candles = router.get_candles(
        btc_symbol, timeframe=timeframe, limit=limit, persist=True, prefer_deep_fallback=prefer_deep_fallback
    )

    df = candles_to_dataframe(candles)
    btc_df = candles_to_dataframe(btc_candles)

    bt_cfg = BacktestConfig(
        starting_capital_inr=config.portfolio.starting_capital_inr,
        taker_fee_pct=config.portfolio.default_taker_fee_pct,
        fee_gst_pct=config.portfolio.fee_gst_pct,
        slippage_bps=config.portfolio.default_slippage_bps,
        max_risk_pct=config.risk_limits.per_trade.max_risk_pct,
        max_risk_inr=config.risk_limits.per_trade.max_risk_inr,
        max_position_pct_of_equity=config.risk_limits.per_trade.max_position_pct_of_equity,
        min_order_inr=config.risk_limits.per_trade.default_exchange_min_order_inr,
        indian_tds_rate_pct=config.portfolio.indian_tds_rate_pct,
    )
    validator = WalkForwardValidator(backtest_config=bt_cfg)
    gate = StrategyValidationGate(config.validation_gates)
    strategies = load_enabled_strategies(config)

    reports: list[WalkForwardReport] = []
    rows: list[dict[str, object]] = []
    for strat in strategies:
        wf = validator.validate(strat, df, symbol=symbol, btc_df=btc_df)
        eval_res = gate.evaluate(wf_report=wf, paper_inputs=None)
        reports.append(wf)
        rows.append(
            {
                "strategy": strat.name,
                "version": strat.version,
                "symbol": symbol,
                "timeframe": timeframe,
                "full_trades": wf.full_result.metrics.total_trades,
                "full_win_rate_pct": wf.full_result.metrics.win_rate_pct,
                "full_profit_factor": wf.full_result.metrics.profit_factor,
                "full_net_pnl_inr": wf.full_result.metrics.net_pnl_inr,
                "full_max_dd_pct": wf.full_result.metrics.max_drawdown_pct,
                "oos_trades": wf.out_of_sample_metrics.total_trades,
                "oos_profit_factor": wf.out_of_sample_metrics.profit_factor,
                "oos_expectancy_inr": wf.out_of_sample_metrics.expectancy_inr,
                "wf_positive_ratio": wf.positive_window_ratio,
                "oos_degradation_ratio": wf.oos_degradation_ratio,
                "robustness_score": wf.robustness_score,
                "gate_decision": eval_res.decision.value,
                "evaluated_at_utc": datetime.now(UTC).isoformat(),
            }
        )

    rows.sort(key=lambda r: float(r["robustness_score"]), reverse=True)  # type: ignore[arg-type]
    logger.info("Completed walk-forward comparison for %d strategies on %s (%s).", len(rows), symbol, timeframe)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible 5-strategy walk-forward backtest comparison.")
    parser.add_argument("--symbol", default="ETH/INR", help="Spot symbol in BASE/QUOTE format (default: ETH/INR)")
    parser.add_argument("--timeframe", default="4h", help="Candle timeframe (15m, 1h, 4h, 1d)")
    parser.add_argument("--limit", type=int, default=500, help="Number of historical bars to fetch (default: 500)")
    args = parser.parse_args()

    results = run_strategy_comparison(symbol=args.symbol, timeframe=args.timeframe, limit=args.limit)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
