"""Chronological Walk-Forward & Out-of-Sample Strategy Validation Engine.

Prevents data leakage and overfitting by:
  - Enforcing strict chronological train/test splits (never shuffling time-series data).
  - Evaluating multiple rolling unseen out-of-sample (OOS) windows.
  - Measuring OOS degradation relative to In-Sample performance.
  - Ranking strategies by risk-adjusted robustness, NEVER solely by highest raw return.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from backtesting.engine import BacktestConfig, BacktestEngine, BacktestResult
from backtesting.metrics import compute_strategy_metrics
from core.models import ClosedTrade, StrategyMetrics
from strategies.base import BaseStrategy


@dataclass
class WalkForwardWindowResult:
    """Performance of a single unseen chronological out-of-sample fold."""

    window_index: int
    start_time: datetime
    end_time: datetime
    metrics: StrategyMetrics
    trades: list[ClosedTrade] = field(default_factory=list)


@dataclass
class WalkForwardReport:
    """Aggregated In-Sample, Out-of-Sample, and rolling Walk-Forward validation report."""

    strategy_name: str
    strategy_version: str
    symbol: str
    timeframe: str
    full_result: BacktestResult
    in_sample_metrics: StrategyMetrics
    out_of_sample_metrics: StrategyMetrics
    windows: list[WalkForwardWindowResult] = field(default_factory=list)
    positive_window_ratio: float = 0.0
    oos_degradation_ratio: float = 0.0
    robustness_score: float = 0.0
    warnings: list[str] = field(default_factory=list)


class WalkForwardValidator:
    """Executes chronological IS/OOS splits and rolling walk-forward folds."""

    def __init__(
        self,
        backtest_config: BacktestConfig | None = None,
        is_ratio: float = 0.65,
        n_windows: int = 3,
    ) -> None:
        if not 0.4 <= is_ratio <= 0.85:
            raise ValueError("is_ratio must lie between 0.40 and 0.85.")
        if n_windows < 2:
            raise ValueError("n_windows must be >= 2 for walk-forward validation.")
        self.engine = BacktestEngine(backtest_config)
        self.is_ratio = is_ratio
        self.n_windows = n_windows

    def validate(
        self,
        strategy: BaseStrategy,
        df: pd.DataFrame,
        symbol: str,
        btc_df: pd.DataFrame | None = None,
    ) -> WalkForwardReport:
        """Run full-history, IS/OOS split, and rolling walk-forward evaluation."""
        ordered = df.sort_values("open_time").reset_index(drop=True)
        ordered_btc = (
            btc_df.sort_values("open_time").reset_index(drop=True) if btc_df is not None and not btc_df.empty else None
        )

        full_res = self.engine.run(strategy, ordered, symbol=symbol, btc_df=ordered_btc, period_label="FULL")

        n_bars = len(ordered)
        warmup = max(strategy.min_bars_required, 60)
        warnings: list[str] = []

        if n_bars < warmup + 60:
            warnings.append(
                f"Insufficient historical bars ({n_bars}) for statistically meaningful walk-forward splits."
            )
            return WalkForwardReport(
                strategy_name=strategy.name,
                strategy_version=strategy.version,
                symbol=symbol,
                timeframe=strategy.timeframe,
                full_result=full_res,
                in_sample_metrics=full_res.metrics,
                out_of_sample_metrics=compute_strategy_metrics(
                    strategy.name,
                    [],
                    starting_capital_inr=self.engine.config.starting_capital_inr,
                    strategy_version=strategy.version,
                    period_label="OOS",
                ),
                windows=[],
                positive_window_ratio=0.0,
                oos_degradation_ratio=1.0,
                robustness_score=0.0,
                warnings=warnings,
            )

        # 1. Strict Chronological In-Sample vs Out-of-Sample Split (zero overlap)
        split_idx = max(warmup + 20, int(n_bars * self.is_ratio))
        split_time = ordered["open_time"].iloc[split_idx]

        is_df = ordered.iloc[:split_idx].reset_index(drop=True)
        is_btc = (
            ordered_btc[ordered_btc["open_time"] < split_time].reset_index(drop=True)
            if ordered_btc is not None
            else None
        )
        is_res = self.engine.run(strategy, is_df, symbol=symbol, btc_df=is_btc, period_label="IN_SAMPLE")

        # Provide causal warmup context immediately preceding split_idx,
        # then keep ONLY trades entered strictly at or after split_time!
        oos_start_with_warmup = max(0, split_idx - warmup)
        oos_slice = ordered.iloc[oos_start_with_warmup:].reset_index(drop=True)
        oos_btc = (
            ordered_btc[ordered_btc["open_time"] >= ordered["open_time"].iloc[oos_start_with_warmup]].reset_index(
                drop=True
            )
            if ordered_btc is not None
            else None
        )
        oos_raw = self.engine.run(strategy, oos_slice, symbol=symbol, btc_df=oos_btc, period_label="OUT_OF_SAMPLE")
        split_dt = split_time.to_pydatetime() if hasattr(split_time, "to_pydatetime") else split_time
        oos_trades = [t for t in oos_raw.trades if t.entry_timestamp >= split_dt]
        oos_metrics = compute_strategy_metrics(
            strategy_name=strategy.name,
            trades=oos_trades,
            starting_capital_inr=self.engine.config.starting_capital_inr,
            strategy_version=strategy.version,
            period_label="OUT_OF_SAMPLE",
        )

        # 2. Rolling Chronological Walk-Forward Windows across post-warmup span
        usable = n_bars - warmup
        fold_size = max(20, usable // self.n_windows)
        windows: list[WalkForwardWindowResult] = []
        positive_windows = 0

        for w_idx in range(self.n_windows):
            w_start = warmup + (w_idx * fold_size)
            w_end = n_bars if w_idx == self.n_windows - 1 else min(n_bars, w_start + fold_size)
            if w_end - w_start < 10:
                continue

            slice_start = max(0, w_start - warmup)
            w_df = ordered.iloc[slice_start:w_end].reset_index(drop=True)
            t_start_raw = ordered["open_time"].iloc[w_start]
            t_end_raw = ordered["open_time"].iloc[w_end - 1]
            t_start = t_start_raw.to_pydatetime() if hasattr(t_start_raw, "to_pydatetime") else t_start_raw
            t_end = t_end_raw.to_pydatetime() if hasattr(t_end_raw, "to_pydatetime") else t_end_raw

            w_btc = (
                ordered_btc[
                    (ordered_btc["open_time"] >= ordered["open_time"].iloc[slice_start])
                    & (ordered_btc["open_time"] <= t_end_raw)
                ].reset_index(drop=True)
                if ordered_btc is not None
                else None
            )
            w_run = self.engine.run(
                strategy,
                w_df,
                symbol=symbol,
                btc_df=w_btc,
                period_label=f"WF_WINDOW_{w_idx + 1}",
            )
            w_trades = [t for t in w_run.trades if t_start <= t.entry_timestamp <= t_end]
            w_metrics = compute_strategy_metrics(
                strategy_name=strategy.name,
                trades=w_trades,
                starting_capital_inr=self.engine.config.starting_capital_inr,
                strategy_version=strategy.version,
                period_label=f"WF_WINDOW_{w_idx + 1}",
            )
            if w_metrics.total_trades > 0 and w_metrics.net_pnl_inr > 0:
                positive_windows += 1
            windows.append(
                WalkForwardWindowResult(
                    window_index=w_idx + 1,
                    start_time=t_start,
                    end_time=t_end,
                    metrics=w_metrics,
                    trades=w_trades,
                )
            )

        pos_ratio = (positive_windows / len(windows)) if windows else 0.0

        # 3. Overfitting / Degradation Ratio: drop in profit factor from IS -> OOS
        is_pf = is_res.metrics.profit_factor
        oos_pf = oos_metrics.profit_factor
        if is_pf > 0:
            degradation = max(0.0, (is_pf - oos_pf) / is_pf)
        else:
            degradation = 0.0 if oos_pf >= 1.0 else 1.0

        if degradation > 0.50:
            warnings.append(
                f"Overfitting warning: OOS profit factor ({oos_pf:.2f}) degraded {degradation * 100:.1f}% vs IS ({is_pf:.2f})."
            )
        if oos_metrics.total_trades < 10:
            warnings.append(
                f"Low OOS sample size ({oos_metrics.total_trades} trades); results are statistically fragile."
            )

        # 4. Composite Robustness Score (0-100) — never based solely on raw returns!
        robustness = _compute_robustness_score(
            oos_metrics=oos_metrics,
            positive_window_ratio=pos_ratio,
            degradation=degradation,
        )

        return WalkForwardReport(
            strategy_name=strategy.name,
            strategy_version=strategy.version,
            symbol=symbol,
            timeframe=strategy.timeframe,
            full_result=full_res,
            in_sample_metrics=is_res.metrics,
            out_of_sample_metrics=oos_metrics,
            windows=windows,
            positive_window_ratio=round(pos_ratio, 3),
            oos_degradation_ratio=round(degradation, 3),
            robustness_score=round(robustness, 2),
            warnings=warnings,
        )


def _compute_robustness_score(
    oos_metrics: StrategyMetrics,
    positive_window_ratio: float,
    degradation: float,
) -> float:
    """Score strategy durability across OOS expectancy, PF, consistency, drawdown, and overfitting."""
    if oos_metrics.total_trades == 0:
        return 0.0

    # OOS Profit Factor component (0-30 pts)
    pf_pts = min(30.0, max(0.0, (oos_metrics.profit_factor - 0.8) * 25.0))
    # OOS Expectancy component (0-20 pts)
    exp_pts = 20.0 if oos_metrics.expectancy_inr > 0 else 0.0
    # Walk-forward consistency across chronological folds (0-25 pts)
    wf_pts = positive_window_ratio * 25.0
    # Drawdown control component (0-15 pts, penalizes DD > 15%)
    dd_pts = max(0.0, 15.0 * (1.0 - (oos_metrics.max_drawdown_pct / 20.0)))
    # Sample-size confidence (0-10 pts, saturates at 20 OOS trades)
    sample_pts = min(10.0, (oos_metrics.total_trades / 20.0) * 10.0)

    raw_score = pf_pts + exp_pts + wf_pts + dd_pts + sample_pts
    # Overfitting penalty for steep IS -> OOS degradation
    penalty = min(25.0, max(0.0, (degradation - 0.25) * 40.0))
    return max(0.0, min(100.0, raw_score - penalty))
