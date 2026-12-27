"""Event-driven, strictly zero-lookahead Spot Backtesting Engine.

Anti-bias guarantees:
  1. Signals computed on bar `i` close NEVER execute at bar `i` close; they fill on bar `i+1` open.
  2. Indicators are strictly causal (bars `0..i` only); BTC benchmark is aligned strictly `<= bar[i].open_time`.
  3. Exchange fees (+ 18% GST) and adverse slippage are deducted on EVERY entry and exit.
  4. Intra-bar SL/TP collisions conservatively assume Stop-Loss executes BEFORE Take-Profit.
  5. Position sizing respects real ₹5,000 capital limits (max ₹50 risk/trade, min order ₹150, Spot-only).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd

from backtesting.metrics import compute_strategy_metrics
from core.models import ClosedTrade, OrderSide, SignalAction, StrategyMetrics, TradeStatus
from strategies.base import BaseStrategy, StrategyOutput
from strategies.indicators import compute_all_indicators


@dataclass(frozen=True)
class BacktestConfig:
    """Reproducible cost and capital parameters for Spot backtesting."""

    starting_capital_inr: float = 5000.0
    taker_fee_pct: float = 0.004
    fee_gst_pct: float = 0.18
    slippage_bps: float = 15.0
    max_risk_pct: float = 0.01
    max_risk_inr: float = 50.0
    max_position_pct_of_equity: float = 0.48
    min_order_inr: float = 150.0
    indian_tds_rate_pct: float = 0.01

    @property
    def effective_fee_rate(self) -> float:
        return self.taker_fee_pct * (1.0 + self.fee_gst_pct)

    @property
    def slippage_rate(self) -> float:
        return self.slippage_bps / 10_000.0


@dataclass
class BacktestResult:
    """Complete deterministic output of a historical backtest run."""

    strategy_name: str
    strategy_version: str
    symbol: str
    timeframe: str
    period_label: str
    metrics: StrategyMetrics
    trades: list[ClosedTrade] = field(default_factory=list)
    equity_timestamps: list[datetime] = field(default_factory=list)
    equity_values: list[float] = field(default_factory=list)
    final_equity_inr: float = 5000.0
    config_snapshot: dict[str, Any] = field(default_factory=dict)


@dataclass
class _SimPosition:
    trade_id: str
    symbol: str
    strategy_name: str
    entry_time: datetime
    entry_price: float
    raw_open_price: float
    quantity: float
    stop_loss: float
    target_price: float
    entry_fee_inr: float
    entry_slippage_inr: float
    entry_reasoning: str


class BacktestEngine:
    """Deterministic Spot-only event-driven backtester with realistic Indian exchange costs."""

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()

    def _size_position(
        self,
        cash_inr: float,
        equity_inr: float,
        entry_price: float,
        stop_loss: float,
    ) -> float:
        """Return Spot quantity adhering strictly to ₹50 max risk, equity cap, cash, and ₹150 min order."""
        stop_dist_pct = (entry_price - stop_loss) / entry_price
        if stop_dist_pct <= 0:
            return 0.0

        risk_budget = min(equity_inr * self.config.max_risk_pct, self.config.max_risk_inr)
        round_trip_cost_pct = 2.0 * (self.config.effective_fee_rate + self.config.slippage_rate)
        denom = stop_dist_pct + round_trip_cost_pct
        if denom <= 0:
            return 0.0

        notional_by_risk = risk_budget / denom
        max_notional_equity = equity_inr * self.config.max_position_pct_of_equity
        max_notional_cash = cash_inr / (1.0 + self.config.effective_fee_rate)
        notional = min(notional_by_risk, max_notional_equity, max_notional_cash)

        if notional < self.config.min_order_inr:
            return 0.0
        return notional / entry_price

    def run(
        self,
        strategy: BaseStrategy,
        df: pd.DataFrame,
        symbol: str,
        btc_df: pd.DataFrame | None = None,
        period_label: str = "FULL",
    ) -> BacktestResult:
        """Execute a strictly causal bar-by-bar backtest."""
        if df.empty or len(df) < max(strategy.min_bars_required + 2, 10):
            empty_metrics = compute_strategy_metrics(
                strategy_name=strategy.name,
                trades=[],
                starting_capital_inr=self.config.starting_capital_inr,
                strategy_version=strategy.version,
                period_label=period_label,
            )
            return BacktestResult(
                strategy_name=strategy.name,
                strategy_version=strategy.version,
                symbol=symbol,
                timeframe=strategy.timeframe,
                period_label=period_label,
                metrics=empty_metrics,
                final_equity_inr=self.config.starting_capital_inr,
                config_snapshot={"strategy_params": strategy.params, "backtest": self.config.__dict__},
            )

        # Precompute strictly causal indicators (mathematically identical to slicing raw df bar-by-bar)
        ind_df = compute_all_indicators(df.reset_index(drop=True))
        ind_btc = (
            compute_all_indicators(btc_df.reset_index(drop=True)) if btc_df is not None and not btc_df.empty else None
        )

        cash = self.config.starting_capital_inr
        position: _SimPosition | None = None
        pending_signal: StrategyOutput | None = None
        trades: list[ClosedTrade] = []
        eq_times: list[datetime] = []
        eq_vals: list[float] = []
        trade_seq = 0

        warmup = max(strategy.min_bars_required, 2)
        fee_rate = self.config.effective_fee_rate
        slip_rate = self.config.slippage_rate

        for idx in range(warmup, len(ind_df)):
            bar = ind_df.iloc[idx]
            bar_time = (
                bar["open_time"].to_pydatetime() if hasattr(bar["open_time"], "to_pydatetime") else bar["open_time"]
            )
            bar_open = float(bar["open"])
            bar_high = float(bar["high"])
            bar_low = float(bar["low"])
            bar_close = float(bar["close"])

            # 1. Execute any signal queued at previous bar close using current bar OPEN (no look-ahead!)
            if pending_signal is not None:
                if pending_signal.action == SignalAction.BUY and position is None:
                    fill_price = bar_open * (1.0 + slip_rate)
                    # Preserve signal's planned stop & target distances relative to fill price if bar gapped
                    orig_entry = pending_signal.entry_price or bar_open
                    orig_sl = pending_signal.stop_loss or (orig_entry * 0.96)
                    orig_tp = pending_signal.target_price or (orig_entry * 1.08)
                    sl_pct = max(0.005, (orig_entry - orig_sl) / orig_entry)
                    tp_pct = max(0.01, (orig_tp - orig_entry) / orig_entry)
                    adj_sl = fill_price * (1.0 - sl_pct)
                    adj_tp = fill_price * (1.0 + tp_pct)

                    qty = self._size_position(
                        cash_inr=cash,
                        equity_inr=cash,
                        entry_price=fill_price,
                        stop_loss=adj_sl,
                    )
                    if qty > 0:
                        notional = qty * fill_price
                        entry_fee = notional * fee_rate
                        entry_slip = qty * (fill_price - bar_open)
                        total_debit = notional + entry_fee
                        if total_debit <= cash + 1e-9:
                            cash -= total_debit
                            trade_seq += 1
                            position = _SimPosition(
                                trade_id=f"bt-{strategy.name}-{trade_seq:04d}",
                                symbol=symbol.upper(),
                                strategy_name=strategy.name,
                                entry_time=bar_time,
                                entry_price=fill_price,
                                raw_open_price=bar_open,
                                quantity=qty,
                                stop_loss=adj_sl,
                                target_price=adj_tp,
                                entry_fee_inr=entry_fee,
                                entry_slippage_inr=entry_slip,
                                entry_reasoning=pending_signal.reasoning,
                            )

                elif pending_signal.action == SignalAction.SELL and position is not None:
                    exit_fill = bar_open * (1.0 - slip_rate)
                    trades.append(
                        self._close_sim_position(
                            pos=position,
                            exit_time=bar_time,
                            raw_exit_ref=bar_open,
                            exit_fill=exit_fill,
                            status=TradeStatus.CLOSED_SIGNAL,
                            exit_reason=pending_signal.reasoning,
                        )
                    )
                    proceeds = position.quantity * exit_fill
                    exit_fee = proceeds * fee_rate
                    cash += proceeds - exit_fee
                    position = None

                pending_signal = None

            # 2. Check intra-bar Stop-Loss / Take-Profit (conservatively SL before TP!)
            if position is not None:
                hit_sl = bar_low <= position.stop_loss
                hit_tp = bar_high >= position.target_price
                if hit_sl:
                    raw_ref = min(bar_open, position.stop_loss)
                    exit_fill = raw_ref * (1.0 - slip_rate)
                    trades.append(
                        self._close_sim_position(
                            pos=position,
                            exit_time=bar_time,
                            raw_exit_ref=raw_ref,
                            exit_fill=exit_fill,
                            status=TradeStatus.CLOSED_SL,
                            exit_reason=f"Stop-loss triggered at ₹{position.stop_loss:.2f} (bar low ₹{bar_low:.2f}).",
                        )
                    )
                    proceeds = position.quantity * exit_fill
                    cash += proceeds - (proceeds * fee_rate)
                    position = None
                elif hit_tp:
                    raw_ref = max(bar_open, position.target_price)
                    exit_fill = raw_ref * (1.0 - slip_rate)
                    trades.append(
                        self._close_sim_position(
                            pos=position,
                            exit_time=bar_time,
                            raw_exit_ref=raw_ref,
                            exit_fill=exit_fill,
                            status=TradeStatus.CLOSED_TP,
                            exit_reason=f"Take-profit hit at ₹{position.target_price:.2f} (bar high ₹{bar_high:.2f}).",
                        )
                    )
                    proceeds = position.quantity * exit_fill
                    cash += proceeds - (proceeds * fee_rate)
                    position = None

            # 3. Mark-to-market equity snapshot
            pos_val = (position.quantity * bar_close) if position is not None else 0.0
            eq_times.append(bar_time)
            eq_vals.append(round(cash + pos_val, 2))

            # 4. Evaluate strategy on bars `0..idx` ONLY and queue for bar `idx + 1` open
            if idx + 1 < len(ind_df):
                btc_slice = None
                if ind_btc is not None:
                    btc_slice = ind_btc[ind_btc["open_time"] <= bar["open_time"]]
                sig = strategy.evaluate(ind_df.iloc[: idx + 1], symbol=symbol, btc_df=btc_slice)
                if sig.action in (SignalAction.BUY, SignalAction.SELL):
                    pending_signal = sig

        final_eq = eq_vals[-1] if eq_vals else self.config.starting_capital_inr
        metrics = compute_strategy_metrics(
            strategy_name=strategy.name,
            trades=trades,
            starting_capital_inr=self.config.starting_capital_inr,
            equity_curve=eq_vals,
            strategy_version=strategy.version,
            period_label=period_label,
        )
        return BacktestResult(
            strategy_name=strategy.name,
            strategy_version=strategy.version,
            symbol=symbol,
            timeframe=strategy.timeframe,
            period_label=period_label,
            metrics=metrics,
            trades=trades,
            equity_timestamps=eq_times,
            equity_values=eq_vals,
            final_equity_inr=round(final_eq, 2),
            config_snapshot={"strategy_params": strategy.params, "backtest": self.config.__dict__},
        )

    def _close_sim_position(
        self,
        pos: _SimPosition,
        exit_time: datetime,
        raw_exit_ref: float,
        exit_fill: float,
        status: TradeStatus,
        exit_reason: str,
    ) -> ClosedTrade:
        gross_pnl = (raw_exit_ref - pos.raw_open_price) * pos.quantity
        exit_notional = pos.quantity * exit_fill
        exit_fee = exit_notional * self.config.effective_fee_rate
        exit_slip = pos.quantity * max(0.0, raw_exit_ref - exit_fill)
        total_fees = pos.entry_fee_inr + exit_fee
        total_slippage = pos.entry_slippage_inr + exit_slip
        net_pnl = ((exit_fill - pos.entry_price) * pos.quantity) - total_fees
        entry_cost = pos.quantity * pos.entry_price
        ret_pct = (net_pnl / entry_cost) * 100.0 if entry_cost > 0 else 0.0
        tds_memo = exit_notional * self.config.indian_tds_rate_pct

        return ClosedTrade(
            trade_id=pos.trade_id,
            symbol=pos.symbol,
            strategy_name=pos.strategy_name,
            side=OrderSide.BUY,
            entry_timestamp=pos.entry_time,
            entry_price=round(pos.entry_price, 4),
            quantity=round(pos.quantity, 8),
            stop_loss=round(pos.stop_loss, 4),
            target_price=round(pos.target_price, 4),
            exit_timestamp=exit_time,
            exit_price=round(exit_fill, 4),
            gross_pnl_inr=round(gross_pnl, 2),
            fees_inr=round(total_fees, 2),
            slippage_inr=round(total_slippage, 2),
            estimated_tds_memo_inr=round(tds_memo, 2),
            net_pnl_inr=round(net_pnl, 2),
            return_pct=round(ret_pct, 2),
            trade_status=status,
            entry_reasoning=pos.entry_reasoning,
            exit_reasoning=exit_reason,
        )
