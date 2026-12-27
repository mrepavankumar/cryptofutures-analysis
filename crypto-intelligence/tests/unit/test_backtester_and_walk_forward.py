"""Unit tests for USDT Perpetual Futures BacktestEngine (Long & Short), WalkForwardValidator, and ValidationGate."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from backtesting.engine import BacktestConfig, BacktestEngine
from backtesting.validation_gate import PaperAuditInputs, StrategyValidationGate
from backtesting.walk_forward import WalkForwardReport, WalkForwardValidator, WalkForwardWindowResult
from core.config_loader import load_config
from core.models import PositionSide, SignalAction, StrategyMetrics, TradeStatus, ValidationDecision
from strategies.base import BaseStrategy, StrategyOutput
from strategies.ema_trend import EMATrendFollowingStrategy


class _ScriptedFuturesStrategy(BaseStrategy):
    name: str = "scripted_futures_strategy"
    min_bars_required: int = 5

    def __init__(
        self,
        trigger_bar_len: int,
        action: SignalAction = SignalAction.LONG,
        stop_pct: float = 0.03,
        target_pct: float = 0.06,
    ) -> None:
        super().__init__(version="2.0.0", timeframe="4h")
        self.trigger_bar_len = trigger_bar_len
        self.action = action
        self.stop_pct = stop_pct
        self.target_pct = target_pct

    def evaluate(
        self,
        df: pd.DataFrame,
        symbol: str,
        btc_df: pd.DataFrame | None = None,
    ) -> StrategyOutput:
        if len(df) == self.trigger_bar_len:
            c = float(df["close"].iloc[-1])
            is_long = self.action == SignalAction.LONG
            sl = c * (1.0 - self.stop_pct) if is_long else c * (1.0 + self.stop_pct)
            tp = c * (1.0 + self.target_pct) if is_long else c * (1.0 - self.target_pct)
            return StrategyOutput(
                strategy_name=self.name,
                strategy_version=self.version,
                symbol=symbol,
                timeframe=self.timeframe,
                action=self.action,
                entry_price=c,
                stop_loss=sl,
                target_price=tp,
                risk_reward=self.target_pct / self.stop_pct,
                confidence=0.8,
                indicators_used=["IND_A", "IND_B"],
                reasoning=f"Scripted {self.action.value} entry.",
            )
        return self._hold(symbol, "wait")


def _synthetic_cycles(n: int = 420) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    start = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    rows = []
    price = 3000.0
    for i in range(n):
        cycle = 0.006 * np.sin(i / 18.0)
        shock = float(rng.normal(0.0, 0.008))
        o = price
        c = max(100.0, o * (1.0 + cycle + shock))
        h = max(o, c) * (1.0 + abs(float(rng.normal(0.004, 0.002))))
        low_v = min(o, c) * (1.0 - abs(float(rng.normal(0.004, 0.002))))
        vol = 100.0 * (1.8 if abs(cycle) > 0.003 else 0.9) + float(rng.uniform(0, 40))
        rows.append(
            {"open_time": start + timedelta(hours=4 * i), "open": o, "high": h, "low": low_v, "close": c, "volume": vol}
        )
        price = c
    return pd.DataFrame(rows)


def test_backtester_fills_long_and_short_at_next_bar_open_with_funding() -> None:
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    # 1. LONG test: signal bar 5 (close=1000) -> fills bar 6 open=1020 -> hits TP on bar 9 (12h later -> funding paid)
    rows_l = []
    for i in range(12):
        o = 1000.0 if i < 6 else (1020.0 if i < 9 else 1100.0)
        c = o
        rows_l.append(
            {
                "open_time": start + timedelta(hours=4 * i),
                "open": o,
                "high": o * 1.01,
                "low": o * 0.99,
                "close": c,
                "volume": 100.0,
            }
        )
    df_l = pd.DataFrame(rows_l)
    cfg = BacktestConfig(starting_capital_usdt=100.0, leverage=1.5, default_funding_rate_8h=0.0005, slippage_bps=10.0)
    res_l = BacktestEngine(cfg).run(_ScriptedFuturesStrategy(6, SignalAction.LONG, 0.03, 0.05), df_l, symbol="ETHUSDT")

    assert len(res_l.trades) == 1
    tr_l = res_l.trades[0]
    assert tr_l.position_side == PositionSide.LONG
    assert tr_l.entry_timestamp == start + timedelta(hours=24)  # bar index 6 open (next bar!)
    assert tr_l.trade_status == TradeStatus.CLOSED_TP
    assert tr_l.fees_usdt > 0 and tr_l.slippage_usdt > 0
    assert tr_l.funding_pnl_usdt < 0  # LONG pays positive funding!
    assert tr_l.net_pnl_usdt < tr_l.gross_pnl_usdt

    # 2. SHORT test: price drops to TP -> SHORT receives positive funding!
    rows_s = []
    for i in range(12):
        o = 1000.0 if i < 6 else (980.0 if i < 9 else 900.0)
        c = o
        rows_s.append(
            {
                "open_time": start + timedelta(hours=4 * i),
                "open": o,
                "high": o * 1.01,
                "low": o * 0.99,
                "close": c,
                "volume": 100.0,
            }
        )
    df_s = pd.DataFrame(rows_s)
    res_s = BacktestEngine(cfg).run(_ScriptedFuturesStrategy(6, SignalAction.SHORT, 0.03, 0.05), df_s, symbol="ETHUSDT")
    assert len(res_s.trades) == 1
    tr_s = res_s.trades[0]
    assert tr_s.position_side == PositionSide.SHORT
    assert tr_s.trade_status == TradeStatus.CLOSED_TP
    assert tr_s.funding_pnl_usdt > 0  # SHORT receives positive funding!
    assert tr_s.net_pnl_usdt > 0


def test_backtester_conservatively_hits_sl_before_tp_on_collision() -> None:
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    rows = []
    for i in range(12):
        o, h, low_v, c = 1000.0, 1005.0, 995.0, 1000.0
        if i == 7:
            o, h, low_v, c = 1000.0, 1100.0, 900.0, 950.0  # hits BOTH SL (1030) and TP (940) for SHORT
        rows.append(
            {
                "open_time": start + timedelta(hours=4 * i),
                "open": o,
                "high": h,
                "low": low_v,
                "close": c,
                "volume": 100.0,
            }
        )
    df = pd.DataFrame(rows)
    res = BacktestEngine(BacktestConfig()).run(
        _ScriptedFuturesStrategy(6, SignalAction.SHORT, 0.03, 0.06), df, symbol="SOLUSDT"
    )
    assert len(res.trades) == 1
    assert res.trades[0].trade_status == TradeStatus.CLOSED_SL
    assert res.trades[0].net_pnl_usdt < 0


def test_backtest_is_reproducible_and_walk_forward_chronological() -> None:
    df = _synthetic_cycles(420)
    strat = EMATrendFollowingStrategy(params={"min_volume_ratio": 1.0})
    validator = WalkForwardValidator(BacktestConfig(leverage=1.0), is_ratio=0.65, n_windows=3)
    wf1 = validator.validate(strat, df, symbol="ETHUSDT")
    wf2 = validator.validate(strat, df, symbol="ETHUSDT")

    assert wf1.full_result.metrics == wf2.full_result.metrics
    assert wf1.out_of_sample_metrics == wf2.out_of_sample_metrics
    assert len(wf1.windows) == 3
    for prev_w, next_w in zip(wf1.windows, wf1.windows[1:], strict=False):
        assert prev_w.end_time < next_w.start_time


def test_validation_gate_enforces_30_day_and_zero_breach_rules() -> None:
    cfg = load_config()
    gate = StrategyValidationGate(cfg.validation_gates)

    strong_full = StrategyMetrics(
        strategy_name="ema_trend_following",
        total_trades=45,
        winning_trades=26,
        losing_trades=19,
        win_rate_pct=57.8,
        profit_factor=1.55,
        expectancy_usdt=0.45,
        max_drawdown_pct=6.2,
        net_pnl_usdt=20.25,
    )
    strong_oos = StrategyMetrics(
        strategy_name="ema_trend_following",
        total_trades=18,
        winning_trades=10,
        losing_trades=8,
        win_rate_pct=55.6,
        profit_factor=1.42,
        expectancy_usdt=0.38,
        max_drawdown_pct=5.4,
        net_pnl_usdt=6.84,
    )
    dummy_bt = BacktestEngine().run(EMATrendFollowingStrategy(), pd.DataFrame(), symbol="ETHUSDT")
    dummy_bt.metrics = strong_full

    now = datetime.now(UTC)
    wf_strong = WalkForwardReport(
        strategy_name="ema_trend_following",
        strategy_version="2.0.0",
        symbol="ETHUSDT",
        timeframe="4h",
        full_result=dummy_bt,
        in_sample_metrics=strong_full,
        out_of_sample_metrics=strong_oos,
        windows=[WalkForwardWindowResult(i + 1, now, now, strong_oos, []) for i in range(3)],
        positive_window_ratio=0.67,
        oos_degradation_ratio=0.08,
        robustness_score=78.0,
    )

    one_week_paper = PaperAuditInputs(
        paper_metrics=StrategyMetrics(
            strategy_name="ema_trend_following",
            total_trades=6,
            winning_trades=5,
            losing_trades=1,
            win_rate_pct=83.3,
            profit_factor=3.5,
            expectancy_usdt=0.90,
            max_drawdown_pct=1.2,
            net_pnl_usdt=5.40,
        ),
        consecutive_paper_days=7,
        risk_limit_breaches=0,
    )
    ev_week = gate.evaluate(wf_strong, one_week_paper)
    assert ev_week.decision == ValidationDecision.APPROVED_FOR_EXTENDED_PAPER_TRADING
    assert ev_week.live_trading_automatically_enabled is False

    ev_breach = gate.evaluate(wf_strong, PaperAuditInputs(one_week_paper.paper_metrics, 35, 1))
    assert ev_breach.decision == ValidationDecision.REJECT_STRATEGY

    qualified_paper = PaperAuditInputs(
        paper_metrics=StrategyMetrics(
            strategy_name="ema_trend_following",
            total_trades=20,
            winning_trades=12,
            losing_trades=8,
            win_rate_pct=60.0,
            profit_factor=1.45,
            expectancy_usdt=0.40,
            max_drawdown_pct=4.1,
            net_pnl_usdt=8.0,
        ),
        consecutive_paper_days=32,
        risk_limit_breaches=0,
        independent_audit_completed=True,
    )
    ev_ready = gate.evaluate(wf_strong, qualified_paper)
    assert ev_ready.decision == ValidationDecision.ELIGIBLE_FOR_MANUAL_LIVE_TRADING_REVIEW
    assert ev_ready.live_trading_automatically_enabled is False
