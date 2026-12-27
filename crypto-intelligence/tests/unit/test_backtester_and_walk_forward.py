"""Unit tests for zero-lookahead BacktestEngine, WalkForwardValidator, and 4-Tier ValidationGate."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from backtesting.engine import BacktestConfig, BacktestEngine
from backtesting.validation_gate import PaperAuditInputs, StrategyValidationGate
from backtesting.walk_forward import WalkForwardReport, WalkForwardValidator, WalkForwardWindowResult
from core.config_loader import load_config
from core.models import SignalAction, StrategyMetrics, TradeStatus, ValidationDecision
from strategies.base import BaseStrategy, StrategyOutput
from strategies.ema_trend import EMATrendFollowingStrategy


class _ScriptedStrategy(BaseStrategy):
    """Deterministic strategy firing BUY at an exact bar index for fill/collision testing."""

    name: str = "scripted_test_strategy"
    min_bars_required: int = 5

    def __init__(self, buy_bar_len: int, stop_pct: float = 0.03, target_pct: float = 0.06) -> None:
        super().__init__(version="1.0.0", timeframe="1h")
        self.buy_bar_len = buy_bar_len
        self.stop_pct = stop_pct
        self.target_pct = target_pct

    def evaluate(
        self,
        df: pd.DataFrame,
        symbol: str,
        btc_df: pd.DataFrame | None = None,
    ) -> StrategyOutput:
        if len(df) == self.buy_bar_len:
            c = float(df["close"].iloc[-1])
            return StrategyOutput(
                strategy_name=self.name,
                strategy_version=self.version,
                symbol=symbol,
                timeframe=self.timeframe,
                action=SignalAction.BUY,
                entry_price=c,
                stop_loss=c * (1.0 - self.stop_pct),
                target_price=c * (1.0 + self.target_pct),
                risk_reward=self.target_pct / self.stop_pct,
                confidence=0.8,
                indicators_used=["IND_A", "IND_B"],
                reasoning="Scripted test entry.",
            )
        return self._hold(symbol, "wait")


def _synthetic_trending_cycles(n: int = 420) -> pd.DataFrame:
    """Create multi-cycle deterministic OHLCV dataset for walk-forward testing."""
    rng = np.random.default_rng(7)
    start = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    rows = []
    price = 10000.0
    for i in range(n):
        cycle = 0.004 * np.sin(i / 18.0) + 0.0012
        shock = float(rng.normal(0.0, 0.008))
        o = price
        c = max(100.0, o * (1.0 + cycle + shock))
        h = max(o, c) * (1.0 + abs(float(rng.normal(0.004, 0.002))))
        low_v = min(o, c) * (1.0 - abs(float(rng.normal(0.004, 0.002))))
        vol = 100.0 * (1.8 if cycle > 0.002 else 0.9) + float(rng.uniform(0, 40))
        rows.append(
            {
                "open_time": start + timedelta(hours=4 * i),
                "open": o,
                "high": h,
                "low": low_v,
                "close": c,
                "volume": vol,
            }
        )
        price = c
    return pd.DataFrame(rows)


def test_backtester_fills_at_next_bar_open_and_deducts_fees_slippage() -> None:
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    rows = []
    for i in range(15):
        o = 1000.0 if i < 6 else (1050.0 if i == 6 else 1130.0)
        c = 1000.0 if i < 6 else (1060.0 if i == 6 else 1135.0)
        h = c * 1.01
        low_v = o * 0.99
        rows.append(
            {
                "open_time": start + timedelta(hours=i),
                "open": o,
                "high": h,
                "low": low_v,
                "close": c,
                "volume": 100.0,
            }
        )
    df = pd.DataFrame(rows)

    # Signal generated on bar index 5 (len=6, close=1000); MUST fill on bar index 6 open=1050 (+ slippage)
    cfg = BacktestConfig(starting_capital_inr=5000.0, taker_fee_pct=0.004, fee_gst_pct=0.18, slippage_bps=20.0)
    engine = BacktestEngine(cfg)
    strat = _ScriptedStrategy(buy_bar_len=6, stop_pct=0.04, target_pct=0.05)

    res = engine.run(strat, df, symbol="ETH/INR")
    assert len(res.trades) == 1
    tr = res.trades[0]
    assert tr.symbol == "ETH/INR"
    assert tr.strategy_name == "scripted_test_strategy"
    assert tr.entry_timestamp == start + timedelta(hours=6)
    expected_fill = 1050.0 * (1.0 + 0.002)
    assert abs(tr.entry_price - expected_fill) < 0.05
    assert tr.trade_status == TradeStatus.CLOSED_TP
    assert tr.fees_inr > 0
    assert tr.slippage_inr > 0
    assert tr.net_pnl_inr < tr.gross_pnl_inr


def test_backtester_conservatively_hits_stop_loss_before_take_profit_on_collision() -> None:
    start = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    rows = []
    for i in range(12):
        o, h, low_v, c = 1000.0, 1005.0, 995.0, 1000.0
        if i == 7:
            # Wide bar spanning BOTH stop-loss (970) and take-profit (1060)
            o, h, low_v, c = 1000.0, 1100.0, 900.0, 1050.0
        rows.append(
            {"open_time": start + timedelta(hours=i), "open": o, "high": h, "low": low_v, "close": c, "volume": 100.0}
        )
    df = pd.DataFrame(rows)

    engine = BacktestEngine(BacktestConfig(slippage_bps=10.0))
    strat = _ScriptedStrategy(buy_bar_len=6, stop_pct=0.03, target_pct=0.06)
    res = engine.run(strat, df, symbol="SOL/INR")

    assert len(res.trades) == 1
    assert res.trades[0].trade_status == TradeStatus.CLOSED_SL
    assert res.trades[0].net_pnl_inr < 0


def test_backtest_is_reproducible_and_walk_forward_has_no_overlap() -> None:
    df = _synthetic_trending_cycles(420)
    strat = EMATrendFollowingStrategy(params={"rsi_min": 45.0, "rsi_max": 80.0, "min_volume_ratio": 1.0})

    validator = WalkForwardValidator(BacktestConfig(), is_ratio=0.65, n_windows=3)
    wf1 = validator.validate(strat, df, symbol="ETH/INR")
    wf2 = validator.validate(strat, df, symbol="ETH/INR")

    # Deterministic reproducibility
    assert wf1.full_result.metrics == wf2.full_result.metrics
    assert wf1.out_of_sample_metrics == wf2.out_of_sample_metrics
    assert wf1.robustness_score == wf2.robustness_score

    # Strict chronological ordering & non-overlapping walk-forward windows
    assert len(wf1.windows) == 3
    for w_prev, w_next in zip(wf1.windows, wf1.windows[1:], strict=False):
        assert w_prev.end_time < w_next.start_time


def test_validation_gate_enforces_30_day_and_zero_breach_rules() -> None:
    cfg = load_config()
    gate = StrategyValidationGate(cfg.validation_gates)

    # Strong backtest + walk-forward fixture
    strong_full = StrategyMetrics(
        strategy_name="ema_trend_following",
        total_trades=45,
        winning_trades=26,
        losing_trades=19,
        win_rate_pct=57.8,
        profit_factor=1.55,
        expectancy_inr=12.5,
        max_drawdown_pct=6.2,
        net_pnl_inr=562.5,
    )
    strong_oos = StrategyMetrics(
        strategy_name="ema_trend_following",
        total_trades=18,
        winning_trades=10,
        losing_trades=8,
        win_rate_pct=55.6,
        profit_factor=1.42,
        expectancy_inr=10.2,
        max_drawdown_pct=5.4,
        net_pnl_inr=183.6,
    )
    dummy_bt = BacktestEngine().run(EMATrendFollowingStrategy(), pd.DataFrame(), symbol="ETH/INR")
    dummy_bt.metrics = strong_full

    now = datetime.now(UTC)
    wf_strong = WalkForwardReport(
        strategy_name="ema_trend_following",
        strategy_version="1.0.0",
        symbol="ETH/INR",
        timeframe="4h",
        full_result=dummy_bt,
        in_sample_metrics=strong_full,
        out_of_sample_metrics=strong_oos,
        windows=[WalkForwardWindowResult(i + 1, now, now, strong_oos, []) for i in range(3)],
        positive_window_ratio=0.67,
        oos_degradation_ratio=0.08,
        robustness_score=78.0,
    )

    # 1. Profitable for ONLY 7 days -> MUST NOT graduate to manual live review!
    one_week_paper = PaperAuditInputs(
        paper_metrics=StrategyMetrics(
            strategy_name="ema_trend_following",
            total_trades=6,
            winning_trades=5,
            losing_trades=1,
            win_rate_pct=83.3,
            profit_factor=3.5,
            expectancy_inr=30.0,
            max_drawdown_pct=1.2,
            net_pnl_inr=180.0,
        ),
        consecutive_paper_days=7,
        risk_limit_breaches=0,
    )
    ev_week = gate.evaluate(wf_strong, one_week_paper)
    assert ev_week.decision == ValidationDecision.APPROVED_FOR_EXTENDED_PAPER_TRADING
    assert ev_week.live_trading_automatically_enabled is False

    # 2. Risk-limit breach -> REJECT STRATEGY immediately
    breached_paper = PaperAuditInputs(
        paper_metrics=one_week_paper.paper_metrics,
        consecutive_paper_days=35,
        risk_limit_breaches=1,
    )
    ev_breach = gate.evaluate(wf_strong, breached_paper)
    assert ev_breach.decision == ValidationDecision.REJECT_STRATEGY

    # 3. Full 30+ days, >=15 trades, positive net expectancy, 0 breaches -> ELIGIBLE FOR MANUAL LIVE-TRADING REVIEW
    qualified_paper = PaperAuditInputs(
        paper_metrics=StrategyMetrics(
            strategy_name="ema_trend_following",
            total_trades=20,
            winning_trades=12,
            losing_trades=8,
            win_rate_pct=60.0,
            profit_factor=1.45,
            expectancy_inr=9.5,
            max_drawdown_pct=4.1,
            net_pnl_inr=190.0,
        ),
        consecutive_paper_days=32,
        risk_limit_breaches=0,
        independent_audit_completed=True,
    )
    ev_ready = gate.evaluate(wf_strong, qualified_paper)
    assert ev_ready.decision == ValidationDecision.ELIGIBLE_FOR_MANUAL_LIVE_TRADING_REVIEW
    assert ev_ready.live_trading_automatically_enabled is False
