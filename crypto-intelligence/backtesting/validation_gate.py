"""Independent 4-Tier Strategy Validation & Live-Trading Readiness Gate.

Enforces Section 8 rules strictly:
  - A single profitable week NEVER qualifies a strategy for live review.
  - Requires historical backtesting, OOS validation, walk-forward testing, positive
    expectancy after costs, acceptable drawdown, adequate sample size, >= 30 consecutive
    paper-trading days, zero risk-limit breaches, and independent performance audit.
  - Produces one of four exact decisions:
      1. REJECT STRATEGY
      2. NEEDS MORE TESTING
      3. APPROVED FOR EXTENDED PAPER TRADING
      4. ELIGIBLE FOR MANUAL LIVE-TRADING REVIEW
  - Never automatically enables live trading.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from backtesting.walk_forward import WalkForwardReport
from core.config_loader import ValidationGatesConfig
from core.models import StrategyMetrics, ValidationDecision


@dataclass(frozen=True)
class PaperAuditInputs:
    """Independent paper-trading evidence supplied by Agent 8 (Performance Auditor)."""

    paper_metrics: StrategyMetrics
    consecutive_paper_days: int
    risk_limit_breaches: int
    independent_audit_completed: bool = True


@dataclass
class ValidationEvaluation:
    """Transparent audit output showing every passed and failed graduation gate."""

    strategy_name: str
    decision: ValidationDecision
    passed_checks: list[str] = field(default_factory=list)
    failed_checks: list[str] = field(default_factory=list)
    rationale: str = ""
    live_trading_automatically_enabled: bool = False  # Permanently False by design


class StrategyValidationGate:
    """Evaluates whether a strategy should be rejected, tested further, or reviewed manually."""

    def __init__(self, gates_config: ValidationGatesConfig) -> None:
        self.bt = gates_config.backtest_gates
        self.pt = gates_config.paper_trading_gates
        self.disc = gates_config.discontinue_thresholds

    def evaluate(
        self,
        wf_report: WalkForwardReport | None,
        paper_inputs: PaperAuditInputs | None = None,
    ) -> ValidationEvaluation:
        strategy_name = (
            wf_report.strategy_name
            if wf_report is not None
            else (paper_inputs.paper_metrics.strategy_name if paper_inputs is not None else "unknown")
        )
        passed: list[str] = []
        failed: list[str] = []

        # -------------------------------------------------------------------
        # Stage A: Discontinue / Rejection Checks (severe failure on adequate sample)
        # -------------------------------------------------------------------
        min_reject_trades = int(self.disc.get("min_trades_before_reject", 15))
        reject_pf = float(self.disc.get("reject_profit_factor_below", 0.85))
        reject_dd_pct = float(self.disc.get("reject_drawdown_above_pct", 0.12)) * 100.0

        if paper_inputs is not None:
            pm = paper_inputs.paper_metrics
            if paper_inputs.risk_limit_breaches > int(self.pt.get("max_allowed_risk_breaches", 0)):
                failed.append(f"Risk limit breaches detected ({paper_inputs.risk_limit_breaches} > 0).")
            if pm.total_trades >= min_reject_trades and pm.profit_factor < reject_pf:
                failed.append(
                    f"Paper profit factor ({pm.profit_factor:.2f}) below reject floor ({reject_pf:.2f}) on {pm.total_trades} trades."
                )
            if pm.max_drawdown_pct > reject_dd_pct:
                failed.append(
                    f"Paper max drawdown ({pm.max_drawdown_pct:.2f}%) breached reject ceiling ({reject_dd_pct:.2f}%)."
                )
            if failed:
                return ValidationEvaluation(
                    strategy_name=strategy_name,
                    decision=ValidationDecision.REJECT_STRATEGY,
                    passed_checks=passed,
                    failed_checks=failed,
                    rationale="Strategy rejected due to risk breach, excessive drawdown, or negative net edge on adequate sample.",
                )

        # -------------------------------------------------------------------
        # Stage B: Historical Backtest, OOS & Walk-Forward Validation
        # -------------------------------------------------------------------
        backtest_passed = True
        if wf_report is None:
            backtest_passed = False
            failed.append("Historical & walk-forward backtest report missing.")
        else:
            full_m = wf_report.full_result.metrics
            oos_m = wf_report.out_of_sample_metrics

            min_hist_trades = int(self.bt.get("min_historical_trades", 30))
            min_oos_trades = int(self.bt.get("min_oos_trades", 15))
            min_wf_windows = int(self.bt.get("min_walk_forward_windows", 3))
            min_wf_ratio = float(self.bt.get("min_positive_wf_window_ratio", 0.60))
            min_bt_pf = float(self.bt.get("min_profit_factor_net", 1.20))
            min_bt_exp = float(self.bt.get("min_expectancy_inr", 0.01))
            max_bt_dd_pct = float(self.bt.get("max_drawdown_pct", 0.15)) * 100.0
            max_deg = float(self.bt.get("max_oos_degradation_ratio", 0.50))

            # Reject if full historical backtest clearly loses money on large sample
            if full_m.total_trades >= min_hist_trades and full_m.profit_factor < reject_pf:
                failed.append(
                    f"Historical net profit factor ({full_m.profit_factor:.2f}) below reject floor ({reject_pf:.2f})."
                )
                return ValidationEvaluation(
                    strategy_name=strategy_name,
                    decision=ValidationDecision.REJECT_STRATEGY,
                    passed_checks=passed,
                    failed_checks=failed,
                    rationale="Strategy rejected after net-of-cost historical backtesting showed sustained negative edge.",
                )

            checks: list[tuple[bool, str, str]] = [
                (
                    full_m.total_trades >= min_hist_trades,
                    f"Historical sample size adequate ({full_m.total_trades} >= {min_hist_trades})",
                    f"Historical sample size too small ({full_m.total_trades} < {min_hist_trades})",
                ),
                (
                    oos_m.total_trades >= min_oos_trades,
                    f"Out-of-sample trade count adequate ({oos_m.total_trades} >= {min_oos_trades})",
                    f"Out-of-sample trade count insufficient ({oos_m.total_trades} < {min_oos_trades})",
                ),
                (
                    len(wf_report.windows) >= min_wf_windows and wf_report.positive_window_ratio >= min_wf_ratio,
                    f"Walk-forward consistency passed ({wf_report.positive_window_ratio * 100:.0f}% positive across {len(wf_report.windows)} windows)",
                    f"Walk-forward consistency unmet ({wf_report.positive_window_ratio * 100:.0f}% < {min_wf_ratio * 100:.0f}%)",
                ),
                (
                    oos_m.profit_factor >= min_bt_pf and oos_m.expectancy_inr >= min_bt_exp,
                    f"OOS net edge positive after costs (PF={oos_m.profit_factor:.2f}, Exp=₹{oos_m.expectancy_inr:.2f})",
                    f"OOS net edge below threshold (PF={oos_m.profit_factor:.2f}, Exp=₹{oos_m.expectancy_inr:.2f})",
                ),
                (
                    full_m.max_drawdown_pct <= max_bt_dd_pct and oos_m.max_drawdown_pct <= max_bt_dd_pct,
                    f"Historical/OOS drawdown contained (Full={full_m.max_drawdown_pct:.2f}%, OOS={oos_m.max_drawdown_pct:.2f}%)",
                    f"Drawdown exceeded {max_bt_dd_pct:.1f}% limit (Full={full_m.max_drawdown_pct:.2f}%, OOS={oos_m.max_drawdown_pct:.2f}%)",
                ),
                (
                    wf_report.oos_degradation_ratio <= max_deg,
                    f"Overfitting check passed (IS->OOS degradation {wf_report.oos_degradation_ratio * 100:.1f}% <= {max_deg * 100:.0f}%)",
                    f"Overfitting risk: IS->OOS degradation {wf_report.oos_degradation_ratio * 100:.1f}% > {max_deg * 100:.0f}%",
                ),
            ]
            for ok, pass_msg, fail_msg in checks:
                if ok:
                    passed.append(pass_msg)
                else:
                    failed.append(fail_msg)
                    backtest_passed = False

        if not backtest_passed:
            return ValidationEvaluation(
                strategy_name=strategy_name,
                decision=ValidationDecision.NEEDS_MORE_TESTING,
                passed_checks=passed,
                failed_checks=failed,
                rationale="Backtest / walk-forward validation criteria are not yet satisfied.",
            )

        # -------------------------------------------------------------------
        # Stage C: 30+ Day Independent Paper-Trading Evaluation Gate
        # -------------------------------------------------------------------
        if paper_inputs is None:
            return ValidationEvaluation(
                strategy_name=strategy_name,
                decision=ValidationDecision.APPROVED_FOR_EXTENDED_PAPER_TRADING,
                passed_checks=passed,
                failed_checks=["30-day paper-trading evaluation has not been completed yet."],
                rationale="Passed historical & walk-forward checks; approved for extended paper trading (minimum 30 days).",
            )

        pm = paper_inputs.paper_metrics
        min_days = int(self.pt.get("min_consecutive_days", 30))
        min_paper_trades = int(self.pt.get("min_closed_paper_trades", 15))
        min_paper_pf = float(self.pt.get("min_paper_profit_factor_net", 1.15))
        min_paper_exp = float(self.pt.get("min_paper_expectancy_inr", 0.01))
        max_paper_dd_pct = float(self.pt.get("max_paper_drawdown_pct", 0.08)) * 100.0
        max_breaches = int(self.pt.get("max_allowed_risk_breaches", 0))

        paper_checks: list[tuple[bool, str, str]] = [
            (
                paper_inputs.consecutive_paper_days >= min_days,
                f"30-day paper-trading review gate satisfied ({paper_inputs.consecutive_paper_days} >= {min_days} days)",
                f"Paper-trading duration insufficient ({paper_inputs.consecutive_paper_days} < {min_days} consecutive days)",
            ),
            (
                pm.total_trades >= min_paper_trades,
                f"Paper trade sample size adequate ({pm.total_trades} >= {min_paper_trades} closed trades)",
                f"Paper trade sample size insufficient ({pm.total_trades} < {min_paper_trades} closed trades)",
            ),
            (
                pm.profit_factor >= min_paper_pf and pm.expectancy_inr >= min_paper_exp,
                f"Paper net expectancy positive after costs (PF={pm.profit_factor:.2f}, Exp=₹{pm.expectancy_inr:.2f})",
                f"Paper net edge below threshold (PF={pm.profit_factor:.2f}, Exp=₹{pm.expectancy_inr:.2f})",
            ),
            (
                pm.max_drawdown_pct <= max_paper_dd_pct,
                f"Paper drawdown within limit ({pm.max_drawdown_pct:.2f}% <= {max_paper_dd_pct:.1f}%)",
                f"Paper drawdown exceeded limit ({pm.max_drawdown_pct:.2f}% > {max_paper_dd_pct:.1f}%)",
            ),
            (
                paper_inputs.risk_limit_breaches <= max_breaches,
                "Zero risk-limit breaches during paper trading",
                f"Risk-limit breaches occurred ({paper_inputs.risk_limit_breaches})",
            ),
            (
                paper_inputs.independent_audit_completed,
                "Independent Performance Auditor review completed",
                "Independent Performance Auditor review pending",
            ),
        ]

        all_paper_passed = True
        for ok, pass_msg, fail_msg in paper_checks:
            if ok:
                passed.append(pass_msg)
            else:
                failed.append(fail_msg)
                all_paper_passed = False

        if all_paper_passed:
            return ValidationEvaluation(
                strategy_name=strategy_name,
                decision=ValidationDecision.ELIGIBLE_FOR_MANUAL_LIVE_TRADING_REVIEW,
                passed_checks=passed,
                failed_checks=[],
                rationale=(
                    "Passed historical, walk-forward, and 30+ day independent paper-trading review gates. "
                    "Eligible for MANUAL human review only — live trading remains technically disabled."
                ),
            )

        return ValidationEvaluation(
            strategy_name=strategy_name,
            decision=ValidationDecision.APPROVED_FOR_EXTENDED_PAPER_TRADING,
            passed_checks=passed,
            failed_checks=failed,
            rationale=(
                "Passed backtest/walk-forward gates but paper-trading review criteria are not yet complete; "
                "continue paper trading under strict ₹5,000 guardrails."
            ),
        )
