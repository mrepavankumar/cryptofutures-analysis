"""Agent 6: Risk Management Agent & Persistent Kill Switch (USDT Perpetual Futures).

Enforces EVERY hard capital-preservation rule before any paper order can execute:
  - Starting virtual capital: $100 USDT (scales dynamically with percentage limits)
  - Isolated margin ONLY; leverage strictly capped in [1.0x, 2.0x]
  - Risk per trade: 0.5% - 1.0% of equity (confidence-scaled within bounds)
  - Daily loss limit: 2.0% of equity -> triggers persistent Kill Switch
  - Weekly loss limit: 5.0% of equity -> triggers persistent Kill Switch
  - Max drawdown halt: 10.0% peak-to-trough -> triggers persistent Kill Switch
  - Max concurrent positions: 2 (including resting limit orders)
  - Max positions per symbol: 1 (no hedging, no averaging down, no martingale)
  - Minimum risk/reward ratio >= 1.5
  - Crowded-trade funding filter: rejects entries when adverse 8h funding > 0.08%
  - Liquidation safety buffer: Stop-Loss MUST sit >= 5% inside isolated liquidation price
  - Exchange min notional & step-size validation (default >= $5.00 USDT)
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

from agents.base import BaseAgent
from backtesting.engine import compute_isolated_liquidation_price
from core.config_loader import PlatformConfig
from core.models import (
    MarketPrice,
    PortfolioSnapshot,
    PositionSide,
    RiskAssessment,
    SignalAction,
    SignalClass,
    SymbolTradeRules,
    TradingSignal,
)
from database.repositories import TradingRepository


class RiskManagementAgent(BaseAgent):
    """Agent 6: Independent risk gatekeeper and persistent Kill Switch controller."""

    agent_name: str = "RiskManagementAgent"

    def __init__(self, config: PlatformConfig, repo: TradingRepository) -> None:
        super().__init__(config=config, repo=repo)
        self.rules = config.risk_limits

    # -----------------------------------------------------------------------
    # Portfolio Risk & Persistent Kill Switch Evaluation
    # -----------------------------------------------------------------------

    def check_and_update_kill_switch(
        self,
        snapshot: PortfolioSnapshot,
        now: datetime | None = None,
    ) -> tuple[bool, str | None]:
        """Evaluate daily loss, weekly loss, and max drawdown limits; trip Kill Switch if breached."""
        assert self.repo is not None
        active, existing_reason = self.repo.is_kill_switch_active()
        if active:
            return True, existing_reason or "Kill switch active (manual reset required)."

        if not self.rules.kill_switch.enabled:
            return False, None

        ref = now.astimezone(UTC) if now is not None else datetime.now(UTC)
        day_start = ref.replace(hour=0, minute=0, second=0, microsecond=0)
        week_start = day_start - timedelta(days=ref.weekday())

        closed_today = self.repo.list_closed_trades(since=day_start)
        closed_week = self.repo.list_closed_trades(since=week_start)
        open_positions = self.repo.list_open_positions()
        open_unrealized = sum(p.unrealized_pnl_usdt for p in open_positions)

        daily_pnl = sum(t.net_pnl_usdt for t in closed_today) + open_unrealized
        weekly_pnl = sum(t.net_pnl_usdt for t in closed_week) + open_unrealized

        # Base equity reference for daily/weekly loss percentage caps
        ref_equity = max(snapshot.starting_capital_usdt, snapshot.total_equity_usdt)
        daily_limit_usdt = ref_equity * self.rules.portfolio_limits.daily_loss_limit_pct
        weekly_limit_usdt = ref_equity * self.rules.portfolio_limits.weekly_loss_limit_pct
        max_dd_limit_pct = self.rules.portfolio_limits.max_portfolio_drawdown_pct * 100.0

        trigger_reason: str | None = None
        if self.rules.kill_switch.auto_trigger_on_daily_limit and daily_pnl <= -daily_limit_usdt:
            trigger_reason = (
                f"Daily loss limit breached: PnL ${daily_pnl:.2f} USDT <= -${daily_limit_usdt:.2f} USDT "
                f"({self.rules.portfolio_limits.daily_loss_limit_pct * 100:.1f}% limit)."
            )
        elif self.rules.kill_switch.auto_trigger_on_weekly_limit and weekly_pnl <= -weekly_limit_usdt:
            trigger_reason = (
                f"Weekly loss limit breached: PnL ${weekly_pnl:.2f} USDT <= -${weekly_limit_usdt:.2f} USDT "
                f"({self.rules.portfolio_limits.weekly_loss_limit_pct * 100:.1f}% limit)."
            )
        elif self.rules.kill_switch.auto_trigger_on_max_drawdown and snapshot.drawdown_pct >= max_dd_limit_pct:
            trigger_reason = (
                f"Max drawdown limit breached: {snapshot.drawdown_pct:.2f}% >= {max_dd_limit_pct:.1f}% ceiling."
            )

        if trigger_reason is not None:
            self.repo.set_kill_switch(True, trigger_reason)
            self.logger.error("KILL SWITCH TRIGGERED: %s", trigger_reason)
            return True, trigger_reason

        return False, None

    def reset_kill_switch(self, operator_note: str) -> None:
        """Explicit manual reset of Kill Switch (logged in agent_decisions for auditability)."""
        assert self.repo is not None
        if not operator_note.strip():
            raise ValueError("Manual kill-switch reset requires a non-empty audit reason.")
        self.repo.set_kill_switch(False)
        self.record_decision(
            run_id="manual-reset",
            symbol="PORTFOLIO",
            decision="KILL_SWITCH_RESET",
            reasoning=f"Kill switch manually reset by operator: {operator_note.strip()}",
            confidence=1.0,
        )

    # -----------------------------------------------------------------------
    # Per-Trade Risk Assessment & Position Sizing
    # -----------------------------------------------------------------------

    def assess_signal(
        self,
        signal: TradingSignal,
        market_price: MarketPrice,
        snapshot: PortfolioSnapshot,
        trade_rules: SymbolTradeRules | None = None,
        estimated_spread_bps: float | None = None,
        now: datetime | None = None,
    ) -> RiskAssessment:
        """Approve and size an executable futures signal, or reject with explicit reasons."""
        assert self.repo is not None
        rejections: list[str] = []

        # 1. Persistent Kill Switch & Portfolio Loss Checks
        ks_active, ks_reason = self.check_and_update_kill_switch(snapshot, now=now)
        if ks_active:
            return self._reject(
                signal=signal,
                reasons=[f"Kill switch active: {ks_reason}"],
                kill_switch_triggered=True,
            )

        # 2. Research vs Executable Signal Check
        if signal.signal_class != SignalClass.EXECUTABLE_PAPER_SIGNAL:
            rejections.append(
                f"Signal class '{signal.signal_class.value}' is not executable (requires EXECUTABLE_PAPER_SIGNAL)."
            )

        if signal.action not in (SignalAction.LONG, SignalAction.SHORT):
            rejections.append(f"Action '{signal.action.value}' is not a new opening trade.")

        if signal.entry_price is None or signal.stop_loss is None or signal.target_price is None:
            rejections.append("Opening signal must specify entry_price, stop_loss, and target_price.")

        if rejections:
            return self._reject(signal, rejections)

        assert signal.entry_price is not None
        assert signal.stop_loss is not None
        assert signal.target_price is not None
        side = PositionSide.LONG if signal.action == SignalAction.LONG else PositionSide.SHORT
        entry = signal.entry_price
        sl = signal.stop_loss
        tp = signal.target_price

        # 3. Concurrency, Same-Symbol No-Hedging & No-Averaging-Down Checks
        open_positions = self.repo.list_open_positions()
        pending_orders = self.repo.list_pending_orders()
        total_active_slots = len(open_positions) + len(pending_orders)
        if total_active_slots >= self.rules.portfolio_limits.max_concurrent_positions:
            rejections.append(
                f"Max concurrent positions reached ({total_active_slots} >= {self.rules.portfolio_limits.max_concurrent_positions})."
            )

        same_sym_open = [p for p in open_positions if p.symbol.upper() == signal.symbol.upper()]
        same_sym_pending = [o for o in pending_orders if o.symbol.upper() == signal.symbol.upper()]
        if same_sym_open or same_sym_pending:
            rejections.append(
                f"Position or pending order already exists on {signal.symbol.upper()} "
                "(no averaging down, martingale, or same-symbol hedging allowed)."
            )

        # 4. Risk/Reward Check
        stop_dist = (entry - sl) if side == PositionSide.LONG else (sl - entry)
        target_dist = (tp - entry) if side == PositionSide.LONG else (entry - tp)
        if stop_dist <= 0 or target_dist <= 0:
            rejections.append("Invalid stop-loss or take-profit direction relative to entry price.")
            return self._reject(signal, rejections, side=side)

        rr = target_dist / stop_dist
        if rr < self.rules.per_trade.min_risk_reward_ratio:
            rejections.append(
                f"Risk/reward ratio {rr:.2f} below minimum {self.rules.per_trade.min_risk_reward_ratio:.2f}."
            )

        # 5. Perpetual Futures Crowded-Trade Funding Rate Filter (0.08% per 8h cap)
        max_adverse_funding = self.rules.per_trade.max_adverse_funding_rate_8h
        if market_price.funding_rate_8h is not None:
            fr = market_price.funding_rate_8h
            if side == PositionSide.LONG and fr > max_adverse_funding:
                rejections.append(
                    f"Crowded LONG blocked: 8h funding rate +{fr * 100:.4f}% exceeds +{max_adverse_funding * 100:.2f}% cap."
                )
            elif side == PositionSide.SHORT and fr < -max_adverse_funding:
                rejections.append(
                    f"Crowded SHORT blocked: 8h funding rate {fr * 100:.4f}% exceeds -{max_adverse_funding * 100:.2f}% cap."
                )

        if rejections:
            return self._reject(signal, rejections, side=side)

        # 6. Isolated Leverage Clamping & Liquidation Safety Buffer Check
        exchange_max_lev = trade_rules.max_leverage if trade_rules is not None else self.rules.capital.max_leverage
        approved_lev = max(1.0, min(signal.requested_leverage, self.rules.capital.max_leverage, exchange_max_lev))
        mmr = (
            trade_rules.maintenance_margin_rate
            if trade_rules is not None
            else self.config.portfolio.maintenance_margin_rate
        )
        liq_price = compute_isolated_liquidation_price(entry, side, approved_lev, mmr)

        if not self._is_sl_safe_from_liq(side, sl, liq_price):
            # Step down to 1x isolated if 2x puts SL too close to liquidation
            approved_lev = 1.0
            liq_price = compute_isolated_liquidation_price(entry, side, approved_lev, mmr)
            if not self._is_sl_safe_from_liq(side, sl, liq_price):
                rejections.append(
                    f"Stop-loss ${sl:.4f} violates liquidation safety buffer relative to isolated liquidation ${liq_price:.4f}."
                )
                return self._reject(signal, rejections, side=side)

        # 7. Percentage Risk-Based Position Sizing (0.5%-1.0% Equity)
        equity = snapshot.total_equity_usdt
        available = snapshot.available_balance_usdt
        if equity <= 0 or available <= 0:
            return self._reject(signal, ["Insufficient virtual USDT wallet balance."], side=side)

        min_r = self.rules.per_trade.min_risk_pct
        max_r = self.rules.per_trade.max_risk_pct
        conf_scale = max(0.0, min(1.0, (signal.confidence - 0.50) / 0.35))
        risk_pct = min_r + (max_r - min_r) * conf_scale
        risk_budget_usdt = equity * risk_pct

        fee_rate = trade_rules.taker_fee_pct if trade_rules is not None else self.config.portfolio.default_taker_fee_pct
        slip_bps = (
            max(self.config.portfolio.default_slippage_bps, estimated_spread_bps * 0.5)
            if estimated_spread_bps is not None
            else self.config.portfolio.default_slippage_bps
        )
        slip_rate = slip_bps / 10_000.0
        stop_dist_pct = stop_dist / entry
        round_trip_cost_pct = 2.0 * (fee_rate + slip_rate)

        notional_by_risk = risk_budget_usdt / (stop_dist_pct + round_trip_cost_pct)
        max_margin_allowed = min(
            equity * self.rules.per_trade.max_margin_pct_of_equity,
            available * 0.98,
        )
        max_notional_by_margin = max_margin_allowed * approved_lev
        raw_notional = min(notional_by_risk, max_notional_by_margin)

        # Floor quantity cleanly to exchange step size
        step_size = trade_rules.step_size if trade_rules is not None else 0.0001
        raw_qty = raw_notional / entry
        qty = math.floor(raw_qty / step_size) * step_size
        qty = round(qty, trade_rules.base_precision if trade_rules is not None else 6)
        final_notional = qty * entry
        required_margin = final_notional / approved_lev
        est_round_trip_fees = final_notional * 2.0 * fee_rate
        est_round_trip_slip = final_notional * 2.0 * slip_rate
        est_total_risk = (final_notional * stop_dist_pct) + est_round_trip_fees + est_round_trip_slip

        min_notional = max(
            self.rules.per_trade.default_exchange_min_notional_usdt,
            trade_rules.min_notional_usdt if trade_rules is not None else 0.0,
        )
        min_qty = trade_rules.min_qty if trade_rules is not None else 0.0001

        if qty < min_qty or final_notional < min_notional:
            rejections.append(
                f"Risk-sized notional ${final_notional:.2f} USDT (qty={qty}) is below minimum order size "
                f"${min_notional:.2f} USDT (stop distance {stop_dist_pct * 100:.2f}% too wide for ${risk_budget_usdt:.2f} risk budget)."
            )
        entry_fee_only = final_notional * fee_rate
        if required_margin + entry_fee_only > available:
            rejections.append(
                f"Required margin + fee (${required_margin + entry_fee_only:.2f} USDT) exceeds available balance (${available:.2f} USDT)."
            )

        if rejections:
            return self._reject(signal, rejections, side=side)

        assessment = RiskAssessment(
            approved=True,
            signal_id=signal.signal_id,
            symbol=signal.symbol.upper(),
            strategy_name=signal.strategy_name,
            position_side=side,
            approved_leverage=round(approved_lev, 2),
            recommended_quantity=qty,
            recommended_notional_usdt=round(final_notional, 4),
            required_margin_usdt=round(required_margin, 4),
            estimated_liquidation_price=round(liq_price, 6),
            estimated_risk_usdt=round(est_total_risk, 4),
            estimated_fees_usdt=round(est_round_trip_fees, 4),
            estimated_slippage_usdt=round(est_round_trip_slip, 4),
            kill_switch_triggered=False,
            rejection_reasons=[],
        )
        self.record_decision(
            run_id=signal.run_id,
            symbol=signal.symbol,
            decision="RISK_APPROVED",
            confidence=signal.confidence,
            reasoning=(
                f"Approved {side.value} {signal.symbol} @ {approved_lev:.1f}x isolated | qty={qty} "
                f"notional=${final_notional:.2f} margin=${required_margin:.2f} est_risk=${est_total_risk:.2f} "
                f"liq=${liq_price:.4f}."
            ),
            evidence=assessment.model_dump(mode="json"),
        )
        return assessment

    def _is_sl_safe_from_liq(self, side: PositionSide, stop_loss: float, liq_price: float) -> bool:
        buf = self.rules.per_trade.liquidation_safety_buffer_pct
        if side == PositionSide.LONG:
            return stop_loss > liq_price * (1.0 + buf)
        return stop_loss < liq_price * (1.0 - buf)

    def _reject(
        self,
        signal: TradingSignal,
        reasons: list[str],
        side: PositionSide | None = None,
        kill_switch_triggered: bool = False,
    ) -> RiskAssessment:
        assessment = RiskAssessment(
            approved=False,
            signal_id=signal.signal_id,
            symbol=signal.symbol.upper(),
            strategy_name=signal.strategy_name,
            position_side=side,
            kill_switch_triggered=kill_switch_triggered,
            rejection_reasons=reasons,
        )
        self.record_decision(
            run_id=signal.run_id,
            symbol=signal.symbol,
            decision="RISK_REJECTED",
            confidence=1.0,
            reasoning="; ".join(reasons),
            evidence={"signal_id": signal.signal_id, "kill_switch": kill_switch_triggered},
        )
        self.logger.info("Risk rejected %s (%s): %s", signal.symbol, signal.strategy_name, "; ".join(reasons))
        return assessment
