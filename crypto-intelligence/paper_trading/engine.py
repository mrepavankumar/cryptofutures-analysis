"""Internal Virtual USDT Perpetual Futures Paper Trading Engine.

SAFETY GUARANTEE:
  - 100% simulated internal execution using real market prices.
  - NEVER touches live exchange order placement APIs.
  - Supports Market & Limit orders, Long & Short isolated-margin positions (<= 2x),
    SL/TP/Liquidation monitoring, 8-hour funding settlements, fees, slippage, and
    strict idempotency preventing duplicate orders.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from backtesting.engine import compute_isolated_liquidation_price
from core.config_loader import PlatformConfig
from core.data_providers.base import OrderBookSnapshot
from core.models import (
    Candle,
    ClosedTrade,
    MarketPrice,
    OpenPosition,
    OrderSide,
    OrderType,
    PendingOrder,
    PortfolioSnapshot,
    PositionSide,
    RiskAssessment,
    SymbolTradeRules,
    TradeExecutionLog,
    TradeStatus,
    TradingSignal,
)
from database.repositories import TradingRepository
from paper_trading.idempotency import make_client_order_id
from paper_trading.order_book_sim import simulate_market_fill

logger = logging.getLogger("crypto_intelligence.paper_engine")


@dataclass
class ExecutionOutcome:
    """Result returned after submitting an approved signal to the paper-trading engine."""

    executed: bool
    status: str  # FILLED | PENDING | DUPLICATE_BLOCKED | REJECTED
    message: str
    position: OpenPosition | None = None
    pending_order: PendingOrder | None = None
    closed_trade: ClosedTrade | None = None
    snapshot: PortfolioSnapshot | None = None


@dataclass
class MarketUpdateSummary:
    """Summary of fills, exits, funding applied, and equity after a market-price tick/bar."""

    filled_limit_orders: list[OpenPosition] = field(default_factory=list)
    expired_limit_orders: list[PendingOrder] = field(default_factory=list)
    closed_trades: list[ClosedTrade] = field(default_factory=list)
    funding_applied_usdt: float = 0.0
    snapshot: PortfolioSnapshot | None = None


class PaperTradingEngine:
    """Stateful SQLite-backed USDT Perpetual Futures virtual paper trading engine."""

    def __init__(self, config: PlatformConfig, repo: TradingRepository) -> None:
        if config.app.trading_mode != "PAPER_ONLY" or config.app.live_trading_enabled:
            raise RuntimeError("Safety violation: PaperTradingEngine requires PAPER_ONLY mode.")
        self.config = config
        self.repo = repo

    # -----------------------------------------------------------------------
    # Wallet State & Peak Drawdown Computation
    # -----------------------------------------------------------------------

    def get_current_snapshot(self) -> PortfolioSnapshot:
        """Return latest portfolio snapshot, initializing a $100 USDT wallet if DB is fresh."""
        latest = self.repo.get_latest_portfolio_snapshot()
        if latest is not None:
            return latest
        starting = self.config.portfolio.starting_capital_usdt
        init_snap = PortfolioSnapshot(
            snapshot_id=f"init-{uuid.uuid4().hex[:12]}",
            starting_capital_usdt=starting,
            available_balance_usdt=starting,
            margin_locked_usdt=0.0,
            total_equity_usdt=starting,
            realized_pnl_usdt=0.0,
            unrealized_pnl_usdt=0.0,
            cumulative_funding_usdt=0.0,
            drawdown_pct=0.0,
            open_positions_count=0,
            kill_switch_active=False,
        )
        self.repo.save_portfolio_snapshot(init_snap)
        return init_snap

    def _record_snapshot(
        self,
        available_balance_usdt: float,
        now: datetime | None = None,
    ) -> PortfolioSnapshot:
        open_positions = self.repo.list_open_positions()
        pending_orders = self.repo.list_pending_orders()
        closed_trades = self.repo.list_closed_trades()
        ks_active, ks_reason = self.repo.is_kill_switch_active()

        starting = self.config.portfolio.starting_capital_usdt
        margin_locked = sum(p.margin_used_usdt for p in open_positions) + sum(
            o.reserved_margin_usdt for o in pending_orders
        )
        unrealized = sum(p.unrealized_pnl_usdt for p in open_positions)
        realized = sum(t.net_pnl_usdt for t in closed_trades)
        cum_funding = sum(t.funding_pnl_usdt for t in closed_trades) + sum(
            p.accrued_funding_usdt for p in open_positions
        )

        # Isolated positions cannot drop total equity below available + remaining margin
        effective_pos_equity = sum(max(0.0, p.margin_used_usdt + p.unrealized_pnl_usdt) for p in open_positions)
        pending_margin = sum(o.reserved_margin_usdt for o in pending_orders)
        total_equity = max(0.0, available_balance_usdt + effective_pos_equity + pending_margin)

        # Track historical peak equity for drawdown calculation
        history = self.repo.list_portfolio_snapshots(limit=1000)
        peak_equity = max([starting, total_equity, *(s.total_equity_usdt for s in history)])
        dd_pct = ((peak_equity - total_equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0

        snap = PortfolioSnapshot(
            snapshot_id=f"snap-{uuid.uuid4().hex[:14]}",
            timestamp=now or datetime.now(UTC),
            starting_capital_usdt=starting,
            available_balance_usdt=round(max(0.0, available_balance_usdt), 4),
            margin_locked_usdt=round(margin_locked, 4),
            total_equity_usdt=round(total_equity, 4),
            realized_pnl_usdt=round(realized, 4),
            unrealized_pnl_usdt=round(unrealized, 4),
            cumulative_funding_usdt=round(cum_funding, 4),
            drawdown_pct=round(max(0.0, dd_pct), 4),
            open_positions_count=len(open_positions),
            kill_switch_active=ks_active,
            kill_switch_reason=ks_reason,
        )
        self.repo.save_portfolio_snapshot(snap)
        return snap

    # -----------------------------------------------------------------------
    # Opening Orders (Market & Limit Simulation)
    # -----------------------------------------------------------------------

    def execute_approved_entry(
        self,
        signal: TradingSignal,
        risk: RiskAssessment,
        market_price: MarketPrice,
        order_book: OrderBookSnapshot | None = None,
        trade_rules: SymbolTradeRules | None = None,
        limit_expiry_hours: int = 8,
        now: datetime | None = None,
    ) -> ExecutionOutcome:
        """Simulate opening a LONG or SHORT isolated-margin futures position from an approved signal."""
        ts = now or datetime.now(UTC)

        # 1. Hard safety check: require RiskAssessment approval
        if not risk.approved or risk.position_side is None or risk.recommended_quantity <= 0:
            reason = "; ".join(risk.rejection_reasons) if risk.rejection_reasons else "Risk approval required."
            return ExecutionOutcome(executed=False, status="REJECTED", message=reason)

        # 2. Idempotency guard: prevent duplicate execution of identical signal_hash
        if self.repo.has_executed_signal_hash(signal.signal_hash):
            dup_log = TradeExecutionLog(
                log_id=f"log-{uuid.uuid4().hex[:12]}",
                client_order_id=f"dup-{uuid.uuid4().hex[:12]}",
                signal_hash=signal.signal_hash,
                symbol=signal.symbol.upper(),
                strategy_name=signal.strategy_name,
                order_type=signal.order_type,
                side=OrderSide.BUY if risk.position_side == PositionSide.LONG else OrderSide.SELL,
                position_side=risk.position_side,
                requested_price=signal.entry_price or market_price.last_price,
                quantity=risk.recommended_quantity,
                leverage=risk.approved_leverage,
                status="DUPLICATE_BLOCKED",
                rejection_reason="Duplicate signal_hash already executed or pending.",
                executed_at=ts,
            )
            self.repo.log_execution(dup_log)
            return ExecutionOutcome(
                executed=False,
                status="DUPLICATE_BLOCKED",
                message=f"Duplicate order prevented for signal_hash={signal.signal_hash}.",
            )

        snap = self.get_current_snapshot()
        side = risk.position_side
        order_side = OrderSide.BUY if side == PositionSide.LONG else OrderSide.SELL
        client_order_id = make_client_order_id(signal.signal_hash, "ENTRY")
        qty = risk.recommended_quantity
        lev = risk.approved_leverage
        mmr = (
            trade_rules.maintenance_margin_rate
            if trade_rules is not None
            else self.config.portfolio.maintenance_margin_rate
        )
        assert signal.stop_loss is not None and signal.target_price is not None

        # 3. Limit Order Path (resting order until price touches limit_price)
        if signal.order_type == OrderType.LIMIT and signal.entry_price is not None:
            limit_p = signal.entry_price
            notional = qty * limit_p
            reserved_margin = notional / lev
            if reserved_margin > snap.available_balance_usdt:
                return ExecutionOutcome(
                    executed=False,
                    status="REJECTED",
                    message="Insufficient available balance to reserve limit-order margin.",
                )

            pending = PendingOrder(
                order_id=f"ord-{uuid.uuid4().hex[:12]}",
                client_order_id=client_order_id,
                signal_hash=signal.signal_hash,
                symbol=signal.symbol.upper(),
                strategy_name=signal.strategy_name,
                position_side=side,
                order_type=OrderType.LIMIT,
                limit_price=round(limit_p, 6),
                quantity=qty,
                leverage=lev,
                reserved_margin_usdt=round(reserved_margin, 4),
                stop_loss=round(signal.stop_loss, 6),
                target_price=round(signal.target_price, 6),
                entry_reasoning=signal.reasoning,
                status="PENDING",
                created_at=ts,
                expires_at=ts + timedelta(hours=limit_expiry_hours),
            )
            self.repo.save_pending_order(pending)
            self.repo.log_execution(
                TradeExecutionLog(
                    log_id=f"log-{uuid.uuid4().hex[:12]}",
                    client_order_id=client_order_id,
                    signal_hash=signal.signal_hash,
                    symbol=pending.symbol,
                    strategy_name=pending.strategy_name,
                    order_type=OrderType.LIMIT,
                    side=order_side,
                    position_side=side,
                    requested_price=limit_p,
                    quantity=qty,
                    leverage=lev,
                    status="PENDING",
                    executed_at=ts,
                )
            )
            new_snap = self._record_snapshot(snap.available_balance_usdt - reserved_margin, now=ts)
            return ExecutionOutcome(
                executed=True,
                status="PENDING",
                message=f"Simulated LIMIT {side.value} order placed on {pending.symbol} @ ${limit_p:.4f}.",
                pending_order=pending,
                snapshot=new_snap,
            )

        # 4. Market Order Path (immediate fill against order book / spread + taker fee)
        fill = simulate_market_fill(
            side=order_side,
            quantity=qty,
            market_price=market_price,
            order_book=order_book,
            default_slippage_bps=self.config.portfolio.default_slippage_bps,
        )
        fee_rate = trade_rules.taker_fee_pct if trade_rules is not None else self.config.portfolio.default_taker_fee_pct
        notional = qty * fill.executed_price
        margin = notional / lev
        entry_fee = notional * fee_rate
        total_debit = margin + entry_fee

        if total_debit > snap.available_balance_usdt + 1e-9:
            return ExecutionOutcome(
                executed=False,
                status="REJECTED",
                message=f"Insufficient balance (${snap.available_balance_usdt:.2f}) for margin+fee (${total_debit:.2f}).",
            )

        liq_price = compute_isolated_liquidation_price(fill.executed_price, side, lev, mmr)
        trade_id = f"pt-{uuid.uuid4().hex[:12]}"
        position = OpenPosition(
            position_id=f"pos-{uuid.uuid4().hex[:12]}",
            trade_id=trade_id,
            symbol=signal.symbol.upper(),
            strategy_name=signal.strategy_name,
            position_side=side,
            margin_mode="ISOLATED",
            leverage=lev,
            entry_timestamp=ts,
            entry_price=fill.executed_price,
            quantity=qty,
            notional_usdt=round(notional, 4),
            margin_used_usdt=round(margin, 4),
            liquidation_price=round(liq_price, 6),
            stop_loss=round(signal.stop_loss, 6),
            target_price=round(signal.target_price, 6),
            current_price=fill.executed_price,
            unrealized_pnl_usdt=0.0,
            entry_fees_usdt=round(entry_fee, 6),
            entry_slippage_usdt=round(fill.slippage_usdt, 6),
            accrued_funding_usdt=0.0,
            last_funding_applied_at=ts,
            entry_reasoning=signal.reasoning,
            status=TradeStatus.OPEN,
        )
        self.repo.upsert_open_position(position)
        self.repo.log_execution(
            TradeExecutionLog(
                log_id=f"log-{uuid.uuid4().hex[:12]}",
                client_order_id=client_order_id,
                signal_hash=signal.signal_hash,
                trade_id=trade_id,
                symbol=position.symbol,
                strategy_name=position.strategy_name,
                order_type=OrderType.MARKET,
                side=order_side,
                position_side=side,
                requested_price=signal.entry_price or market_price.last_price,
                executed_price=fill.executed_price,
                quantity=qty,
                leverage=lev,
                fee_usdt=round(entry_fee, 6),
                slippage_usdt=round(fill.slippage_usdt, 6),
                status="FILLED",
                executed_at=ts,
            )
        )
        new_snap = self._record_snapshot(snap.available_balance_usdt - total_debit, now=ts)
        logger.info(
            "Paper FILL %s %s | qty=%.6f @ $%.4f | lev=%.1fx | margin=$%.2f | fee=$%.4f | slip=$%.4f",
            side.value,
            position.symbol,
            qty,
            fill.executed_price,
            lev,
            margin,
            entry_fee,
            fill.slippage_usdt,
        )
        return ExecutionOutcome(
            executed=True,
            status="FILLED",
            message=f"Simulated MARKET {side.value} filled on {position.symbol} @ ${fill.executed_price:.4f}.",
            position=position,
            snapshot=new_snap,
        )

    # -----------------------------------------------------------------------
    # Market-Price Updates: Limit Fills, 8h Funding, SL/TP/Liquidation Exits
    # -----------------------------------------------------------------------

    def process_market_update(
        self,
        tickers: dict[str, MarketPrice],
        latest_candles: dict[str, Candle] | None = None,
        order_books: dict[str, OrderBookSnapshot] | None = None,
        trade_rules_map: dict[str, SymbolTradeRules] | None = None,
        now: datetime | None = None,
    ) -> MarketUpdateSummary:
        """Process resting limit orders, apply 8h funding, mark-to-market, and trigger SL/TP/Liquidation."""
        ts = now or datetime.now(UTC)
        snap = self.get_current_snapshot()
        available = snap.available_balance_usdt
        summary = MarketUpdateSummary()

        # 1. Evaluate Pending Limit Orders (expiry or fill at limit price with maker fee)
        for order in self.repo.list_pending_orders():
            if order.expires_at is not None and ts >= order.expires_at:
                self.repo.update_pending_order_status(order.order_id, "EXPIRED")
                available += order.reserved_margin_usdt
                summary.expired_limit_orders.append(order)
                continue

            ticker = tickers.get(order.symbol.upper())
            candle = (latest_candles or {}).get(order.symbol.upper())
            if ticker is None and candle is None:
                continue

            low_touch = min(
                [p for p in (ticker.last_price if ticker else None, candle.low if candle else None) if p is not None]
            )
            high_touch = max(
                [p for p in (ticker.last_price if ticker else None, candle.high if candle else None) if p is not None]
            )
            touched = (
                (low_touch <= order.limit_price)
                if order.position_side == PositionSide.LONG
                else (high_touch >= order.limit_price)
            )
            if not touched:
                continue

            # Fill limit order at exact limit price with maker fee & zero slippage
            rules = (trade_rules_map or {}).get(order.symbol.upper())
            maker_rate = rules.maker_fee_pct if rules else self.config.portfolio.default_maker_fee_pct
            mmr = rules.maintenance_margin_rate if rules else self.config.portfolio.maintenance_margin_rate
            notional = order.quantity * order.limit_price
            maker_fee = notional * maker_rate
            available = max(0.0, available - maker_fee)

            liq_price = compute_isolated_liquidation_price(order.limit_price, order.position_side, order.leverage, mmr)
            cur_p = ticker.last_price if ticker else (candle.close if candle else order.limit_price)
            unr = _compute_unrealized_pnl(order.position_side, order.limit_price, cur_p, order.quantity)

            pos = OpenPosition(
                position_id=f"pos-{uuid.uuid4().hex[:12]}",
                trade_id=f"pt-{uuid.uuid4().hex[:12]}",
                symbol=order.symbol,
                strategy_name=order.strategy_name,
                position_side=order.position_side,
                margin_mode="ISOLATED",
                leverage=order.leverage,
                entry_timestamp=ts,
                entry_price=order.limit_price,
                quantity=order.quantity,
                notional_usdt=round(notional, 4),
                margin_used_usdt=order.reserved_margin_usdt,
                liquidation_price=round(liq_price, 6),
                stop_loss=order.stop_loss,
                target_price=order.target_price,
                current_price=cur_p,
                unrealized_pnl_usdt=round(unr, 4),
                entry_fees_usdt=round(maker_fee, 6),
                entry_slippage_usdt=0.0,
                accrued_funding_usdt=0.0,
                last_funding_applied_at=ts,
                entry_reasoning=order.entry_reasoning,
                status=TradeStatus.OPEN,
            )
            self.repo.update_pending_order_status(order.order_id, "FILLED")
            self.repo.upsert_open_position(pos)
            self.repo.log_execution(
                TradeExecutionLog(
                    log_id=f"log-{uuid.uuid4().hex[:12]}",
                    client_order_id=f"fill-{order.client_order_id}",
                    signal_hash=order.signal_hash,
                    trade_id=pos.trade_id,
                    symbol=pos.symbol,
                    strategy_name=pos.strategy_name,
                    order_type=OrderType.LIMIT,
                    side=OrderSide.BUY if pos.position_side == PositionSide.LONG else OrderSide.SELL,
                    position_side=pos.position_side,
                    requested_price=order.limit_price,
                    executed_price=order.limit_price,
                    quantity=order.quantity,
                    leverage=order.leverage,
                    fee_usdt=round(maker_fee, 6),
                    slippage_usdt=0.0,
                    status="FILLED",
                    executed_at=ts,
                )
            )
            summary.filled_limit_orders.append(pos)

        # 2. Evaluate Open Positions: Funding -> Liquidation -> Stop-Loss -> Take-Profit -> MTM
        for pos in self.repo.list_open_positions():
            ticker = tickers.get(pos.symbol.upper())
            candle = (latest_candles or {}).get(pos.symbol.upper())
            if ticker is None and candle is None:
                continue

            mark_p = (
                ticker.mark_price or ticker.last_price
                if ticker is not None
                else (candle.close if candle is not None else pos.current_price)
            )
            # Apply proportional 8h funding settlement
            last_fund_ts = pos.last_funding_applied_at or pos.entry_timestamp
            elapsed_hours = max(0.0, (ts - last_fund_ts).total_seconds() / 3600.0)
            funding_periods = elapsed_hours / float(self.config.portfolio.funding_interval_hours)
            if funding_periods > 0:
                fr = (
                    ticker.funding_rate_8h
                    if ticker is not None and ticker.funding_rate_8h is not None
                    else self.config.portfolio.default_funding_rate_8h
                )
                direction_sign = -1.0 if pos.position_side == PositionSide.LONG else 1.0
                funding_delta = direction_sign * (pos.quantity * mark_p) * fr * funding_periods
                pos.accrued_funding_usdt = round(pos.accrued_funding_usdt + funding_delta, 6)
                pos.last_funding_applied_at = ts
                available += funding_delta
                summary.funding_applied_usdt = round(summary.funding_applied_usdt + funding_delta, 6)

            # Worst-case intra-bar / mark-price bounds
            low_p = min([p for p in (mark_p, candle.low if candle else None) if p is not None])
            high_p = max([p for p in (mark_p, candle.high if candle else None) if p is not None])
            is_long = pos.position_side == PositionSide.LONG

            hit_liq = (low_p <= pos.liquidation_price) if is_long else (high_p >= pos.liquidation_price)
            hit_sl = (low_p <= pos.stop_loss) if is_long else (high_p >= pos.stop_loss)
            hit_tp = (high_p >= pos.target_price) if is_long else (low_p <= pos.target_price)

            rules = (trade_rules_map or {}).get(pos.symbol.upper())
            fee_rate = rules.taker_fee_pct if rules else self.config.portfolio.default_taker_fee_pct
            slip_rate = self.config.portfolio.default_slippage_bps / 10_000.0

            if hit_liq:
                exec_exit = pos.liquidation_price * (1.0 - slip_rate if is_long else 1.0 + slip_rate)
                closed, _ = self._finalize_close(
                    pos=pos,
                    raw_exit_ref=pos.liquidation_price,
                    exit_fill=exec_exit,
                    exit_fee_rate=fee_rate,
                    order_type=OrderType.LIQUIDATION,
                    status=TradeStatus.CLOSED_LIQUIDATION,
                    exit_reason=f"Isolated liquidation triggered at ${pos.liquidation_price:.4f}.",
                    ts=ts,
                )
                summary.closed_trades.append(closed)
            elif hit_sl:
                exec_exit = pos.stop_loss * (1.0 - slip_rate if is_long else 1.0 + slip_rate)
                closed, release = self._finalize_close(
                    pos=pos,
                    raw_exit_ref=pos.stop_loss,
                    exit_fill=exec_exit,
                    exit_fee_rate=fee_rate,
                    order_type=OrderType.STOP_LOSS,
                    status=TradeStatus.CLOSED_SL,
                    exit_reason=f"Stop-loss triggered at ${pos.stop_loss:.4f} (mark/low-high touched).",
                    ts=ts,
                )
                available += release
                summary.closed_trades.append(closed)
            elif hit_tp:
                exec_exit = pos.target_price * (1.0 - slip_rate if is_long else 1.0 + slip_rate)
                closed, release = self._finalize_close(
                    pos=pos,
                    raw_exit_ref=pos.target_price,
                    exit_fill=exec_exit,
                    exit_fee_rate=fee_rate,
                    order_type=OrderType.TAKE_PROFIT,
                    status=TradeStatus.CLOSED_TP,
                    exit_reason=f"Take-profit target hit at ${pos.target_price:.4f}.",
                    ts=ts,
                )
                available += release
                summary.closed_trades.append(closed)
            else:
                pos.current_price = mark_p
                pos.unrealized_pnl_usdt = round(
                    _compute_unrealized_pnl(pos.position_side, pos.entry_price, mark_p, pos.quantity),
                    4,
                )
                self.repo.upsert_open_position(pos)

        summary.snapshot = self._record_snapshot(available, now=ts)
        return summary

    def close_position_at_market(
        self,
        symbol: str,
        market_price: MarketPrice,
        exit_reasoning: str,
        order_book: OrderBookSnapshot | None = None,
        trade_rules: SymbolTradeRules | None = None,
        status: TradeStatus = TradeStatus.CLOSED_SIGNAL,
        now: datetime | None = None,
    ) -> ExecutionOutcome:
        """Close an active position at simulated live market price (e.g. strategy exit or manual close)."""
        ts = now or datetime.now(UTC)
        pos = self.repo.get_open_position_by_symbol(symbol)
        if pos is None:
            return ExecutionOutcome(
                executed=False,
                status="REJECTED",
                message=f"No open paper position found on {symbol.upper()}.",
            )

        snap = self.get_current_snapshot()
        close_order_side = OrderSide.SELL if pos.position_side == PositionSide.LONG else OrderSide.BUY
        fill = simulate_market_fill(
            side=close_order_side,
            quantity=pos.quantity,
            market_price=market_price,
            order_book=order_book,
            default_slippage_bps=self.config.portfolio.default_slippage_bps,
        )
        fee_rate = trade_rules.taker_fee_pct if trade_rules else self.config.portfolio.default_taker_fee_pct
        closed, release = self._finalize_close(
            pos=pos,
            raw_exit_ref=fill.reference_price,
            exit_fill=fill.executed_price,
            exit_fee_rate=fee_rate,
            order_type=OrderType.MARKET,
            status=status,
            exit_reason=exit_reasoning,
            ts=ts,
        )
        new_snap = self._record_snapshot(snap.available_balance_usdt + release, now=ts)
        return ExecutionOutcome(
            executed=True,
            status="FILLED",
            message=f"Closed {pos.position_side.value} {pos.symbol} @ ${fill.executed_price:.4f} (net ${closed.net_pnl_usdt:+.4f} USDT).",
            closed_trade=closed,
            snapshot=new_snap,
        )

    def _finalize_close(
        self,
        pos: OpenPosition,
        raw_exit_ref: float,
        exit_fill: float,
        exit_fee_rate: float,
        order_type: OrderType,
        status: TradeStatus,
        exit_reason: str,
        ts: datetime,
    ) -> tuple[ClosedTrade, float]:
        is_long = pos.position_side == PositionSide.LONG
        gross_pnl = (
            (raw_exit_ref - pos.entry_price) * pos.quantity
            if is_long
            else (pos.entry_price - raw_exit_ref) * pos.quantity
        )
        price_pnl_after_slip = (
            (exit_fill - pos.entry_price) * pos.quantity if is_long else (pos.entry_price - exit_fill) * pos.quantity
        )
        exit_notional = pos.quantity * exit_fill
        exit_fee = exit_notional * exit_fee_rate
        exit_slip = pos.quantity * abs(raw_exit_ref - exit_fill)
        total_fees = pos.entry_fees_usdt + exit_fee
        total_slippage = pos.entry_slippage_usdt + exit_slip
        net_pnl = price_pnl_after_slip - total_fees + pos.accrued_funding_usdt

        margin_release = (
            0.0
            if status == TradeStatus.CLOSED_LIQUIDATION
            else max(0.0, pos.margin_used_usdt + price_pnl_after_slip - exit_fee)
        )
        rom_pct = (net_pnl / pos.margin_used_usdt) * 100.0 if pos.margin_used_usdt > 0 else 0.0

        closed = ClosedTrade(
            trade_id=pos.trade_id,
            symbol=pos.symbol,
            strategy_name=pos.strategy_name,
            position_side=pos.position_side,
            leverage=pos.leverage,
            entry_timestamp=pos.entry_timestamp,
            entry_price=pos.entry_price,
            quantity=pos.quantity,
            notional_usdt=pos.notional_usdt,
            margin_used_usdt=pos.margin_used_usdt,
            stop_loss=pos.stop_loss,
            target_price=pos.target_price,
            exit_timestamp=ts,
            exit_price=round(exit_fill, 6),
            gross_pnl_usdt=round(gross_pnl, 4),
            fees_usdt=round(total_fees, 4),
            slippage_usdt=round(total_slippage, 4),
            funding_pnl_usdt=round(pos.accrued_funding_usdt, 4),
            net_pnl_usdt=round(net_pnl, 4),
            return_on_margin_pct=round(rom_pct, 2),
            trade_status=status,
            entry_reasoning=pos.entry_reasoning,
            exit_reasoning=exit_reason,
        )
        self.repo.close_position_atomically(pos.position_id, closed)
        self.repo.log_execution(
            TradeExecutionLog(
                log_id=f"log-{uuid.uuid4().hex[:12]}",
                client_order_id=f"exit-{pos.trade_id}-{uuid.uuid4().hex[:6]}",
                signal_hash=f"exit-{pos.trade_id}",
                trade_id=pos.trade_id,
                symbol=pos.symbol,
                strategy_name=pos.strategy_name,
                order_type=order_type,
                side=OrderSide.SELL if is_long else OrderSide.BUY,
                position_side=pos.position_side,
                requested_price=raw_exit_ref,
                executed_price=round(exit_fill, 6),
                quantity=pos.quantity,
                leverage=pos.leverage,
                fee_usdt=round(exit_fee, 6),
                slippage_usdt=round(exit_slip, 6),
                status="FILLED",
                executed_at=ts,
            )
        )
        return closed, margin_release


def _compute_unrealized_pnl(side: PositionSide, entry: float, current: float, qty: float) -> float:
    return (current - entry) * qty if side == PositionSide.LONG else (entry - current) * qty
