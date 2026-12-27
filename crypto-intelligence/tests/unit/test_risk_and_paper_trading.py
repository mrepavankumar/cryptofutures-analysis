"""Phase 4 unit & integration tests for Agent 6 (RiskManagementAgent + Kill Switch) and Agent 7 (PaperTradingEngine)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agents.paper_execution import PaperTradingExecutionAgent
from agents.risk_management import RiskManagementAgent
from core.config_loader import load_config
from core.data_providers.base import OrderBookLevel, OrderBookSnapshot
from core.models import (
    Candle,
    ClosedTrade,
    MarketPrice,
    OrderType,
    PositionSide,
    SignalAction,
    SignalClass,
    SymbolTradeRules,
    TradeStatus,
    TradingSignal,
)
from database.connection import DatabaseManager
from database.repositories import TradingRepository
from paper_trading.idempotency import compute_signal_hash


def _setup_phase4(tmp_path: Path) -> tuple[RiskManagementAgent, PaperTradingExecutionAgent, TradingRepository]:
    cfg = load_config()
    db = DatabaseManager(tmp_path / "phase4_paper.db")
    db.initialize()
    repo = TradingRepository(db)
    risk = RiskManagementAgent(cfg, repo)
    exec_agent = PaperTradingExecutionAgent(cfg, repo, risk_agent=risk)
    return risk, exec_agent, repo


def _ticker(symbol: str, price: float, funding: float = 0.0001, ts: datetime | None = None) -> MarketPrice:
    now = ts or datetime.now(UTC)
    return MarketPrice(
        symbol=symbol,
        exchange="EXCHANGE_2",
        source="coinswitch_futures",
        last_price=price,
        mark_price=price,
        bid_price=price * 0.9998,
        ask_price=price * 1.0002,
        quote_volume_24h_usdt=150_000_000.0,
        funding_rate_8h=funding,
        data_timestamp=now,
    )


def _signal(
    symbol: str = "ETHUSDT",
    action: SignalAction = SignalAction.LONG,
    entry: float = 3000.0,
    sl: float = 2910.0,
    tp: float = 3180.0,
    strategy: str = "ema_trend_following",
    signal_class: SignalClass = SignalClass.EXECUTABLE_PAPER_SIGNAL,
    order_type: OrderType = OrderType.MARKET,
    leverage: float = 1.5,
    confidence: float = 0.80,
    bar_ts: datetime | None = None,
) -> TradingSignal:
    ts = bar_ts or datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
    s_hash = compute_signal_hash(symbol, strategy, "4h", action, ts)
    rr = abs(tp - entry) / abs(entry - sl) if abs(entry - sl) > 0 else 0.0
    return TradingSignal(
        signal_id=f"sig-{s_hash[:10]}",
        signal_hash=s_hash,
        run_id="run-phase4",
        symbol=symbol,
        strategy_name=strategy,
        timeframe="4h",
        signal_class=signal_class,
        action=action,
        entry_price=entry,
        stop_loss=sl,
        target_price=tp,
        risk_reward=round(rr, 2),
        requested_leverage=leverage,
        order_type=order_type,
        confidence=confidence,
        indicators_used=["EMA_ALIGNED", "MACD_EXPANDING", "VOLUME_CONFIRMED"],
        reasoning=f"Multi-factor {action.value} setup on {symbol}.",
        created_at=ts,
    )


def test_risk_agent_sizes_within_100_usdt_limits_and_enforces_rules(tmp_path: Path) -> None:
    risk, exec_agent, _ = _setup_phase4(tmp_path)
    snap = exec_agent.engine.get_current_snapshot()
    assert snap.starting_capital_usdt == 100.0
    assert snap.total_equity_usdt == 100.0

    # 1. Valid LONG signal approved with isolated leverage <= 2x, risk <= 1% ($1.00), margin <= $45
    sig = _signal("ETHUSDT", SignalAction.LONG, 3000.0, 2910.0, 3180.0, leverage=2.0)
    res = risk.assess_signal(sig, _ticker("ETHUSDT", 3000.0), snap)
    assert res.approved is True
    assert res.approved_leverage == 2.0
    assert res.estimated_risk_usdt <= 1.05
    assert res.required_margin_usdt <= 45.0
    assert res.recommended_notional_usdt >= 5.0
    assert res.estimated_liquidation_price is not None and res.estimated_liquidation_price < 2910.0

    # 2. RESEARCH_OPINION rejected (never executable)
    research_sig = _signal(signal_class=SignalClass.RESEARCH_OPINION)
    rej_res = risk.assess_signal(research_sig, _ticker("ETHUSDT", 3000.0), snap)
    assert rej_res.approved is False
    assert any("EXECUTABLE_PAPER_SIGNAL" in r for r in rej_res.rejection_reasons)

    # 3. Low risk/reward (< 1.5) rejected
    poor_rr = _signal(entry=3000.0, sl=2900.0, tp=3100.0)
    rej_rr = risk.assess_signal(poor_rr, _ticker("ETHUSDT", 3000.0), snap)
    assert rej_rr.approved is False
    assert any("Risk/reward" in r for r in rej_rr.rejection_reasons)

    # 4. Crowded funding rate > +0.08% blocks LONG; < -0.08% blocks SHORT
    crowded_long = risk.assess_signal(sig, _ticker("ETHUSDT", 3000.0, funding=0.0012), snap)
    assert crowded_long.approved is False
    assert any("Crowded LONG" in r for r in crowded_long.rejection_reasons)

    short_sig = _signal("SOLUSDT", SignalAction.SHORT, 200.0, 206.0, 188.0)
    crowded_short = risk.assess_signal(short_sig, _ticker("SOLUSDT", 200.0, funding=-0.0010), snap)
    assert crowded_short.approved is False
    assert any("Crowded SHORT" in r for r in crowded_short.rejection_reasons)

    # 5. Stop-loss too wide -> notional falls below $5 min order -> rejected
    huge_stop = _signal("SOLUSDT", SignalAction.LONG, 200.0, 140.0, 320.0)
    rej_min = risk.assess_signal(
        huge_stop,
        _ticker("SOLUSDT", 200.0),
        snap,
        trade_rules=SymbolTradeRules(symbol="SOLUSDT", exchange="EXCHANGE_2", min_notional_usdt=10.0),
    )
    assert rej_min.approved is False
    assert any("below minimum order size" in r for r in rej_min.rejection_reasons)


def test_market_long_and_short_lifecycle_idempotency_funding_and_tp_sl(tmp_path: Path) -> None:
    _, exec_agent, repo = _setup_phase4(tmp_path)
    t0 = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)

    # L2 order book for realistic fill slippage
    book = OrderBookSnapshot(
        symbol="ETHUSDT",
        exchange="EXCHANGE_2",
        source="coinswitch_futures",
        timestamp=t0,
        bids=[OrderBookLevel(price=2999.0, quantity=5.0)],
        asks=[OrderBookLevel(price=3001.0, quantity=5.0)],
    )
    sig_eth = _signal("ETHUSDT", SignalAction.LONG, 3000.0, 2910.0, 3180.0, leverage=1.5, bar_ts=t0)
    out1 = exec_agent.submit_signal(sig_eth, _ticker("ETHUSDT", 3000.0, funding=0.0002, ts=t0), order_book=book, now=t0)
    assert out1.executed is True
    assert out1.status == "FILLED"
    assert out1.position is not None
    assert out1.position.entry_price == pytest.approx(3001.0, rel=1e-4)

    # Duplicate submission with identical signal_hash MUST be blocked (no 2nd position / averaging down)
    dup_out = exec_agent.submit_signal(sig_eth, _ticker("ETHUSDT", 3000.0, ts=t0), now=t0)
    assert dup_out.executed is False
    assert len(repo.list_open_positions()) == 1

    # Open 2nd concurrent position (SHORT SOLUSDT)
    sig_sol = _signal("SOLUSDT", SignalAction.SHORT, 200.0, 206.0, 188.0, leverage=1.0, bar_ts=t0)
    out2 = exec_agent.submit_signal(sig_sol, _ticker("SOLUSDT", 200.0, funding=0.0002, ts=t0), now=t0)
    assert out2.executed is True
    assert len(repo.list_open_positions()) == 2

    # 3rd concurrent position MUST be rejected (max concurrent = 2)
    sig_link = _signal("LINKUSDT", SignalAction.LONG, 20.0, 19.4, 21.2, bar_ts=t0)
    out3 = exec_agent.submit_signal(sig_link, _ticker("LINKUSDT", 20.0, ts=t0), now=t0)
    assert out3.executed is False
    assert "Max concurrent positions" in out3.message

    # Advance 8 hours: funding settles (ETH LONG pays, SOL SHORT receives), ETH hits TP ($3,185), SOL hits SL ($207)
    t1 = t0 + timedelta(hours=8)
    update = exec_agent.sync_positions_with_market(
        tickers={
            "ETHUSDT": _ticker("ETHUSDT", 3185.0, funding=0.0002, ts=t1),
            "SOLUSDT": _ticker("SOLUSDT", 207.0, funding=0.0002, ts=t1),
        },
        now=t1,
    )
    assert len(update.closed_trades) == 2
    assert len(repo.list_open_positions()) == 0

    by_sym = {tr.symbol: tr for tr in update.closed_trades}
    assert by_sym["ETHUSDT"].trade_status == TradeStatus.CLOSED_TP
    assert by_sym["ETHUSDT"].funding_pnl_usdt < 0
    assert by_sym["ETHUSDT"].net_pnl_usdt > 0

    assert by_sym["SOLUSDT"].trade_status == TradeStatus.CLOSED_SL
    assert by_sym["SOLUSDT"].funding_pnl_usdt > 0
    assert by_sym["SOLUSDT"].net_pnl_usdt < 0


def test_limit_order_fill_and_expiry_lifecycle(tmp_path: Path) -> None:
    _, exec_agent, repo = _setup_phase4(tmp_path)
    t0 = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)

    # 1. Place Limit LONG on LINKUSDT @ $19.80 while current price is $20.00
    lim_sig = _signal(
        "LINKUSDT",
        SignalAction.LONG,
        entry=19.80,
        sl=19.20,
        tp=21.20,
        order_type=OrderType.LIMIT,
        leverage=1.0,
        bar_ts=t0,
    )
    res = exec_agent.submit_signal(lim_sig, _ticker("LINKUSDT", 20.0, ts=t0), now=t0)
    assert res.executed is True
    assert res.status == "PENDING"
    assert len(repo.list_pending_orders()) == 1
    assert len(repo.list_open_positions()) == 0

    # 2. Price dips to $19.75 -> Limit order fills with maker fee & zero slippage
    t1 = t0 + timedelta(hours=2)
    candle_dip = Candle(
        symbol="LINKUSDT",
        exchange="EXCHANGE_2",
        source="coinswitch_futures",
        timeframe="1h",
        open_time=t1,
        open=19.95,
        high=20.05,
        low=19.75,
        close=19.90,
        volume=1000.0,
    )
    upd = exec_agent.sync_positions_with_market(
        tickers={"LINKUSDT": _ticker("LINKUSDT", 19.90, ts=t1)},
        latest_candles={"LINKUSDT": candle_dip},
        now=t1,
    )
    assert len(upd.filled_limit_orders) == 1
    assert upd.filled_limit_orders[0].entry_price == 19.80
    assert upd.filled_limit_orders[0].entry_slippage_usdt == 0.0
    assert len(repo.list_pending_orders()) == 0
    assert len(repo.list_open_positions()) == 1

    # 3. Place another Limit order and let it expire after 9 hours -> margin released
    lim_exp = _signal(
        "AVAXUSDT",
        SignalAction.LONG,
        entry=35.0,
        sl=33.8,
        tp=38.0,
        order_type=OrderType.LIMIT,
        leverage=1.0,
        bar_ts=t1,
    )
    res2 = exec_agent.submit_signal(lim_exp, _ticker("AVAXUSDT", 36.0, ts=t1), now=t1)
    assert res2.status == "PENDING"
    avail_after_reserve = res2.snapshot.available_balance_usdt  # type: ignore[union-attr]

    t2 = t1 + timedelta(hours=10)
    upd_exp = exec_agent.sync_positions_with_market(
        tickers={"AVAXUSDT": _ticker("AVAXUSDT", 36.5, ts=t2)},
        now=t2,
    )
    assert len(upd_exp.expired_limit_orders) == 1
    assert upd_exp.snapshot is not None
    assert upd_exp.snapshot.available_balance_usdt > avail_after_reserve


def test_kill_switch_triggers_on_daily_loss_blocks_entries_and_requires_manual_reset(tmp_path: Path) -> None:
    risk, exec_agent, repo = _setup_phase4(tmp_path)
    t0 = datetime(2026, 12, 27, 10, 0, tzinfo=UTC)

    # Inject a closed trade realizing -$2.20 loss today (> 2% of $100 = $2.00 daily limit!)
    repo.save_closed_trade(
        ClosedTrade(
            trade_id="tr-loss-daily",
            symbol="BTCUSDT",
            strategy_name="momentum_trading",
            position_side=PositionSide.LONG,
            leverage=1.0,
            entry_timestamp=t0 - timedelta(hours=2),
            entry_price=95000.0,
            quantity=0.0005,
            notional_usdt=47.5,
            margin_used_usdt=47.5,
            stop_loss=90600.0,
            target_price=104000.0,
            exit_timestamp=t0 - timedelta(minutes=10),
            exit_price=90600.0,
            gross_pnl_usdt=-2.20,
            fees_usdt=0.05,
            slippage_usdt=0.03,
            funding_pnl_usdt=0.0,
            net_pnl_usdt=-2.28,
            return_on_margin_pct=-4.80,
            trade_status=TradeStatus.CLOSED_SL,
            entry_reasoning="test",
            exit_reasoning="sl",
        )
    )

    # Next entry attempt MUST trip Kill Switch and reject!
    sig = _signal("ETHUSDT", SignalAction.LONG, 3000.0, 2910.0, 3180.0, bar_ts=t0)
    out = exec_agent.submit_signal(sig, _ticker("ETHUSDT", 3000.0, ts=t0), now=t0)
    assert out.executed is False
    assert "Kill switch active" in out.message
    active, reason = repo.is_kill_switch_active()
    assert active is True
    assert reason is not None and "Daily loss limit breached" in reason

    # Manual reset requires non-empty audit note and clears Kill Switch
    with pytest.raises(ValueError):
        risk.reset_kill_switch("   ")
    risk.reset_kill_switch("Reviewed daily loss and approved resume for paper test.")
    assert repo.is_kill_switch_active() == (False, None)
