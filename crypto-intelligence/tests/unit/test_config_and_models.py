"""Unit tests for USDT Perpetual Futures configs, safety locks, Pydantic models, and log redaction."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.config_loader import AppSection, EnvCredentials, RiskCapitalRules, load_config
from core.logger import SecretRedactingFilter, setup_logging
from core.models import (
    Candle,
    ClosedTrade,
    PositionSide,
    SignalAction,
    SignalClass,
    TradeStatus,
    TradingSignal,
)


def test_load_project_config_succeeds() -> None:
    cfg = load_config()
    assert cfg.app.instrument_type == "USDT_PERPETUAL_FUTURES"
    assert cfg.app.quote_currency == "USDT"
    assert cfg.app.trading_mode == "PAPER_ONLY"
    assert cfg.app.live_trading_enabled is False
    assert cfg.portfolio.starting_capital_usdt == 100.0
    assert cfg.risk_limits.capital.margin_mode == "ISOLATED"
    assert cfg.risk_limits.capital.max_leverage == 2.0
    assert cfg.risk_limits.per_trade.max_adverse_funding_rate_8h == 0.0008
    assert cfg.risk_limits.portfolio_limits.max_concurrent_positions == 2
    assert cfg.risk_limits.portfolio_limits.daily_loss_limit_pct == 0.02
    assert cfg.risk_limits.portfolio_limits.weekly_loss_limit_pct == 0.05
    assert cfg.watchlist.liquidity_filter.min_avg_daily_volume_usdt == 45_000_000.0
    assert cfg.watchlist.liquidity_filter.min_24h_volume_usdt == 45_000_000.0
    assert len(cfg.strategies) >= 5
    assert len(cfg.watchlist.watchlist) == 10


def test_safety_locks_reject_live_mode_cross_margin_and_high_leverage() -> None:
    with pytest.raises(ValidationError):
        AppSection(name="test", version="0.2", live_trading_enabled=True)

    with pytest.raises(ValidationError):
        AppSection(name="test", version="0.2", trading_mode="LIVE")

    with pytest.raises(ValidationError):
        EnvCredentials(TRADING_MODE="LIVE")

    with pytest.raises(ValidationError):
        RiskCapitalRules(margin_mode="CROSS")

    with pytest.raises(ValidationError):
        RiskCapitalRules(max_leverage=5.0)

    with pytest.raises(ValidationError):
        RiskCapitalRules(allow_martingale=True)

    with pytest.raises(ValidationError):
        RiskCapitalRules(allow_same_symbol_hedging=True)


def test_candle_validates_ohlc_integrity() -> None:
    now = datetime.now(UTC)
    valid = Candle(
        symbol="BTCUSDT",
        exchange="EXCHANGE_2",
        source="test",
        timeframe="4h",
        open_time=now,
        open=90000.0,
        high=91000.0,
        low=89500.0,
        close=90500.0,
        volume=120.5,
        quote_volume_usdt=10_900_000.0,
    )
    assert valid.close == 90500.0

    with pytest.raises(ValidationError):
        Candle(
            symbol="BTCUSDT",
            exchange="EXCHANGE_2",
            source="test",
            timeframe="4h",
            open_time=now,
            open=90000.0,
            high=89900.0,
            low=89500.0,
            close=90500.0,
            volume=120.5,
        )


def test_trading_signal_enforces_multi_indicator_and_long_short_bounds() -> None:
    with pytest.raises(ValidationError, match="at least 2 independent indicators"):
        TradingSignal(
            signal_id="sig-1",
            signal_hash="hash-1",
            run_id="run-1",
            symbol="BTCUSDT",
            strategy_name="ema_trend_following",
            timeframe="4h",
            signal_class=SignalClass.EXECUTABLE_PAPER_SIGNAL,
            action=SignalAction.LONG,
            entry_price=90000.0,
            stop_loss=88000.0,
            target_price=94000.0,
            risk_reward=2.0,
            confidence=0.75,
            indicators_used=["RSI"],
            reasoning="Single indicator should be blocked.",
        )

    # LONG stop_loss above entry rejected
    with pytest.raises(ValidationError, match="LONG signals, stop_loss must be strictly below"):
        TradingSignal(
            signal_id="sig-2",
            signal_hash="hash-2",
            run_id="run-1",
            symbol="ETHUSDT",
            strategy_name="ema_trend_following",
            timeframe="4h",
            signal_class=SignalClass.EXECUTABLE_PAPER_SIGNAL,
            action=SignalAction.LONG,
            entry_price=3000.0,
            stop_loss=3050.0,
            target_price=3200.0,
            risk_reward=2.0,
            confidence=0.75,
            indicators_used=["EMA", "MACD"],
            reasoning="Invalid LONG SL.",
        )

    # SHORT stop_loss below entry rejected
    with pytest.raises(ValidationError, match="SHORT signals, stop_loss must be strictly above"):
        TradingSignal(
            signal_id="sig-3",
            signal_hash="hash-3",
            run_id="run-1",
            symbol="ETHUSDT",
            strategy_name="ema_trend_following",
            timeframe="4h",
            signal_class=SignalClass.EXECUTABLE_PAPER_SIGNAL,
            action=SignalAction.SHORT,
            entry_price=3000.0,
            stop_loss=2950.0,
            target_price=2800.0,
            risk_reward=2.0,
            confidence=0.75,
            indicators_used=["EMA", "MACD"],
            reasoning="Invalid SHORT SL.",
        )

    # Valid SHORT signal passes
    short_sig = TradingSignal(
        signal_id="sig-4",
        signal_hash="hash-4",
        run_id="run-1",
        symbol="SOLUSDT",
        strategy_name="ema_trend_following",
        timeframe="4h",
        signal_class=SignalClass.EXECUTABLE_PAPER_SIGNAL,
        action=SignalAction.SHORT,
        entry_price=200.0,
        stop_loss=206.0,
        target_price=188.0,
        risk_reward=2.0,
        confidence=0.76,
        indicators_used=["EMA_BEAR_ALIGNED", "MACD_HIST_FALLING", "VOLUME"],
        reasoning="Confirmed multi-indicator short breakdown.",
    )
    assert short_sig.action == SignalAction.SHORT


def test_closed_trade_rejects_open_status() -> None:
    now = datetime.now(UTC)
    with pytest.raises(ValidationError, match="ClosedTrade cannot have status OPEN"):
        ClosedTrade(
            trade_id="tr-1",
            symbol="ETHUSDT",
            strategy_name="ema_trend_following",
            position_side=PositionSide.LONG,
            leverage=1.0,
            entry_timestamp=now,
            entry_price=3000.0,
            quantity=0.01,
            notional_usdt=30.0,
            margin_used_usdt=30.0,
            stop_loss=2900.0,
            target_price=3200.0,
            exit_timestamp=now,
            exit_price=3200.0,
            gross_pnl_usdt=2.0,
            fees_usdt=0.03,
            slippage_usdt=0.02,
            funding_pnl_usdt=-0.005,
            net_pnl_usdt=1.945,
            return_on_margin_pct=6.48,
            trade_status=TradeStatus.OPEN,
            entry_reasoning="entry",
            exit_reasoning="exit",
        )


def test_secret_redaction_in_logger(tmp_path: Path) -> None:
    secret = "super_secret_ed25519_key_123456"
    logger = setup_logging(
        log_dir=tmp_path / "logs",
        level="INFO",
        secrets=[secret],
        logger_name="test_redaction_logger",
    )
    logger.info("Connecting with key=%s to endpoint", secret)

    log_file = tmp_path / "logs" / "platform.log"
    content = log_file.read_text(encoding="utf-8")
    assert secret not in content
    assert "[REDACTED_SECRET]" in content

    filt = SecretRedactingFilter([secret])
    rec = logging.LogRecord("x", logging.INFO, __file__, 1, f"raw {secret}", (), None)
    filt.filter(rec)
    assert secret not in str(rec.msg)
