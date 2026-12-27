"""Unit tests for configuration validation, safety locks, Pydantic models, and log redaction."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.config_loader import (
    AppSection,
    EnvCredentials,
    RiskCapitalRules,
    load_config,
)
from core.logger import SecretRedactingFilter, setup_logging
from core.models import (
    Candle,
    ClosedTrade,
    OrderSide,
    SignalAction,
    SignalClass,
    TradeStatus,
    TradingSignal,
)


def test_load_project_config_succeeds() -> None:
    cfg = load_config()
    assert cfg.app.trading_mode == "PAPER_ONLY"
    assert cfg.app.live_trading_enabled is False
    assert cfg.portfolio.starting_capital_inr == 5000.0
    assert cfg.risk_limits.per_trade.max_risk_inr == 50.0
    assert cfg.risk_limits.portfolio_limits.daily_loss_limit_inr == 100.0
    assert cfg.risk_limits.portfolio_limits.weekly_loss_limit_inr == 250.0
    assert cfg.risk_limits.portfolio_limits.max_concurrent_positions == 2
    assert len(cfg.strategies) >= 5
    assert len(cfg.watchlist.watchlist) >= 10


def test_safety_locks_reject_live_mode_and_leverage() -> None:
    with pytest.raises(ValidationError):
        AppSection(name="test", version="0.1", live_trading_enabled=True)

    with pytest.raises(ValidationError):
        AppSection(name="test", version="0.1", trading_mode="LIVE")

    with pytest.raises(ValidationError):
        EnvCredentials(TRADING_MODE="LIVE")

    with pytest.raises(ValidationError):
        RiskCapitalRules(allow_leverage=True)

    with pytest.raises(ValidationError):
        RiskCapitalRules(allow_martingale=True)


def test_candle_validates_ohlc_integrity() -> None:
    now = datetime.now(UTC)
    valid = Candle(
        symbol="BTC/INR",
        exchange="coinswitchx",
        source="test",
        timeframe="1h",
        open_time=now,
        open=100.0,
        high=110.0,
        low=95.0,
        close=105.0,
        volume=12.5,
    )
    assert valid.close == 105.0

    with pytest.raises(ValidationError):
        Candle(
            symbol="BTC/INR",
            exchange="coinswitchx",
            source="test",
            timeframe="1h",
            open_time=now,
            open=100.0,
            high=99.0,  # invalid: high < open
            low=95.0,
            close=105.0,
            volume=12.5,
        )


def test_trading_signal_enforces_multi_indicator_and_sl_tp_bounds() -> None:
    # Single-indicator BUY signal MUST be rejected
    with pytest.raises(ValidationError, match="at least 2 independent indicators"):
        TradingSignal(
            signal_id="sig-1",
            signal_hash="hash-1",
            run_id="run-1",
            symbol="BTC/INR",
            strategy_name="ema_trend_following",
            timeframe="4h",
            signal_class=SignalClass.EXECUTABLE_PAPER_SIGNAL,
            action=SignalAction.BUY,
            entry_price=5000000.0,
            stop_loss=4900000.0,
            target_price=5200000.0,
            risk_reward=2.0,
            confidence=0.75,
            indicators_used=["RSI"],
            reasoning="Single indicator should be blocked.",
        )

    # Stop loss above entry on BUY MUST be rejected
    with pytest.raises(ValidationError, match="stop_loss must be strictly below entry_price"):
        TradingSignal(
            signal_id="sig-2",
            signal_hash="hash-2",
            run_id="run-1",
            symbol="BTC/INR",
            strategy_name="ema_trend_following",
            timeframe="4h",
            signal_class=SignalClass.EXECUTABLE_PAPER_SIGNAL,
            action=SignalAction.BUY,
            entry_price=100.0,
            stop_loss=105.0,
            target_price=120.0,
            risk_reward=2.0,
            confidence=0.75,
            indicators_used=["EMA_20_50", "MACD", "VOLUME"],
            reasoning="Invalid stop-loss placement.",
        )

    # Valid multi-indicator signal passes
    sig = TradingSignal(
        signal_id="sig-3",
        signal_hash="hash-3",
        run_id="run-1",
        symbol="ETH/INR",
        strategy_name="ema_trend_following",
        timeframe="4h",
        signal_class=SignalClass.EXECUTABLE_PAPER_SIGNAL,
        action=SignalAction.BUY,
        entry_price=250000.0,
        stop_loss=240000.0,
        target_price=270000.0,
        risk_reward=2.0,
        confidence=0.72,
        indicators_used=["EMA_9_20_50", "MACD", "VOLUME_RATIO"],
        reasoning="Aligned EMAs with rising MACD histogram and volume confirmation.",
    )
    assert sig.signal_class == SignalClass.EXECUTABLE_PAPER_SIGNAL


def test_closed_trade_rejects_open_status() -> None:
    now = datetime.now(UTC)
    with pytest.raises(ValidationError, match="ClosedTrade cannot have status OPEN"):
        ClosedTrade(
            trade_id="tr-1",
            symbol="BTC/INR",
            strategy_name="ema_trend_following",
            side=OrderSide.BUY,
            entry_timestamp=now,
            entry_price=100.0,
            quantity=5.0,
            stop_loss=95.0,
            target_price=110.0,
            exit_timestamp=now,
            exit_price=110.0,
            gross_pnl_inr=50.0,
            fees_inr=4.0,
            slippage_inr=1.0,
            net_pnl_inr=45.0,
            return_pct=9.0,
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
