"""Strategy factory and versioned registry loading all configured Long/Short Futures strategies."""

from __future__ import annotations

from core.config_loader import PlatformConfig, StrategyDefinition
from strategies.base import BaseStrategy
from strategies.btc_regime_altcoin import BTCRegimeAltcoinStrategy
from strategies.ema_trend import EMATrendFollowingStrategy
from strategies.momentum import MomentumTradingStrategy
from strategies.rsi_mean_reversion import RSIMeanReversionStrategy
from strategies.volume_breakout import VolumeConfirmedBreakoutStrategy

STRATEGY_CLASSES: dict[str, type[BaseStrategy]] = {
    "ema_trend_following": EMATrendFollowingStrategy,
    "rsi_mean_reversion": RSIMeanReversionStrategy,
    "volume_confirmed_breakout": VolumeConfirmedBreakoutStrategy,
    "momentum_trading": MomentumTradingStrategy,
    "btc_regime_altcoin": BTCRegimeAltcoinStrategy,
}


def build_strategy(name: str, definition: StrategyDefinition) -> BaseStrategy:
    """Instantiate a single configured strategy by registered name."""
    cls = STRATEGY_CLASSES.get(name)
    if cls is None:
        raise KeyError(f"Unknown strategy '{name}'. Registered strategies: {sorted(STRATEGY_CLASSES)}")
    return cls(
        version=definition.version,
        timeframe=definition.timeframe,
        params=definition.params,
        allow_short=definition.allow_short,
    )


def load_enabled_strategies(config: PlatformConfig) -> list[BaseStrategy]:
    """Instantiate all enabled strategies from validated PlatformConfig."""
    strategies: list[BaseStrategy] = []
    for name, definition in config.strategies.items():
        if not definition.enabled:
            continue
        if name in STRATEGY_CLASSES:
            strategies.append(build_strategy(name, definition))
    if len(strategies) < 5:
        raise ValueError(f"Expected at least 5 enabled strategies, loaded {len(strategies)}.")
    return strategies
