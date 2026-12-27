"""Deterministic idempotency hashing to guarantee duplicate paper orders can never execute."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime

from core.models import SignalAction


def compute_signal_hash(
    symbol: str,
    strategy_name: str,
    timeframe: str,
    action: SignalAction,
    bar_timestamp: datetime,
) -> str:
    """Create a deterministic SHA-256 hash uniquely identifying a strategy signal on a specific bar."""
    utc_ts = bar_timestamp.replace(tzinfo=UTC) if bar_timestamp.tzinfo is None else bar_timestamp.astimezone(UTC)
    canonical = (
        f"{symbol.upper().strip()}|{strategy_name.strip()}|{timeframe.strip()}|{action.value}|{utc_ts.isoformat()}"
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def make_client_order_id(signal_hash: str, leg: str = "ENTRY") -> str:
    """Create a deterministic client order ID tied to a signal hash and leg ('ENTRY' or 'EXIT')."""
    digest = hashlib.sha256(f"{signal_hash}:{leg.upper()}".encode()).hexdigest()[:20]
    return f"paper-{leg.lower()}-{digest}"
