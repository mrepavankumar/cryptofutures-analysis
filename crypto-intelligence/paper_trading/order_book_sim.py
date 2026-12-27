"""Order-book depth & spread slippage simulator for realistic USDT Perpetual Futures fills."""

from __future__ import annotations

from dataclasses import dataclass

from core.data_providers.base import OrderBookSnapshot
from core.models import MarketPrice, OrderSide


@dataclass(frozen=True)
class SimulatedFill:
    """Result of simulating a Market fill against live book depth or ticker spread."""

    reference_price: float
    executed_price: float
    slippage_usdt: float
    effective_slippage_bps: float
    spread_bps: float | None


def simulate_market_fill(
    side: OrderSide,
    quantity: float,
    market_price: MarketPrice,
    order_book: OrderBookSnapshot | None = None,
    default_slippage_bps: float = 8.0,
) -> SimulatedFill:
    """Simulate a realistic Market fill walking L2 book depth if available, else ticker bid/ask + slippage."""
    ref_price = market_price.last_price
    spread_bps: float | None = None

    # 1. Walk real L2 book levels if available
    if order_book is not None:
        spread_bps = order_book.spread_bps
        levels = order_book.asks if side == OrderSide.BUY else order_book.bids
        if levels and quantity > 0:
            remaining = quantity
            total_cost = 0.0
            for lvl in levels:
                take = min(remaining, lvl.quantity)
                total_cost += take * lvl.price
                remaining -= take
                if remaining <= 1e-12:
                    break
            if remaining > 1e-12:
                # Book exhausted: price remainder conservatively 10 bps worse than worst visible level
                tail_price = levels[-1].price * (1.001 if side == OrderSide.BUY else 0.999)
                total_cost += remaining * tail_price

            vwap_fill = total_cost / quantity
            mid = order_book.mid_price or ref_price
            adverse_diff = max(0.0, (vwap_fill - mid) if side == OrderSide.BUY else (mid - vwap_fill))
            slip_usdt = adverse_diff * quantity
            eff_bps = (adverse_diff / mid) * 10_000.0 if mid > 0 else default_slippage_bps
            return SimulatedFill(
                reference_price=round(mid, 6),
                executed_price=round(vwap_fill, 6),
                slippage_usdt=round(slip_usdt, 6),
                effective_slippage_bps=round(eff_bps, 2),
                spread_bps=round(spread_bps, 2) if spread_bps is not None else None,
            )

    # 2. Fallback to ticker best bid/ask + half-baseline slippage
    if market_price.bid_price and market_price.ask_price and market_price.ask_price >= market_price.bid_price:
        mid = (market_price.bid_price + market_price.ask_price) / 2.0
        spread_bps = ((market_price.ask_price - market_price.bid_price) / mid) * 10_000.0 if mid > 0 else None
        extra_rate = (default_slippage_bps * 0.5) / 10_000.0
        exec_price = (
            market_price.ask_price * (1.0 + extra_rate)
            if side == OrderSide.BUY
            else market_price.bid_price * (1.0 - extra_rate)
        )
        adverse_diff = max(0.0, (exec_price - mid) if side == OrderSide.BUY else (mid - exec_price))
        return SimulatedFill(
            reference_price=round(mid, 6),
            executed_price=round(exec_price, 6),
            slippage_usdt=round(adverse_diff * quantity, 6),
            effective_slippage_bps=round((adverse_diff / mid) * 10_000.0, 2) if mid > 0 else default_slippage_bps,
            spread_bps=round(spread_bps, 2) if spread_bps is not None else None,
        )

    # 3. Pure last_price + baseline slippage fallback
    slip_rate = default_slippage_bps / 10_000.0
    exec_price = ref_price * (1.0 + slip_rate) if side == OrderSide.BUY else ref_price * (1.0 - slip_rate)
    slip_usdt = abs(exec_price - ref_price) * quantity
    return SimulatedFill(
        reference_price=round(ref_price, 6),
        executed_price=round(exec_price, 6),
        slippage_usdt=round(slip_usdt, 6),
        effective_slippage_bps=round(default_slippage_bps, 2),
        spread_bps=None,
    )
