"""Profit-and-loss calculations for open and closed trading positions."""
from dataclasses import dataclass


@dataclass
class Position:
    """A single open position: symbol, quantity, and entry price."""

    symbol: str
    quantity: float
    entry_price: float


def calculate_pnl(position: Position, current_price: float) -> float:
    """Return unrealized profit/loss for `position` at `current_price`.

    Depends on Position for its fields and assumes `quantity` is signed
    (negative for short positions), so no separate long/short branch is
    needed here.
    """
    return (current_price - position.entry_price) * position.quantity


def calculate_portfolio_pnl(positions: list[Position], prices: dict[str, float]) -> float:
    """Sum calculate_pnl() across every position, using the current prices map."""
    return sum(calculate_pnl(p, prices[p.symbol]) for p in positions)


async def fetch_and_calculate_pnl(position: Position, price_feed) -> float:
    """Pull the latest price from an async price feed, then calculate_pnl()."""
    current_price = await price_feed.get_price(position.symbol)
    return calculate_pnl(position, current_price)
