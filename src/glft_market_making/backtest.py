"""Trade-print replay matching the backtest convention in Section 7."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .calibration import seconds_from_timestamps
from .model import GLFTModel


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    timestamp_column: str = "timestamp"
    trade_price_column: str = "price"
    mid_price_column: str | None = "mid_price"
    tick_size: float = 0.01
    refresh_interval: float = 1.0
    order_size: float = 1.0
    initial_cash: float = 0.0
    initial_inventory: int = 0

    def __post_init__(self) -> None:
        if self.tick_size <= 0 or self.refresh_interval <= 0 or self.order_size <= 0:
            raise ValueError("tick_size, refresh_interval and order_size must be positive")


@dataclass(frozen=True, slots=True)
class BacktestResult:
    events: pd.DataFrame

    @property
    def final_pnl(self) -> float:
        return float(self.events["wealth"].iloc[-1] - self.events["wealth"].iloc[0])

    @property
    def fills(self) -> int:
        return int(self.events["fill_side"].notna().sum())


def _round_to_tick(price: float, tick: float) -> float:
    return float(np.round(price / tick) * tick)


def backtest_trades(
    model: GLFTModel, trades: pd.DataFrame, config: BacktestConfig | None = None
) -> BacktestResult:
    """Replay trade prints against model quotes.

    A print at or above our ask fills the ask; a print at or below our bid fills
    the bid. The quote is refreshed after a fill or after ``refresh_interval``.
    With no mid-price column, the latest trade price is used as reference price.
    """

    if config is None:
        config = BacktestConfig()
    required = {config.timestamp_column, config.trade_price_column}
    if config.mid_price_column is not None:
        required.add(config.mid_price_column)
    missing = required - set(trades.columns)
    if missing:
        raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
    if len(trades) < 2:
        raise ValueError("at least two trade rows are required")
    times = seconds_from_timestamps(trades[config.timestamp_column])
    if np.any(np.diff(times) < 0):
        raise ValueError("trades must be sorted by timestamp")
    prices = trades[config.trade_price_column].to_numpy(dtype=float)
    mids = (
        prices.copy()
        if config.mid_price_column is None
        else trades[config.mid_price_column].to_numpy(dtype=float)
    )
    if not np.all(np.isfinite(prices)) or not np.all(np.isfinite(mids)):
        raise ValueError("prices must be finite")
    if abs(config.initial_inventory) > model.params.Q:
        raise ValueError("initial_inventory exceeds Q")

    cash = float(config.initial_cash)
    inventory = int(config.initial_inventory)
    last_refresh = -np.inf
    bid_price: float | None = None
    ask_price: float | None = None
    rows: list[dict[str, float | int | str | None]] = []
    for time, trade_price, mid in zip(times, prices, mids, strict=True):
        model_time = min(float(time), model.params.horizon)
        if time - last_refresh >= config.refresh_interval or bid_price is None or ask_price is None:
            quote = model.quote(model_time, inventory, float(mid))
            bid_price = (
                None
                if quote.bid_price is None
                else _round_to_tick(quote.bid_price, config.tick_size)
            )
            ask_price = (
                None
                if quote.ask_price is None
                else _round_to_tick(quote.ask_price, config.tick_size)
            )
            last_refresh = float(time)

        fill_side = None
        fill_price = None
        if ask_price is not None and trade_price >= ask_price and inventory > -model.params.Q:
            fill_side = "ask"
            fill_price = ask_price
            cash += fill_price * config.order_size
            inventory -= 1
        elif bid_price is not None and trade_price <= bid_price and inventory < model.params.Q:
            fill_side = "bid"
            fill_price = bid_price
            cash -= fill_price * config.order_size
            inventory += 1

        rows.append(
            {
                "time": float(time),
                "trade_price": float(trade_price),
                "mid_price": float(mid),
                "bid_price": bid_price,
                "ask_price": ask_price,
                "fill_side": fill_side,
                "fill_price": fill_price,
                "inventory": inventory,
                "cash": cash,
                "wealth": cash + inventory * config.order_size * float(mid),
            }
        )
        if fill_side is not None:
            # Force a state-aware refresh on the next market event.
            last_refresh = -np.inf
            bid_price = None
            ask_price = None
    return BacktestResult(pd.DataFrame.from_records(rows))
