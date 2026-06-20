"""Discrete quote-refresh simulation of the GLFT strategy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .model import GLFTModel


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    dt: float = 0.1
    initial_price: float = 100.0
    initial_cash: float = 0.0
    initial_inventory: int = 0
    seed: int | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be strictly positive")
        if not np.isfinite(self.initial_price) or not np.isfinite(self.initial_cash):
            raise ValueError("initial price and cash must be finite")


@dataclass(frozen=True, slots=True)
class SimulationResult:
    path: pd.DataFrame

    @property
    def final_pnl(self) -> float:
        return float(self.path["wealth"].iloc[-1] - self.path["wealth"].iloc[0])

    @property
    def fills(self) -> int:
        return int(self.path["bid_fills"].sum() + self.path["ask_fills"].sum())

    @property
    def max_absolute_inventory(self) -> int:
        return int(self.path["inventory"].abs().max())


def simulate(model: GLFTModel, config: SimulationConfig | None = None) -> SimulationResult:
    """Simulate price, quotes, fills, cash and mark-to-market wealth.

    The continuous point processes are approximated over intervals of length
    ``dt``. Poisson fill counts are capped at one per side and interval, which
    is accurate when ``max(lambda) * dt`` is small. Quotes are recomputed after
    each interval. Market impact ``xi`` is applied after executions.
    """

    if config is None:
        config = SimulationConfig()
    p = model.params
    if abs(config.initial_inventory) > p.Q:
        raise ValueError("initial_inventory exceeds Q")
    rng = np.random.default_rng(config.seed)
    steps = int(np.ceil(p.horizon / config.dt))
    times = np.minimum(np.arange(steps + 1) * config.dt, p.horizon)
    records: list[dict[str, float | int | None]] = []
    price = float(config.initial_price)
    cash = float(config.initial_cash)
    inventory = int(config.initial_inventory)

    for step, time in enumerate(times):
        quote = model.quote(float(time), inventory, price)
        records.append(
            {
                "time": float(time),
                "mid_price": price,
                "bid_price": quote.bid_price,
                "ask_price": quote.ask_price,
                "bid_distance": quote.bid_distance,
                "ask_distance": quote.ask_distance,
                "inventory": inventory,
                "cash": cash,
                "wealth": cash + inventory * price,
                "bid_fills": 0,
                "ask_fills": 0,
            }
        )
        if step == len(times) - 1:
            break
        interval = float(times[step + 1] - time)
        bid_probability = -np.expm1(-model.intensity(quote.bid_distance) * interval)
        ask_probability = -np.expm1(-model.intensity(quote.ask_distance) * interval)
        bid_fill = bool(rng.random() < bid_probability) and inventory < p.Q
        ask_fill = bool(rng.random() < ask_probability) and inventory > -p.Q

        # Random ordering removes the directional bias when both sides fill.
        events = ["bid"] * int(bid_fill) + ["ask"] * int(ask_fill)
        rng.shuffle(events)
        for event in events:
            if event == "bid" and inventory < p.Q and quote.bid_price is not None:
                cash -= quote.bid_price
                inventory += 1
                price -= p.xi
                records[-1]["bid_fills"] = int(records[-1]["bid_fills"]) + 1
            elif event == "ask" and inventory > -p.Q and quote.ask_price is not None:
                cash += quote.ask_price
                inventory -= 1
                price += p.xi
                records[-1]["ask_fills"] = int(records[-1]["ask_fills"]) + 1
        price += p.mu * interval + p.sigma * np.sqrt(interval) * rng.normal()

    frame = pd.DataFrame.from_records(records)
    frame.loc[frame.index[-1], "wealth"] = cash + inventory * price
    frame.loc[frame.index[-1], "cash"] = cash
    frame.loc[frame.index[-1], "inventory"] = inventory
    frame.loc[frame.index[-1], "mid_price"] = price
    return SimulationResult(frame)


def monte_carlo(
    model: GLFTModel,
    paths: int,
    config: SimulationConfig | None = None,
) -> pd.DataFrame:
    """Run independent paths and return one summary row per path."""

    if config is None:
        config = SimulationConfig()
    if not isinstance(paths, int) or paths < 1:
        raise ValueError("paths must be a positive integer")
    seed_sequence = np.random.SeedSequence(config.seed)
    rows = []
    for path_number, child_seed in enumerate(seed_sequence.spawn(paths)):
        child_config = SimulationConfig(
            dt=config.dt,
            initial_price=config.initial_price,
            initial_cash=config.initial_cash,
            initial_inventory=config.initial_inventory,
            seed=int(child_seed.generate_state(1)[0]),
        )
        result = simulate(model, child_config)
        rows.append(
            {
                "path": path_number,
                "final_pnl": result.final_pnl,
                "fills": result.fills,
                "final_inventory": int(result.path["inventory"].iloc[-1]),
                "max_absolute_inventory": result.max_absolute_inventory,
            }
        )
    return pd.DataFrame(rows)
