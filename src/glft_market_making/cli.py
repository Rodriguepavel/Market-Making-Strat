"""Command-line interface for the complete GLFT workflow."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .backtest import BacktestConfig, backtest_trades
from .calibration import calibrate_intensity, calibrate_price, seconds_from_timestamps
from .model import GLFTModel, ModelParameters
from .plotting import reproduce_theoretical_figures
from .simulation import SimulationConfig, monte_carlo, simulate


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--sigma", type=float, required=True, help="price volatility per sqrt(time)"
    )
    parser.add_argument("--A", type=float, required=True, help="arrival intensity at zero distance")
    parser.add_argument("--k", type=float, required=True, help="exponential intensity decay")
    parser.add_argument("--gamma", type=float, required=True, help="CARA absolute risk aversion")
    parser.add_argument("--Q", type=int, required=True, help="absolute inventory limit")
    parser.add_argument("--horizon", type=float, required=True, help="strategy horizon")
    parser.add_argument("--mu", type=float, default=0.0, help="reference-price drift")
    parser.add_argument("--xi", type=float, default=0.0, help="per-fill market impact")


def _model(namespace: argparse.Namespace) -> GLFTModel:
    return GLFTModel(
        ModelParameters(
            sigma=namespace.sigma,
            A=namespace.A,
            k=namespace.k,
            gamma=namespace.gamma,
            Q=namespace.Q,
            horizon=namespace.horizon,
            mu=namespace.mu,
            xi=namespace.xi,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="glft-mm", description="GLFT optimal market making")
    subparsers = parser.add_subparsers(dest="command", required=True)

    quotes = subparsers.add_parser("quotes", help="compute exact and asymptotic quotes")
    _add_model_arguments(quotes)
    quotes.add_argument("--time", type=float, default=0.0)
    quotes.add_argument("--inventory", type=int, default=0)
    quotes.add_argument("--mid", type=float, default=100.0)

    simulation = subparsers.add_parser("simulate", help="simulate one or more strategy paths")
    _add_model_arguments(simulation)
    simulation.add_argument("--dt", type=float, default=0.1)
    simulation.add_argument("--initial-price", type=float, default=100.0)
    simulation.add_argument("--seed", type=int, default=42)
    simulation.add_argument("--paths", type=int, default=1)
    simulation.add_argument("--output", type=Path)

    intensity = subparsers.add_parser(
        "calibrate-intensity", help="fit A and k from quote exposures"
    )
    intensity.add_argument("csv", type=Path)
    intensity.add_argument("--distance", default="distance")
    intensity.add_argument("--exposure", default="exposure")
    intensity.add_argument("--fills", default="fills")

    price = subparsers.add_parser("calibrate-price", help="fit arithmetic Brownian mu and sigma")
    price.add_argument("csv", type=Path)
    price.add_argument("--timestamp", default="timestamp")
    price.add_argument("--price", default="mid_price")

    replay = subparsers.add_parser("backtest", help="replay a trade-print CSV")
    _add_model_arguments(replay)
    replay.add_argument("csv", type=Path)
    replay.add_argument("--timestamp", default="timestamp")
    replay.add_argument("--price", default="price")
    replay.add_argument("--mid-column", default="mid_price")
    replay.add_argument("--tick-size", type=float, default=0.01)
    replay.add_argument("--refresh", type=float, default=1.0)
    replay.add_argument("--order-size", type=float, default=1.0)
    replay.add_argument("--output", type=Path, required=True)

    figures = subparsers.add_parser("figures", help="reproduce theoretical paper figures")
    figures.add_argument("--output", type=Path, default=Path("artifacts/figures"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "quotes":
        model = _model(args)
        payload = {
            "finite_horizon": asdict(model.quote(args.time, args.inventory, args.mid)),
            "asymptotic": asdict(model.asymptotic_quote(args.inventory, args.mid)),
            "gaussian_approximation": asdict(
                model.approximate_asymptotic_quote(args.inventory, args.mid)
            ),
        }
        print(json.dumps(payload, indent=2, allow_nan=False))
    elif args.command == "simulate":
        model = _model(args)
        config = SimulationConfig(dt=args.dt, initial_price=args.initial_price, seed=args.seed)
        if args.paths == 1:
            result = simulate(model, config)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                result.path.to_csv(args.output, index=False)
            print(
                json.dumps(
                    {
                        "final_pnl": result.final_pnl,
                        "fills": result.fills,
                        "max_absolute_inventory": result.max_absolute_inventory,
                    },
                    indent=2,
                )
            )
        else:
            summary = monte_carlo(model, args.paths, config)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                summary.to_csv(args.output, index=False)
            print(summary.describe().to_string())
    elif args.command == "calibrate-intensity":
        frame = pd.read_csv(args.csv)
        result = calibrate_intensity(frame[args.distance], frame[args.exposure], frame[args.fills])
        print(json.dumps(asdict(result), indent=2))
    elif args.command == "calibrate-price":
        frame = pd.read_csv(args.csv)
        times = seconds_from_timestamps(frame[args.timestamp])
        result = calibrate_price(frame[args.price], times)
        print(json.dumps(asdict(result), indent=2))
    elif args.command == "backtest":
        frame = pd.read_csv(args.csv)
        config = BacktestConfig(
            timestamp_column=args.timestamp,
            trade_price_column=args.price,
            mid_price_column=None if args.mid_column.lower() == "none" else args.mid_column,
            tick_size=args.tick_size,
            refresh_interval=args.refresh,
            order_size=args.order_size,
        )
        result = backtest_trades(_model(args), frame, config)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.events.to_csv(args.output, index=False)
        print(json.dumps({"final_pnl": result.final_pnl, "fills": result.fills}, indent=2))
    elif args.command == "figures":
        paths = reproduce_theoretical_figures(args.output)
        print("\n".join(str(path) for path in paths))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
