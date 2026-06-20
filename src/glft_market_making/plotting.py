"""Reproduce the theoretical figures of the GLFT paper."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .model import GLFTModel, ModelParameters


def _matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:  # pragma: no cover - depends on optional extra
        raise RuntimeError("plotting requires: pip install 'glft-market-making[plots]'") from error
    return plt


def _save(fig, destination: Path, name: str) -> Path:
    path = destination / name
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    return path


def reproduce_theoretical_figures(destination: str | Path) -> list[Path]:
    """Create paper-style Figures 1-8 and return the generated PNG paths.

    Figures 1-5 use the paper's displayed parameter sets. Figures 6-8 provide
    the comparative statics discussed in Section 6. The proprietary France
    Telecom data used for Figures 9-11 is not distributed with the article.
    """

    plt = _matplotlib()
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    base = ModelParameters(sigma=0.3, A=0.9, k=0.3, gamma=0.01, Q=30, horizon=600)
    model = GLFTModel(base)
    times = np.linspace(0, base.horizon, 121)
    grid = model.quote_grid(times)
    inventory_mesh, time_mesh = np.meshgrid(grid["inventories"], times)

    for key, number, title, zlabel in (
        ("bid", "01", "Optimal bid distance", "mid - bid [tick]"),
        ("ask", "02", "Optimal ask distance", "ask - mid [tick]"),
    ):
        fig = plt.figure(figsize=(9, 6))
        axis = fig.add_subplot(111, projection="3d")
        axis.plot_surface(inventory_mesh, time_mesh, grid[key], cmap="viridis", linewidth=0)
        axis.set(xlabel="Inventory", ylabel="Time [s]", zlabel=zlabel, title=title)
        paths.append(_save(fig, output, f"figure_{number}_{key}_surface.png"))
        plt.close(fig)

    spread = grid["bid"] + grid["ask"]
    fig = plt.figure(figsize=(9, 6))
    axis = fig.add_subplot(111, projection="3d")
    axis.plot_surface(inventory_mesh, time_mesh, spread, cmap="plasma", linewidth=0)
    axis.set(xlabel="Inventory", ylabel="Time [s]", zlabel="Spread [tick]", title="Optimal spread")
    paths.append(_save(fig, output, "figure_03_spread_surface.png"))
    plt.close(fig)

    comparison_models = [
        GLFTModel(ModelParameters(sigma=0.4, A=0.9, k=0.3, gamma=0.01, Q=30, horizon=600)),
        GLFTModel(ModelParameters(sigma=1.0, A=0.2, k=0.3, gamma=0.01, Q=30, horizon=600)),
    ]
    inventories = np.arange(-29, 30)
    for side, number in (("bid", "04"), ("ask", "05")):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
        for axis, current in zip(axes, comparison_models, strict=True):
            exact = [
                getattr(current.asymptotic_quote(int(q)), f"{side}_distance") for q in inventories
            ]
            approximate = [
                getattr(current.approximate_asymptotic_quote(int(q)), f"{side}_distance")
                for q in inventories
            ]
            axis.plot(inventories, exact, label="Eigenvector", linewidth=2)
            axis.plot(inventories, approximate, "--", label="Gaussian approximation")
            axis.set(
                title=f"sigma={current.params.sigma}, A={current.params.A}",
                xlabel="Inventory",
                ylabel="Distance [tick]",
            )
            axis.legend()
        paths.append(_save(fig, output, f"figure_{number}_{side}_asymptotic.png"))
        plt.close(fig)

    cases = [
        ("06", "sigma", [0.1, 0.3, 0.6], "Volatility"),
        ("07", "gamma", [0.005, 0.01, 0.03], "Risk aversion"),
        ("08", "k", [0.15, 0.3, 0.6], "Liquidity decay"),
    ]
    for number, field, values, title in cases:
        fig, axis = plt.subplots(figsize=(7, 4.5))
        for value in values:
            arguments = dict(sigma=0.3, A=0.9, k=0.3, gamma=0.01, Q=30, horizon=600)
            arguments[field] = value
            current = GLFTModel(ModelParameters(**arguments))
            bids = [current.asymptotic_quote(int(q)).bid_distance for q in inventories]
            axis.plot(inventories, bids, label=f"{field}={value}")
        axis.set(title=title, xlabel="Inventory", ylabel="Asymptotic bid distance [tick]")
        axis.legend()
        paths.append(_save(fig, output, f"figure_{number}_{field}.png"))
        plt.close(fig)
    return paths
